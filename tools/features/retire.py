"""Plan and safely retire feature rows and unreferenced shards from index.sqlite."""
from __future__ import annotations

import argparse
from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3
import uuid
from filelock import FileLock

from .. import FEATURES_DIR
from ..storage import require_capacity
from .index import file_sha256

COMMIT_KEY_PREFIX = "retire_commit:"


def _ro(path: Path) -> sqlite3.Connection:
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    return db


def _has_table(db: sqlite3.Connection, name: str) -> bool:
    return db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)
    ).fetchone() is not None


def _write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf8") as handle:
        handle.write(json.dumps(payload, indent=2) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    tmp.replace(path)


def _plan_on_db(
    db: sqlite3.Connection,
    root: Path,
    extractor: str,
    *,
    dataset: str | None = None,
    pool: str | None = None,
    shard_ids: list[int] | None = None,
    include_unreferenced_shards: bool = False,
    require_replacement: str | None = None,
) -> dict:
    ext = db.execute(
        "SELECT extractor_id, name FROM extractors WHERE name=?", (extractor,)
    ).fetchone()
    if ext is None:
        raise LookupError(f"Extractor not found in index: {extractor}")
    ext_id = int(ext["extractor_id"])

    where = ["f.extractor_id = ?"]
    args: list = [ext_id]
    if dataset is not None or pool is not None:
        m_where = ["m.game_id = f.game_id", "m.color = f.color"]
        if dataset is not None:
            m_where.append("m.dataset = ?")
            args.append(dataset)
        if pool is not None:
            m_where.append("m.pool = ?")
            args.append(pool)
        where.append(f"EXISTS (SELECT 1 FROM memberships m WHERE {' AND '.join(m_where)})")
    if shard_ids is not None:
        ids = sorted({int(s) for s in shard_ids})
        if not ids:
            raise ValueError("shard_ids must not be empty when provided")
        where.append(f"f.shard_id IN ({','.join('?' * len(ids))})")
        args.extend(ids)

    target_rows = db.execute(
        f"SELECT f.game_id, f.color, f.shard_id FROM features f "
        f"WHERE {' AND '.join(where)} ORDER BY f.shard_id, f.game_id, f.color",
        args,
    ).fetchall()
    target_views = [(int(r["game_id"]), str(r["color"])) for r in target_rows]
    target_set = set(target_views)
    touched_shards = sorted({int(r["shard_id"]) for r in target_rows})

    candidate_shards = set(touched_shards)
    if include_unreferenced_shards:
        extra_where = [
            "s.extractor_id = ?",
            "NOT EXISTS (SELECT 1 FROM features f WHERE f.shard_id = s.shard_id)",
        ]
        extra_args: list = [ext_id]
        if shard_ids is not None:
            ids = sorted({int(s) for s in shard_ids})
            extra_where.append(f"s.shard_id IN ({','.join('?' * len(ids))})")
            extra_args.extend(ids)
        for row in db.execute(
            f"SELECT s.shard_id FROM shards s WHERE {' AND '.join(extra_where)}", extra_args
        ):
            candidate_shards.add(int(row["shard_id"]))

    affected_other_memberships: list[dict] = []
    if (dataset is not None or pool is not None) and target_views:
        for gid, color in target_views:
            for m in db.execute(
                "SELECT DISTINCT dataset, pool, role FROM memberships WHERE game_id=? AND color=?",
                (gid, color),
            ):
                if (dataset is not None and m["dataset"] != dataset) or (
                    pool is not None and m["pool"] != pool
                ):
                    affected_other_memberships.append(
                        dict(game_id=gid, color=color, dataset=m["dataset"], pool=m["pool"], role=m["role"])
                    )

    replacement_report = None
    if require_replacement is not None:
        if require_replacement == extractor:
            raise ValueError("Replacement extractor must differ from retired extractor")
        rep = db.execute(
            "SELECT extractor_id FROM extractors WHERE name=?", (require_replacement,)
        ).fetchone()
        if rep is None:
            raise LookupError(f"Replacement extractor not found: {require_replacement}")
        rep_id = int(rep["extractor_id"])
        missing_replacement = []
        for gid, color in target_views:
            hit = db.execute(
                "SELECT 1 FROM features WHERE game_id=? AND color=? AND extractor_id=?",
                (gid, color, rep_id),
            ).fetchone()
            if hit is None:
                missing_replacement.append([gid, color])
        replacement_report = dict(
            extractor=require_replacement,
            required_views=len(target_views),
            covered_views=len(target_views) - len(missing_replacement),
            missing_views=missing_replacement,
            complete=len(missing_replacement) == 0,
        )

    has_hist_axes = _has_table(db, "historical_view_axes")
    retire_shards = []
    shared_shards_preserved = []
    blocked_historical_shards = []

    for sid in sorted(candidate_shards):
        srow = db.execute(
            "SELECT shard_id, extractor_id, path, n_rows, sha256 FROM shards WHERE shard_id=?",
            (sid,),
        ).fetchone()
        if srow is None:
            continue
        if int(srow["extractor_id"]) != ext_id:
            raise ValueError(f"Shard {sid} does not belong to extractor {extractor}")

        remaining = 0
        for frow in db.execute(
            "SELECT game_id, color, extractor_id FROM features WHERE shard_id=?", (sid,)
        ):
            if int(frow["extractor_id"]) == ext_id and (int(frow["game_id"]), str(frow["color"])) in target_set:
                continue
            remaining += 1

        if remaining > 0:
            shared_shards_preserved.append(
                dict(shard_id=sid, path=srow["path"], remaining_views=remaining)
            )
            continue

        if has_hist_axes:
            h_refs = db.execute(
                "SELECT COUNT(*) FROM historical_view_axes WHERE shard_id=?", (sid,)
            ).fetchone()[0]
            if h_refs > 0:
                blocked_historical_shards.append(
                    dict(shard_id=sid, path=srow["path"], historical_view_axes_refs=int(h_refs))
                )
                continue

        resolved = (root / srow["path"]).resolve()
        resolved.relative_to(root)
        exists = resolved.is_file()
        size = resolved.stat().st_size if exists else 0
        actual_sha = file_sha256(resolved) if exists else None
        if exists and actual_sha != srow["sha256"]:
            raise ValueError(f"Shard checksum mismatch before retire: {srow['path']}")

        retire_shards.append(
            dict(
                shard_id=sid,
                path=srow["path"],
                sha256=srow["sha256"],
                exists=exists,
                bytes=size,
            )
        )

    return dict(
        operation="retire_plan",
        extractor=extractor,
        extractor_id=ext_id,
        filters=dict(
            dataset=dataset,
            pool=pool,
            shard_ids=shard_ids,
            include_unreferenced_shards=include_unreferenced_shards,
        ),
        target_views=[[g, c] for g, c in target_views],
        target_view_count=len(target_views),
        retire_shards=retire_shards,
        retire_shard_count=len(retire_shards),
        reclaim_bytes=sum(s["bytes"] for s in retire_shards),
        shared_shards_preserved=shared_shards_preserved,
        blocked_historical_shards=blocked_historical_shards,
        affected_other_memberships=affected_other_memberships,
        replacement=replacement_report,
        primary_index_written=False,
        deleted_files=0,
    )


def plan(
    extractor: str,
    *,
    features_dir: str | Path = FEATURES_DIR,
    dataset: str | None = None,
    pool: str | None = None,
    shard_ids: list[int] | None = None,
    include_unreferenced_shards: bool = False,
    require_replacement: str | None = None,
) -> dict:
    """Read-only retirement plan: exact features rows, 0-ref shards, and safety checks."""
    root = Path(features_dir).resolve()
    with closing(_ro(root / "index.sqlite")) as db:
        return _plan_on_db(
            db,
            root,
            extractor,
            dataset=dataset,
            pool=pool,
            shard_ids=shard_ids,
            include_unreferenced_shards=include_unreferenced_shards,
            require_replacement=require_replacement,
        )


def _finish_pending_locked(jpath: Path, root: Path) -> dict:
    journal = json.loads(jpath.read_text(encoding="utf8"))
    op_id = journal.get("operation_id")
    if not op_id:
        raise ValueError("Retirement journal is missing operation_id")

    # Hold SQLite's exclusive write lock (BEGIN IMMEDIATE) across live-ref check,
    # SHA verification, and physical unlink so concurrent FeatureIndex.commit_shard
    # writers cannot re-register a shard between snapshot and unlink.
    db = sqlite3.connect(root / "index.sqlite", isolation_level=None)
    db.row_factory = sqlite3.Row
    try:
        db.execute("BEGIN IMMEDIATE")
        marker_row = db.execute(
            "SELECT value FROM meta WHERE key=?", (COMMIT_KEY_PREFIX + op_id,)
        ).fetchone()
        if marker_row is None:
            raise ValueError("Cannot unlink physical shards before primary index commit")
        marker = json.loads(marker_row["value"])
        if journal.get("extractor") and marker.get("extractor") != journal.get("extractor"):
            raise ValueError("Commit marker extractor does not match journal")

        # Authoritative counts & identity from the committed DB marker.
        journal["db_committed"] = True
        journal["extractor"] = marker["extractor"]
        journal["deleted_feature_rows"] = int(marker["deleted_feature_rows"])
        journal["deleted_shard_rows"] = int(marker["deleted_shard_rows"])
        if not journal.get("pending_unlinks") and not journal.get("unlinked") and marker.get("pending_unlinks"):
            journal["pending_unlinks"] = list(marker["pending_unlinks"])

        active_paths: set[str] = set()
        active_resolved: set[Path] = set()
        for row in db.execute("SELECT path FROM shards"):
            rel = str(row["path"])
            active_paths.add(rel)
            active_resolved.add((root / rel).resolve())

        remaining = []
        unlinked = list(journal.get("unlinked", []))
        errors = []
        for item in journal.get("pending_unlinks", []):
            rel = item["path"]
            resolved = (root / rel).resolve()
            resolved.relative_to(root)
            if rel in active_paths or resolved in active_resolved:
                errors.append(dict(path=rel, error="re_registered_active_shard"))
                remaining.append(item)
                continue
            if not resolved.exists():
                unlinked.append(rel)
                continue
            if file_sha256(resolved) != item["sha256"]:
                errors.append(dict(path=rel, error="checksum_mismatch"))
                remaining.append(item)
                continue
            try:
                resolved.unlink()
                unlinked.append(rel)
            except OSError as exc:
                errors.append(dict(path=rel, error=str(exc)))
                remaining.append(item)
    finally:
        if db.in_transaction:
            db.rollback()
        db.close()

    journal["pending_unlinks"] = remaining
    journal["unlinked"] = unlinked
    journal["unlink_errors"] = errors
    journal["status"] = "completed" if not remaining else "pending_unlink"
    _write_json_atomic(jpath, journal)
    return journal


def finish_pending(journal_path: str | Path, *, features_dir: str | Path = FEATURES_DIR) -> dict:
    """Resume post-commit physical unlinks under the main index lock with live ref checks."""
    root = Path(features_dir).resolve()
    jpath = Path(journal_path).resolve()
    jpath.relative_to(root)
    (root / "recovery").mkdir(parents=True, exist_ok=True)
    with FileLock(str(root / "recovery/main_index_registration.lock"), timeout=0):
        return _finish_pending_locked(jpath, root)


def retire(
    extractor: str,
    *,
    features_dir: str | Path = FEATURES_DIR,
    dataset: str | None = None,
    pool: str | None = None,
    shard_ids: list[int] | None = None,
    include_unreferenced_shards: bool = False,
    require_replacement: str | None = None,
    backup: str | Path | None = None,
    journal: str | Path | None = None,
    execute: bool = False,
) -> dict:
    """Plan or execute atomic DB retirement followed by journaled physical shard cleanup."""
    if not execute:
        return plan(
            extractor,
            features_dir=features_dir,
            dataset=dataset,
            pool=pool,
            shard_ids=shard_ids,
            include_unreferenced_shards=include_unreferenced_shards,
            require_replacement=require_replacement,
        )

    if backup is None or journal is None:
        raise ValueError("Explicit new backup and journal paths under features_dir are required")

    root = Path(features_dir).resolve()
    backup_path = Path(backup).resolve()
    journal_path = Path(journal).resolve()
    backup_path.relative_to(root)
    journal_path.relative_to(root)

    (root / "recovery").mkdir(parents=True, exist_ok=True)
    with FileLock(str(root / "recovery/main_index_registration.lock"), timeout=0):
        require_capacity(
            root, (root / "index.sqlite").stat().st_size * 2 + 64 * 2**20, reserve_gib=12, margin_gib=0.25
        )
        if backup_path.exists():
            raise FileExistsError(backup_path)
        if journal_path.exists():
            raise FileExistsError(journal_path)
        backup_path.parent.mkdir(parents=True, exist_ok=True)

        db = sqlite3.connect(root / "index.sqlite", isolation_level=None)
        db.row_factory = sqlite3.Row
        saved = sqlite3.connect(backup_path)
        try:
            db.backup(saved)
        finally:
            saved.close()

        op_id = uuid.uuid4().hex
        committed = False
        state = dict(
            operation="retire_execute",
            operation_id=op_id,
            status="db_pending",
            extractor=extractor,
            backup=backup_path.relative_to(root).as_posix(),
            db_committed=False,
            deleted_feature_rows=0,
            deleted_shard_rows=0,
            pending_unlinks=[],
            unlinked=[],
            unlink_errors=[],
        )
        try:
            db.execute("PRAGMA foreign_keys=ON")
            db.execute("BEGIN IMMEDIATE")
            # Re-compute and validate the entire plan inside the exclusive transaction.
            planned = _plan_on_db(
                db,
                root,
                extractor,
                dataset=dataset,
                pool=pool,
                shard_ids=shard_ids,
                include_unreferenced_shards=include_unreferenced_shards,
                require_replacement=require_replacement,
            )
            if planned["blocked_historical_shards"]:
                raise ValueError("Blocked: target shards are referenced by historical_view_axes provenance")
            if planned["replacement"] is not None and not planned["replacement"]["complete"]:
                raise ValueError(
                    f"Blocked: replacement {require_replacement!r} is missing "
                    f"{len(planned['replacement']['missing_views'])} views"
                )
            state["pending_unlinks"] = [
                dict(path=s["path"], sha256=s["sha256"], shard_id=s["shard_id"])
                for s in planned["retire_shards"]
                if s["exists"]
            ]
            _write_json_atomic(journal_path, state)

            ext_id = planned["extractor_id"]
            for gid, color in planned["target_views"]:
                cur = db.execute(
                    "DELETE FROM features WHERE game_id=? AND color=? AND extractor_id=?",
                    (gid, color, ext_id),
                )
                state["deleted_feature_rows"] += cur.rowcount
            for s in planned["retire_shards"]:
                cur = db.execute("DELETE FROM shards WHERE shard_id=?", (s["shard_id"],))
                state["deleted_shard_rows"] += cur.rowcount
            marker_payload = dict(
                extractor=extractor,
                status="committed",
                deleted_feature_rows=state["deleted_feature_rows"],
                deleted_shard_rows=state["deleted_shard_rows"],
                pending_unlinks=state["pending_unlinks"],
            )
            db.execute(
                "INSERT INTO meta (key, value) VALUES (?, ?)",
                (COMMIT_KEY_PREFIX + op_id, json.dumps(marker_payload)),
            )
            if db.execute("PRAGMA foreign_key_check").fetchall():
                raise ValueError("Foreign key check failed during retirement")
            db.commit()
            committed = True
        except BaseException:
            if not committed:
                if db.in_transaction:
                    db.rollback()
                state["status"] = "rolled_back"
                _write_json_atomic(journal_path, state)
            raise
        finally:
            db.close()

        state["db_committed"] = True
        state["status"] = "pending_unlink" if state["pending_unlinks"] else "completed"
        _write_json_atomic(journal_path, state)
        return _finish_pending_locked(journal_path, root)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--extractor")
    p.add_argument("--features-dir", type=Path, default=FEATURES_DIR)
    p.add_argument("--dataset")
    p.add_argument("--pool")
    p.add_argument("--shard-id", type=int, action="append")
    p.add_argument("--include-unreferenced-shards", action="store_true")
    p.add_argument("--require-replacement")
    p.add_argument("--backup", type=Path)
    p.add_argument("--journal", type=Path)
    p.add_argument("--execute", action="store_true")
    p.add_argument("--resume-journal", type=Path)
    args = p.parse_args()
    if args.resume_journal is not None:
        result = finish_pending(args.resume_journal, features_dir=args.features_dir)
    else:
        if not args.extractor:
            p.error("--extractor is required unless --resume-journal is given")
        result = retire(
            args.extractor,
            features_dir=args.features_dir,
            dataset=args.dataset,
            pool=args.pool,
            shard_ids=args.shard_id,
            include_unreferenced_shards=args.include_unreferenced_shards,
            require_replacement=args.require_replacement,
            backup=args.backup,
            journal=args.journal,
            execute=args.execute,
        )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
