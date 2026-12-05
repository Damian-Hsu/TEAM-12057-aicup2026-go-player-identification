"""Bind the paired CNN physical axes to regenerated rows and the primary library."""
from argparse import ArgumentParser
from contextlib import closing
import hashlib
import io
import json
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd

from .. import PROJECT_ROOT
from ..features.index import file_sha256
from .portability import checked_record, project_path

DEFAULT = "models/training/paired_source_axes.json"
THREE_K = ("historical_human_raw_base", "historical_human_raw_additional")
NINE_D = "historical_human_raw_paired_9d"


def _npy_sha(values):
    data = io.BytesIO()
    np.save(data, np.asarray(values, dtype="<i8"), allow_pickle=False)
    return hashlib.sha256(data.getbuffer()).hexdigest()


def ordered_schedule(training, *, seed, epochs, batch):
    per_epoch = len(training) // batch
    rng = np.random.default_rng(seed)
    return np.stack([
        rng.permutation(training)[:per_epoch * batch].reshape(per_epoch, batch)
        for _ in range(epochs)
    ])


def _primary_rows(db, index, root):
    views = db.execute("""
        SELECT e.name, g.sgf_sha256, f.color, f.game_id, f.n_rows,
               s.path, s.sha256, a.source_key, a.physical_game_id, s.storage, f.row_start
        FROM features f
        JOIN extractors e USING (extractor_id)
        JOIN games g USING (game_id)
        JOIN shards s USING (shard_id)
        JOIN historical_view_axes a ON a.game_id=f.game_id AND a.color=f.color
            AND a.extractor_id=f.extractor_id AND a.shard_id=f.shard_id
            AND a.n_rows=f.n_rows AND a.row_start=f.row_start
        JOIN historical_sources h ON h.source_key=a.source_key
        WHERE e.name IN (?, ?, ?) AND h.origin='historical_import' AND h.acceptance_eligible=0
    """, (*THREE_K, NINE_D))
    lookup, shards = {}, {}
    for name, sgf, color, game, count, path, sha, source, physical, storage, start in views:
        key = name, sgf, color
        if key in lookup:
            raise ValueError(f"Ambiguous indexed paired view: {key}")
        if path not in shards:
            project_path(path, root=root, base=index.parent)
            blocks = json.loads(storage)
            if any(blocks.get(block) != "float16" for block in ("board_mean384", "played384")):
                raise ValueError(f"Paired shard is not indexed as raw FP16: {path}")
            shards[path] = sha
        if not sha or shards[path] != sha:
            raise ValueError(f"Missing or inconsistent indexed shard SHA: {path}")
        lookup[key] = (game, count, path, sha, source, physical, start)
    return lookup


def bind(config=DEFAULT, *, root=PROJECT_ROOT):
    root = Path(root).resolve()
    config_path = project_path(config, root=root)
    settings = json.loads(config_path.read_bytes())
    deep_path = project_path(settings["deep_source_config"], root=root)
    deep = json.loads(deep_path.read_bytes())
    if deep["index"] != "_features/index.sqlite":
        raise ValueError("Paired source binding requires the primary index")
    roster_path = checked_record(deep["roster"], root=root)
    receipt_path = checked_record(deep["roster_receipt"], root=root)
    receipt = json.loads(receipt_path.read_bytes())
    if (receipt.get("complete") is not True
            or any(receipt.get(key) is not False for key in (
                "historical_roster_used_as_generation_input", "learned_features_read", "historical_weights_read"))
            or roster_path != receipt_path.parent / "roster.parquet"
            or receipt["outputs"]["roster.parquet"]["sha256"] != file_sha256(roster_path)):
        raise ValueError("Paired source roster must come from the independent generator")
    roster = pd.read_parquet(roster_path)
    if (len(roster) != 100229 or not np.array_equal(roster.row, np.arange(len(roster)))
            or roster.duplicated(["sgf_sha256", "color"]).any()
            or not roster.role.isin(["train", "holdout"]).all()
            or not roster.color.isin(["B", "W"]).all()):
        raise ValueError("Invalid paired source order, roles or view identities")
    labels = roster.class_index.to_numpy()
    counts = np.array([len(turns) for turns in roster.turns], dtype=np.int64)
    if labels.dtype.kind not in "iu" or np.any(counts <= 0):
        raise ValueError("Invalid paired source labels or own-move counts")
    train = np.flatnonzero(roster.role.eq("train"))
    held = np.flatnonzero(roster.role.eq("holdout"))
    bounds = np.r_[0, counts.cumsum()]
    axes = dict(bounds=bounds, labels=labels, train_indices=train, holdout_indices=held)
    hashes = {name: _npy_sha(value) for name, value in axes.items()}
    if hashes != settings["original_axes_sha256"]:
        raise ValueError("Regenerated paired bank bounds, labels or splits differ from the original axes")

    schedule_settings = settings["schedule"]
    schedule = ordered_schedule(train, seed=schedule_settings["seed"],
        epochs=schedule_settings["epochs"], batch=schedule_settings["batch"])
    schedule_sha = _npy_sha(schedule)
    if schedule_sha != schedule_settings["sha256"]:
        raise ValueError("Regenerated paired schedule differs from the original physical row order")
    axes["schedule"] = schedule

    index = project_path(deep["index"], root=root)
    with closing(sqlite3.connect(index.as_uri() + "?mode=ro", uri=True)) as db, db:
        db.execute("BEGIN")
        indexed = _primary_rows(db, index, root)
        sources = {value[4] for key, value in indexed.items() if key[0] == NINE_D}
        if len(sources) != 1 or sum(name == NINE_D for name, _, _ in indexed) != len(roster):
            raise ValueError("Expected one complete paired 9D source in the primary index")
        source = sources.pop()
        metadata, = db.execute("SELECT metadata_json FROM historical_sources WHERE source_key=?", (source,)).fetchone()
        metadata = json.loads(metadata)
        if (json.loads(metadata["import_complete"]) is not True
                or json.loads(metadata["streamed_bank_sha256"]) != settings["original_nine_d_payload_sha256"]):
            raise ValueError("Paired 9D source does not have the verified full-stream SHA")
        three_k_sources = {value[4] for key, value in indexed.items() if key[0] in THREE_K}
        if len(three_k_sources) != 2:
            raise ValueError("Expected one 3K source per archive segment")
        three_k = {
            (source_key, row): json.loads(payload)
            for source_key, row, payload in db.execute("""
                SELECT source_key, archive_row, payload_json FROM historical_roster_rows
                WHERE source_key IN (?, ?)
            """, tuple(three_k_sources))
        }
        original = db.execute("""
            SELECT archive_row, payload_json FROM historical_roster_rows
            WHERE source_key=? ORDER BY archive_row
        """, (source,)).fetchall()
    if len(original) != len(roster):
        raise ValueError("Missing paired 9D original positional metadata")
    paired = []
    for r, (archive_row, payload) in zip(roster.itertuples(index=False), original, strict=True):
        a = indexed.get((THREE_K[r.row >= 54000], r.sgf_sha256, r.color))
        b = indexed.get((NINE_D, r.sgf_sha256, r.color))
        record = json.loads(payload)
        linked = three_k.get((a[4], record["linked_training_archive_row"])) if a else None
        digest = hashlib.sha256(json.dumps(r.turns.tolist(), separators=(",", ":")).encode()).hexdigest()
        role = {"train": "gradient_train", "holdout": "diagnostic_holdout"}[r.role]
        if (linked is None or b is None or a[:2] != b[:2] or b[1] != counts[r.row]
                or linked["physical_game_id"] != a[5] or linked["game_id"] != a[0]
                or linked["raw_sgf_sha256"] != r.sgf_sha256 or linked["source_game_id"] != r.game_id
                or linked["color"] != r.color or linked["player_id"] != r.player_id
                or linked["source_stop"] - linked["source_start"] != b[1]
                or archive_row != r.row or record["physical_game_id"] != b[5]
                or record["game_id"] != b[0] or record["color"] != r.color
                or record["player_label"] != r.class_index or record["source_split"] != role
                or record["source_start"] != bounds[r.row] or record["source_stop"] != bounds[r.row + 1]
                or record["original_ply_sha256"] != digest):
            raise ValueError(f"Paired primary feature axes differ at roster row {r.row}")
        paired.append((a, b))
    if len({(a[4], a[5]) for a, _ in paired}) != len(three_k):
        raise ValueError("Paired roster does not cover the complete 3K source metadata")
    axes["colors"] = roster.color.to_numpy()
    axes["turns"] = roster.turns.to_numpy()
    summary = dict(passed=True, games=len(paired), positions=int(bounds[-1]), training=len(train), holdout=len(held),
        original_axes_sha256=hashes, roster_sha256=file_sha256(roster_path),
        schedule_sha256=schedule_sha, schedule_shape=list(schedule.shape),
        schedule_seed=schedule_settings["seed"],
        three_k_shards=len({a[2] for a, _ in paired}), nine_d_shards=len({b[2] for _, b in paired}),
        primary_index_written=False, feature_values_read=False)
    return axes, paired, summary


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT)
    args = parser.parse_args()
    _, _, summary = bind(args.config)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
