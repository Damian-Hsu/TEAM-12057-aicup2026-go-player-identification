"""Feature index: one SQLite file that knows every game and every extracted feature.

Every game is registered once, keyed by the SHA-256 of its SGF text. Where the
game is used (training, validation pools, official reference or query sets) is
stored separately in `memberships`. Extracted features live in shard files on
disk; `features` records which shard rows hold one (game, colour, extractor).

Extraction asks `missing()` for the views that have no features yet, writes a
new shard, and calls `commit_shard()`; the shard and all its rows become
visible in one transaction, so an interrupted run leaves nothing half-written
and a rerun only extracts what is still missing.
"""
from __future__ import annotations

from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
from pathlib import Path
import sqlite3

SCHEMA_VERSION = 1

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
-- One row per distinct SGF text.
CREATE TABLE IF NOT EXISTS games (
    game_id     INTEGER PRIMARY KEY,
    sgf_sha256  TEXT NOT NULL UNIQUE,
    n_moves     INTEGER NOT NULL,
    handicap    INTEGER NOT NULL,
    source_file TEXT NOT NULL,      -- relative to the project root
    source_row  INTEGER NOT NULL,   -- 0-based data row in that file
    source_col  TEXT NOT NULL       -- column holding the SGF (sgf_content, sgf_1 ...)
);
-- Where a game is used. `color` is the target player's colour in that use.
CREATE TABLE IF NOT EXISTS memberships (
    dataset   TEXT NOT NULL,        -- official / training / validate
    pool      TEXT NOT NULL,        -- pub, priv, pub2, priv2, train, A, B
    role      TEXT NOT NULL,        -- train, reference, query
    item_id   TEXT NOT NULL,        -- official game_id, question_id for queries, rank:game_id for training
    slot      INTEGER NOT NULL,     -- game position inside a question (0 otherwise)
    game_id   INTEGER NOT NULL REFERENCES games(game_id),
    color     TEXT NOT NULL CHECK (color IN ('B', 'W')),
    player_id TEXT,                 -- NULL for queries
    rank      TEXT,                 -- training data only
    PRIMARY KEY (dataset, pool, role, item_id, slot)
);
CREATE INDEX IF NOT EXISTS memberships_game ON memberships(game_id, color);
CREATE TABLE IF NOT EXISTS extractors (
    extractor_id   INTEGER PRIMARY KEY,
    name           TEXT NOT NULL UNIQUE,
    profile        TEXT NOT NULL,
    weights_sha256 TEXT NOT NULL,
    config_sha256  TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS shards (
    shard_id     INTEGER PRIMARY KEY,
    extractor_id INTEGER NOT NULL REFERENCES extractors(extractor_id),
    path         TEXT NOT NULL UNIQUE,  -- relative to the features folder
    n_rows       INTEGER NOT NULL,
    sha256       TEXT NOT NULL
);
-- Provenance columns of shards (added in place to older indexes, see PROVENANCE):
--   replay_rule      board replay rules used for the inputs (katago.REPLAY_RULES)
--   gpu              device that ran the network ("cpu" for saved replays)
--   torch, cuda, cudnn   library versions on that machine
--   cudnn_benchmark  1 if cuDNN autotuning was on
--   batch_positions  positions per network forward
--   forward_precision  fp32 or bf16 (autocast) in the network forward
--   storage          stored dtype of each block, JSON {block: dtype}
-- One row per (game, colour, extractor): rows [row_start, row_start + n_rows) of a shard.
CREATE TABLE IF NOT EXISTS features (
    game_id      INTEGER NOT NULL REFERENCES games(game_id),
    color        TEXT NOT NULL CHECK (color IN ('B', 'W')),
    extractor_id INTEGER NOT NULL REFERENCES extractors(extractor_id),
    shard_id     INTEGER NOT NULL REFERENCES shards(shard_id),
    row_start    INTEGER NOT NULL,
    n_rows       INTEGER NOT NULL,
    PRIMARY KEY (game_id, color, extractor_id)
);
"""


PROVENANCE = {"replay_rule": "TEXT", "gpu": "TEXT", "torch": "TEXT", "cuda": "TEXT", "cudnn": "TEXT",
              "cudnn_benchmark": "INTEGER", "batch_positions": "INTEGER", "forward_precision": "TEXT",
              "storage": "TEXT"}


def sgf_sha256(sgf: str) -> str:
    """Return the SHA256 of the exact UTF-8 SGF text without normalization."""
    return hashlib.sha256(sgf.encode("utf-8")).hexdigest()


def file_sha256(path: Path) -> str:
    """Stream a file and return its hexadecimal SHA256 digest."""
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


@dataclass(frozen=True)
class Membership:
    """Describe one source SGF's use in a dataset/pool/role/item slot.

    color is the target perspective; player_id/rank may be absent for queries.
    sgf is the exact source text. source_file, source_row and source_col locate it
    relative to the data root. Registration deduplicates games by SGF SHA while
    retaining separate memberships; these fields are not physical shard offsets.
    """

    dataset: str
    pool: str
    role: str
    item_id: str
    slot: int
    color: str
    player_id: str | None
    rank: str | None
    sgf: str
    source_file: str
    source_row: int
    source_col: str


@dataclass(frozen=True)
class View:
    """Identify one indexed game and target color selected for feature extraction.

    game_id is the primary library ID, not an external archive row/key. The SGF
    digest and relative source coordinates let the extractor recover its exact
    input text. Distinct pool memberships do not create a new view identity.
    """

    game_id: int
    color: str
    sgf_sha256: str
    source_file: str
    source_row: int
    source_col: str


@dataclass(frozen=True)
class FeatureRows:
    """Locate one game/color's contiguous leading-axis rows in a completed shard.

    row_start is a zero-based physical row offset, and n_rows is its extent. These
    are not SGF ply numbers; a per-move shard's turns array stores those separately.
    Archive game aggregates may instead use a declared one-row-per-game recipe.
    """

    game_id: int
    color: str
    row_start: int
    n_rows: int


def _sgf_stats(sgf: str) -> tuple[int, int]:
    moves = sgf.count(";B[") + sgf.count(";W[")
    handicap = 0
    start = sgf.find("HD[")
    if start >= 0:
        end = sgf.find("]", start)
        handicap = int(sgf[start + 3:end] or 0)
    return moves, handicap


class FeatureIndex:
    """Manage game memberships, extractor identities, and relative shard locations.

    ``path`` identifies the SQLite database and ``db`` exposes its connection.
    Use as a context manager or call close. Read-only mode verifies schema_version
    and prohibits queries that write; writable mode initializes/migrates the schema
    and uses WAL. Membership registration and shard publication are distinct steps.
    The index stores row locations/provenance, not the neural feature values.
    """

    def __init__(self, path: str | Path, *, read_only: bool = False):
        """Open the index read-only or initialize its writable schema.

        ``path`` is the SQLite file. With read_only=True the file must already exist,
        the schema must match, and query_only is enabled; no migration is performed.
        Otherwise create parents, tables, missing runtime-provenance columns and schema
        metadata. Unsupported schema raises RuntimeError; SQLite/file errors propagate.
        Keep the connection open until close or context-manager exit.
        """
        self.path = Path(path)
        if read_only:
            self.db = sqlite3.connect(self.path.resolve().as_uri() + '?mode=ro', uri=True)
            try:
                self.db.execute('PRAGMA query_only=ON')
                found = self.db.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()
                if found is None or int(found[0]) != SCHEMA_VERSION:
                    raise RuntimeError('Unsupported feature index schema')
            except BaseException:
                self.db.close()
                raise
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path)
        self.db.execute("PRAGMA foreign_keys = ON")
        self.db.execute("PRAGMA journal_mode = WAL")
        self.db.executescript(SCHEMA)
        present = {r[1] for r in self.db.execute("PRAGMA table_info(shards)")}
        with self.db:
            for column, kind in PROVENANCE.items():
                if column not in present:
                    self.db.execute(f"ALTER TABLE shards ADD COLUMN {column} {kind}")
        found = self.db.execute("SELECT value FROM meta WHERE key = 'schema_version'").fetchone()
        if found is None:
            with self.db:
                self.db.execute("INSERT INTO meta VALUES ('schema_version', ?)", (str(SCHEMA_VERSION),))
        elif int(found[0]) != SCHEMA_VERSION:
            raise RuntimeError(f"{self.path}: schema {found[0]}, expected {SCHEMA_VERSION}; delete it and rebuild")

    def close(self) -> None:
        """Close this index connection."""
        self.db.close()

    def __enter__(self) -> FeatureIndex:
        """Return this open FeatureIndex for a with block."""
        return self

    def __exit__(self, *exc) -> None:
        """Close the connection on leaving the with block without suppressing errors."""
        self.close()

    # ---- registration -------------------------------------------------
    def register(self, members: Iterable[Membership], dataset_dir: Path, batch: int = 20000) -> tuple[int, int]:
        """Register source games and their membership uses in batches.

        Args:
            members: Iterable of Membership records with exact SGF text and source axes.
            dataset_dir: Root against which relative source files are resolved.
            batch: Number of pending memberships per registration transaction.

        Returns:
            (new_games, new_memberships); repeated identical uses add no records.

        Games are deduplicated by exact SGF SHA256. An existing missing source location
        may be updated to a currently available one. A membership that now identifies a
        different game/color raises ValueError. Writes the games and memberships tables
        but never extracts arrays; SQLite errors propagate and transactions roll back.
        """
        self.dataset_dir = Path(dataset_dir)
        new_games = new_members = 0
        pending: list[Membership] = []

        def flush() -> None:
            nonlocal new_games, new_members
            with self.db:
                for m in pending:
                    sha = sgf_sha256(m.sgf)
                    row = self.db.execute("SELECT game_id, source_file, source_row, source_col FROM games"
                                          " WHERE sgf_sha256 = ?", (sha,)).fetchone()
                    if row is None:
                        moves, handicap = _sgf_stats(m.sgf)
                        cur = self.db.execute(
                            "INSERT INTO games (sgf_sha256, n_moves, handicap, source_file, source_row, source_col)"
                            " VALUES (?,?,?,?,?,?)", (sha, moves, handicap, m.source_file, m.source_row, m.source_col))
                        game_id = cur.lastrowid
                        new_games += 1
                    else:
                        game_id = row[0]
                        if row[1] == m.source_file and (row[2], row[3]) != (m.source_row, m.source_col):
                            pass  # same file, another copy of the game: keep the first location
                        elif row[1] != m.source_file and not (self.dataset_dir / row[1]).exists():
                            # the data folder was moved or renamed: point at the file seen now
                            self.db.execute("UPDATE games SET source_file=?, source_row=?, source_col=? WHERE game_id=?",
                                            (m.source_file, m.source_row, m.source_col, game_id))
                    key = (m.dataset, m.pool, m.role, m.item_id, m.slot)
                    old = self.db.execute(
                        "SELECT game_id, color FROM memberships WHERE dataset=? AND pool=? AND role=? AND item_id=? AND slot=?",
                        key).fetchone()
                    if old is None:
                        self.db.execute("INSERT INTO memberships VALUES (?,?,?,?,?,?,?,?,?)",
                                        (*key, game_id, m.color, m.player_id, m.rank))
                        new_members += 1
                    elif tuple(old) != (game_id, m.color):
                        raise ValueError(f"membership {key} changed: was game {old[0]}/{old[1]}, now {game_id}/{m.color}")
            pending.clear()

        for m in members:
            if m.color not in ("B", "W"):
                raise ValueError(f"{m.source_file} row {m.source_row}: colour {m.color!r}")
            pending.append(m)
            if len(pending) >= batch:
                flush()
        flush()
        return new_games, new_members

    # ---- extraction bookkeeping ---------------------------------------
    def extractor_id(self, name: str, profile: str, weights_sha256: str, config_sha256: str) -> int:
        """Register a recipe identity or return the ID of the identical existing recipe.

        name uniquely binds profile, weights_sha256 and config_sha256. A different
        tuple under the same name raises ValueError instead of replacing the recipe.
        This method may insert/commit one extractor row; it does not inspect a model.
        """
        row = self.db.execute("SELECT extractor_id, profile, weights_sha256, config_sha256 FROM extractors WHERE name=?",
                              (name,)).fetchone()
        if row is None:
            with self.db:
                return self.db.execute("INSERT INTO extractors (name, profile, weights_sha256, config_sha256) VALUES (?,?,?,?)",
                                       (name, profile, weights_sha256, config_sha256)).lastrowid
        if tuple(row[1:]) != (profile, weights_sha256, config_sha256):
            raise ValueError(f"extractor {name!r} already registered with different weights or settings")
        return row[0]

    def missing(self, extractor_id: int, *, dataset=None, pool=None, role=None) -> list[View]:
        """Return distinct feature-missing views in game-ID/color order.

        dataset, pool and role each accept a string, an iterable of strings, or None
        for all memberships. Only views without the requested extractor_id are returned.
        This is a metadata query and does not validate existing shard bytes or extract
        missing data. Each result is a View with exact SGF source coordinates.
        """
        where, args = ["f.game_id IS NULL"], [extractor_id]
        for column, value in (("dataset", dataset), ("pool", pool), ("role", role)):
            if value is None:
                continue
            values = [value] if isinstance(value, str) else list(value)
            where.append(f"m.{column} IN ({','.join('?' * len(values))})")
            args.extend(values)
        rows = self.db.execute(f"""
            SELECT DISTINCT g.game_id, m.color, g.sgf_sha256, g.source_file, g.source_row, g.source_col
            FROM memberships m JOIN games g ON g.game_id = m.game_id
            LEFT JOIN features f ON f.game_id = m.game_id AND f.color = m.color AND f.extractor_id = ?
            WHERE {' AND '.join(where)}
            ORDER BY g.game_id, m.color""", args).fetchall()
        return [View(*r) for r in rows]

    def commit_shard(self, extractor_id: int, features_dir: Path, shard_path: Path,
                     rows: list[FeatureRows], provenance: dict | None = None, *, fresh_receipt: dict | None = None) -> int:
        """Atomically register a finished shard, its view offsets, and optional fresh provenance.

        Args:
            extractor_id: Previously registered recipe identity.
            features_dir: Library root; shard_path must resolve below this directory.
            shard_path: Complete, already written NPZ to hash and publish in the index.
            rows: FeatureRows describing each view's leading-axis slice.
            provenance: Optional runtime fields listed in PROVENANCE; absent values stay NULL.
            fresh_receipt: Optional independently extracted receipt validated against
                the rows, recipe, source evidence and computed shard digest.

        Return the new shard ID. Inserts shard metadata, all feature rows, and fresh
        receipt tables in one SQLite transaction. Validation or uniqueness failures
        propagate and roll back index publication; this function neither writes nor
        deletes the NPZ. It does not synthesize provenance for historical imports.
        """
        rel = shard_path.resolve().relative_to(Path(features_dir).resolve()).as_posix()
        n_rows = max((r.row_start + r.n_rows for r in rows), default=0)
        digest = file_sha256(shard_path)
        with self.db:
            if fresh_receipt is not None:
                from .provenance import validate_for_commit
                validate_for_commit(self.db,extractor_id,rows,digest,fresh_receipt)
            prov = {k: (provenance or {}).get(k) for k in PROVENANCE}
            shard_id = self.db.execute(
                f"INSERT INTO shards (extractor_id, path, n_rows, sha256, {', '.join(prov)}) "
                f"VALUES (?,?,?,?,{','.join('?' * len(prov))})",
                (extractor_id, rel, n_rows, digest, *prov.values())).lastrowid
            self.db.executemany("INSERT INTO features VALUES (?,?,?,?,?,?)",
                                [(r.game_id, r.color, extractor_id, shard_id, r.row_start, r.n_rows) for r in rows])
            if fresh_receipt is not None:
                from .provenance import store
                store(self.db,shard_id,fresh_receipt)
        return shard_id

    # ---- lookup --------------------------------------------------------
    def members(self, dataset: str, pool: str, role: str) -> list[sqlite3.Row]:
        """Return one dataset/pool/role's joined membership rows ordered by item_id and slot."""
        self.db.row_factory = sqlite3.Row
        try:
            return self.db.execute("""
                SELECT m.*, g.sgf_sha256, g.n_moves, g.handicap, g.source_file, g.source_row, g.source_col
                FROM memberships m JOIN games g USING (game_id)
                WHERE m.dataset=? AND m.pool=? AND m.role=? ORDER BY m.item_id, m.slot""",
                (dataset, pool, role)).fetchall()
        finally:
            self.db.row_factory = None

    def locate(self, extractor_id: int, views: Iterable[tuple[int, str]]) -> Iterator[tuple[str, int, int]]:
        """Yield (relative shard path, row_start, n_rows) in requested view order.

        ``views`` contains (game_id, color) pairs. Every pair must have the requested
        extractor_id; a missing pair raises LookupError at that point. Offsets refer to
        the shard's leading row axis, not SGF plies. No file is opened or mutated.
        """
        for game_id, color in views:
            row = self.db.execute("""
                SELECT s.path, f.row_start, f.n_rows FROM features f JOIN shards s USING (shard_id)
                WHERE f.game_id=? AND f.color=? AND f.extractor_id=?""", (game_id, color, extractor_id)).fetchone()
            if row is None:
                raise LookupError(f"game {game_id}/{color} has no features from extractor {extractor_id}; run features.extract first")
            yield row

    def summary(self) -> dict:
        """Return counts of games, scoped memberships, and views per registered extractor."""
        q = lambda sql: self.db.execute(sql).fetchall()
        return {
            "games": q("SELECT COUNT(*) FROM games")[0][0],
            "memberships": {f"{d}/{p}/{r}": n for d, p, r, n in
                            q("SELECT dataset, pool, role, COUNT(*) FROM memberships GROUP BY 1,2,3 ORDER BY 1,2,3")},
            "features": {name: n for name, n in
                         q("SELECT e.name, COUNT(f.game_id) FROM extractors e LEFT JOIN features f USING (extractor_id) GROUP BY e.name")},
        }


@contextmanager
def open_index(features_dir: str | Path):
    """Yield a writable FeatureIndex for features_dir/index.sqlite and close it on exit."""
    index = FeatureIndex(Path(features_dir) / "index.sqlite")
    try:
        yield index
    finally:
        index.close()
