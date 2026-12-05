"""Read the official files into index memberships.

Official test data (both task formats, public and private), in dataset/testing/ (kept in the project; the official download has closed):
  player_identification_candidates{,2}_{public,private}.csv  game_id, player_id, sgf_content, color
  player_identification_test{,2}_{public,private}.csv        question_id, num_games, sgf_1..20, color_1..20
Training data v1.1 (_training/train_<rank>.csv, downloaded): player_id, game_id, rank, color, sgf_content
"""
from __future__ import annotations

from collections.abc import Iterator
import csv
from pathlib import Path

from ..features.index import Membership

csv.field_size_limit(1 << 30)

# pool name -> (candidates file, questions file)
OFFICIAL_POOLS = {
    "pub": ("player_identification_candidates_public.csv", "player_identification_test_public.csv"),
    "priv": ("player_identification_candidates_private.csv", "player_identification_test_private.csv"),
    "pub2": ("player_identification_candidates2_public.csv", "player_identification_test2_public.csv"),
    "priv2": ("player_identification_candidates2_private.csv", "player_identification_test2_private.csv"),
}
# Paths are relative to the project root, which is also how the index stores them.
TESTING_DIR = "dataset/testing"
TEMPLATE = f"{TESTING_DIR}/sample_submission_player_v2.csv"
TRAINING_DIR = "_training"
TRAINING_FILES = [f"train_{r}.csv" for r in ("D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D")]
MAX_QUERY_GAMES = 20


def _rows(path: Path) -> Iterator[tuple[int, dict]]:
    with path.open(encoding="utf-8", newline="") as handle:
        yield from enumerate(csv.DictReader(handle))


def official_members(data_dir: Path, pool: str) -> Iterator[Membership]:
    cand_name, test_name = (f"{TESTING_DIR}/{name}" for name in OFFICIAL_POOLS[pool])
    for i, r in _rows(data_dir / cand_name):
        yield Membership("official", pool, "reference", r["game_id"], 0, r["color"], r["player_id"], None,
                         r["sgf_content"], cand_name, i, "sgf_content")
    for i, r in _rows(data_dir / test_name):
        n = int(r["num_games"])
        if not 1 <= n <= MAX_QUERY_GAMES:
            raise ValueError(f"{test_name} row {i}: num_games {n}")
        for slot in range(1, n + 1):
            sgf, color = r[f"sgf_{slot}"], r[f"color_{slot}"]
            if not sgf:
                raise ValueError(f"{test_name} {r['question_id']}: sgf_{slot} empty but num_games={n}")
            yield Membership("official", pool, "query", r["question_id"], slot, color, None, None, sgf, test_name, i, f"sgf_{slot}")
        for slot in range(n + 1, MAX_QUERY_GAMES + 1):
            if r[f"sgf_{slot}"]:
                raise ValueError(f"{test_name} {r['question_id']}: sgf_{slot} present beyond num_games={n}")


def training_members(data_dir: Path) -> Iterator[Membership]:
    for name in TRAINING_FILES:
        rel = f"{TRAINING_DIR}/{name}"
        for i, r in _rows(data_dir / rel):
            # game_id restarts in every rank file, so the item id carries the rank.
            yield Membership("training", "train", "train", f"{r['rank']}:{r['game_id']}", 0, r["color"], r["player_id"], r["rank"],
                             r["sgf_content"], rel, i, "sgf_content")


def read_template(data_dir: Path) -> list[str]:
    """Question ids in the order the submission must follow."""
    return [r["question_id"] for _, r in _rows(data_dir / TEMPLATE)]


def load_sgfs(data_dir: Path, views) -> dict[tuple[str, int, str], str]:
    """SGF text for views that carry (source_file, source_row, source_col); each file is read once."""
    wanted: dict[str, dict[int, set[str]]] = {}
    for v in views:
        wanted.setdefault(v.source_file, {}).setdefault(v.source_row, set()).add(v.source_col)
    out = {}
    for name, rows in wanted.items():
        for i, r in _rows(data_dir / name):
            for col in rows.get(i, ()):
                out[(name, i, col)] = r[col]
    missing = sum(len(c) for rows in wanted.values() for c in rows.values()) - len(out)
    if missing:
        raise LookupError(f"{missing} SGF sources not found; the dataset files changed since registration")
    return out
