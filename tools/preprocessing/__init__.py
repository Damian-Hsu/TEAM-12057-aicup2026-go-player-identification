"""Data preprocessing: get the official data and register every game in the feature index.

    from tools import preprocessing
    preprocessing.download_training()   # only needed for retraining / validation pools
    preprocessing.prepare()             # register official test games (+ training games if present)
"""
from __future__ import annotations

from pathlib import Path

from .. import DATA_ROOT, FEATURES_DIR, PROJECT_ROOT
from ..features.index import open_index
from .dataset import download_dataset
from .feature_download import download_features
from .official import OFFICIAL_POOLS, TEMPLATE, TESTING_DIR, TRAINING_DIR, official_members, read_template, training_members
from .release_download import download_release_assets

__all__ = ["download_features", "download_release_assets", "download_training", "prepare", "generate_rosters"]


def generate_rosters(config=None, **kwargs):
    """Plan or regenerate ordered source rosters with rosters.generate; extract no features."""
    from .rosters import generate
    return generate(config or PROJECT_ROOT/'models/training/roster_generation.json', **kwargs)


def download_training(archive: str | Path | None = None) -> Path:
    """Download/verify or unpack official v1.1 training data into _training without overwriting it."""
    return download_dataset(PROJECT_ROOT, archive=archive)


def prepare(data_root: str | Path = DATA_ROOT, features_dir: str | Path = FEATURES_DIR,
            training: bool | None = None, *, pools=None) -> dict:
    """Register official games and optional training memberships in the primary index.

    ``data_root`` supplies official pool files/template; ``features_dir`` owns
    index.sqlite. ``training=None`` includes training only when _training exists;
    False registers official data only and True requires the training directory.
    With ``pools``, register only those official CSV pairs and check their own
    question IDs against the corresponding section of the submission template.
    Return index.summary() after registration and template membership checks.

    Creates/opens a writable index and prints registration counts. Re-registering
    identical uses is a no-op; missing official/training files raise FileNotFoundError
    and template/source conflicts raise ValueError. Does not extract features or
    download data implicitly.
    """
    data_root = Path(data_root)
    test_dir = data_root / TESTING_DIR
    selected = tuple(OFFICIAL_POOLS) if pools is None else tuple(pools)
    missing = [n for pool in selected for n in OFFICIAL_POOLS[pool] if not (test_dir / n).exists()]
    if not (data_root / TEMPLATE).exists():
        missing.append(Path(TEMPLATE).name)
    if missing:
        raise FileNotFoundError(f"put the official test files in {test_dir}; missing: {', '.join(missing)}")
    if training is None:
        training = (data_root / TRAINING_DIR).is_dir()
    if training and not (data_root / TRAINING_DIR).is_dir():
        raise FileNotFoundError(f"{data_root / TRAINING_DIR} not found; run preprocessing.download_training() first")

    added = {}
    with open_index(features_dir) as index:
        for pool in selected:
            added[f"official/{pool}"] = index.register(official_members(data_root, pool), data_root)
        if training:
            added["training"] = index.register(training_members(data_root), data_root)
        _check_template(data_root, index, None if pools is None else selected)
        summary = index.summary()
    for name, (games, uses) in added.items():
        print(f"{name}: +{games} games, +{uses} uses")
    print(f"index: {summary['games']} games")
    return summary


def _check_template(data_root: Path, index, pools=None) -> None:
    """Compare selected official memberships with their template question IDs."""
    template = read_template(data_root)
    sql = "SELECT DISTINCT item_id FROM memberships WHERE dataset='official' AND role='query'"
    if pools is None:
        registered = {row[0] for row in index.db.execute(sql)}
    else:
        template = [qid for qid in template if qid.partition('_q_')[0] in pools]
        registered = {row[0] for pool in pools for row in index.db.execute(sql + " AND pool=?", (pool,))}
    if len(template) != len(set(template)) or set(template) != registered:
        raise ValueError(f"template has {len(template)} questions, test files {len(registered)}; they must match")
