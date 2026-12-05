"""Prepare board encoder game axes and fingerprint a bounded sample of raw replays."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ... import PROJECT_ROOT
from ...features.index import file_sha256
from .generate import checked_path
from .raw_catalog import source_plan
from .selection import RANKS
from .source_sgfs import bind_raw

SHARD_GAMES = 60_000
EXPORT_GAMES_PER_COLOR = 8
EXPORT_SEED = 20261227
OUTPUT_ROLE_FILE = 'candidate_matched_roles_02.parquet'


def training_rows(catalog, player_roles):
    """Use full train and previous-confirm games ordered by the source row ID."""
    eligible = catalog[catalog.hd.le(1)].drop_duplicates('sgf_sha256', keep=False)
    roles = player_roles[player_roles.role.isin(('train', 'previous_confirm'))]
    games = eligible.merge(roles[['player_id', 'role']], on='player_id')
    games = games[games.groupby('player_id').row_id.transform('size').ge(4)]
    games = games.sort_values('row_id').reset_index(drop=True)
    _, labels = np.unique(games.player_id, return_inverse=True)
    return games.assign(label=labels)


def subspace_indices(games):
    """Return sorted indices of the seeded per-player, per-color subspace sample."""
    groups = games.label.to_numpy() * 2 + games.color.eq('W').to_numpy()
    indices = np.argsort(groups, kind='stable')
    cuts = np.flatnonzero(np.diff(groups[indices])) + 1
    rng = np.random.default_rng(EXPORT_SEED)
    drawn = [rng.choice(part, min(EXPORT_GAMES_PER_COLOR, len(part)), replace=False)
             for part in np.split(indices, cuts)]
    return np.sort(np.concatenate(drawn))


def source_inputs(root):
    """Resolve the canonical catalog and generated player roles used by this family."""
    settings = json.loads((root/'models/training/source_pool_inputs.json').read_bytes())
    inputs = settings['inputs']
    catalog = checked_path(inputs['raw_catalog'], root)
    receipt_path = checked_path(inputs['role_receipt'], root)
    receipt = json.loads(receipt_path.read_bytes())
    role_path = receipt_path.parent / OUTPUT_ROLE_FILE
    roles = checked_path({
        'path': role_path.relative_to(root).as_posix(),
        'sha256': receipt['files'][OUTPUT_ROLE_FILE]['sha256'],
    }, root)
    return catalog, roles, settings['raw_sources']


def replay_sample(games, raw_sources, root):
    """Fingerprint first, middle and last source game of each original train shard."""
    from ...modeling.bayesian import move_encoder

    known = []
    indices = []
    for start in range(0, len(games), SHARD_GAMES):
        size = min(len(games) - start, SHARD_GAMES)
        slots = (0, size // 2, size - 1)
        known.extend((start // SHARD_GAMES, slot) for slot in slots)
        indices.extend(start + slot for slot in slots)
    paths = source_plan(raw_sources, root, RANKS)
    bound = bind_raw(games.iloc[indices], paths, root)
    records = []
    for (shard, slot), row in zip(known, bound.itertuples(), strict=True):
        stones, meta = move_encoder.replay(move_encoder.encode_moves(row.sgf_content), row.color == 'W')
        digest = hashlib.sha256(stones.tobytes() + meta.tobytes()).hexdigest()
        records.append(dict(shard=f'train_{shard:02d}.npz', slot=slot, row_id=row.row_id,
                            own_moves=len(stones), replay_sha256=digest))
    return records


def preflight(*, project_root=PROJECT_ROOT, replay_samples=False):
    """Report ordered training and export axes, optionally reading the raw SGF replay sample."""
    root = Path(project_root).resolve()
    catalog_path, roles_path, raw_sources = source_inputs(root)
    games = training_rows(pd.read_parquet(catalog_path), pd.read_parquet(roles_path))
    export = games.iloc[subspace_indices(games)]
    result = {
        'inputs': {p.relative_to(root).as_posix(): file_sha256(p) for p in (catalog_path, roles_path)},
        'training_games': len(games),
        'training_players': int(games.player_id.nunique()),
        'subspace_games': len(export),
        'ordered_train_row_ids_sha256': hashlib.sha256(games.row_id.to_numpy(dtype='<i8').tobytes()).hexdigest(),
        'ordered_subspace_row_ids_sha256': hashlib.sha256(export.row_id.to_numpy(dtype='<i8').tobytes()).hexdigest(),
        'ordered_subspace_labels_sha256': hashlib.sha256(export.label.to_numpy(dtype='<i8').tobytes()).hexdigest(),
    }
    if replay_samples:
        result['replay_samples'] = replay_sample(games, raw_sources, root)
    return result


def main():
    """Run the read-only source preparation preflight from the project root."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root', type=Path, default=PROJECT_ROOT)
    parser.add_argument('--replay-samples', action='store_true')
    print(json.dumps(preflight(**vars(parser.parse_args())), indent=2))


if __name__ == '__main__':
    main()
