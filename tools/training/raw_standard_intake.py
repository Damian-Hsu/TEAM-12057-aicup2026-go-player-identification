"""Plan or extract the raw SGF views for the balanced standard CNN and its normalizer."""
import argparse
import json
from pathlib import Path

import pandas as pd

from .. import PROJECT_ROOT, features
from ..features.index import FeatureIndex, Membership, View, sgf_sha256
from ..preprocessing.official import load_sgfs
from ..storage import require_capacity
from . import cnn_normalizer_bank, cnn_source_axes, normalizer_workflow
from .portability import project_path
from .raw_standard_cnn import NORMALIZER


RECIPE = 'katago_standard_hd'
BALANCED, RESIDUAL = 'temporal_balanced2000', 'temporal_residual1000'
BRANCHES = (BALANCED, RESIDUAL)
KEY = ['source_file', 'source_row', 'color']
IDENTITY = [*KEY, 'rank', 'game_id', 'player_id', 'sgf_sha256', 'sgf_sha256_v11',
            'n_positions', 'turns_sha256']


def roster_union(*rosters):
    """Retain the first occurrence of each exact view in the supplied roster order."""
    rows = pd.concat([roster[IDENTITY] for roster in rosters], ignore_index=True).drop_duplicates()
    if rows.duplicated(KEY).any():
        raise ValueError('CNN and normalizer disagree on a shared raw view')
    return rows.reset_index(drop=True).assign(fit_order=range(len(rows)))


def _registered(index, rows):
    items = [f'{row.rank}:{row.game_id}' for row in rows.itertuples(index=False)]
    actual = index.db.execute('''SELECT g.game_id, m.color, m.player_id, g.sgf_sha256,
        g.source_file, g.source_row, g.source_col
        FROM json_each(?) AS requested
        LEFT JOIN memberships m ON m.dataset='training' AND m.pool='train' AND m.role='train'
             AND m.item_id=requested.value AND m.slot=0
        LEFT JOIN games g USING (game_id) ORDER BY CAST(requested.key AS INTEGER)''',
        (json.dumps(items),)).fetchall()
    ordered, absent = [], []
    for row, (game, color, player, sha, source, offset, column) in zip(rows.itertuples(index=False), actual, strict=True):
        if game is None:
            absent.append(row)
        elif (color, player, source, offset, column) != (row.color, row.player_id, row.source_file,
                                                         row.source_row, 'sgf_content') or sha not in (row.sgf_sha256, row.sgf_sha256_v11):
            raise ValueError(f'Indexed source differs at {row.source_file}:{row.source_row}/{row.color}')
        else:
            ordered.append((game, color))
    return ordered, absent


def _new_members(rows, root):
    views = [View(i, row.color, row.sgf_sha256_v11, row.source_file, row.source_row, 'sgf_content')
             for i, row in enumerate(rows)]
    sgfs = load_sgfs(root, views)
    for row in rows:
        text = sgfs[(row.source_file, row.source_row, 'sgf_content')]
        if sgf_sha256(text) != row.sgf_sha256_v11:
            raise ValueError('Training CSV changed after source binding')
        yield Membership('training', 'train', 'train', f'{row.rank}:{row.game_id}', 0, row.color,
                         row.player_id, row.rank, text, row.source_file, row.source_row, 'sgf_content')


def run(*, execute=False, batch_positions=None, cudnn_benchmark=None, assets=(BALANCED,),root=PROJECT_ROOT):
    selected = set(assets)
    if not selected or not selected<=set(BRANCHES):
        raise ValueError('Select a supported Standard Teacher training roster')
    if execute and (batch_positions is None or batch_positions < 1 or cudnn_benchmark is None):
        raise ValueError('Set the CUDA forward batch size and cuDNN benchmark mode explicitly')
    root = Path(root).resolve()
    settings = normalizer_workflow.prepare_sources(execute=execute, root=root)
    if isinstance(settings, dict):
        return dict(source_binding=settings, extraction_started=False)
    binding = json.loads(settings.read_bytes())['source_binding']
    training = {}
    for name in BRANCHES:
        if name not in selected:
            continue
        source = (dict(family='balanced_player_source', binding=binding) if name==BALANCED
                  else cnn_source_axes.residual_source(binding,execute=execute,root=root))
        training[name], _, _ = cnn_source_axes.load(source,root=root)
    _, normalizers = cnn_normalizer_bank.bound_frames(binding, root=root)
    normalizer = normalizers[NORMALIZER]
    counts = {name:len(frame) for name,frame in training.items()}
    rows = roster_union(*training.values(),normalizer)
    primary = project_path('_features/index.sqlite', root=root, must_exist=False)
    directory = root / '_features'
    indexed = 0
    positions = int(rows.n_positions.sum())
    if primary.exists():
        with FeatureIndex(primary, read_only=True) as index:
            ordered, _ = _registered(index, rows)
            indexed = len(ordered)
        coverage = cnn_normalizer_bank.preflight(rows, NORMALIZER, root=root)
    else:
        coverage = dict(missing_views=len(rows), missing_positions=positions, indexed_views=0, unproven_shards=0)
    raw_bytes = coverage['missing_positions'] * (768 * 4 + 4)
    needed = raw_bytes + 2**30 if raw_bytes else 0
    result = dict(training_views=sum(counts.values()),training_branches=counts,normalizer_views=len(normalizer),
                  unique_views=len(rows),shared_views=sum(counts.values())+len(normalizer)-len(rows),indexed_memberships=indexed,
                  positions=positions, remaining_uncompressed_feature_and_turn_bytes=raw_bytes,
                  planned_additional_bytes=needed, coverage=coverage, extraction_started=False)
    if not execute or (not coverage['missing_views'] and not coverage['unproven_shards']):
        return result
    if coverage['unproven_shards']:
        raise ValueError('Selected views already contain features without valid raw-SGF receipts')
    result['capacity'] = require_capacity(directory, needed)
    with FeatureIndex(primary) as index:
        ordered, absent = _registered(index, rows)
        if absent:
            index.register(_new_members(absent, root), root)
            ordered, absent = _registered(index, rows)
            if absent:
                raise ValueError('Not all selected raw training views were registered')
    result['extraction'] = features.extract(RECIPE, dataset='training', pool='train', role='train',
        view_order=ordered, record_fresh=True, keep_replay=False, data_root=root, features_dir=directory,
        local_batch_positions=batch_positions, local_cudnn_benchmark=cudnn_benchmark)
    result['extraction_started'] = True
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--asset',action='append',choices=BRANCHES)
    parser.add_argument('--batch-positions', type=int)
    parser.add_argument('--cudnn-benchmark', action=argparse.BooleanOptionalAction)
    args = parser.parse_args()
    print(json.dumps(run(execute=args.execute, batch_positions=args.batch_positions,
                         cudnn_benchmark=args.cudnn_benchmark,assets=args.asset or (BALANCED,)), indent=2))


if __name__ == '__main__':
    main()
