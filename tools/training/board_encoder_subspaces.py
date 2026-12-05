"""Fit board game-embedding source subspaces from newly trained encoder exports."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import uuid

from filelock import FileLock
import numpy as np
from threadpoolctl import threadpool_limits

from .. import PROJECT_ROOT
from ..features.index import file_sha256
from ..modeling.frozen_game_aggregate_bank import POLICY
from ..preprocessing.rosters.board_encoder_sources import subspace_indices
from ..storage import require_capacity
from . import board_encoder_data as data
from . import board_encoder_training as trainer
from .source_subspaces import summarize

NAMES = {'source_subspace_board_continuation': 'board_encoder_continuation',
         'source_subspace_board_final': 'board_encoder_final'}
SCHEMA = 'frozen-board-source-subspace.v1'
VIEWS = 85_129


def preflight(name, *, root=PROJECT_ROOT):
    """Check the new encoder export required by the original source-only fit."""
    root = Path(root).resolve()
    stage = NAMES[name]
    phase = root / trainer.RUNS / stage
    receipt = phase / 'receipt.json'
    payload = phase / 'source_embeddings.npz'
    return dict(name=name, stage=stage, ready=receipt.is_file() and payload.is_file(),
                phase_receipt=receipt.relative_to(root).as_posix(), new_encoder_export=payload.relative_to(root).as_posix(),
                games=VIEWS, players=data.PLAYERS, width=256,
                input_dtype='float16', accumulation_dtype='float64', planned_disk_bytes=3 * 2**20)


def _load_source(name, root):
    stage = NAMES[name]
    phase = root / trainer.RUNS / stage
    receipt = phase / 'receipt.json'
    proof = json.loads(receipt.read_bytes())
    manifest = phase / 'source_manifest.json'
    validated = trainer.audit_inputs(manifest, root=root)
    model = phase / 'model.pt'
    values = phase / 'source_embeddings.npz'
    if (proof['phase'] != stage or proof['initialization'] != 'new_source_only'
            or proof['historical_weights_loaded'] or not proof['complete']
            or validated['data_origin'] != POLICY
            or file_sha256(model) != proof['output_sha256']
            or file_sha256(values) != proof['source_embeddings']['sha256']):
        raise ValueError('Source embeddings require the complete newly rebuilt board phase')
    games, _ = data.roster(root=root)
    selected = games.iloc[subspace_indices(games)]
    with np.load(values, allow_pickle=False) as z:
        np.testing.assert_array_equal(z['row_ids'], selected.row_id)
        np.testing.assert_array_equal(z['labels'], selected.label)
        np.testing.assert_array_equal(z['white'], selected.color.eq('W'))
        embeddings = z['embeddings']
        labels = z['labels'].astype(str)
    if embeddings.shape != (VIEWS, 256) or embeddings.dtype != np.float16:
        raise ValueError('Original 85,129-game FP16 board embedding export shape differs')
    source = {path.relative_to(root).as_posix(): file_sha256(path) for path in (receipt, manifest, model, values)}
    return embeddings, labels, source


def fit(name, *, root=PROJECT_ROOT):
    """Refit FP64 moments on the ordered source export and publish the statistics."""
    root = Path(root).resolve()
    out = root / 'models/retrained/frozen_library' / name
    require_capacity(out, 3 * 2**20, reserve_gib=12, margin_gib=.25)
    with FileLock(str(out) + '.lock', timeout=0):
        if out.exists():
            audit_inputs(out / 'source_manifest.json', root=root)
            return json.loads((out / 'receipt.json').read_bytes())
        values, labels, source = _load_source(name, root)
        with threadpool_limits(limits=1):
            result = summarize(values, labels)
        pending = out.with_name(out.name + '.pending-' + uuid.uuid4().hex)
        pending.mkdir()
        model = pending / 'statistics.npz'
        with model.open('xb') as handle:
            np.savez(handle, **result)
            handle.flush()
            os.fsync(handle.fileno())
        manifest = dict(schema=SCHEMA, asset_name=name, space=name, source=source,
            completed_games=int(result['n']), classes=int(result['classes']), output_sha256=file_sha256(model),
            data_origin=POLICY, data_policy=POLICY, historical_weights_loaded=False,
            source_gradient_input='raw_board_replay', parent_selection_input='frozen_verified_game_aggregates',
            historical_statistics_loaded=False, fit_source_sha256=file_sha256(Path(__file__)))
        target = pending / 'source_manifest.json'
        trainer._write_json(target, manifest)
        receipt = dict(complete=True, passed=True, asset_name=name, space=name, data_origin=POLICY, data_policy=POLICY,
            acceptance_eligible=True, historical_feature_values_read=True, fresh_sgf_extraction=False,
            full_input_provenance_bound=True, source_selection_verified=True, historical_checkpoints_loaded=False,
            historical_statistics_loaded=False, source_manifest=(out / target.name).relative_to(root).as_posix(),
            source_manifest_sha256=file_sha256(target), output_sha256=manifest['output_sha256'])
        trainer._write_json(pending / 'receipt.json', receipt)
        pending.rename(out)
    return receipt


def audit_inputs(manifest, *, root=PROJECT_ROOT):
    """Verify the exact newly trained parent, ordered export and published moments."""
    root = Path(root).resolve()
    manifest = Path(manifest).resolve()
    spec = json.loads(manifest.read_bytes())
    name = spec['asset_name']
    path = root / 'models/retrained/frozen_library' / name
    if (manifest != path / 'source_manifest.json' or spec['schema'] != SCHEMA or spec['data_origin'] != POLICY
            or spec['space'] != name or file_sha256(Path(__file__)) != spec['fit_source_sha256']):
        raise ValueError('Board source-subspace manifest differs')
    values, labels, source = _load_source(name, root)
    target = path / 'statistics.npz'
    if source != spec['source'] or file_sha256(target) != spec['output_sha256']:
        raise ValueError('Board source-subspace inputs or fitted moments changed')
    with np.load(target, allow_pickle=False) as z:
        np.testing.assert_array_equal(z['source_player_ids'], np.unique(labels))
        if (int(z['n']), int(z['classes'])) != (len(values), data.PLAYERS):
            raise ValueError('Board source-subspace fit extent differs')
    return dict(passed=True, schema=SCHEMA, asset_name=name, space=name, data_origin=POLICY,
                statistics_path=target.relative_to(root).as_posix(), games=len(values), classes=data.PLAYERS)


def rebuild(name, *, root=PROJECT_ROOT):
    """Rebuild and register the subspace from its corresponding new board encoder."""
    from .registry import register

    root = Path(root).resolve()
    out = Path('models/retrained/frozen_library') / name
    if not (root / out / 'receipt.json').is_file():
        trainer.rebuild((NAMES[name],), root=root)
        fit(name, root=root)
    return register(name, (out / 'statistics.npz').as_posix(), (out / 'receipt.json').as_posix(), root=root, data_policy=POLICY)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--asset', choices=NAMES, required=True)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    print(rebuild(args.asset) if args.execute else json.dumps(preflight(args.asset), indent=2), flush=True)


if __name__ == '__main__':
    main()
