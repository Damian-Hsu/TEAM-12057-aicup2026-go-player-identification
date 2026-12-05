"""Rebuild CPU retrieval projections from the verified per-game feature library."""

import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path

from filelock import FileLock
import numpy as np
import pandas as pd
import psutil
import torch

from .. import PROJECT_ROOT
from ..features.index import file_sha256
from ..modeling.frozen_game_aggregate_bank import FrozenGameAggregateBank, POLICY
from ..modeling.retrieval_head import RetrievalHead
from ..storage import require_capacity
from .portability import checked_record
from .retrieval_head import roles, schedule_check, train
from .retrieval_stream import atomic_json

SCHEMA = 'frozen-retrieval-training.v1'
SETTINGS = 'models/training/frozen_retrieval.json'
NAMES = ('standalone_human_retrieval', 'source_reference_embedding')


def _code(root):
    names = ('tools/training/frozen_retrieval.py', 'tools/training/retrieval_head.py',
             'tools/modeling/retrieval_head.py', 'tools/modeling/frozen_game_aggregate_bank.py',
             'tools/features/aggregate_archive_inputs.py', 'tools/features/extract.py',
             'tools/features/index.py', 'tools/features/shard_arrays.py')
    return {name: file_sha256(root / name) for name in names}


def _record(path, root):
    return dict(path=path.relative_to(root).as_posix(), sha256=file_sha256(path))


def _prepare(name, root, *, materialize=False):
    config = root / 'models/training' / (name + '.json')
    cfg = json.loads(config.read_bytes())
    common = root / SETTINGS
    inputs = json.loads(common.read_bytes())
    paths = [(entry['segment'], checked_record(entry, root=root)) for entry in inputs['feature_banks']]
    pools = [checked_record(entry, root=root) for entry in inputs['families'][name]['exclusion_pools']]
    with ExitStack() as stack:
        banks = [(segment, stack.enter_context(FrozenGameAggregateBank(path, root=root, data_policy=POLICY)))
                 for segment, path in paths]
        frames = [bank.frame[['row_id', 'player_id', 'color', 'sgf_sha256']].assign(source_segment=segment)
                  for segment, bank in banks]
        features = {segment: bank.audit() for segment, bank in banks}
        frame = pd.concat(frames, ignore_index=True)
        frame.insert(0, 'logical_row', np.arange(len(frame)))
        frame = frame.rename(columns={'row_id': 'source_row_key'})
        frame['source_row_key'] = frame['source_row_key'].astype(str)
        r = roles(frame, cfg, verify_masks=False)
        excluded_players = set()
        excluded_sgfs = set()
        if pools:
            validation = pd.concat([pd.read_csv(path) for path in pools], ignore_index=True)
            validation[['rank', 'game_id']] = validation.training_item.str.split(':', n=1, expand=True)
            keys = ['rank', 'game_id', 'color', 'player_id']
            raw = checked_record(banks[0][1].spec['catalog'], root=root)
            matched = validation[keys].merge(pd.read_parquet(raw, columns=[*keys, 'sgf_sha256']),
                                             on=keys, validate='one_to_one')
            if len(matched) != len(validation):
                raise ValueError('Validation roster does not join the canonical raw source identities')
            excluded_players = set(matched.player_id)
            excluded_sgfs = set(matched.sgf_sha256)
        frame['player_order'] = r['inv']
        frame['dev_player'] = frame.player_id.isin(r['dev_ids'])
        frame['excluded_row'] = frame.player_id.isin(excluded_players) | frame.sgf_sha256.isin(excluded_sgfs)
        r['normalizer_rows'] = np.flatnonzero(~frame.dev_player & ~frame.excluded_row)
        r['train_players'] = np.setdiff1d(r['train_players'], frame.loc[frame.player_id.isin(excluded_players), 'player_order'])
        frame['normalizer_train'] = ~frame.dev_player & ~frame.excluded_row
        frame['episode_train_player'] = frame.player_order.isin(r['train_players'])
        if (frame.excluded_row & frame.episode_train_player).any():
            raise ValueError('Excluded validation games overlap eligible training episodes')
        counts = dict(rows=len(frame), training_players=len(r['train_players']),
                      normalizer_rows=len(r['normalizer_rows']), dev_players=len(r['dev_ids']),
                      episode_eligible_rows=int(frame.episode_train_player.sum()),
                      excluded_rows=int(frame.excluded_row.sum()))
        dev_sha = hashlib.sha256('|'.join(r['dev_ids']).encode()).hexdigest()
        expected = cfg['verified_roster']
        if any(counts[key] != expected[key] for key in ('rows', 'training_players', 'normalizer_rows')):
            raise ValueError('Reconstructed training roster counts differ')
        if dev_sha != expected['dev_player_sha256']:
            raise ValueError('Developing-player draw differs from the source training run')
        schedule = schedule_check(r, cfg)
        axis_sha = hashlib.sha256(pd.util.hash_pandas_object(frame, index=False).to_numpy(dtype='<u8').tobytes()).hexdigest()
        source = dict(origin=POLICY, config=_record(config, root), settings=_record(common, root),
                      pools=[_record(path, root) for path in pools], feature_banks=features,
                      counts=counts, dev_player_sha256=dev_sha, ordered_axis_sha256=axis_sha,
                      schedule=schedule, source_code_sha256=_code(root))
        if not materialize:
            return None, frame, r, source
        x = np.empty((len(frame), cfg['input_width']), dtype=np.float32)
        offset = 0
        for _, bank in banks:
            for i in range(0, len(bank.views), 256):
                values = bank.reader.get(bank.views[i:i + 256], blocks=cfg['systems'])
                for row in values:
                    x[offset, :1536] = row['EL_all'][0]
                    x[offset, 1536:] = row['M_all'][0]
                    offset += 1
    return x, frame, r, source


def plan(name, *, root=PROJECT_ROOT):
    """Bind source features, rebuild the ordered roster and check the episode schedule."""
    root = Path(root).resolve()
    _, _, _, source = _prepare(name, root)
    cfg = json.loads((root / source['config']['path']).read_bytes())
    return dict(ready=True, asset_name=name, data_policy=POLICY, device='cpu', threads=cfg['threads'],
                planned_ram_bytes=9 * 2**29, planned_disk_bytes=320 * 2**20, source=source)


def _selection(history, completed, cfg):
    selection = cfg['selection']
    evaluated = [row for row in history if 'dev' in row]
    expected = list(range(selection['every'], completed + 1, selection['every']))
    if [row['step'] for row in evaluated] != expected:
        raise ValueError('Training checkpoint evaluations do not match the source schedule')
    best = max(evaluated, key=lambda row: row['dev'])
    stale = 0
    score = -1.
    stop = cfg['schedule']['horizon_steps']
    for row in evaluated:
        stale = 0 if row['dev'] > score + selection['stale_threshold'] else stale + 1
        score = max(score, row['dev'])
        if row['step'] >= selection['minimum_steps'] and stale >= selection['patience']:
            stop = row['step']
            break
    if stop != completed:
        raise ValueError('Training has not completed the original stopping rule')
    return best['step']


def _publish(name, run_path, out, cfg, source):
    state_path = run_path / 'training_state.json'
    state = json.loads(state_path.read_bytes())
    completed = state['step']
    selected = _selection(state['history'], completed, cfg)
    checkpoint = run_path / state['checkpoint']
    if state['status'] != 'complete' or file_sha256(checkpoint) != state['checkpoint_sha256']:
        raise ValueError('Completed own training checkpoint required for publication')
    saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
    if saved['contract'] != state['contract'] or saved['contract']['source'] != source:
        raise ValueError('Own trained checkpoint does not bind the current source inputs')
    pending = out.with_name(out.name + '.pending')
    pending.mkdir()
    model = pending / 'model.pt'
    with model.open('xb') as handle:
        torch.save({**{key: saved[key] for key in ('best', 'mu', 'sd', 'systems', 'width', 'way', 'colour')},
                    'last': saved['model']}, handle)
        handle.flush()
        os.fsync(handle.fileno())
    model_sha = file_sha256(model)
    manifest = dict(schema=SCHEMA, asset_name=name, data_origin=POLICY, source=source, complete=True,
                    completed_steps=completed, selected_checkpoint_step=selected, device='cpu',
                    runtime={key: state['contract'][key] for key in ('python', 'numpy', 'torch')},
                    initialization='fresh_seeded', initial_state_sha256=state['initial_state_sha256'],
                    development_history=[row for row in state['history'] if 'dev' in row], output_sha256=model_sha)
    atomic_json(pending / 'source_manifest.json', manifest)
    atomic_json(pending / 'receipt.json', dict(passed=True, complete=True, asset_name=name, data_policy=POLICY,
        data_origin=POLICY, acceptance_eligible=True, source_selection_verified=True, full_input_provenance_bound=True,
        historical_feature_values_read=True, historical_checkpoints_loaded=False, historical_statistics_loaded=False,
        fresh_sgf_extraction=False, gpu_used=False, device='cpu', torch_threads=cfg['threads'],
        initialization='fresh_seeded', completed_steps=completed, selected_checkpoint_step=selected,
        source_manifest=(out / 'source_manifest.json').relative_to(PROJECT_ROOT).as_posix(),
        source_manifest_sha256=file_sha256(pending / 'source_manifest.json'), output_sha256=model_sha))
    pending.replace(out)


def audit_inputs(manifest, *, root=PROJECT_ROOT):
    """Recheck the published weights and the indexed feature and selection provenance."""
    root = Path(root).resolve()
    manifest = Path(manifest).resolve()
    spec = json.loads(manifest.read_bytes())
    name = spec['asset_name']
    out = root / 'models/retrained/frozen_library' / name
    if (manifest != out / 'source_manifest.json' or spec['schema'] != SCHEMA or spec['data_origin'] != POLICY
            or not spec['complete'] or spec['initialization'] != 'fresh_seeded' or spec['device'] != 'cpu'):
        raise ValueError('Frozen retrieval publication provenance differs')
    _, _, _, source = _prepare(name, root)
    if spec['source'] != source:
        raise ValueError('Frozen retrieval features or source selection changed')
    cfg = json.loads((root / source['config']['path']).read_bytes())
    selected = _selection(spec['development_history'], spec['completed_steps'], cfg)
    target = out / 'model.pt'
    if selected != spec['selected_checkpoint_step'] or file_sha256(target) != spec['output_sha256']:
        raise ValueError('Frozen retrieval checkpoint selection or output SHA differs')
    saved = torch.load(target, map_location='cpu', weights_only=False)
    if (saved['systems'] != tuple(cfg['systems']) or saved['width'] != cfg['projection_width']
            or saved['way'] != cfg['way'] or saved['colour'] or np.any(saved['sd'] <= 0)):
        raise ValueError('Frozen retrieval model or fitted scaler differs')
    np.testing.assert_equal(saved['mu'].shape, (cfg['input_width'],))
    np.testing.assert_equal(saved['sd'].shape, (cfg['input_width'],))
    with torch.random.fork_rng(devices=[]):
        model = RetrievalHead(cfg['input_width'], cfg['projection_width'], torch.zeros(cfg['input_width']))
    model.load_state_dict(saved['best'])
    model.load_state_dict(saved['last'])
    return dict(passed=True, schema=SCHEMA, asset_name=name, data_origin=POLICY,
                model_path=target.relative_to(root).as_posix(), completed_steps=spec['completed_steps'],
                selected_checkpoint_step=selected)


def run(name, *, root=PROJECT_ROOT):
    """Train with the original CPU recipe, publish selected weights and register the asset."""
    from .registry import register

    root = Path(root).resolve()
    out = root / 'models/retrained/frozen_library' / name
    checkpoint_dir = root / 'models/retrained/frozen_library/runs' / name
    out.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(out) + '.lock', timeout=0):
        if not out.exists():
            require_capacity(out, 320 * 2**20, reserve_gib=12, margin_gib=1)
            if psutil.virtual_memory().available < 9 * 2**29:
                raise MemoryError('Retrieval training requires at least 4.5 GiB available RAM')
            prepared = _prepare(name, root, materialize=True)
            source = prepared[3]
            cfg_path = root / source['config']['path']
            cfg = json.loads(cfg_path.read_bytes())
            print(json.dumps(dict(asset_name=name, device='cpu', training_started=True,
                                  counts=source['counts'], threads=cfg['threads'])), flush=True)
            train(checkpoint_dir, config=cfg_path, prepared=prepared, execute=True,
                  max_new_steps=cfg['schedule']['horizon_steps'])
            if _code(root) != source['source_code_sha256'] or file_sha256(cfg_path) != source['config']['sha256']:
                raise ValueError('Frozen retrieval recipe changed during training')
            _publish(name, checkpoint_dir, out, cfg, source)
        return register(name, (out / 'model.pt').relative_to(root), (out / 'receipt.json').relative_to(root),
                        root=root, data_policy=POLICY)


def main():
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--asset', choices=NAMES, required=True)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    print(run(args.asset) if args.execute else json.dumps(plan(args.asset), indent=2), flush=True)


if __name__ == '__main__':
    main()
