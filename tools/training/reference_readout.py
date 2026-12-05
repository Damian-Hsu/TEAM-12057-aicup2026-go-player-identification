"""Train the standard-network source reference projection from rebuilt inputs."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import hashlib
import json
import os
import platform
from pathlib import Path
import time

import numpy as np
import psutil
import torch
from filelock import FileLock
from torch.nn import functional as F

from .. import PROJECT_ROOT
from ..features.index import file_sha256
from ..modeling.reference_readout import ReferenceReadout, normalize_summaries, summarize_game
from ..storage import require_capacity
from .asset_registries import FROZEN_POLICY, RAW_POLICY
from .portability import project_path


DEFAULT_CONFIG = 'models/training/reference_readout.json'
ASSET = 'reference_embedding'
SCHEMA = 'reference-readout-rebuild.v1'
POLICIES = {'acceptance': RAW_POLICY, 'frozen-library': FROZEN_POLICY}


def _source_bank(cfg, purpose, root):
    if purpose == 'archive-control':
        from ..modeling.indexed_source_bank import IndexedSourceBank
        return IndexedSourceBank(project_path(cfg['inputs']['archive_control_bank_manifest'], root=root), root=root)
    if purpose == 'frozen-library':
        from ..modeling.frozen_standard_source_bank import FrozenStandardSourceBank
        return FrozenStandardSourceBank(project_path(cfg['inputs']['frozen_bank_manifest'], root=root), root=root)
    from ..modeling.fresh_source_bank import FreshIndexedSourceBank
    return FreshIndexedSourceBank(project_path(cfg['inputs']['bank_manifest'], root=root), 'standard', root=root)


def settings(config, root):
    path = project_path(config, root=root)
    cfg = json.loads(path.read_text(encoding='utf8'))
    if (cfg['schema'] != 'standard-reference-readout.v1'
            or cfg['training'] != dict(seed=11008, epochs=12, batch_size=256,
                lr=.002, weight_decay=.01, betas=[.9, .999], eps=1e-8,
                scheduler=None, checkpoint_selection='terminal_epoch')
            or cfg['players'] != 2000 or cfg['train_games_per_player'] != 25
            or cfg['holdout_games_per_player'] != 2
            or (cfg['input_width'], cfg['summary_width'], cfg['projection_width']) != (768, 2304, 256)):
        raise ValueError('Unsupported source reference-readout contract')
    return path, cfg


def preflight(config=DEFAULT_CONFIG, *, purpose='acceptance', smoke_players=None, root=PROJECT_ROOT):
    root = Path(root).resolve()
    path, cfg = settings(config, root)
    if purpose not in ('acceptance', 'frozen-library', 'archive-control', 'synthetic-smoke'):
        raise ValueError('Unknown readout training purpose')
    players = 6 if purpose == 'synthetic-smoke' else cfg['players']
    if smoke_players is not None:
        if purpose != 'archive-control' or not 5 <= smoke_players <= players:
            raise ValueError('Player subsets are restricted to archive controls with at least five classes')
        players = smoke_players
    missing = []
    names = {'synthetic-smoke': [], 'archive-control': ['archive_control_bank_manifest'],
        'frozen-library': ['frozen_bank_manifest', 'frozen_registry'], 'acceptance': ['bank_manifest', 'raw_registry']}[purpose]
    for name in names:
        target = project_path(cfg['inputs'][name], root=root, must_exist=False)
        if not target.is_file():
            missing.append(cfg['inputs'][name])
    memory = players*27*2304*4*4+128*2**20
    available = psutil.virtual_memory().available
    return dict(ready=not missing and available >= memory+2*2**30, missing_inputs=missing, purpose=purpose,
        players=players, games=players*27, training_games=players*25, holdout_games=players*2,
        config_sha256=file_sha256(path), planned_disk_peak_bytes=48*2**20,
        planned_memory_bytes=memory, available_memory_bytes=available,
        memory_ready=available >= memory+2*2**30,
        per_move_cache_written=False, full_training_steps=12*((players*25+255)//256),
        historical_weights_loaded=False, acceptance_eligible=False, execution_started=False,
        source_values_verified=False)


def source_summaries(bank, players, *, normalization=None):
    layout = bank.layout
    classes = len(layout['training'])//25
    if (len(layout['training']) != classes*25 or len(layout['holdout']) != classes*2
            or not 5 <= players <= classes):
        raise ValueError('Exact source training/held partition is required')
    train, held = layout['training'], layout['holdout']
    if (not np.array_equal(train, np.arange(classes*25))
            or not np.array_equal(held, np.arange(classes*25, classes*27))
            or not np.array_equal(layout['labels'][train], np.repeat(np.arange(classes), 25))
            or not np.array_equal(layout['labels'][held], np.repeat(np.arange(classes), 2))
            or not np.array_equal(bank.game_color[held], np.tile(['B', 'W'], classes))):
        raise ValueError('Source class order, role order or B/W held sequence differs')
    rows = np.r_[train[:players*25], held[:players*2]]
    raw = np.empty((len(rows), 2304), dtype=np.float32)
    for i, row in enumerate(rows):
        moves = np.asarray(bank.read_game(int(row)), np.float32)
        if not bank.already_normalized:
            if normalization is None:
                raise ValueError('A rebuilt move-level normalizer is required')
            moves = (moves-normalization[0])/normalization[1]
        raw[i] = summarize_game(moves)
    return raw, bank.game_color[train[:players*25]] == 'W'


def synthetic_summaries(players=6):
    rng = np.random.default_rng(481)
    raw = np.stack([summarize_game(rng.normal(size=(3+i%4, 768)).astype(np.float32))
                    for i in range(players*27)])
    return raw, np.tile(np.arange(25)%2 == 1, players)


def schedules(players):
    rng = np.random.default_rng(11008)
    return [order[start:start+256] for _ in range(12)
            for order in [rng.permutation(players*25)] for start in range(0, players*25, 256)]


def snapshot(out, model, optimizer, step, report, pins, purpose, statistics=None):
    state = dict(config_sha256=report['config_sha256'], input_pins=pins, purpose=purpose,
        players=report['players'], steps=step, model=model.state_dict(), optimizer=optimizer.state_dict())
    if statistics is not None:
        state['statistics'] = {key: torch.from_numpy(value) for key, value in statistics.items()}
    with (out/'latest.pending.pt').open('xb') as handle:
        torch.save(state, handle)
        handle.flush()
        os.fsync(handle.fileno())
    (out/'latest.pending.pt').replace(out/'latest.pt')


def _record(path, root):
    return dict(path=path.relative_to(root).as_posix(), sha256=file_sha256(path))


def _bind_publication(config, report, out, policy, root):
    manifest = out/'source_manifest.json'
    source = dict(schema=SCHEMA, asset_name=ASSET, data_origin=policy, purpose=report['purpose'],
        config=_record(config, root), bank_manifest=_record(root/report['source_manifest'], root),
        bank_pins=report['bank_pins'], input_pins=report['input_pins'], runtime=report['runtime'],
        completed_steps=report['steps'], model=_record(out/'readout.npz', root),
        checkpoint=_record(out/'latest.pt', root), source_code_sha256=report['source_code_sha256'])
    manifest.write_text(json.dumps(source, indent=2)+'\n', encoding='utf8')
    report.update(asset_name=ASSET, acceptance_eligible=True, full_input_provenance_bound=True,
        source_selection_verified=True, completed_steps=report['steps'], selected_checkpoint_step=report['steps'],
        data_policy=policy, historical_feature_values_read=policy==FROZEN_POLICY, historical_checkpoints_loaded=False,
        fresh_sgf_extraction=policy==RAW_POLICY, output_sha256=report['readout_sha256'],
        source_manifest=manifest.relative_to(root).as_posix(), source_manifest_sha256=file_sha256(manifest))


def audit(manifest, *, root=PROJECT_ROOT):
    from .portability import checked_record
    source = json.loads(manifest.read_bytes())
    purpose = source['purpose']
    policy = POLICIES[purpose]
    if (source['asset_name'] != ASSET or source['data_origin'] != policy or source['completed_steps'] != 2352
            or source['runtime']['device'] != 'cuda' or source['runtime']['precision'] != 'float32'
            or source['source_code_sha256'] != file_sha256(root/'tools/training/reference_readout.py')):
        raise ValueError('Reference readout requires completed original CUDA training')
    config = checked_record(source['config'], root=root)
    _, cfg = settings(config.relative_to(root), root)
    model = checked_record(source['model'], root=root)
    checkpoint = checked_record(source['checkpoint'], root=root)
    if model != manifest.parent/'readout.npz' or checkpoint != manifest.parent/'latest.pt':
        raise ValueError('Reference readout output provenance differs')
    bank_path = checked_record(source['bank_manifest'], root=root)
    with ExitStack() as scope:
        bank = _source_bank(cfg, purpose, root)
        scope.callback(bank.close)
        if bank.path != bank_path or bank.audit()['input_pins'] != source['bank_pins']:
            raise ValueError('Reference readout training source differs')
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if (saved['purpose'] != purpose or saved['steps'] != source['completed_steps']
            or saved['players'] != cfg['players'] or saved['config_sha256'] != source['config']['sha256']
            or saved['input_pins'] != source['input_pins'] or saved['input_pins']['runtime'] != source['runtime']
            or {int(value['step']) for value in saved['optimizer']['state'].values()} != {2352}):
        raise ValueError('Reference readout terminal checkpoint differs')
    shapes = {'mean': (2304,), 'scale': (2304,), 'color_shift': (2304,), 'weight': (256,2304), 'bias': (256,)}
    with np.load(model, allow_pickle=False) as learned:
        if (set(learned.files) != shapes.keys() or any(learned[key].shape != shape or learned[key].dtype != np.float32
                or not np.isfinite(learned[key]).all() for key, shape in shapes.items())
                or np.any(learned['scale'] < 1e-6)
                or any(not np.array_equal(learned[key], saved['statistics'][key].numpy()) for key in ('mean','scale','color_shift'))
                or any(not np.array_equal(learned[key], saved['model']['projection.'+key].numpy()) for key in ('weight','bias'))):
            raise ValueError('Published parameters differ from the reference readout terminal checkpoint')
    return dict(passed=True, schema=SCHEMA, asset_name=ASSET, data_origin=policy, completed_steps=2352,
        model_path=model.relative_to(root).as_posix())


def rebuild(*, data_policy=RAW_POLICY, root=PROJECT_ROOT):
    from .registry import register
    root = Path(root).resolve()
    purpose = {policy: purpose for purpose, policy in POLICIES.items()}[data_policy]
    base = 'frozen_library' if data_policy == FROZEN_POLICY else 'raw_sgf'
    output = f'models/retrained/{base}/published_gpu/{ASSET}'
    out = project_path(output, root=root, must_exist=False)
    locks = root/'_features/recovery/training_workflow'
    locks.mkdir(parents=True, exist_ok=True)
    with FileLock(str(locks/f'{ASSET}_{base}.lock'), timeout=0):
        if not out.exists():
            if data_policy == RAW_POLICY:
                from . import normalizer_workflow, raw_standard_cnn
                if not raw_standard_cnn.prepare(execute=True, root=root)['ready']:
                    raise LookupError('Reference readout requires the regenerated Standard 54,000-view fresh source bank')
                normalizer_workflow.rebuild({'standard_normalizer'}, root=root)
            run(DEFAULT_CONFIG, output, purpose=purpose, root=root)
        return register(ASSET, f'{output}/readout.npz', f'{output}/receipt.json', root=root, data_policy=data_policy)


def run(config, output, *, purpose='acceptance', smoke_players=None,
        max_steps=None, resume=None, device=None, root=PROJECT_ROOT):
    root = Path(root).resolve()
    report = preflight(config, purpose=purpose, smoke_players=smoke_players, root=root)
    if not report['ready']:
        if not report['memory_ready']:
            raise MemoryError('Source readout needs its planned memory plus 2 GiB OS headroom')
        raise FileNotFoundError('Build readout training inputs first: '+', '.join(report['missing_inputs']))
    config_path, cfg = settings(config, root)
    policy = POLICIES.get(purpose)
    device = torch.device(device or ('cuda' if policy else 'cpu'))
    if policy and (device.type != 'cuda' or not torch.cuda.is_available()):
        raise RuntimeError('Source reference readout requires the original CUDA training route')
    out = project_path(output, root=root, must_exist=False)
    out.relative_to(root/'models/retrained')
    if not policy:
        out.relative_to(root/('models/retrained/smoke' if purpose == 'synthetic-smoke'
                             else 'models/retrained/comparison'))
    elif out.is_relative_to(root/'models/retrained/comparison') or out.is_relative_to(root/'models/retrained/smoke'):
        raise ValueError('Acceptance outputs must be separate from smoke and comparison outputs')
    checkpoint = project_path(resume, root=root) if resume is not None else None
    continuing = checkpoint == out/'latest.pt'
    if out.exists() and not continuing:
        raise FileExistsError(out)
    previous = out/'receipt.json'
    previous_receipt = json.loads(previous.read_bytes()) if continuing and previous.is_file() else None
    if previous_receipt and previous_receipt['complete']:
        raise ValueError('Completed reference readout is already published')
    require_capacity(root/'_features', report['planned_disk_peak_bytes'])
    pins = {}
    started = time.perf_counter()
    with ExitStack() as scope:
        if purpose == 'synthetic-smoke':
            raw, white = synthetic_summaries()
        else:
            bank = _source_bank(cfg, purpose, root)
            report['source_manifest'] = bank.path.relative_to(root).as_posix()
            scope.callback(bank.close)
            if len(bank.layout['training'])//25 != cfg['players']:
                raise ValueError('Full source class count differs from the pinned recipe')
            if policy:
                report['bank_pins'] = bank.audit()['input_pins']
            raw, white = source_summaries(bank, report['players'])
            report['source_values_verified'] = True
            pins.update({Path(k).resolve().relative_to(root).as_posix() if Path(k).is_absolute() else k: v
                         for k, v in bank.pins.items()})
    report['input_read_seconds'] = time.perf_counter()-started
    pins['summary_fp32_sha256'] = hashlib.sha256(raw.tobytes()).hexdigest()
    pins['training_white_sha256'] = hashlib.sha256(white.tobytes()).hexdigest()
    train, validation, stats = normalize_summaries(raw, white, report['players'])
    torch.set_num_threads(2)
    torch.manual_seed(11008)
    if not policy:
        torch.backends.cuda.matmul.allow_tf32 = False
    runtime = dict(python=platform.python_version(), torch=str(torch.__version__), numpy=str(np.__version__),
        torch_threads=torch.get_num_threads(), device=device.type, precision='float32')
    if policy:
        runtime.update(gpu=torch.cuda.get_device_name(device), cuda=torch.version.cuda,
            matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32)
        pins['runtime'] = runtime
    model = ReferenceReadout(report['players']).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.01,
                                  betas=(.9, .999), eps=1e-8)
    inputs = torch.from_numpy(train).to(device)
    held = torch.from_numpy(validation).to(device)
    labels = torch.arange(report['players'], device=device).repeat_interleave(25)
    expected = torch.arange(report['players'], device=device).repeat_interleave(2)
    schedule = schedules(report['players'])
    step = 0
    if checkpoint is not None:
        checkpoint.relative_to(root/'models/retrained')
        if policy and not continuing:
            raise ValueError('CUDA readout may resume only its own latest.pt')
        saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
        if (saved['config_sha256'] != report['config_sha256'] or saved['input_pins'] != pins
                or saved['purpose'] != purpose or saved['players'] != report['players']):
            raise ValueError('Resume training contract or source inputs changed')
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        step = int(saved['steps'])
    stop = len(schedule) if max_steps is None else min(int(max_steps), len(schedule))
    if not step < stop:
        raise ValueError('The absolute stopping step must exceed the saved step')
    out.mkdir(parents=True, exist_ok=continuing)
    metrics = [row for row in previous_receipt['metrics'] if row['step'] <= step] if previous_receipt else []
    started = time.perf_counter()
    while step < stop:
        rows = schedule[step]
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(inputs[rows]), labels[rows])
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite readout identity loss')
        loss.backward()
        optimizer.step()
        step += 1
        if step%100 == 0 or step%((len(train)+255)//256) == 0:
            snapshot(out, model, optimizer, step, report, pins, purpose)
        if step%((len(train)+255)//256) == 0:
            with torch.inference_mode():
                hits = model(held, scale=1).topk(5, dim=1).indices == expected[:, None]
            metrics.append(dict(step=step, last_batch_ce=float(loss.detach()),
                holdout_top1=float(hits[:, 0].float().mean()),
                holdout_top5=float(hits.any(1).float().mean())))
    snapshot(out, model, optimizer, step, report, pins, purpose, stats)
    with (out/'readout.pending.npz').open('xb') as handle:
        np.savez(handle, **model.export(stats))
        handle.flush()
        os.fsync(handle.fileno())
    (out/'readout.pending.npz').replace(out/'readout.npz')
    report.update(passed=True, execution_started=True, steps=step, input_pins=pins,
        complete=step == len(schedule), device=str(device), metrics=metrics,
        checkpoint_selection='terminal_epoch', readout_sha256=file_sha256(out/'readout.npz'),
        data_origin=policy or (
            'historical_import' if purpose == 'archive-control' else purpose),
        historical_statistics_loaded=purpose == 'archive-control', summary_statistics_fitted_here=True,
        training_seconds=time.perf_counter()-started,
        runtime=runtime, acceptance_eligible=False,
        formal_acceptance_passed=False, source_code_sha256=file_sha256(Path(__file__)))
    if policy and report['complete']:
        _bind_publication(config_path, report, out, policy, root)
    pending = out/'receipt.pending.json'
    with pending.open('x', encoding='utf8', newline='\n') as handle:
        handle.write(json.dumps(report, indent=2)+'\n')
        handle.flush()
        os.fsync(handle.fileno())
    pending.replace(out/'receipt.json')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=DEFAULT_CONFIG)
    parser.add_argument('--purpose', choices=[*POLICIES, 'archive-control', 'synthetic-smoke'], default='acceptance')
    parser.add_argument('--smoke-players', type=int)
    parser.add_argument('--max-steps', type=int)
    parser.add_argument('--resume')
    parser.add_argument('--device')
    parser.add_argument('--output')
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if args.execute and not args.output:
        parser.error('--execute requires --output, or use tools.training.workflow to rebuild and register')
    result = run(args.config, args.output, purpose=args.purpose, smoke_players=args.smoke_players,
        max_steps=args.max_steps, resume=args.resume, device=args.device) if args.execute else preflight(
        args.config, purpose=args.purpose, smoke_players=args.smoke_players)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
