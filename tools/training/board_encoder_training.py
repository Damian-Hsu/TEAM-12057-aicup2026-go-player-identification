"""Train the three original board-encoder phases with their native replay and selection."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import subprocess

from filelock import FileLock
import numpy as np
import torch
from torch import nn

from .. import PROJECT_ROOT
from ..features.index import file_sha256
from ..modeling.bayesian import move_encoder
from ..modeling.frozen_game_aggregate_bank import POLICY
from ..preprocessing.rosters.board_encoder_sources import preflight as roster_preflight, subspace_indices
from ..storage import require_capacity
from . import board_encoder_data as data
from .portability import checked_record

HISTORY = Path('models/training/board_encoder_history.json')
RUNS = Path('models/retrained/frozen_library/board_encoder_training')
PHASES = ('base', 'board_encoder_continuation', 'board_encoder_final')
NAMES = PHASES[1:]
SCHEMA = 'frozen-board-encoder.v1'
ORIGINAL_CUDA_BYTES = 23_659_151_360
ORIGINAL_OBSERVED_FREE_BYTES = 458_358_784


def _config(root):
    evidence = json.loads((root / HISTORY).read_bytes())
    base, extension, final = evidence['stages']
    presets = [
        dict(lr=evidence['base_optimizer']['lr'], patience_from=3000, patience=3, select='best', export_train=0),
        dict(patience=3, select='best'),
        {},
    ]
    return {stage: dict(**{**preset, **record['config']}, historical_last=record['last_step'],
                        historical_selected=record['selected_step'])
            for stage, record, preset in zip(PHASES, (base, extension, final), presets, strict=True)}


def _gpu_capacity():
    executable = shutil.which('nvidia-smi')
    if not executable:
        return []
    lines = subprocess.check_output(
        [executable, '--query-gpu=name,memory.total,memory.free', '--format=csv,noheader,nounits'], text=True)
    cards = []
    for row in lines.splitlines():
        name, total, free = row.split(',')
        cards.append(dict(name=name.strip(), total_mib=int(total), free_mib=int(free)))
    return cards


def preflight(*, root=PROJECT_ROOT, gpu_index=0):
    """Report original recipe and measured resource incompatibilities without CUDA training."""
    root = Path(root).resolve()
    cfg = _config(root)
    cards = _gpu_capacity()
    card = dict(available=False, name='unavailable', total_mib=0, free_mib=0)
    if 0 <= gpu_index < len(cards):
        card = dict(available=True, **cards[gpu_index])
    roster = roster_preflight(project_root=root)
    minimum_free = ORIGINAL_CUDA_BYTES - ORIGINAL_OBSERVED_FREE_BYTES
    capacity_ready = card['total_mib'] * 2**20 >= ORIGINAL_CUDA_BYTES and card['free_mib'] * 2**20 >= minimum_free
    control_ready = (root / data.CONTROL).is_file()
    return dict(ready=capacity_ready and control_ready, gpu_index=gpu_index, gpu=card, roster=roster,
                planned_disk_bytes=384 * 2**20, historical_l4_total_bytes=ORIGINAL_CUDA_BYTES,
                historical_oom_free_bytes=ORIGINAL_OBSERVED_FREE_BYTES, minimum_free_bytes=minimum_free,
                control_ready=control_ready, capacity_ready=capacity_ready, stages=cfg,
                weights_read=False, neural_training_started=False)


def _write(path, obj):
    pending = path.with_name(path.name + '.pending')
    with pending.open('wb') as handle:
        torch.save(obj, handle)
        handle.flush()
        os.fsync(handle.fileno())
    pending.replace(path)


def _write_json(path, obj):
    pending = path.with_name(path.name + '.pending')
    with pending.open('w', encoding='utf8', newline='\n') as handle:
        json.dump(obj, handle, indent=2)
        handle.write('\n')
        handle.flush()
        os.fsync(handle.fileno())
    pending.replace(path)


def _payload_sha(root):
    paths = [HISTORY, data.CONTROL, Path(__file__).relative_to(root),
        Path(data.__file__).relative_to(root), Path('tools/modeling/bayesian/move_encoder.py'),
        Path('tools/preprocessing/rosters/board_encoder_sources.py'), Path('tools/training/board_encoder_control.py'),
        Path('models/training/source_pool_inputs.json')]
    return {p.as_posix(): file_sha256(root / p) for p in paths}


def _completed_phase(path, name, files):
    receipt = json.loads((path / 'receipt.json').read_bytes())
    if (receipt['phase'] != name or not receipt['complete'] or receipt['initialization'] != 'new_source_only'
            or receipt['code_and_inputs']['files'] != files
            or receipt['last_sha256'] != file_sha256(path / 'last.pt')
            or receipt['output_sha256'] != file_sha256(path / 'model.pt')):
        raise ValueError('Existing board phase does not match this source rebuild')
    exports = list(receipt['evaluation_embeddings'].values())
    if receipt['source_embeddings']:
        exports.append(receipt['source_embeddings'])
    for exported in exports:
        if file_sha256(path / exported['path']) != exported['sha256']:
            raise ValueError('Existing board source export differs from the phase receipt')
    return receipt


def _state(step, model, optimizer, scheduler, rng, history, best, best_step, best_model, stale, pins):
    return dict(step=step, model=model.state_dict(), optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all(),
                numpy_rng=np.random.get_state(), python_rng=random.getstate(), sampler_rng=rng.bit_generator.state,
                history=history, best=best, best_step=best_step, best_model=best_model, stale=stale, input_pins=pins)


def _restore(saved, model, optimizer, scheduler, rng):
    model.load_state_dict(saved['model'])
    optimizer.load_state_dict(saved['optimizer'])
    scheduler.load_state_dict(saved['scheduler'])
    torch.set_rng_state(saved['torch_rng'])
    torch.cuda.set_rng_state_all(saved['cuda_rng'])
    np.random.set_state(saved['numpy_rng'])
    random.setstate(saved['python_rng'])
    rng.bit_generator.state = saved['sampler_rng']


def _evaluate(values, refs, queries, truth, control):
    component = data.cosine_scores(values, refs, queries)
    def utility(scores):
        top = np.argsort(-scores, axis=1, kind='stable')[:, :5]
        return float(np.mean(np.sum((top == truth[:, None]) * np.exp(-np.arange(5)), axis=1)))
    return utility(control + component), utility(component)


def _export_training(out, model, train, rows, device):
    selected = subspace_indices(rows)
    subset = train.select(selected, device)
    values = data.embeddings(model, subset, device).cpu().numpy().astype(np.float16)
    path = out / 'source_embeddings.npz'
    tmp = path.with_suffix('.pending')
    with tmp.open('wb') as handle:
        np.savez(handle, embeddings=values, row_ids=rows.row_id.to_numpy(dtype='<i8')[selected],
                 labels=rows.label.to_numpy(dtype='<i8')[selected], white=rows.color.eq('W').to_numpy()[selected])
        handle.flush()
        os.fsync(handle.fileno())
    tmp.replace(path)
    return dict(path=path.name, sha256=file_sha256(path), games=len(values), width=values.shape[1], dtype='float16')


def _export_evaluation(out, model, sets, device):
    records = {}
    for name, (positions, keys) in sets.items():
        values = data.embeddings(model, positions, device).cpu().numpy().astype(np.float16)
        path = out / f'embedding_{name}.npz'
        staged = path.with_suffix('.pending')
        with staged.open('wb') as handle:
            np.savez(handle, keys=keys, embeddings=values)
            handle.flush()
            os.fsync(handle.fileno())
        staged.replace(path)
        records[name] = dict(path=path.name, sha256=file_sha256(path), games=len(values))
    return records


def _fit(phase, cfg, out, train, rows, evaluation, axes, truth, control, device, pins, saved, root):
    torch.manual_seed(cfg['model_seed'])
    np.random.seed(cfg['model_seed'])
    random.seed(cfg['model_seed'])
    rng = np.random.default_rng(cfg['data_seed'])
    labels = rows.label.to_numpy(dtype=np.int64)
    counts = np.bincount(labels)
    order = np.argsort(labels, kind='stable')
    starts = np.r_[0, np.cumsum(counts)]

    model = move_encoder.MoveEncoder(len(counts), cfg['channels'], cfg['blocks']).to(device).to(memory_format=torch.channels_last)
    parent_sha = None
    parent = None
    if phase != 'base':
        parent_name = PHASES[PHASES.index(phase) - 1]
        parent_path = out.parent / parent_name
        parent_sha = _completed_phase(parent_path, parent_name, pins['files'])['last_sha256']
        parent = torch.load(parent_path / 'last.pt', map_location='cpu', weights_only=False)
        model.load_state_dict(parent['model'])
    pins = dict(**pins, phase=phase, parent_last_sha256=parent_sha, cfg=cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=.01)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(1., (s + 1) / cfg['warmup']) * .5 *
        (1 + np.cos(np.pi * min(s, cfg['steps']) / cfg['steps'])))
    step, history, best, best_step, best_model, stale = 0, [], -1., 0, None, 0
    if saved is not None:
        if saved['input_pins'] != pins:
            raise ValueError('Board resume inputs or runtime changed')
        _restore(saved, model, optimizer, scheduler, rng)
        step, history = saved['step'], saved['history']
        best, best_step, best_model, stale = saved['best'], saved['best_step'], saved['best_model'], saved['stale']
    elif phase == 'board_encoder_final':
        _restore(parent, model, optimizer, scheduler, rng)
        step, history, best_step = parent['step'], parent['history'], parent['best_step']
    refs, queries = (torch.tensor(axes[k], dtype=torch.long, device=device) for k in ('reference_rows', 'question_game_rows'))
    validation = evaluation['internal'][0]
    out.mkdir(parents=True, exist_ok=True)
    running = 0.
    model.train()
    while step < cfg['steps'] and stale < cfg['patience']:
        step += 1
        classes = np.repeat(rng.choice(len(counts), cfg['players'], replace=False), cfg['games'])
        games = order[starts[classes] + (rng.random(len(classes)) * counts[classes]).astype(np.int64)]
        samples = train.starts[games][:, None] + (
            rng.random((len(games), cfg['moves'])) * train.counts[games][:, None]).astype(np.int64)
        x, move = train.batch(torch.as_tensor(samples.reshape(-1), device=device))
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.bfloat16):
            values = model.moves(x, move)
        logits = model.logits(values.float().view(len(games), cfg['moves'], -1).mean(1))
        loss = nn.functional.cross_entropy(logits, torch.as_tensor(classes, device=device))
        loss.backward()
        optimizer.step()
        scheduler.step()
        running += float(loss.detach())
        if step % 100 == 0:
            print(json.dumps(dict(phase=phase, step=step, loss=running / 100)), flush=True)
            running = 0.
        if step % cfg['every'] == 0:
            criterion, alone = _evaluate(data.embeddings(model, validation, device), refs, queries, truth, control)
            model.train()
            if criterion > best + .003:
                best, best_step, stale = criterion, step, 0
                best_model = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}
            elif step >= cfg['patience_from']:
                stale += 1
            history.append(dict(step=step, internal_weight1=criterion, internal_alone=alone))
            _write(out / 'last.pt', _state(step, model, optimizer, scheduler, rng, history, best, best_step, best_model, stale, pins))
            print(json.dumps(dict(phase=phase, **history[-1])), flush=True)
    selected = best_step if cfg['select'] == 'best' else step
    if cfg['select'] == 'last' and step != cfg['steps']:
        raise ValueError('Terminal board checkpoint requires the original complete schedule')
    if cfg['select'] == 'best':
        model.load_state_dict(best_model)
    model_path = out / 'model.pt'
    _write(model_path, model.state_dict())
    evaluation_embeddings = _export_evaluation(out, model, evaluation, device)
    source_embeddings = _export_training(out, model, train, rows, device) if cfg['export_train'] else None
    receipt = dict(passed=True, complete=True, phase=phase, asset_name=phase, completed_steps=step, selected_checkpoint_step=selected,
                   historical_last_step=cfg['historical_last'], historical_selected_step=cfg['historical_selected'],
                   selection=dict(mode=cfg['select'], criterion='internal utility', minimum_improvement=.003,
                                  stopped_by='schedule' if step == cfg['steps'] else 'patience'),
                   initialization='new_source_only', data_origin=POLICY, data_policy=POLICY,
                   acceptance_eligible=True, full_input_provenance_bound=True, source_selection_verified=True,
                   historical_weights_loaded=False, historical_checkpoints_loaded=False, historical_scores_loaded=False,
                   historical_statistics_loaded=False, historical_feature_values_read=True, fresh_sgf_extraction=False,
                   source_gradient_input='raw_board_replay', selection_teacher_input='frozen_verified_game_aggregates',
                   last_sha256=file_sha256(out / 'last.pt'), output_sha256=file_sha256(model_path),
                   source_embeddings=source_embeddings, evaluation_embeddings=evaluation_embeddings,
                   code_and_inputs=pins, checkpoints=history)
    source = out / 'source_manifest.json'
    _write_json(source, dict(schema=SCHEMA, **receipt))
    receipt.update(source_manifest=source.relative_to(root).as_posix(), source_manifest_sha256=file_sha256(source))
    _write_json(out / 'receipt.json', receipt)
    return receipt


def run(phase, *, root=PROJECT_ROOT, gpu_index=0, workers=4):
    """Run or resume one original owned phase after native resource preflight."""
    root = Path(root).resolve()
    phases = PHASES if phase == 'all' else PHASES[:PHASES.index(phase) + 1]
    directory = root / RUNS
    files = _payload_sha(root) if (root / data.CONTROL).is_file() else {}
    receipts = {name: _completed_phase(directory / name, name, files) for name in phases
                if (directory / name / 'receipt.json').is_file()}
    remaining = [name for name in phases if name not in receipts]
    if not remaining:
        return receipts
    report = preflight(root=root, gpu_index=gpu_index)
    if not report['ready']:
        raise RuntimeError('Board encoder preflight: ' + json.dumps({k: report[k] for k in (
            'gpu', 'capacity_ready', 'control_ready', 'minimum_free_bytes')}))
    require_capacity(directory, report['planned_disk_bytes'], reserve_gib=12, margin_gib=.25)
    directory.mkdir(parents=True, exist_ok=True)
    with FileLock(str(directory / '.training.lock'), timeout=0):
        receipts.update({name: _completed_phase(directory / name, name, files) for name in remaining
                         if (directory / name / 'receipt.json').is_file()})
        remaining = [name for name in remaining if name not in receipts]
        if not remaining:
            return receipts
        torch.backends.cudnn.benchmark = True
        device = torch.device(f'cuda:{gpu_index}')
        torch.cuda.set_device(device)
        pins = dict(files=files, runtime=dict(device=torch.cuda.get_device_name(device),
            torch=str(torch.__version__), numpy=str(np.__version__), cuda=torch.version.cuda,
            cudnn=torch.backends.cudnn.version(), autocast='bfloat16', memory_format='channels_last',
            cudnn_benchmark=torch.backends.cudnn.benchmark))
        saved = {}
        for name in remaining:
            checkpoint = directory / name / 'last.pt'
            if checkpoint.is_file():
                payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
                if any(payload['input_pins'][key] != pins[key] for key in pins):
                    raise ValueError('Board resume source or GPU runtime changed')
                saved[name] = payload
        rows, arrays = data.training_arrays(root=root, workers=workers)
        train = data.Positions(*arrays, device)
        del arrays
        arrays, axes, truth, control, internal_keys = data.validation_arrays(root=root, workers=workers)
        evaluation = {'internal': (data.Positions(*arrays, device), internal_keys)}
        del arrays
        for name, games, keys in data.additional_sets(root=root):
            evaluation[name] = (data.Positions(*data.replay_arrays(games, workers=workers), device), keys)
        for name in remaining:
            out = directory / name
            receipts[name] = _fit(name, report['stages'][name], out, train, rows, evaluation, axes, truth,
                                  control, device, pins, saved.pop(name, None), root)
    return receipts


def audit_inputs(manifest, *, root=PROJECT_ROOT):
    """Verify the local source lineage and selected weights without retraining."""
    root = Path(root).resolve()
    manifest = Path(manifest).resolve()
    spec = json.loads(manifest.read_bytes())
    name = spec['phase']
    output = root / RUNS / name
    if manifest != output / 'source_manifest.json' or spec['schema'] != SCHEMA or name not in NAMES:
        raise ValueError('Board publication does not identify a canonical deliverable phase')
    files = _payload_sha(root)
    receipt = _completed_phase(output, name, files)
    if any(receipt[k] != v for k, v in spec.items() if k != 'schema') or receipt['data_origin'] != POLICY:
        raise ValueError('Board manifest and phase receipt differ')
    control = json.loads((root / data.CONTROL).read_bytes())
    checked_record(control, root=root)
    cfg = _config(root)[name]
    for phase in PHASES[1:PHASES.index(name) + 1]:
        parent = PHASES[PHASES.index(phase) - 1]
        child_proof = _completed_phase(root / RUNS / phase, phase, files)
        parent_proof = _completed_phase(root / RUNS / parent, parent, files)
        if child_proof['code_and_inputs']['parent_last_sha256'] != parent_proof['last_sha256']:
            raise ValueError('Board continuation is not bound to the newly trained parent state')
    if cfg['select'] == 'last':
        completed, selected = (cfg['steps'], cfg['steps'])
    else:
        selected, stale, best = 0, 0, -1.
        completed = cfg['steps']
        for row in spec['checkpoints']:
            step, score = row['step'], row['internal_weight1']
            if score > best + .003:
                selected, stale, best = step, 0, score
            elif step >= cfg['patience_from']:
                stale += 1
            if stale >= cfg['patience']:
                completed = step
                break
    if (spec['completed_steps'], spec['selected_checkpoint_step']) != (completed, selected):
        raise ValueError('Recorded board phase selection differs from the original rule')
    return dict(passed=True, schema=SCHEMA, asset_name=name, data_origin=POLICY,
                model_path=(output / 'model.pt').relative_to(root).as_posix(),
                completed_steps=completed, selected_checkpoint_step=selected)


def rebuild(targets, *, root=PROJECT_ROOT, gpu_index=0, workers=4):
    """Complete the required phase prefix and register the requested deliverable weights."""
    from .registry import register

    root = Path(root).resolve()
    selected = set(targets)
    last_phase = max(selected, key=PHASES.index)
    run(last_phase, root=root, gpu_index=gpu_index, workers=workers)
    return {name: register(name, (RUNS / name / 'model.pt').as_posix(), (RUNS / name / 'receipt.json').as_posix(),
                           root=root, data_policy=POLICY) for name in NAMES if name in selected}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=(*PHASES, 'all'), default='all')
    parser.add_argument('--gpu-index', type=int, default=0)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if not args.execute:
        result = preflight(gpu_index=args.gpu_index)
    elif args.stage == 'base':
        result = run(args.stage, gpu_index=args.gpu_index, workers=args.workers)
    else:
        targets = NAMES if args.stage == 'all' else (args.stage,)
        result = rebuild(targets, gpu_index=args.gpu_index, workers=args.workers)
    print(json.dumps(result, indent=2, default=str), flush=True)


if __name__ == '__main__':
    main()
