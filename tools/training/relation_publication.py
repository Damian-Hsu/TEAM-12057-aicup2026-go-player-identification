"""Publish the source-validation-selected CUDA relation EMA for inference."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys

from filelock import FileLock
import torch

from .. import PROJECT_ROOT
from ..features.index import file_sha256
from ..modeling.frozen_relation_source_bank import FrozenRelationSourceBank, POLICY
from ..modeling.relation import HSv2, load_normalizer
from ..storage import require_capacity
from .deep50_mmap import CACHE as DEEP50_CACHE
from .frozen_relation import NAMES, READER, SCHEMA as TRAINING_SCHEMA, _continuation_pins, _normalizer, _settings, role_groups
from .portability import checked_record, project_path
from .relation import early_plan, validate

SCHEMA = 'frozen-relation-publication.v1'


def select_ema(rows, config, end_step):
    """Replay the original utility/CE stop rule and first strict utility maximum."""
    interval = config['validate_every']
    expected = list(range(interval, end_step + 1, interval))
    if end_step == config['max_steps'] and end_step % interval:
        expected.append(end_step)
    if [row['step'] for row in rows] != expected or not expected or expected[-1] != end_step:
        raise ValueError('Incomplete relation source validation history')
    monitor = dict(best=None, best_step=None, stale=0, best_ce=None, best_ce_step=None, ce_stale=0)
    selected = None
    for row in rows:
        step, metrics = row['step'], row['early_stop']
        utility, ce = metrics['utility'], metrics['ce']
        if not (0 <= utility <= 1 and math.isfinite(ce) and ce >= 0):
            raise ValueError('Invalid relation source validation metrics')
        if monitor['best'] is None or utility > monitor['best']:
            monitor.update(best=utility, best_step=step, stale=0)
            selected = row
        else:
            monitor['stale'] += 1
        if monitor['best_ce'] is None or ce < monitor['best_ce']:
            monitor.update(best_ce=ce, best_ce_step=step, ce_stale=0)
        else:
            monitor['ce_stale'] += 1
        if step <= config['min_stop_step']:
            monitor['stale'] = monitor['ce_stale'] = 0
        stopped = step > config['min_stop_step'] and min(monitor['stale'], monitor['ce_stale']) >= 5
        if stopped and step < end_step or step == end_step and end_step != config['max_steps'] and not stopped:
            raise ValueError('Relation training ended outside its original stopping rule')
    return selected, dict(monitor, step=end_step)


def _training(root, name):
    return project_path(Path('models/retrained/frozen_library/gpu_training') / name, root=root, must_exist=False)


def _published(root, name):
    return project_path(Path('models/retrained/frozen_library/published_gpu') / name, root=root, must_exist=False)


def _load(path):
    return json.loads(path.read_bytes())


def _publication_inputs(name, train, protocol, metrics, root):
    config, cfg = _settings(name, root)
    pins = train['input_pins']
    runtime = pins['runtime']
    if (train['schema'] != TRAINING_SCHEMA or train['asset_name'] != name or train['complete'] is not True
            or train['gpu'] is not True or train['data_policy'] != POLICY or runtime['device'] != 'cuda'
            or runtime['precision'] != 'bf16' or runtime['memory_fraction'] != .9
            or train['historical_checkpoints_loaded'] is not False or train['historical_statistics_loaded'] is not False
            or pins['config_sha256'] != file_sha256(config) or train['full_lr_steps'] != cfg['max_steps']
            or protocol['name'] != name or protocol['input_pins'] != pins
            or not 1 <= train['end_step'] <= cfg['max_steps']):
        raise ValueError('Completed original CUDA BF16 relation training is required')
    rows = [row for row in map(json.loads, metrics.read_bytes().splitlines()) if 'early_stop' in row]
    selected, monitor = select_ema(rows, cfg, train['end_step'])
    if monitor != train['monitor'] or pins['normalizer'] != _normalizer(name, root):
        raise ValueError('Relation monitor or newly fitted normalizer differs')
    for path, sha in pins['source_code_sha256'].items():
        checked_record(dict(path=path, sha256=sha), root=root)
    return config, cfg, pins, selected


def _source(bank, pins, cfg, protocol):
    if bank.audit()['input_pins'] != pins['bank']:
        raise ValueError('Relation training feature provenance differs')
    _, held = role_groups(bank.frame)
    plan = early_plan(held, cfg['early_seed'])
    if json.loads(json.dumps(plan)) != protocol['early_stop_plan']:
        raise ValueError('Relation source validation plan differs')
    return plan


def preflight(name, *, root=PROJECT_ROOT):
    root = Path(root).resolve()
    _settings(name, root)
    receipt = _training(root, name) / 'receipt.json'
    ready = receipt.is_file() and _load(receipt).get('complete') is True
    return dict(asset_name=name, ready=ready, training_receipt=receipt.relative_to(root).as_posix())


def rebuild(name, *, root=PROJECT_ROOT):
    root = Path(root).resolve()
    _settings(name, root)
    locks = root / '_features/recovery/training_workflow'
    locks.mkdir(parents=True, exist_ok=True)
    with FileLock(str(locks / (name + '.lock')), timeout=0):
        out = _published(root, name)
        if not out.exists() and not preflight(name, root=root)['ready']:
            run = _training(root, name)
            logs = root / '_logs'
            logs.mkdir(exist_ok=True)
            command = [sys.executable, '-X', 'utf8', '-m', 'tools.training.frozen_relation',
                       '--asset', name, '--execute']
            if name == 'relation_auxiliary' and (root / DEEP50_CACHE / 'receipt.json').is_file():
                command.append('--fast-input')
            if run.exists():
                checkpoint = project_path((run / 'last.pt').relative_to(root), root=root)
                command.extend(['--resume', checkpoint.relative_to(root).as_posix()])
            with (logs / (name + '_workflow_gpu.log')).open('a', encoding='utf8') as log:
                subprocess.run(command, cwd=root, stdout=log, stderr=subprocess.STDOUT, check=True)
        return publish(name, root=root)


def publish(name, *, root=PROJECT_ROOT):
    from .registry import register
    root = Path(root).resolve()
    _settings(name, root)
    out = _published(root, name)
    if not (out / 'receipt.json').exists():
        if not preflight(name, root=root)['ready']:
            raise RuntimeError('Relation publication requires completed original CUDA training')
        folder = _training(root, name)
        train_file = folder / 'receipt.json'
        train_bytes = train_file.read_bytes()
        train = json.loads(train_bytes)
        protocol_file, metrics_file = (checked_record(dict(path=(folder / filename).relative_to(root).as_posix(),
            sha256=train[key]), root=root) for filename, key in
            [('protocol.json', 'protocol_sha256'), ('metrics.jsonl', 'metrics_sha256')])
        protocol_bytes = protocol_file.read_bytes()
        protocol = json.loads(protocol_bytes)
        config, cfg, pins, selected = _publication_inputs(name, train, protocol, metrics_file, root)
        checkpoint = checked_record(dict(path=(folder / f"ema_{selected['step']:06d}.pt").relative_to(root).as_posix(),
            sha256=train['selected_ema_sha256']), root=root)
        last = checked_record(dict(path=(folder / 'last.pt').relative_to(root).as_posix(), sha256=train['last_sha256']), root=root)
        final = torch.load(last, map_location='cpu', weights_only=True)
        candidate = torch.load(checkpoint, map_location='cpu', weights_only=True)
        if (final['training_complete'] is not True or final['monitor'] != train['monitor'] or final['input_pins'] != pins
                or not final['cuda_rng'].numel() or {int(value['step']) for value in final['optimizer']['state'].values()} != {train['end_step']}
                or candidate['step'] != selected['step'] or candidate['dev'] != selected['early_stop']
                or not _continuation_pins(name, dict(input_pins=candidate['input_pins'], monitor={'step': candidate['step']}), pins, cfg, root)):
            raise ValueError('Selected EMA or final CUDA training state differs')
        runtime = pins['runtime']
        if (not torch.cuda.is_available() or torch.cuda.get_device_name() != runtime['gpu']
                or str(torch.__version__) != runtime['torch_version'] or torch.version.cuda != runtime['cuda']
                or torch.backends.cudnn.version() != runtime['cudnn']):
            raise RuntimeError('EMA validation requires the recorded CUDA training runtime')
        torch.backends.cuda.matmul.allow_tf32 = runtime['matmul_allow_tf32']
        torch.backends.cudnn.allow_tf32 = runtime['cudnn_allow_tf32']
        torch.backends.cudnn.benchmark = runtime['cudnn_benchmark']
        torch.set_float32_matmul_precision(runtime['float32_matmul_precision'])
        torch.set_num_threads(runtime['torch_threads'])
        device = torch.device('cuda:0')
        model = HSv2(**cfg['model']).to(device)
        model.load_state_dict(candidate['ema'], strict=True)
        model.eval().requires_grad_(False)
        with FrozenRelationSourceBank(config.relative_to(root), data_policy=POLICY, root=root, reader=READER) as bank:
            plan = _source(bank, pins, cfg, protocol)
            normalizer = load_normalizer(root / pins['normalizer']['path'], device)
            replay = validate(model, bank, plan, normalizer, device, 'bf16')
        if replay != selected['early_stop']:
            raise ValueError('Rerunning source validation for the selected EMA gave different scores')
        if (file_sha256(checkpoint) != train['selected_ema_sha256'] or file_sha256(last) != train['last_sha256']
                or file_sha256(protocol_file) != train['protocol_sha256'] or file_sha256(metrics_file) != train['metrics_sha256']):
            raise ValueError('Completed relation training files changed during replay')
        payloads = {'training_receipt.json': train_bytes, 'protocol.json': protocol_bytes, 'metrics.jsonl': metrics_file.read_bytes()}
        require_capacity(root / '_features', sum(t.numel() * t.element_size() for t in candidate['ema'].values()) + 8 * 2**20,
                         reserve_gib=12, margin_gib=.25)
        out.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(str(out) + '.lock', timeout=0):
            pending = out.with_name(out.name + '.pending')
            if out.exists():
                raise FileExistsError(out)
            pending.mkdir()
            with (pending / 'model.pt').open('xb') as handle:
                torch.save(dict(ema=candidate['ema']), handle)
            for filename, payload in payloads.items():
                (pending / filename).write_bytes(payload)
            output_sha = file_sha256(pending / 'model.pt')
            source = dict(schema=SCHEMA, asset_name=name, data_origin=POLICY, completed_steps=train['end_step'],
                selected_checkpoint_step=selected['step'], validation_replay=replay, model_sha256=output_sha,
                training_receipt_sha256=file_sha256(pending / 'training_receipt.json'))
            (pending / 'source_manifest.json').write_text(json.dumps(source, indent=2)+'\n', encoding='utf8')
            receipt = dict(passed=True, complete=True, acceptance_eligible=True, asset_name=name, data_origin=POLICY,
                data_policy=POLICY, historical_feature_values_read=True, historical_checkpoints_loaded=False,
                historical_statistics_loaded=False, fresh_sgf_extraction=False, full_input_provenance_bound=True,
                source_selection_verified=True, completed_steps=train['end_step'], selected_checkpoint_step=selected['step'],
                source_manifest=(out / 'source_manifest.json').relative_to(root).as_posix(),
                source_manifest_sha256=file_sha256(pending / 'source_manifest.json'), output_sha256=output_sha)
            (pending / 'receipt.json').write_text(json.dumps(receipt, indent=2)+'\n', encoding='utf8')
            for path in pending.iterdir():
                with path.open('r+b') as handle:
                    os.fsync(handle.fileno())
            pending.rename(out)
    return register(name, (out / 'model.pt').relative_to(root), (out / 'receipt.json').relative_to(root), root=root, data_policy=POLICY)


def audit(manifest, *, root=PROJECT_ROOT):
    root = Path(root).resolve()
    source = _load(manifest)
    name = source['asset_name']
    out = _published(root, name)
    if name not in NAMES or manifest != out / 'source_manifest.json' or source['data_origin'] != POLICY:
        raise ValueError('Unrecognized relation publication location or data policy')
    model_path = out / 'model.pt'
    train_path = out / 'training_receipt.json'
    if file_sha256(train_path) != source['training_receipt_sha256'] or file_sha256(model_path) != source['model_sha256']:
        raise ValueError('Relation published file SHA differs')
    train = _load(train_path)
    protocol, metrics = (checked_record(dict(path=(out / filename).relative_to(root).as_posix(),
        sha256=train[key]), root=root) for filename, key in [('protocol.json', 'protocol_sha256'), ('metrics.jsonl', 'metrics_sha256')])
    config, cfg, pins, selected = _publication_inputs(name, train, _load(protocol), metrics, root)
    if (source['completed_steps'] != train['end_step'] or source['selected_checkpoint_step'] != selected['step']
            or source['validation_replay'] != selected['early_stop']):
        raise ValueError('Relation published selection differs from source validation')
    with FrozenRelationSourceBank(config.relative_to(root), data_policy=POLICY, root=root, reader=READER) as bank:
        _source(bank, pins, cfg, _load(protocol))
    return dict(source, passed=True, model_path=model_path.relative_to(root).as_posix())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--asset', required=True, choices=sorted(NAMES))
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    print(publish(args.asset) if args.execute else json.dumps(preflight(args.asset), indent=2))


if __name__ == '__main__':
    main()
