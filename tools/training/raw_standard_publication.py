"""Validate and publish Standard CNNs rebuilt from raw-SGF features."""
import argparse
from contextlib import closing
import hashlib
import json
import math
import os
from pathlib import Path

from filelock import FileLock
import numpy as np

from .. import PROJECT_ROOT
from ..features.index import file_sha256
from ..storage import require_capacity
from .asset_registries import RAW_POLICY
from .portability import checked_record, project_path
from .raw_standard_cnn import ASSET, CONFIG, MANIFEST, NORMALIZER, RESIDUAL, SUPPORTED


SCHEMA = 'raw-sgf-balanced-cnn-publication.v1'
SCHEMAS = {ASSET:SCHEMA,RESIDUAL:'raw-sgf-residual-cnn-publication.v1'}
METADATA = ('protocol.json', 'result.json', 'receipt.json', 'metrics.jsonl')


def paths(asset):
    if asset not in SUPPORTED:
        raise ValueError('Unknown raw-SGF Standard CNN: '+asset)
    return (f'_features/recovery/rosters/raw_cnn/{asset}',f'models/retrained/raw_sgf/training/{asset}',
            f'models/retrained/raw_sgf/published/{asset}')


def _read(path):
    return json.loads(path.read_bytes())


def _record(path, root):
    return dict(path=path.relative_to(root).as_posix(), sha256=file_sha256(path))


def _inputs(asset,root):
    workspace, _, _ = paths(asset)
    path = project_path(f'{workspace}/{CONFIG}', root=root)
    bank = project_path(f'{workspace}/{MANIFEST}', root=root)
    recipe = _read(project_path(f'models/training/{asset}_gpu.json', root=root))
    family = 'balanced_player_source' if asset==ASSET else 'standard_residual_source'
    schedule=recipe['inputs']['schedule']
    if asset==RESIDUAL:
        schedule=dict(schedule,path='schedule.npy')
    recipe['inputs'] = dict(bank_manifest=MANIFEST, normalization=dict(asset=NORMALIZER),
                            schedule=schedule)
    recipe['full_roster_verified'] = True
    config = _read(path)
    if config != recipe or _read(bank)['source']['family'] != family:
        raise ValueError('Published CNN requires its original Standard CUDA recipe and roster')
    return config, path, bank


def select(config, protocol, result, receipt, runtime, metrics):
    training = config['training']; total = training['total_steps']; interval = training['steps_per_epoch']
    if (protocol.get('purpose') != 'acceptance' or protocol.get('stop_step') != total
            or protocol.get('full_cosine_Tmax') != total
            or protocol.get('AB_gradient_training') is not False or protocol.get('official_inputs') is not False
            or result.get('completed_steps') != total or result.get('full_schedule_steps') != total
            or result.get('selected_stop_reached') is not True or result.get('partial_smoke_only') is not False
            or receipt.get('completed_steps') != total or receipt.get('full_schedule_steps') != total
            or receipt.get('selected_stop_step') != total or receipt.get('purpose') != 'acceptance'
            or receipt.get('data_origin') != RAW_POLICY or receipt.get('acceptance_eligible') is not True
            or receipt.get('passed') is not True or receipt.get('historical_checkpoints_loaded') is not False
            or receipt.get('historical_statistics_loaded') is not False
            or receipt.get('input_pins') != protocol.get('input_pins')):
        raise ValueError('Complete raw-SGF training receipt required')
    if (runtime.get('device') != 'cuda' or not runtime.get('gpu') or runtime.get('completed_steps') != total
            or runtime.get('torch_threads') != training['cpu_threads'] or runtime.get('precision') != 'float32'
            or any(runtime.get(k) is not False for k in ('autocast', 'matmul_allow_tf32', 'cudnn_allow_tf32', 'cudnn_benchmark'))):
        raise ValueError('Complete original-precision CUDA training runtime required')
    epochs = [row for row in metrics if 'heldout' in row]
    if [row['step'] for row in epochs] != list(range(interval, total+1, interval)):
        raise ValueError('Missing, duplicate or unordered source holdout checkpoints')
    inventory = {'best.pt', 'latest.pt'} | {f"checkpoint_{row['step']:06d}.pt" for row in epochs}
    if set(receipt['outputs']) != inventory:
        raise ValueError('Complete epoch checkpoint SHA inventory required')
    count = config['expected_roles']['holdout_games']
    for row in epochs:
        held = row['heldout']
        if (held['games'] != count or not 0 <= held['Top1'] <= 1 or not math.isfinite(held['CE']) or held['CE'] < 0):
            raise ValueError('Invalid source holdout metric')
    if config.get('model_id') == RESIDUAL:
        return dict(step=total, metric='terminal', value=epochs[-1]['heldout']['Top1']), epochs
    best = max(epochs, key=lambda row: row['heldout']['Top1'])
    return dict(step=best['step'], metric='Top1', value=best['heldout']['Top1']), epochs


def _check_pins(config, bank, source, protocol, receipt, root):
    cfg = _read(config); training = bank.layout['training']; settings = cfg['inputs']['schedule']
    batch = cfg['training']['batch_size']; steps = len(training) // batch
    pins = dict(bank.pins)
    if settings['mode']=='external':
        schedule_path=project_path(settings['path'],root=root,base=config.parent)
        schedule_sha=file_sha256(schedule_path)
        if schedule_sha!=settings['sha256'] or schedule_sha!=bank.source_proof['schedule_npy_sha256']:
            raise ValueError('Generated residual schedule SHA differs from the source roster')
        schedule=np.load(schedule_path,allow_pickle=False)
        if schedule.shape!=(cfg['training']['total_steps'],batch) or not np.isin(schedule,training).all():
            raise ValueError('Generated residual schedule includes invalid training views')
        pins[schedule_path.relative_to(root).as_posix()]=schedule_sha
    else:
        rng = np.random.default_rng(settings['order_seed'])
        schedule = np.stack([rng.permutation(training)[:steps*batch].reshape(steps,batch) for _ in range(settings['epochs'])])
    digest = hashlib.sha256(schedule.tobytes()).hexdigest()
    if (bank.source_proof['source_selection_rebuilt'] is not True
            or protocol['original_schedule_shape'] != list(schedule.shape)
            or protocol['input_pins'] != dict(pins, schedule_content_sha256=digest)
            or receipt['source_manifest'] != source.relative_to(root).as_posix()
            or protocol['config_sha256'] != file_sha256(config) or receipt['config_sha256'] != protocol['config_sha256']):
        raise ValueError('Recipe, fresh feature bank, normalizer or schedule differs from CUDA receipts')


def preflight(*, asset=ASSET, root=PROJECT_ROOT):
    root = Path(root).resolve()
    workspace, run, _ = paths(asset)
    folder = project_path(run, root=root, must_exist=False)
    settings = project_path(f'{workspace}/{CONFIG}', root=root, must_exist=False)
    if not settings.is_file():
        return dict(ready=False, missing=[settings.relative_to(root).as_posix()], payload_read=False)
    config, _, _ = _inputs(asset,root)
    runtime = f"gpu_runtime_{config['training']['total_steps']:06d}.json"
    missing = [name for name in (*METADATA, 'latest.pt', 'best.pt', runtime) if not (folder/name).is_file()]
    if missing:
        return dict(ready=False, missing=missing, payload_read=False)
    protocol, result, receipt = (_read(folder/name) for name in METADATA[:3])
    metrics = [json.loads(line) for line in (folder/'metrics.jsonl').read_text(encoding='utf8').splitlines()]
    selection, _ = select(config, protocol, result, receipt, _read(folder/runtime), metrics)
    return dict(ready=True, selection=selection, runtime=runtime, payload_read=False)


def audit(path, *, root=PROJECT_ROOT):
    from ..modeling.fresh_source_bank import FreshIndexedSourceBank
    from .cnn_publication import _tensor_sha
    import torch

    root = Path(root).resolve(); path = Path(path).resolve(); path.relative_to(root)
    record = _read(path); asset=record['asset_name']; config, recipe, source = _inputs(asset,root)
    if (record['schema'] != SCHEMAS[asset] or record['data_origin'] != RAW_POLICY
            or checked_record(record['config'], root=root) != recipe
            or checked_record(record['bank'], root=root) != source):
        raise ValueError('Published balanced CNN source contract differs')
    selection, _ = select(config, record['protocol'], record['result'], record['training_receipt'],
                          record['runtime'], record['heldout_epochs'])
    with closing(FreshIndexedSourceBank(source, 'standard', root=root)) as bank:
        _check_pins(recipe, bank, source, record['protocol'], record['training_receipt'], root)
        bank.audit()
    model_path = checked_record(record['model'], root=root)
    if model_path != path.parent/'model.pt' or selection != record['selection'] or record['holdout_replay']['Top1'] != selection['value']:
        raise ValueError('Published model or source holdout selection differs')
    model = torch.load(model_path, map_location='cpu', weights_only=True)
    if set(model) != {'model'} or _tensor_sha(model['model']) != record['selected_tensor_sha256']:
        raise ValueError('Published lean weights differ from the selected tensors')
    return dict(data_origin=RAW_POLICY, asset_name=asset, model_path=model_path.relative_to(root).as_posix(),
                completed_steps=config['training']['total_steps'], selected_checkpoint_step=selection['step'])


def publish(*, asset=ASSET, root=PROJECT_ROOT):
    root = Path(root).resolve()
    _, run, output = paths(asset)
    out = project_path(output, root=root, must_exist=False)
    from .registry import register

    if not out.exists():
        report = preflight(asset=asset,root=root)
        if not report['ready']:
            raise ValueError('Raw-SGF CUDA training is incomplete: ' + ', '.join(report['missing']))
        from ..modeling.fresh_source_bank import FreshIndexedSourceBank
        from ..modeling.temporal_cnn import build_model, load_normalization
        from .cnn import evaluate
        from .cnn_publication import _checkpoint, _tensor_sha, _write
        import torch

        config, recipe, source = _inputs(asset,root)
        folder = project_path(run, root=root)
        protocol, result, receipt = (_read(folder/name) for name in METADATA[:3])
        metrics = [json.loads(line) for line in (folder/'metrics.jsonl').read_text(encoding='utf8').splitlines()]
        runtime = _read(folder/report['runtime'])
        selection, epochs = select(config, protocol, result, receipt, runtime, metrics)
        total = config['training']['total_steps']; step = selection['step']
        pending = out.with_suffix('.pending')
        out.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(str(out.with_suffix('.lock')), timeout=0):
            if out.exists() or pending.exists():
                raise FileExistsError('CNN publication output already exists')
            with closing(FreshIndexedSourceBank(source, 'standard', root=root)) as bank:
                _check_pins(recipe, bank, source, protocol, receipt, root)
                bank.audit()
                if any(file_sha256(project_path(name,root=root,base=folder)) != digest
                       for name,digest in receipt['outputs'].items()):
                    raise ValueError('Training checkpoints differ from their CUDA receipts')
                latest = _checkpoint(folder/'latest.pt', config, protocol, total)
                epoch = _checkpoint(folder/f'checkpoint_{step:06d}.pt', config, protocol, step)
                if selection['metric'] == 'terminal':
                    chosen = latest
                else:
                    chosen = _checkpoint(folder/'best.pt', config, protocol, step)
                    if latest['best'] != selection or chosen['best'] != selection:
                        raise ValueError('Best weights do not match the first maximum source holdout epoch')
                digest = _tensor_sha(chosen['model'])
                if digest != _tensor_sha(epoch['model']):
                    raise ValueError('Selected weights differ from the corresponding epoch checkpoint')
                torch.set_num_threads(config['training']['cpu_threads'])
                torch.backends.cuda.matmul.allow_tf32 = False
                with torch.backends.cudnn.flags(enabled=True, benchmark=False, allow_tf32=False):
                    model = build_model(config['model']).cuda()
                    model.load_state_dict(chosen['model'], strict=True)
                    norm = load_normalization(bank.normalization_path,768,'cuda')
                    heldout = evaluate(model, bank, norm, bank.layout['holdout'], bank.layout['labels'],
                        config['training'].get('evaluation_batch_size',64), 'cuda', config['training']['normalization_mask'])
            if heldout['Top1'] != selection['value'] or not math.isfinite(heldout['CE']):
                raise ValueError('Selected CUDA holdout replay differs from the training selection')
            require_capacity(root/'_features', sum(v.numel()*v.element_size() for v in chosen['model'].values())+8*2**20)
            pending.mkdir()
            with (pending/'model.pt').open('xb') as handle:
                torch.save({'model':chosen['model']},handle); handle.flush(); os.fsync(handle.fileno())
            artifact = dict(path=f'{output}/model.pt', sha256=file_sha256(pending/'model.pt'))
            publication = dict(schema=SCHEMAS[asset], asset_name=asset, data_origin=RAW_POLICY,
                config=_record(recipe,root), bank=_record(source,root), model=artifact, protocol=protocol,
                result=result, training_receipt=receipt, runtime=runtime, heldout_epochs=epochs,
                selection=selection, selected_tensor_sha256=digest, holdout_replay=heldout)
            _write(pending/'source_manifest.json',publication)
            _write(pending/'receipt.json',dict(passed=True, complete=True, acceptance_eligible=True,
                asset_name=asset, data_origin=RAW_POLICY, historical_checkpoints_loaded=False,
                historical_statistics_loaded=False, completed_steps=total, selected_checkpoint_step=step,
                source_manifest=f'{output}/source_manifest.json', source_manifest_sha256=file_sha256(pending/'source_manifest.json'),
                output_sha256=artifact['sha256']))
            pending.rename(out)
    return register(asset, f'{output}/model.pt', f'{output}/receipt.json', root=root, data_policy=RAW_POLICY)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--asset',choices=SUPPORTED,default=ASSET)
    args = parser.parse_args()
    print(publish(asset=args.asset) if args.execute else json.dumps(preflight(asset=args.asset),indent=2))


if __name__ == '__main__':
    main()
