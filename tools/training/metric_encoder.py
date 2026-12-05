"""Rebuild the terminal source mean encoder from native primary-library features."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import time

from filelock import FileLock
import numpy as np
import psutil
import torch

from .. import PROJECT_ROOT
from ..features.index import file_sha256
from ..modeling.bayesian.lda import column_stats
from ..modeling.statistical_components import MetricNet
from ..storage import require_capacity
from .metric_encoder_data import MetricSourceBank,POLICY
from . import metric_encoder_math as math
from .portability import checked_record

CONFIG='models/training/source_mean_encoder.json'
NAME='source_mean_encoder'
SCHEMA='frozen-source-metric-encoder.v1'


def _settings(root):
    path=root/CONFIG;cfg=json.loads(path.read_bytes());t=cfg['training']
    if (cfg.get('schema')!='source-metric-encoder-training.v1' or cfg.get('name')!=NAME or cfg.get('data_policy')!=POLICY
            or any(t.get(k)!=v for k,v in dict(model_seed=20261123,data_seed=20261121,ways=128,max_steps=400,
                schedule_horizon=600,warmup_steps=100,optimizer='AdamW',lr=.001,weight_decay=.01,cpu_threads=4).items())
            or cfg.get('checkpoint_selection')!=dict(mode='terminal',step=400)
            or cfg.get('model')!=dict(input_width=768,color_one_hot_width=2,hidden=192,output_width=128,dropout=.1)):
        raise ValueError('Verified fixed-endpoint source mean recipe required')
    return path,cfg


def _code(root):
    names=['tools/training/metric_encoder.py','tools/training/metric_encoder_cpu.py','tools/training/metric_encoder_data.py','tools/training/metric_encoder_math.py',
        'tools/features/sampled_mean_inputs.py','tools/modeling/statistical_components.py','tools/modeling/bayesian/lda.py',
        'tools/features/extract.py','tools/features/index.py','tools/features/shard_arrays.py']
    return {name:file_sha256(root/name) for name in names}


def _tensor_sha(state):
    h=hashlib.sha256()
    for name,value in sorted(state.items()):
        x=value.detach().cpu().contiguous();h.update(name.encode());h.update(str(x.dtype).encode());h.update(str(tuple(x.shape)).encode());h.update(x.numpy().tobytes())
    return h.hexdigest()


def _atomic(path,value,*,tensor=False):
    pending=path.with_name(path.name+'.pending')
    with pending.open('wb' if tensor else 'w',**({} if tensor else dict(encoding='utf8',newline='\n'))) as handle:
        if tensor:torch.save(value,handle)
        else:json.dump(value,handle,indent=2);handle.write('\n')
        handle.flush();os.fsync(handle.fileno())
    pending.replace(path)


def preflight(*,root=PROJECT_ROOT):
    root=Path(root).resolve();config,cfg=_settings(root)
    with MetricSourceBank(config,root=root) as bank:
        n=len(bank.frame)
        return dict(ready=bank.ready,name=NAME,games=n,players=int(bank.frame.player_id.nunique()),missing_native_views=bank.missing_views,
            feature_representation='native sampled_mean768 FP32; no MS/M_all substitution',data_policy=POLICY,
            planned_disk_peak_bytes=32*2**20,planned_memory_bytes=n*768*4+2*2**30,
            max_steps=400,schedule_horizon=600,selected_step=400,device='cuda',cpu_threads=4,large_allocation_started=False)


def _runtime(device='cuda'):
    result=dict(python=platform.python_version(),torch=str(torch.__version__),numpy=str(np.__version__),device=device,torch_threads=torch.get_num_threads())
    if device=='cuda':result.update(gpu=torch.cuda.get_device_name(),cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),precision='float32',autocast=False)
    return result


def _legacy_numpy_state():
    s=np.random.get_state();return dict(name=s[0],keys=s[1].tolist(),position=s[2],has_gaussian=s[3],cached_gaussian=s[4])


def run(*,root=PROJECT_ROOT,output=None,max_steps=None,resume=False,device='cuda'):
    root=Path(root).resolve();config,cfg=_settings(root)
    if device not in {'cuda','cpu'}:raise ValueError('Unsupported training device')
    if device=='cuda' and not torch.cuda.is_available():raise RuntimeError('Source mean training requires an available CUDA device')
    if device=='cpu' and max_steps is None:raise ValueError('CPU is restricted to explicitly isolated controls, not full source mean training')
    control=max_steps is not None
    if control and not 1<=max_steps<400:raise ValueError('Control stop must precede terminal400')
    out=(root/'models/retrained/frozen_library'/NAME) if output is None else (root/Path(output)).resolve()
    if control:
        if output is None:raise ValueError('Control training requires an explicit isolated output')
        out.relative_to(root/'models/retrained/frozen_library/control')
    elif out!=root/'models/retrained/frozen_library'/NAME:raise ValueError('Formal training uses its canonical owned output')
    stop=max_steps if control else 400;torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
    with MetricSourceBank(config,root=root) as bank:
        if not bank.ready:raise RuntimeError(f'Native sampled-mean features missing: {bank.missing_views}/{len(bank.frame)}')
        fingerprint=bank.audit();code=_code(root);config_sha=file_sha256(config);available=psutil.virtual_memory().available
        planned=len(bank.frame)*768*4+2*2**30
        if available<planned+4*2**30:raise MemoryError('Mean training must preserve 4 GiB available RAM')
        capacity=require_capacity(root/'_features',32*2**20,reserve_gib=12,margin_gib=.25)
        out.parent.mkdir(parents=True,exist_ok=True)
        with FileLock(str(out)+'.lock',timeout=0):
            if out.exists() and not resume:raise FileExistsError('Existing source mean training retained; explicitly resume own checkpoint')
            if resume and not (out/'last.pt').exists():raise FileNotFoundError('Owned source mean checkpoint is missing')
            pins=dict(config_sha256=config_sha,feature_fingerprint=fingerprint,source_code_sha256=code,runtime=_runtime(device),output=out.relative_to(root).as_posix())
            values=bank.load();mu,sd=column_stats(values);x=torch.from_numpy(values).to(device)
            colors=torch.tensor(bank.frame.color.eq('W').to_numpy(np.int64),device=device)
            groups=[(g.index[g.color.eq('B')].to_numpy(),g.index[g.color.eq('W')].to_numpy()) for _,g in bank.frame.groupby('player_id',sort=True)]
            model,optimizer,scheduler,rng=math.initialize(mu,sd,device=device);step=0;history=[]
            if resume:
                saved=torch.load(out/'last.pt',map_location='cpu',weights_only=True)
                if saved.get('schema')!='source-metric-training-state.v1' or saved.get('input_pins')!=pins:
                    raise ValueError('Owned source mean checkpoint contract differs')
                step=saved['step']
                if not 0<=step<stop or saved['scheduler']['last_epoch']!=step or any(float(s['step'])!=step for s in saved['optimizer']['state'].values()):
                    raise ValueError('Owned source mean optimizer/schedule step differs')
                if not torch.equal(saved['model']['mu'],model.mu.cpu()) or not torch.equal(saved['model']['sd'],model.sd.cpu()):
                    raise ValueError('Owned checkpoint train-only normalization differs from source refit')
                model.load_state_dict(saved['model'],strict=True);optimizer.load_state_dict(saved['optimizer']);scheduler.load_state_dict(saved['scheduler'])
                torch.set_rng_state(saved['torch_rng']);rng.bit_generator.state=saved['sampler_rng'];random.setstate(saved['python_rng'])
                if device=='cuda':torch.cuda.set_rng_state_all(saved['cuda_rng'])
                state=saved['numpy_rng'];np.random.set_state((state['name'],np.asarray(state['keys'],np.uint32),state['position'],state['has_gaussian'],state['cached_gaussian']))
                history=saved['history']
            out.mkdir(exist_ok=True);started=time.monotonic()
            for step in range(step+1,stop+1):
                loss,_=math.step(model,optimizer,scheduler,rng,x,colors,groups,bank.black_counts,bank.query_colors)
                history.append(dict(step=step,loss=loss,lr=float(optimizer.param_groups[0]['lr'])))
                if step%100==0 or step==stop:
                    if _code(root)!=code or file_sha256(config)!=config_sha:raise ValueError('Metric training code/settings changed')
                    _atomic(out/'last.pt',dict(schema='source-metric-training-state.v1',input_pins=pins,step=step,model=model.state_dict(),
                        optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if device=='cuda' else [],sampler_rng=rng.bit_generator.state,
                        python_rng=random.getstate(),numpy_rng=_legacy_numpy_state(),history=history),tensor=True)
                    print(json.dumps(history[-1]),flush=True)
            if bank.audit()!=fingerprint:raise ValueError('Metric source changed during training')
            result=dict(complete=step==400 and not control and device=='cuda',completed_steps=step,selected_checkpoint_step=400 if step==400 else None,
                training_started=True,source_mean_normalization_fitted=True,model_fresh_initialized=True,input_pins=pins,
                seconds=time.monotonic()-started,capacity=capacity,memory_available_before_bytes=available,source_only=True,
                historical_weights_loaded=False,historical_statistics_loaded=False,acceptance_eligible=False,
                terminal_state_sha256=file_sha256(out/'last.pt'))
            _atomic(out/'training_receipt.json',result)
    return result


def publish(*,root=PROJECT_ROOT):
    root=Path(root).resolve();config,cfg=_settings(root);run=root/'models/retrained/frozen_library'/NAME
    torch.set_num_threads(4)
    out=root/'models/retrained/frozen_library/published'/NAME;pending=out.with_name(out.name+'.pending')
    if out.exists():audit_inputs(out/'source_manifest.json',root=root);return out
    receipt=json.loads((run/'training_receipt.json').read_bytes())
    if receipt.get('complete') is not True or receipt.get('completed_steps')!=400 or receipt.get('selected_checkpoint_step')!=400:
        raise ValueError('Only completed terminal400 source mean training may be published')
    with MetricSourceBank(config,root=root) as bank:
        fingerprint=bank.audit();pins=receipt['input_pins']
        if pins!=dict(config_sha256=file_sha256(config),feature_fingerprint=fingerprint,source_code_sha256=_code(root),runtime=_runtime(),output=run.relative_to(root).as_posix()):
            raise ValueError('Completed mean source/code/runtime contract differs')
        if file_sha256(run/'last.pt')!=receipt['terminal_state_sha256']:raise ValueError('Completed training checkpoint SHA differs')
        state=torch.load(run/'last.pt',map_location='cpu',weights_only=True)
        if state.get('step')!=400 or not state.get('cuda_rng') or state.get('input_pins')!=pins or state['scheduler']['last_epoch']!=400 or any(float(s['step'])!=400 for s in state['optimizer']['state'].values()):
            raise ValueError('Terminal mean checkpoint and completed training differ')
        check=MetricNet(np.zeros(768,np.float32),np.ones(768,np.float32));check.load_state_dict(state['model'],strict=True)
        if not all(torch.isfinite(v).all() for v in state['model'].values()) or not torch.all(state['model']['sd']>0):raise ValueError('Nonfinite mean model state')
        require_capacity(root/'_features',8*2**20,reserve_gib=12,margin_gib=.25)
        with FileLock(str(out)+'.lock',timeout=0):
            if out.exists() or pending.exists():raise FileExistsError('Mean publication retained')
            out.parent.mkdir(parents=True,exist_ok=True);pending.mkdir()
            _atomic(pending/'model.pt',state['model'],tensor=True)
            source=dict(schema=SCHEMA,asset_name=NAME,data_origin=POLICY,complete=True,completed_steps=400,selected_checkpoint_step=400,
                config=dict(path=CONFIG,sha256=file_sha256(config)),feature_fingerprint=fingerprint,source_code_sha256=_code(root),runtime=_runtime(),
                roster_generation_rebuilt=cfg['roster_generation_rebuilt'],model_tensor_sha256=_tensor_sha(state['model']),
                episodic_template_provenance=fingerprint['templates'],
                normalization='Train-only FP64 column stats; std+1e-6; FP32 buffers',output_sha256=file_sha256(pending/'model.pt'))
            _atomic(pending/'source_manifest.json',source)
            proof=dict(passed=True,complete=True,asset_name=NAME,asset_family='source_representation',data_origin=POLICY,data_policy=POLICY,
                historical_feature_values_read=True,historical_checkpoints_loaded=False,historical_statistics_loaded=False,fresh_sgf_extraction=False,
                acceptance_eligible=True,source_selection_verified=True,full_input_provenance_bound=True,roster_generation_rebuilt=cfg['roster_generation_rebuilt'],
                completed_steps=400,selected_checkpoint_step=400,source_manifest=(out/'source_manifest.json').relative_to(root).as_posix(),
                source_manifest_sha256=file_sha256(pending/'source_manifest.json'),output_sha256=source['output_sha256'])
            _atomic(pending/'receipt.json',proof);pending.rename(out)
    return out


def audit_inputs(manifest,*,root=PROJECT_ROOT):
    root=Path(root).resolve();manifest=Path(manifest).resolve();spec=json.loads(manifest.read_bytes());config,cfg=_settings(root)
    out=root/'models/retrained/frozen_library/published'/NAME
    if (manifest!=out/'source_manifest.json' or spec.get('schema')!=SCHEMA or spec.get('asset_name')!=NAME
            or spec.get('data_origin')!=POLICY or spec.get('complete') is not True or spec.get('completed_steps')!=400
            or spec.get('selected_checkpoint_step')!=400 or spec.get('source_code_sha256')!=_code(root)
            or checked_record(spec['config'],root=root)!=config):raise ValueError('Native mean model provenance differs')
    with MetricSourceBank(config,root=root) as bank:
        if bank.audit()!=spec['feature_fingerprint']:raise ValueError('Native mean source fingerprint differs')
    path=out/'model.pt'
    if file_sha256(path)!=spec['output_sha256']:raise ValueError('Mean model output SHA differs')
    state=torch.load(path,map_location='cpu',weights_only=True);model=MetricNet(np.zeros(768,np.float32),np.ones(768,np.float32));model.load_state_dict(state,strict=True)
    if _tensor_sha(state)!=spec['model_tensor_sha256'] or not all(torch.isfinite(v).all() for v in state.values()) or not torch.all(state['sd']>0):
        raise ValueError('Mean model numeric state differs')
    if spec.get('episodic_template_provenance')!=spec['feature_fingerprint']['templates']:
        raise ValueError('Unlabeled episodic template provenance differs')
    return dict(passed=True,data_origin=POLICY,asset_name=NAME,model_path=path.relative_to(root).as_posix(),completed_steps=400,selected_checkpoint_step=400)


def rebuild(*,root=PROJECT_ROOT):
    from .registry import register
    root=Path(root).resolve();out=root/'models/retrained/frozen_library/published'/NAME
    if not out.exists():
        work=root/'models/retrained/frozen_library'/NAME
        receipt=work/'training_receipt.json'
        complete=receipt.exists() and json.loads(receipt.read_bytes()).get('complete') is True
        if not complete:run(root=root,resume=(work/'last.pt').exists())
        publish(root=root)
    return register(NAME,(out/'model.pt').relative_to(root),(out/'receipt.json').relative_to(root),root=root,data_policy=POLICY)


def main(default_device='cuda'):
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--execute',action='store_true')
    parser.add_argument('--max-steps',type=int);parser.add_argument('--output',type=Path);parser.add_argument('--resume',action='store_true');parser.add_argument('--device',choices=('cuda','cpu'),default=default_device);args=parser.parse_args()
    if args.max_steps is None and (args.output is not None or args.resume):parser.error('Control output/resume requires --max-steps; full training resumes its canonical owned run')
    if not args.execute and (args.max_steps is not None or args.output is not None or args.resume):parser.error('Training controls require --execute')
    if args.device=='cpu' and args.execute and args.max_steps is None:parser.error('Full training uses CUDA; CPU controls require --max-steps and --output')
    if args.execute:
        print(json.dumps(run(output=args.output,max_steps=args.max_steps,resume=args.resume,device=args.device),indent=2) if args.max_steps is not None else rebuild())
    else:print(json.dumps(preflight(),indent=2))


if __name__=='__main__':main()
