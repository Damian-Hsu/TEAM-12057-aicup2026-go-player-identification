"""Train relation weights from the frozen primary library and newly fitted normalization."""
import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import time
import uuid

from filelock import FileLock
import numpy as np
import torch

from .. import PROJECT_ROOT
from ..features.index import file_sha256
from ..modeling.frozen_relation_source_bank import FrozenRelationSourceBank,POLICY
from ..modeling.relation import HSv2,load_normalizer
from ..storage import require_capacity
from .acceptance import validate_record
from .frozen_relation_normalizers import READER
from .portability import comparison_output,project_path
from .relation import early_plan,lr_at,training_episode,training_loss,update_ema,validate
from .relation_reader_migration import same_reader_pins

NAMES={'relation_main','relation_auxiliary'}
SCHEMA='frozen-relation-training-state.v1'
PREVIOUS_AUXILIARY_TRAINER='2ccc75dd5d7ff94b9c0644638b69c79343509fcd56552b575d6c14305ad44e91'
PRE_ACCELERATION_TRAINER='4c7695c89b9342f99bb6d6a632759df157902ebb196fe4fbc8a223fe9081298e'


def _continuation_pins(name, checkpoint, current, config, root):
    recorded=checkpoint['input_pins']
    if recorded==current:return True
    if name!='relation_auxiliary':
        return False
    expected=dict(current,source_code_sha256=dict(current['source_code_sha256']))
    transport=expected.pop('input_transport',None)
    if transport is not None:
        del expected['source_code_sha256'][transport['source']]
    expected['source_code_sha256']['tools/training/frozen_relation.py']=PRE_ACCELERATION_TRAINER
    if recorded==expected:return True
    if checkpoint['monitor']['step']>=config['validate_every']:return False
    expected['source_code_sha256']['tools/training/frozen_relation.py']=PREVIOUS_AUXILIARY_TRAINER
    if not same_reader_pins(name,recorded['bank'],current['bank'],root=root):return False
    return recorded==dict(expected,bank=recorded['bank'])


def _settings(name,root):
    if name not in NAMES:raise ValueError('Unknown relation source model')
    path=project_path('models/training/'+name+'.json',root=root);cfg=json.loads(path.read_bytes())
    if cfg.get('schema')!='relation-source-training.v1' or cfg.get('name')!=name or cfg.get('initialization')!='fresh':
        raise ValueError('Canonical fresh-initialized relation recipe required')
    return path,cfg


def _normalizer(name,root,*,verify=True):
    path=root/'models/retrained/assets.json';records=json.loads(path.read_bytes()) if path.exists() else {}
    asset_name=name+'_normalizer'
    if asset_name not in records:return None
    record=records[asset_name];target=project_path(record['path'],root=root)
    if target!=root/'models/retrained/frozen_library'/asset_name/'normalization.npz':
        raise ValueError('Only newly fitted corresponding relation normalization is accepted')
    if verify:validate_record(asset_name,record,root=root,data_policy=POLICY)
    return record


def preflight(name,*,device='cpu',root=PROJECT_ROOT):
    root=Path(root).resolve();_,cfg=_settings(name,root);record=_normalizer(name,root,verify=False)
    return dict(name=name,data_policy=POLICY,ready=record is not None,
        reason='new_normalizer_registered; source integrity revalidated at execution' if record else 'missing_newly_fitted_relation_normalizer',
        model_seed=cfg['model_seed'],episode_seed=cfg['episode_seed'],full_lr_steps=cfg['max_steps'],
        normalizer_asset=name+'_normalizer',device=device,precision='bf16' if device=='cuda' else 'fp32',torch_threads=1,
        training_started=False,full_training_completed=False)


def role_groups(frame):
    train={};held={}
    for (role,player),group in frame.groupby(['hs_role','player_id'],sort=False):
        if role not in ('gradient','early_stop_only') or not np.array_equal(group.game_slot,np.arange(len(group))):
            raise ValueError('Canonical relation role/game-slot order differs')
        (train if role=='gradient' else held)[str(player)]=tuple(group.key)
    if set(train)&set(held):raise ValueError('Relation player crosses gradient/early-stop roles')
    return train,held


def _atomic(path,value,*,tensor=False):
    pending=path.with_name(path.name+'.pending')
    with pending.open('wb' if tensor else 'w',**({} if tensor else dict(encoding='utf8'))) as handle:
        if tensor:torch.save(value,handle)
        else:json.dump(value,handle,indent=2);handle.write('\n')
        handle.flush();os.fsync(handle.fileno())
    pending.replace(path)


def _metrics_prefix(path,step):
    if not path.exists():return
    original=path.read_bytes();lines=original.splitlines();retained=[]
    for i,line in enumerate(lines):
        try:item=json.loads(line)
        except (ValueError,UnicodeDecodeError):
            if i!=len(lines)-1:raise ValueError('Malformed relation metric before final line')
            break
        if item['step']<=step:retained.append(line+b'\n')
    content=b''.join(retained)
    if content!=original:
        backup=path.with_name(path.name+'.interrupted-'+uuid.uuid4().hex)
        with backup.open('xb') as handle:handle.write(original);handle.flush();os.fsync(handle.fileno())
        pending=path.with_name(path.name+'.pending')
        with pending.open('wb') as handle:handle.write(content);handle.flush();os.fsync(handle.fileno())
        pending.replace(path)


def run(name,output=None,*,max_steps=None,resume=None,device='cpu',fast_input=False,root=PROJECT_ROOT):
    """Train or resume with the original episode and optimizer schedule."""
    gpu=device=='cuda'
    if not gpu and (os.environ.get('CUDA_VISIBLE_DEVICES')!='-1' or torch.cuda.is_initialized()):
        raise ValueError('Use the isolated CPU launcher with CUDA_VISIBLE_DEVICES=-1')
    dev=torch.device('cuda:0' if gpu else 'cpu')
    precision='bf16' if gpu else 'fp32'
    root=Path(root).resolve();config,cfg=_settings(name,root)
    default='models/retrained/frozen_library/'+('gpu_training/' if gpu else '')+name
    out=project_path(output or default,root=root,must_exist=False)
    out.relative_to(root/'models/retrained/frozen_library')
    if comparison_output(out,root=root):raise ValueError('Frozen relation source weights require an independent output')
    endpoint=cfg['max_steps'] if max_steps is None else max_steps
    if type(endpoint) is not int or not 1<=endpoint<=cfg['max_steps']:raise ValueError('Absolute endpoint outside unchanged LR schedule')
    if out.exists() and resume is None:raise FileExistsError('Existing relation run preserved; use its own last.pt for continuation')
    parent=project_path(resume,root=root) if resume is not None else None
    if parent is not None and parent!=out/'last.pt':raise ValueError('Continuation accepts only this run own last.pt')
    normalizer_record=_normalizer(name,root)
    if normalizer_record is None:raise RuntimeError('Missing newly fitted corresponding relation normalizer')
    torch.set_num_threads(1)
    if gpu:
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError('Relation training requires a BF16-capable CUDA device')
        torch.cuda.set_per_process_memory_fraction(.9,dev)
        torch.cuda.reset_peak_memory_stats(dev)
    bank_type=FrozenRelationSourceBank
    if fast_input:
        from ..modeling.relation_fast_bank import FastFrozenRelationSourceBank
        bank_type=FastFrozenRelationSourceBank
    with bank_type(config.relative_to(root),data_policy=POLICY,root=root,reader=READER) as bank:
        audit=bank.audit();train,held=role_groups(bank.frame)
        people=np.array(sorted(p for p,g in train.items() if len(g)>=cfg['episode_minimum_games']))
        if len(people)!=cfg['expected_source']['episode_players'] or len(held)!=150:
            raise ValueError('Relation episode or source early-stop population differs')
        plan=early_plan(held,cfg['early_seed']);torch.manual_seed(cfg['model_seed']);rng=np.random.default_rng(cfg['episode_seed'])
        model=HSv2(**cfg['model']).to(dev);ema=deepcopy(model).eval().requires_grad_(False)
        optimizer=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.05)
        normalizer=load_normalizer(root/normalizer_record['path'],dev)
        runtime=dict(device=device,precision=precision,torch_threads=1,torch_interop_threads=torch.get_num_interop_threads(),
            torch_version=str(torch.__version__),numpy_version=str(np.__version__),mkldnn_enabled=torch.backends.mkldnn.enabled,
            deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),float32_matmul_precision=torch.get_float32_matmul_precision())
        if gpu:
            runtime.update(gpu=torch.cuda.get_device_name(dev),cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),
                memory_fraction=.9,matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
                cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,cudnn_benchmark=torch.backends.cudnn.benchmark)
        code={p:file_sha256(project_path(p,root=root)) for p in
            ('tools/training/frozen_relation.py','tools/training/relation.py','tools/modeling/relation.py')}
        pins=dict(config_sha256=file_sha256(config),bank=audit['input_pins'],normalizer=normalizer_record,runtime=runtime,source_code_sha256=code)
        if fast_input:
            pins['input_transport']=bank.acceleration
            code[bank.acceleration['source']]=bank.acceleration['source_sha256']
        state=dict(step=0,best=None,best_step=None,stale=0,best_ce=None,best_ce_step=None,ce_stale=0)
        if parent is not None:
            parent_sha=file_sha256(parent)
            cp=torch.load(parent,map_location='cpu',weights_only=True)
            if file_sha256(parent)!=parent_sha:raise ValueError('Relation checkpoint changed while loading')
            if cp.get('schema')!=SCHEMA or not _continuation_pins(name,cp,pins,cfg,root):
                raise ValueError('Relation continuation source/runtime contract differs')
            if cp.get('training_complete') is not False:raise ValueError('Completed relation run cannot be resumed')
            if type(cp['monitor']['step']) is not int or not 1<=cp['monitor']['step']<cfg['max_steps']:
                raise ValueError('Invalid own relation checkpoint step')
            model.load_state_dict(cp['model'],strict=True);ema.load_state_dict(cp['ema'],strict=True)
            optimizer.load_state_dict(cp['optimizer']);rng.bit_generator.state=cp['episode_rng'];torch.set_rng_state(cp['torch_rng'])
            if gpu:torch.cuda.set_rng_state(cp['cuda_rng'],dev)
            state.update(cp['monitor'])
            steps={int(v['step']) for v in optimizer.state.values() if 'step' in v}
            if steps!={state['step']}:raise ValueError('Relation optimizer step differs from its own checkpoint')
        if not state['step']<endpoint:raise ValueError('Relation continuation must advance its own checkpoint')
        parameter_bytes=sum(v.numel()*v.element_size() for v in model.parameters())
        checkpoint_upper=parameter_bytes*(12+cfg['max_steps']//cfg['validate_every'])+16*2**20
        capacity=require_capacity(root/'_features',checkpoint_upper,reserve_gib=12,margin_gib=.25)
        out.parent.mkdir(parents=True,exist_ok=True)
        with FileLock(str(out)+'.train.lock',timeout=0):
            if parent is None and out.exists():raise FileExistsError(out)
            if parent is not None and file_sha256(parent)!=parent_sha:raise ValueError('Relation checkpoint advanced before continuation acquired its lock')
            out.mkdir(exist_ok=parent is not None)
            metrics=out/'metrics.jsonl';_metrics_prefix(metrics,state['step'])
            _atomic(out/'protocol.json',dict(schema=SCHEMA,name=name,input_pins=pins,early_stop_plan=plan,
                max_steps=cfg['max_steps'],checkpoint_upper_bytes=checkpoint_upper,parameter_bytes=parameter_bytes,
                resumed_from=dict(step=state['step'],sha256=parent_sha) if parent is not None else None))
            if parent is not None:
                print(json.dumps(dict(resumed_at=state['step'],fast_input=fast_input)),flush=True)
            started=time.perf_counter();start_step=state['step'];complete=False;model.train()
            with metrics.open('a',encoding='utf8') as log:
                for step in range(start_step+1,endpoint+1):
                    episode=training_episode(train,people,rng,step-1,cfg['ways'],cfg['episode_profile'])
                    x,ply,valid,*rest=bank.pack(episode['reference_keys'],episode['query_keys'],dev,*normalizer)
                    keep=valid&(torch.rand(valid.shape,device=dev)>=.20);keep[:,0]|=~keep.any(1)
                    if torch.any(keep&~valid):raise ValueError('Relation training mask includes padding')
                    target=torch.tensor(episode['target_slots'],dtype=torch.long,device=dev)
                    for group in optimizer.param_groups:group['lr']=lr_at(step,cfg['max_steps'])
                    optimizer.zero_grad(set_to_none=True)
                    total,ce,aux,scores=training_loss(model,(x,ply,keep,*rest),target,dev,precision)
                    if step==1:torch.testing.assert_close(scores,torch.zeros_like(scores),atol=0,rtol=0)
                    if not torch.isfinite(total):raise ValueError('Nonfinite relation loss')
                    total.backward();grad=float(torch.nn.utils.clip_grad_norm_(model.parameters(),1.))
                    if not np.isfinite(grad):raise ValueError('Nonfinite relation gradient')
                    optimizer.step();decay=update_ema(ema,model,step);state['step']=step
                    if step%cfg['log_every']==0 or step==endpoint:
                        row=dict(step=step,loss=float(total.detach()),ce=float(ce.detach()),aux=float(aux.detach()),
                            lr=lr_at(step,cfg['max_steps']),ema_decay=decay,gradient_norm=grad,seconds=time.perf_counter()-started)
                        log.write(json.dumps(row)+'\n');log.flush();print(json.dumps(row),flush=True)
                    if step%cfg['validate_every']==0 or step==cfg['max_steps']:
                        metrics_dev=validate(ema,bank,plan,normalizer,dev,precision)
                        if state['best'] is None or metrics_dev['utility']>state['best']:
                            state.update(best=metrics_dev['utility'],best_step=step,stale=0)
                            _atomic(out/f'ema_{step:06d}.pt',dict(step=step,ema=ema.state_dict(),dev=metrics_dev,input_pins=pins),tensor=True)
                        else:state['stale']+=1
                        if state['best_ce'] is None or metrics_dev['ce']<state['best_ce']:state.update(best_ce=metrics_dev['ce'],best_ce_step=step,ce_stale=0)
                        else:state['ce_stale']+=1
                        if step<=cfg['min_stop_step']:state['stale']=state['ce_stale']=0
                        log.write(json.dumps(dict(step=step,early_stop=metrics_dev,monitor=state.copy()))+'\n');log.flush()
                    complete=step==cfg['max_steps'] or step>cfg['min_stop_step'] and min(state['stale'],state['ce_stale'])>=5
                    if step%cfg['save_every']==0 or step==endpoint or complete:
                        checkpoint=dict(schema=SCHEMA,input_pins=pins,monitor=state.copy(),training_complete=complete,
                            model=model.state_dict(),ema=ema.state_dict(),optimizer=optimizer.state_dict(),
                            episode_rng=rng.bit_generator.state,torch_rng=torch.get_rng_state())
                        if gpu:checkpoint['cuda_rng']=torch.cuda.get_rng_state(dev)
                        _atomic(out/'last.pt',checkpoint,tensor=True)
                    if complete:break
            if (file_sha256(config)!=pins['config_sha256'] or torch.get_num_threads()!=runtime['torch_threads']
                    or any(file_sha256(project_path(p,root=root))!=sha for p,sha in code.items())):
                raise ValueError('Relation source implementation/settings changed while training')
            receipt=dict(schema=SCHEMA,passed=True,complete=complete,acceptance_eligible=False,data_origin=POLICY,data_policy=POLICY,
                historical_feature_values_read=True,historical_checkpoints_loaded=False,historical_statistics_loaded=False,
                own_new_normalizer=True,start_step=start_step,end_step=state['step'],full_lr_steps=cfg['max_steps'],
                monitor=state,input_pins=pins,last_sha256=file_sha256(out/'last.pt'),
                seconds=time.perf_counter()-started,capacity=capacity,gpu=gpu,publication_required=True)
            if gpu:
                receipt['peak_cuda_reserved_bytes']=torch.cuda.max_memory_reserved(dev)
                if complete:
                    receipt.update(asset_name=name,protocol_sha256=file_sha256(out/'protocol.json'),
                        metrics_sha256=file_sha256(metrics),
                        selected_ema_sha256=file_sha256(out/f"ema_{state['best_step']:06d}.pt"))
            _atomic(out/'receipt.json',receipt)
    return receipt


def main(*,device='cuda'):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--asset',required=True,choices=sorted(NAMES))
    p.add_argument('--output');p.add_argument('--execute',action='store_true');p.add_argument('--max-steps',type=int);p.add_argument('--resume')
    p.add_argument('--fast-input',action='store_true',help='Reuse verified uncompressed feature views for auxiliary training')
    a=p.parse_args();print(json.dumps(run(a.asset,a.output,max_steps=a.max_steps,resume=a.resume,device=device,fast_input=a.fast_input) if a.execute else preflight(a.asset,device=device),indent=2))


if __name__=='__main__':main()
