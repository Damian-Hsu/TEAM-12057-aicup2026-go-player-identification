"""Exercise relation training and exact continuation on deterministic synthetic CPU inputs."""
from copy import deepcopy
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import time
import uuid

import numpy as np
import torch

from .. import PROJECT_ROOT
from ..features.index import file_sha256
from ..modeling.relation import FeatureBank,HSv2
from ..storage import require_capacity
from .portability import project_path
from .relation import early_plan,lr_at,training_episode,training_loss,update_ema,validate
from .relation_inputs import preflight


class SyntheticBank(FeatureBank):
    def __init__(self,profile,seed=437):
        if profile not in ('hs50','r10'):raise ValueError('Unknown synthetic episode profile')
        self.seed=seed;self.records={};self.cache={};self.train={};self.held={}
        n=15 if profile=='r10' else 12
        for role,players,games,target in [('gradient',32,n,self.train),('early_stop_only',150,12,self.held)]:
            for p in range(players):
                person=role+':'+str(p).zfill(3);keys=[]
                for g in range(games):
                    key=person+':'+str(g).zfill(2);self.records[key]=(len(self.records),g,'W' if g%2 else 'B');keys.append(key)
                target[person]=tuple(keys)
        self.keys=list(self.records);self.input_manifests=[dict(data_origin='synthetic',seed=seed,profile='synthetic_raw768')]

    def game(self,key):
        if key not in self.cache:
            i,g,color=self.records[key];n=3+g%3
            rng=np.random.default_rng(self.seed+i)
            self.cache[key]=(rng.normal(size=(n,768)).astype(np.float16),np.arange(n,dtype=np.int32)*2+(color=='W'),color)
        return self.cache[key]

    def close(self):self.cache.clear()


def write_checkpoint(path,payload):
    buffer=io.BytesIO();torch.save(payload,buffer)
    pending=path.with_suffix('.pending.pt')
    with pending.open('xb') as handle:
        handle.write(buffer.getvalue());handle.flush();os.fsync(handle.fileno())
    pending.replace(path)


def run(config,output,*,stop_after=1,resume=None,device='cpu',torch_threads=2,root=PROJECT_ROOT):
    if device!='cpu':raise ValueError('Synthetic relation smoke is restricted to CPU')
    if type(torch_threads) is not int or torch_threads<1:raise ValueError('Positive integer CPU thread count required')
    root=Path(root).resolve();config_path=project_path(config,root=root)
    report=preflight(config,root=root)
    cfg=json.loads(config_path.read_bytes())
    if not 1<=stop_after<=2:raise ValueError('Synthetic smoke is bounded to absolute steps one or two')
    out=project_path(output,root=root,must_exist=False);out.relative_to(root/'models/retrained/comparison')
    if out.exists():raise FileExistsError(out)
    capacity=require_capacity(root/'_features',128*2**20)
    torch.set_num_threads(torch_threads);torch.manual_seed(cfg['model_seed'])
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    runtime=dict(device='cpu',precision='fp32',torch_threads=torch.get_num_threads(),
        torch_interop_threads=torch.get_num_interop_threads(),torch_version=str(torch.__version__),
        numpy_version=np.__version__,machine=platform.machine(),system=platform.system(),
        processor=platform.processor() or 'unknown',mkldnn_enabled=torch.backends.mkldnn.enabled,
        deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
        float32_matmul_precision=torch.get_float32_matmul_precision())
    bank=SyntheticBank(cfg['episode_profile']);train,held=bank.train,bank.held
    normkeys=[k for values in train.values() for k in values]
    people=np.array(sorted(train));plan=early_plan(held,cfg['early_seed'])
    pins=dict(config_sha256=file_sha256(config_path),source=cfg['source'],generator_seed=bank.seed,runtime=runtime,
        synthetic_gradient_games=len(normkeys),synthetic_early_stop_games=sum(map(len,held.values())),
        source_code_sha256={p.relative_to(root).as_posix():file_sha256(p) for p in
            [Path(__file__),Path(__file__).with_name('relation.py'),root/'tools/modeling/relation.py']})
    model=HSv2(**cfg['model']).to('cpu');ema=deepcopy(model).eval().requires_grad_(False)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.05)
    rng=np.random.default_rng(cfg['episode_seed']);start_step=0;parent=None
    if resume:
        parent=project_path(resume,root=root);parent.relative_to(root/'models/retrained/comparison')
        receipt=json.loads((parent.parent/'receipt.json').read_bytes())
        if (receipt.get('purpose')!='synthetic-smoke' or receipt.get('acceptance_eligible') is not False
                or receipt.get('data_origin')!='synthetic' or receipt.get('input_pins')!=pins
                or receipt['artifacts']['latest.pt']['sha256']!=file_sha256(parent)
                or receipt['artifacts']['normalization.npz']['sha256']!=file_sha256(parent.parent/'normalization.npz')):
            raise ValueError('Synthetic resume inputs or artifact provenance differ')
        state=torch.load(parent,map_location='cpu',weights_only=False)
        if state['input_pins']!=pins:raise ValueError('Synthetic checkpoint input contract differs')
        model.load_state_dict(state['model'],strict=True);ema.load_state_dict(state['ema'],strict=True)
        optimizer.load_state_dict(state['optimizer']);rng.bit_generator.state=state['episode_rng'];torch.set_rng_state(state['torch_rng'])
        start_step=state['step']
        with np.load(parent.parent/'normalization.npz',allow_pickle=False) as z:mu,sd=(np.array(z[n],copy=True) for n in ('mu','sd'))
    else:mu,sd=bank.normalizer(normkeys)
    if not start_step<stop_after:raise ValueError('Synthetic continuation must advance its preserved checkpoint')
    normalizer=(torch.from_numpy(mu),torch.from_numpy(sd))
    pending=out.with_name(out.name+'.pending-'+uuid.uuid4().hex);pending.mkdir(parents=True,exist_ok=False)
    np.savez(pending/'normalization.npz',mu=mu,sd=sd)
    metrics=[];started=time.perf_counter();model.train()
    try:
        for step in range(start_step+1,stop_after+1):
            episode=training_episode(train,people,rng,step-1,cfg['ways'],cfg['episode_profile'])
            args=bank.pack(episode['reference_keys'],episode['query_keys'],'cpu',*normalizer)
            feats,ply,valid,*rest=args
            keep=valid&(torch.rand(valid.shape)>=.20);keep[:,0]|=~keep.any(1)
            if torch.any(keep&~valid):raise ValueError('Synthetic move mask includes padded positions')
            target=torch.tensor(episode['target_slots'],dtype=torch.long)
            for group in optimizer.param_groups:group['lr']=lr_at(step,cfg['max_steps'])
            optimizer.zero_grad(set_to_none=True)
            total,ce,aux,scores=training_loss(model,(feats,ply,keep,*rest),target,torch.device('cpu'),'fp32')
            if step==1:torch.testing.assert_close(scores,torch.zeros_like(scores),atol=0,rtol=0)
            if not torch.isfinite(total):raise ValueError('Nonfinite synthetic training loss')
            total.backward();grad=float(torch.nn.utils.clip_grad_norm_(model.parameters(),1.))
            if not np.isfinite(grad):raise ValueError('Nonfinite synthetic training gradient')
            optimizer.step();decay=update_ema(ema,model,step)
            metrics.append(dict(step=step,lr=lr_at(step,cfg['max_steps']),loss=float(total.detach()),
                ce=float(ce.detach()),aux=float(aux.detach()),gradient_norm=grad,ema_decay=decay))
        dev=validate(ema,bank,plan,normalizer,torch.device('cpu'),'fp32')
        checkpoint=dict(schema='relation-synthetic-state.v1',purpose='synthetic-smoke',step=stop_after,
            input_pins=pins,model=model.state_dict(),ema=ema.state_dict(),optimizer=optimizer.state_dict(),
            episode_rng=rng.bit_generator.state,torch_rng=torch.get_rng_state())
        write_checkpoint(pending/'latest.pt',checkpoint)
    finally:bank.close()
    receipt=dict(schema='relation-training-smoke.v1',complete=True,purpose='synthetic-smoke',data_origin='synthetic',
        acceptance_eligible=False,full_training_completed=False,upstream_network_weights_loaded=False,
        historical_features_read=False,historical_weights_loaded=False,gpu=False,device='cpu',precision='fp32',
        runtime=runtime,
        initialization='fresh' if parent is None else 'own synthetic checkpoint continuation',
        start_step=start_step,end_step=stop_after,unchanged_full_lr_steps=cfg['max_steps'],
        input_pins=pins,normalizer_fit_role='gradient_only',normalizer_games=len(normkeys),
        metrics=metrics,early_stop=dev,seconds=time.perf_counter()-started,capacity=capacity,
        source_roster_ready=report['source_roster_ready'],formal_training_ready=report['ready'],
        parent_checkpoint_sha256=file_sha256(parent) if parent else None,
        artifacts={name:dict(sha256=file_sha256(pending/name),bytes=(pending/name).stat().st_size)
            for name in ('latest.pt','normalization.npz')})
    with (pending/'receipt.json').open('xb') as handle:
        handle.write((json.dumps(receipt,indent=2)+'\n').encode());handle.flush();os.fsync(handle.fileno())
    if out.exists():raise FileExistsError(out)
    pending.rename(out)
    return receipt
