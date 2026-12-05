"""Train source CNNs from raw-SGF banks, frozen primary features or archive controls.

Archive controls stream primary-index shards and remain comparison-only.
Acceptance requires newly rebuilt inputs and statistics; a smoke is not full training.
"""
from __future__ import annotations
import argparse
from contextlib import ExitStack
import hashlib
import io
import json
import os
import random
import time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from ..modeling.temporal_cnn import (ExternalFeatureBank,angular_loss,build_model,
    features,file_sha256,load_checkpoint,load_normalization)
from ..modeling.paths import resolve_path
from .. import PROJECT_ROOT, MODELS_DIR


def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)


def capture_rng():
    a,k,p,h,c=np.random.get_state()
    return dict(python=random.getstate(),numpy=(a,torch.from_numpy(k.copy()),p,h,c),torch_cpu=torch.get_rng_state(),torch_cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else [])


def restore_rng(state):
    random.setstate(state['python']);a,k,p,h,c=state['numpy'];np.random.set_state((a,k.numpy(),p,h,c));torch.set_rng_state(state['torch_cpu'])
    if state['torch_cuda']:
        if not torch.cuda.is_available():raise ValueError('CUDA RNG checkpoint requires CUDA device')
        torch.cuda.set_rng_state_all(state['torch_cuda'])


def make_optimizer(model,config):
    return torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=float(config['lr']),weight_decay=float(config['weight_decay']))


def make_scheduler(optimizer,config):
    return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,int(config['total_steps']),eta_min=float(config['eta_min']))


def update(model,optimizer,scheduler,x,mask,y,training):
    model.train();optimizer.zero_grad(set_to_none=True);h=features(model,x,mask)
    if training.get('apply_dropout',True):h=model.drop(h)
    scores=model.logits(h)
    loss=angular_loss(scores,y,float(training.get('angular_margin',0.)),model.cosine_scale)
    if not torch.isfinite(loss):raise FloatingPointError('Nonfinite source training loss')
    loss.backward();optimizer.step();scheduler.step()
    return float(loss.detach())


def snapshot(path,model,optimizer,scheduler,step,config_hash,input_pins,best=None):
    state=dict(schema_version=1,model={k:v.detach().cpu() for k,v in model.state_dict().items()},optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),steps=int(step),rng=capture_rng(),config_sha256=config_hash,input_pins=input_pins,best=best)
    temp=path.with_suffix(path.suffix+'.tmp');torch.save(state,temp);temp.replace(path)
    return state


def restore(path,model,optimizer,scheduler,config_hash,input_pins):
    state=torch.load(path,map_location='cpu',weights_only=True)
    if state['config_sha256']!=config_hash or state['input_pins']!=input_pins:raise ValueError('Resume config or external input contract changed')
    model.load_state_dict(state['model'],strict=True);optimizer.load_state_dict(state['optimizer']);scheduler.load_state_dict(state['scheduler']);restore_rng(state['rng'])
    return state


@torch.inference_mode()
def evaluate(model,bank,norm,rows,labels,batch_size,device,mask_mode='masked_fill'):
    model.eval();loss=0.;correct=0
    for start in range(0,len(rows),batch_size):
        rr=rows[start:start+batch_size];x,m=bank.batch(rr,norm,device,mask_mode);y=torch.as_tensor(labels[rr],device=device,dtype=torch.long);logits=model.logits(features(model,x,m));loss+=float(F.cross_entropy(logits,y,reduction='sum'));correct+=int((logits.argmax(1)==y).sum())
    return dict(CE=loss/len(rows),Top1=correct/len(rows),games=len(rows),scope='Known-source identities, disjoint held games; not A/B or unseen-player confirmation')


def run(config_path,out,device='cpu',max_steps=None,resume=None,*,purpose='acceptance'):
    if purpose=='frozen-library' and str(device)=='cpu':
        if torch.cuda.is_initialized() or os.environ.get('CUDA_VISIBLE_DEVICES')!='-1' or torch.cuda.is_available():
            raise ValueError('Frozen CPU training requires isolated CUDA visibility; use tools.training.cnn_cpu')
    with ExitStack() as scope:
        return _run(config_path,out,device,max_steps,resume,purpose=purpose,scope=scope)


def _run(config_path,out,device,max_steps,resume,*,purpose,scope):
    from .contracts import training_output,rebuilt_input
    training_output(out)
    config_path=Path(config_path);cfg=json.loads(config_path.read_text(encoding='utf-8'));directory=config_path.parent
    if not cfg.get('enable_training',False):raise ValueError('Historical training is not enabled: '+cfg.get('training_blocker','missing authoritative recipe'))
    if purpose=='archive-control':
        from ..modeling.indexed_source_bank import IndexedSourceBank
        Path(out).resolve().relative_to(MODELS_DIR/'retrained/comparison')
        if cfg.get('initialization',{}).get('mode','fresh')!='fresh':
            raise ValueError('Archive control requires fresh initialization; only its own new checkpoint may resume')
        if not cfg['inputs'].get('archive_control_bank_manifest'):
            raise FileNotFoundError(cfg.get('archive_control_blocker','Missing original source roster mapping for archive control'))
        bank_path=resolve_path(cfg['inputs']['archive_control_bank_manifest'],directory)
        bank_spec=json.loads(bank_path.read_text(encoding='utf8'))
        if bank_spec.get('schema')=='primary-index-human-source-bank.v1':
            from ..modeling.indexed_human_source_bank import IndexedHumanSourceBank
            bank=IndexedHumanSourceBank(bank_path,cfg.get('feature_profile'))
        else:
            bank=IndexedSourceBank(bank_path,cfg.get('feature_profile'))
    elif purpose=='frozen-library':
        from ..modeling.frozen_human_source_bank import FrozenHumanSourceBank,SCHEMA as HUMAN_SCHEMA
        from ..modeling.frozen_standard_source_bank import FrozenStandardSourceBank,SCHEMA as STANDARD_SCHEMA
        Path(out).resolve().relative_to(MODELS_DIR/'retrained/frozen_library')
        if cfg.get('initialization',{}).get('mode','fresh')!='fresh':
            raise ValueError('Frozen CNN entry currently requires fresh initialization')
        bank_path=resolve_path(cfg['inputs']['frozen_bank_manifest'],directory)
        bank_spec=json.loads(bank_path.read_bytes())
        classes={HUMAN_SCHEMA:FrozenHumanSourceBank,STANDARD_SCHEMA:FrozenStandardSourceBank}
        if bank_spec.get('schema') not in classes:raise ValueError('Unknown frozen source CNN schema')
        bank=classes[bank_spec['schema']](bank_path,cfg.get('feature_profile'),root=PROJECT_ROOT)
        try:bank.audit()
        except BaseException:
            bank.close();raise
    elif purpose=='acceptance':
        bank_path=resolve_path(cfg['inputs']['bank_manifest'],directory)
        bank_spec=json.loads(bank_path.read_bytes())
        if bank_spec.get('schema')=='primary-index-fresh-source-bank.v1':
            from ..modeling.fresh_source_bank import FreshIndexedSourceBank
            bank=FreshIndexedSourceBank(bank_path,cfg.get('feature_profile'),root=PROJECT_ROOT)
            try:bank.audit()
            except BaseException:
                bank.close();raise
        else:
            from .portability import audit_bank
            audit_bank(bank_path)
            bank=ExternalFeatureBank(bank_path,cfg.get('feature_profile'))
    else:raise ValueError('Unknown source training purpose')
    scope.callback(bank.close)
    if 'bank_already_normalized' in cfg['training'] and bank.already_normalized!=cfg['training']['bank_already_normalized']:raise ValueError('Bank normalization status differs from original training recipe')
    normspec=cfg['inputs']['normalization']
    indexed_fresh=purpose=='acceptance' and bank_spec.get('schema')=='primary-index-fresh-source-bank.v1'
    indexed_frozen=purpose=='frozen-library'
    if indexed_fresh or indexed_frozen:
        asset=cfg['inputs'].get('frozen_normalizer_asset') if indexed_frozen else normspec.get('asset')
        if asset!=bank.normalizer_name:
            raise ValueError('Fresh indexed CNN input must name its verified rebuilt normalizer asset')
        normpath=bank.normalization_path
    else:
        normpath=bank.normalization_path if purpose=='archive-control' else rebuilt_input(resolve_path(normspec['path'],directory))
    norm=load_normalization(normpath,bank.width,device,None if purpose=='archive-control' else normspec.get('sha256'))
    layout=bank.layout
    for key in ('labels','training','holdout'):
        if key not in layout:raise ValueError('External role layout lacks '+key)
    labels=layout['labels'];training=layout['training'];holdout=layout['holdout'];games=len(bank.bounds)-1
    if labels.shape!=(games,) or labels.dtype.kind not in 'iu' or np.any(labels<0) or np.any(labels>=cfg['model']['classes']):raise ValueError('Invalid source class labels')
    if training.dtype.kind not in 'iu' or holdout.dtype.kind not in 'iu' or training.ndim!=1 or holdout.ndim!=1:raise ValueError('Source roles must be1D integer indices')
    if len(np.unique(training))!=len(training) or len(np.unique(holdout))!=len(holdout):raise ValueError('Duplicate source role rows')
    if not len(training) or not len(holdout) or set(training)&set(holdout):raise ValueError('Training/holdout game roles overlap or are empty')
    if np.any(np.r_[training,holdout]<0) or np.any(np.r_[training,holdout]>=games):raise ValueError('Source role outside packed game bank')
    schedulespec=cfg['inputs']['schedule'];schedulepath=None
    if schedulespec.get('mode','external')=='external':
        schedulepath=resolve_path(schedulespec['path'],directory)
        if schedulespec.get('sha256') and file_sha256(schedulepath)!=schedulespec['sha256']:raise ValueError('Original schedule hash mismatch')
        schedule=np.load(schedulepath,mmap_mode='r',allow_pickle=False)
    elif schedulespec['mode']=='epoch_permutation':
        rng=np.random.default_rng(schedulespec['order_seed']);batch=cfg['training']['batch_size'];steps=len(training)//batch
        schedule=np.stack([rng.permutation(training)[:steps*batch].reshape(steps,batch) for _ in range(schedulespec['epochs'])])
        if schedulespec.get('expected_npy_sha256'):
            encoded=io.BytesIO();np.save(encoded,schedule,allow_pickle=False)
            if hashlib.sha256(encoded.getvalue()).hexdigest()!=schedulespec['expected_npy_sha256']:raise ValueError('Regenerated original schedule hash mismatch')
    else:raise ValueError('Unsupported historical schedule generation rule')
    schedule_shape=list(schedule.shape);schedule_content_hash=hashlib.sha256(np.asarray(schedule).tobytes()).hexdigest()
    if schedule.ndim==3:schedule=schedule.reshape(-1,schedule.shape[-1])
    if schedule.ndim!=2 or schedule.dtype.kind not in 'iu' or schedule.shape[1]!=cfg['training']['batch_size']:raise ValueError('Invalid explicit source batch schedule')
    if schedule.shape[0]!=cfg['training']['total_steps'] or not np.isin(schedule,training).all():raise ValueError('Schedule steps/roles disagree with frozen recipe')
    if bank.width!=cfg['model'].get('input_width',768):raise ValueError('Feature width differs from original architecture')
    for key,actual in [('training_games',len(training)),('holdout_games',len(holdout))]:
        if cfg.get('expected_roles',{}).get(key,actual)!=actual:raise ValueError('Historical '+key+' changed')
    seed_all(cfg['training']['seed']);torch.set_num_threads(cfg['training'].get('cpu_threads',2))
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
    model=build_model(cfg['model'])
    if indexed_frozen:
        state_bytes=sum(v.numel()*v.element_size() for v in model.state_dict().values())
        selected=int(cfg['training'].get('stop_step',len(schedule)))
        copies=selected//int(cfg['training']['steps_per_epoch'])+3
        training_output(out,additional_gib=(copies*(3*state_bytes+4*2**20)+64*2**20)/2**30)
    normkey=normpath.resolve().relative_to(PROJECT_ROOT).as_posix() if purpose=='archive-control' or indexed_fresh or indexed_frozen else str(normpath)
    pins={**bank.pins,normkey:file_sha256(normpath),'schedule_content_sha256':schedule_content_hash}
    if indexed_frozen:
        pins['runtime']=dict(torch=str(torch.__version__),numpy=str(np.__version__),device=str(device),
            torch_threads=torch.get_num_threads(),torch_interop_threads=torch.get_num_interop_threads())
        for relative in ('tools/training/cnn.py','tools/modeling/temporal_cnn.py'):
            pins[relative]=file_sha256(PROJECT_ROOT/relative)
    if schedulepath is not None:
        key=schedulepath.resolve().relative_to(PROJECT_ROOT).as_posix() if indexed_fresh or indexed_frozen else str(schedulepath)
        pins[key]=file_sha256(schedulepath)
    init=cfg.get('initialization',{'mode':'fresh'})
    if init['mode']=='checkpoint':
        p=rebuilt_input(resolve_path(init['path'],directory));load_checkpoint(model,p,init.get('sha256'));pins[str(p)]=file_sha256(p)
    elif init['mode']!='fresh':raise ValueError('Unknown initialization mode')
    model=model.to(device);optimizer=make_optimizer(model,cfg['training']);scheduler=make_scheduler(optimizer,cfg['training']);step=0;best=None
    config_hash=file_sha256(config_path);out=Path(out)
    if resume:
        state=restore(Path(resume),model,optimizer,scheduler,config_hash,pins);step=state['steps'];best=state['best'];out.mkdir(parents=True,exist_ok=True)
    else:out.mkdir(parents=True,exist_ok=False)
    if step>=len(schedule):raise ValueError('Checkpoint already finished this frozen schedule')
    selected_stop=int(cfg['training'].get('stop_step',len(schedule)))
    end=min(selected_stop,len(schedule)) if max_steps is None else min(int(max_steps),selected_stop,len(schedule))
    if end<=step:raise ValueError('--max-steps is an absolute stopping step and must exceed current step')
    receipt=dict(config_sha256=config_hash,input_pins=pins,purpose=purpose,original_schedule_shape=schedule_shape,start_step=step,stop_step=end,full_cosine_Tmax=len(schedule),data_features_copied=False,AB_gradient_training=False,official_inputs=False,normalization_fitted_here=False,training_equivalence=cfg.get('recipe_fidelity','Explicit recipe execution; historical whole-training equality not established'))
    (out/'protocol.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8');tick=time.monotonic();interval=int(cfg['training']['steps_per_epoch'])
    while step<end:
        rows=np.asarray(schedule[step]);x,mask=bank.batch(rows,norm,device,cfg['training'].get('normalization_mask','masked_fill'));y=torch.as_tensor(labels[rows],device=device,dtype=torch.long);loss=update(model,optimizer,scheduler,x,mask,y,cfg['training']);step+=1
        record=dict(step=step,loss=loss,lr=optimizer.param_groups[0]['lr'])
        if step%interval==0:
            val=evaluate(model,bank,norm,holdout,labels,cfg['training'].get('evaluation_batch_size',64),device,cfg['training'].get('normalization_mask','masked_fill'));record['heldout']=val
            metric=cfg['training'].get('best_metric','CE');value=val[metric];is_best=best is None or (value<best['value'] if metric=='CE' else value>best['value'])
            if is_best:best=dict(value=value,metric=metric,step=step)
            snapshot(out/f'checkpoint_{step:06d}.pt',model,optimizer,scheduler,step,config_hash,pins,best)
            if is_best:snapshot(out/'best.pt',model,optimizer,scheduler,step,config_hash,pins,best)
        if step%int(cfg['training'].get('log_every',100))==0 or step==end:
            print(json.dumps(record),flush=True)
            with (out/'metrics.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(record)+'\n')
    snapshot(out/'latest.pt',model,optimizer,scheduler,step,config_hash,pins,best)
    result=dict(completed_steps=step,full_schedule_steps=len(schedule),selected_stop_step=selected_stop,selected_stop_reached=step==selected_stop,partial_smoke_only=step<selected_stop,seconds=time.monotonic()-tick,sourceNNtraining=True,long_training_historical_equivalence_proven=False,AB_inputs=False,official_inputs=False,features_copied=False)
    (out/'result.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    proof=dict(passed=True,purpose=purpose,acceptance_eligible=purpose=='acceptance' and bool(cfg.get('full_roster_verified')) and step==selected_stop,
        historical_checkpoints_loaded=False,historical_statistics_loaded=purpose=='archive-control',config_sha256=config_hash,
        data_origin='verified_frozen_feature_library' if indexed_frozen else ('historical_import' if purpose=='archive-control' else 'raw_sgf_project'),source_manifest=bank_path.resolve().relative_to(PROJECT_ROOT).as_posix(),
        input_pins=pins,completed_steps=step,full_schedule_steps=len(schedule),selected_stop_step=selected_stop,
        outputs={p.name:file_sha256(p) for p in out.glob('*.pt')})
    if indexed_frozen:
        proof.update(data_policy='verified_frozen_feature_library',fresh_sgf_extraction=False,
            historical_feature_values_read=True,normalizer_asset=bank.normalizer_name,
            normalizer_record=bank.normalizer_record,
            publication_pending=True,acceptance_eligible=False)
    (out/'receipt.json').write_text(json.dumps(proof,indent=2)+'\n',encoding='utf8')
    return result


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--device',default='cpu');p.add_argument('--max-steps',type=int);p.add_argument('--resume',type=Path);p.add_argument('--purpose',choices=('acceptance','archive-control','frozen-library'),default='acceptance');a=p.parse_args(argv);print(json.dumps(run(a.config,a.out,a.device,a.max_steps,a.resume,purpose=a.purpose),indent=2))


if __name__=='__main__':main()
