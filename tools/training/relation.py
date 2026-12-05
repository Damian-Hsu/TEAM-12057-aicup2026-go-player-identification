"""Train relation source models with explicit acceptance, archive-control and CPU smoke boundaries."""
import argparse
from copy import deepcopy
import hashlib,json,math,sys,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from ..modeling.relation import HSv2,FeatureBank,autocast_context,file_sha256,load_normalizer,score_groups,validate_hs_bank

SIZES=(1,2,3,5)
def lr_at(step,max_steps):
    if step<=1000:return .0003*step/1000
    return .00003+.00027*(1+math.cos(math.pi*(step-1000)/max(max_steps-1000,1)))/2

def training_episode(bank,people,rng,step,ways=32,profile='r10'):
    nq=SIZES[step%4]
    if profile=='hs50':
        nr=int(rng.integers(5,min(10,12-nq)+1));keep=nr-int(rng.integers(0,min(2,nr-5)+1))
    elif profile=='r10':nr=keep=10
    else:raise ValueError('Unknown training episode profile')
    names=rng.choice(people,ways,replace=False);ref=[];query=[]
    for name in names:
        order=rng.permutation(bank[str(name)])
        if len(order)<nr+nq:raise ValueError('Not enough disjoint reference/query games')
        ref.append(order[:keep].tolist());query.append(order[nr:nr+nq].tolist())
    return dict(reference_keys=ref,query_keys=query,target_slots=list(range(ways)),q=nq,r=keep)

def early_plan(bank,seed=20261593):
    if len(bank)!=150:raise ValueError('Historical early-stop panel requires150source players')
    rng=np.random.default_rng(seed);names=rng.permutation(sorted(bank));ordered=[rng.permutation(bank[n]).tolist() for n in names]
    refs=[r[:7] for r in ordered]
    return dict(reference_keys=refs,queries={q:dict(target_slots=list(range(150)),query_keys=[r[7:7+q] for r in ordered]) for q in SIZES})

def source_roles(path,bank):
    path=Path(path).resolve()
    if path.suffix=='.parquet':
        import pandas as pd
        rows=pd.read_parquet(path).to_dict('records')
    else:
        d=json.loads(path.read_text(encoding='utf-8-sig'));rows=d['games'] if isinstance(d,dict) else d
    groups={};ordered=[];seen=set();player_roles={}
    for row in rows:
        key=str(row.get('key',row.get('game_id')));role=row.get('hs_role',row.get('role'));player=str(row['player_id'])
        if key not in bank.records or key in seen:raise ValueError('Missing/duplicate source game '+key)
        if role not in ('gradient','early_stop_only'):raise ValueError('Only source gradient/early_stop_only roles accepted')
        if player in player_roles and player_roles[player]!=role:raise ValueError('Player crosses source train/dev roles')
        player_roles[player]=role;seen.add(key);ordered.append((key,role));groups.setdefault((role,player),[]).append((int(row['game_slot']),key))
    tr={};dev={}
    for (role,p),games in groups.items():
        if len({i for i,_ in games})!=len(games) or len(games)<12:raise ValueError('Source player needs>=12unique game slots')
        (tr if role=='gradient' else dev)[p]=tuple(k for _,k in sorted(games))
    return tr,dev,[k for k,r in ordered if r=='gradient']

def training_loss(model,args,target,device,precision):
    with autocast_context(device,precision):
        x,ply,valid,color,qslots,rslots=args
        desc=model.compress_games(x,ply,valid,color)
        query=model.encode_side(desc,qslots,0);ref=model.encode_side(desc,rslots,1);p=model.compare(query,ref)
        ce=F.cross_entropy(p,target);qv=F.normalize(query.float().mean(1),dim=1);rv=F.normalize(ref.float().mean(1),dim=1)
        aux=F.cross_entropy(12*(qv@rv.T),target);total=ce+.2*aux
    return total,ce,aux,p

def update_ema(ema,model,step):
    decay=min(.999,(1+step)/(10+step))
    with torch.no_grad():
        for a,b in zip(ema.parameters(),model.parameters(),strict=True):a.lerp_(b,1-decay)
    return decay

@torch.inference_mode()
def validate(model,bank,plan,normalizer,device,precision):
    model.eval();refs=plan['reference_keys'];qplan=plan['queries'];keys=list(dict.fromkeys(k for group in refs+[r for v in qplan.values() for r in v['query_keys']] for k in group))
    descriptors=[]
    for start in range(0,len(keys),48):
        args=bank.pack([],[[key] for key in keys[start:start+48]],device,*normalizer)
        with autocast_context(device,precision):
            descriptors.append(model.compress_games(*args[:4]))
    desc=torch.cat(descriptors)
    loc={k:i for i,k in enumerate(keys)}
    def slots(groups):return torch.tensor([[loc[k] for k in g] for g in groups],device=device,dtype=torch.long)
    result={}
    with autocast_context(device,precision):
        r=model.encode_side(desc,slots(refs),1)
        for nq,item in qplan.items():
            q=model.encode_side(desc,slots(item['query_keys']),0);s=model.compare(q,r).float().cpu().numpy().astype(np.float64);y=np.asarray(item['target_slots']);order=np.argsort(-s,axis=1,kind='stable');rank=np.argmax(order==y[:,None],axis=1)+1;shift=s-s.max(1,keepdims=True)
            result[str(nq)]=dict(utility=float(np.where(rank<=5,np.exp(-(rank-1)),0).mean()),top1=float((rank==1).mean()),top5=float((rank<=5).mean()),ce=float((np.log(np.exp(shift).sum(1))-shift[np.arange(len(y)),y]).mean()))
    return dict(utility=float(np.mean([r['utility'] for r in result.values()])),ce=float(np.mean([r['ce'] for r in result.values()])),by_q=result)

def atomic_pt(path,value):
    tmp=path.with_suffix('.tmp.pt');torch.save(value,tmp);tmp.replace(path)

def run(a):
    from .. import PROJECT_ROOT
    cfg=json.loads(Path(a.config).read_text(encoding='utf-8-sig'))
    purpose=getattr(a,'purpose','acceptance')
    if cfg.get('schema')=='relation-source-training.v1':
        if a.features or a.roles:raise ValueError('Canonical relation inputs must be bound by the source config, not CLI overrides')
        if a.checkpoint and a.scratch:raise ValueError('Choose continuation or fresh initialization')
        from .relation_inputs import preflight
        report=preflight(a.config,coverage=getattr(a,'coverage',False))
        if getattr(a,'plan',False):return report
        if not a.output:raise ValueError('A new output directory is required')
        if purpose=='synthetic-smoke':
            if a.normalizer:raise ValueError('Synthetic smoke fits its own gradient normalizer or resumes its own snapshot')
            if a.precision not in (None,'fp32'):raise ValueError('CPU synthetic smoke requires FP32')
            if a.checkpoint_sha256:
                if not a.checkpoint or file_sha256(a.checkpoint)!=a.checkpoint_sha256:raise ValueError('Synthetic checkpoint SHA mismatch')
            from .relation_smoke import run as smoke
            return smoke(a.config,a.output,stop_after=a.stop_after or 1,resume=a.checkpoint,
                         device=a.device,torch_threads=a.torch_threads)
        if not report['ready']:raise FileNotFoundError('Relation training inputs are not ready: '+', '.join(report['blockers']))
        raise RuntimeError('Fresh primary-index relation training entry is not yet bound')
    if purpose!='archive-control':raise ValueError('Acceptance and smoke require a canonical relation source-training config')
    Path(a.output).resolve().relative_to(PROJECT_ROOT/'models/retrained/comparison')
    if not a.features or not a.roles:raise ValueError('Archive controls require explicit feature and role manifests')
    from .contracts import training_output,rebuilt_input
    training_output(a.output)
    if a.checkpoint:rebuilt_input(a.checkpoint)
    if a.normalizer:rebuilt_input(a.normalizer)
    cfg=json.loads(Path(a.config).read_text(encoding='utf-8-sig'));device=torch.device(a.device);torch.set_num_threads(a.torch_threads)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
    precision=a.precision or ('bf16' if device.type=='cuda' else 'fp32')
    if cfg.get('historical_resume_required') and not a.checkpoint and not a.scratch:raise ValueError('Continuation requires this run\'s own full checkpoint; use --scratch for a new initialization')
    if a.checkpoint and a.scratch:raise ValueError('Choose resume or scratch')
    bank=FeatureBank(a.features);profile_contract=validate_hs_bank(bank);train,held,normkeys=source_roles(a.roles,bank);minimum=15 if cfg['episode_profile']=='r10' else 12;people=np.array(sorted(p for p,g in train.items() if len(g)>=minimum))
    if len(people)<cfg['ways']:raise ValueError('Too few source players for the original32way objective')
    plan=early_plan(held,cfg['early_seed']);out=Path(a.output).resolve()
    if out.exists():raise FileExistsError('Use a new run directory; --checkpoint reads an external snapshot')
    out.mkdir(parents=True);torch.manual_seed(cfg['model_seed']);rng=np.random.default_rng(cfg['episode_seed'])
    model=HSv2(**cfg['model']).to(device);ema=deepcopy(model).eval().requires_grad_(False);opt=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.05)
    state=dict(step=0,best=None,best_step=None,stale=0,best_ce=None,best_ce_step=None,ce_stale=0)
    if a.normalizer:
        norm=load_normalizer(a.normalizer,device);np.savez(out/'normalization.npz',mu=norm[0].cpu().numpy(),sd=norm[1].cpu().numpy())
    elif a.checkpoint:raise ValueError('Resume requires original source normalizer; do not refit silently')
    else:
        mu,sd=bank.normalizer(normkeys);np.savez(out/'normalization.npz',mu=mu,sd=sd);norm=(torch.from_numpy(mu).to(device),torch.from_numpy(sd).to(device))
    if a.checkpoint:
        if a.checkpoint_sha256 and file_sha256(a.checkpoint)!=a.checkpoint_sha256:raise ValueError('Parent checkpoint SHA mismatch')
        cp=torch.load(a.checkpoint,map_location='cpu',weights_only=False)
        for k in ('model','ema','optimizer','episode_rng','torch_rng','step'):
            if k not in cp:raise ValueError('Training resume requires full snapshot; EMA-only is inference-only')
        expected_norm=cp.get('provenance',{}).get('normalizer_sha256',cfg.get('historical_normalizer_sha256'))
        if expected_norm and file_sha256(a.normalizer)!=expected_norm:raise ValueError('Resume normalizer differs from parent provenance')
        model.load_state_dict(cp['model'],strict=True);ema.load_state_dict(cp['ema'],strict=True);opt.load_state_dict(cp['optimizer']);rng.bit_generator.state=cp['episode_rng'];torch.set_rng_state(cp['torch_rng'].cpu())
        if device.type=='cuda' and cp.get('cuda_rng') is not None:torch.cuda.set_rng_state_all([x.cpu() for x in cp['cuda_rng']])
        for k in state:
            if k in cp:state[k]=cp[k]
    provenance=dict(profile_contract=profile_contract,config=cfg,config_sha256=file_sha256(a.config),feature_manifests=bank.input_manifests,roles_sha256=file_sha256(a.roles),normalizer_sha256=file_sha256(out/'normalization.npz'),parent_checkpoint=str(Path(a.checkpoint).resolve()) if a.checkpoint else None,parent_checkpoint_sha256=file_sha256(a.checkpoint) if a.checkpoint else None,acceptance_eligible=False,data_origin='historical_import',purpose='archive-control',initialization='own full snapshot continuation' if a.checkpoint else 'fresh',gradient_players=len(train),eligible_episode_players=len(people),early_stop_players=len(held),precision=precision,device=str(device),no_network=True,no_query_labels=True)
    (out/'provenance.json').write_text(json.dumps(provenance,indent=2),encoding='utf8');(out/'early_stop_plan.json').write_text(json.dumps(plan,indent=2),encoding='utf8')
    endpoint=a.stop_after or cfg['max_steps']
    if not state['step']<endpoint<=cfg['max_steps']:raise ValueError('--stop-after is an absolute step inside the unchanged LR schedule')
    start=time.monotonic();model.train()
    with (out/'metrics.jsonl').open('w',encoding='utf8') as log:
        for step in range(state['step']+1,endpoint+1):
            episode=training_episode(train,people,rng,step-1,cfg['ways'],cfg['episode_profile']);args=bank.pack(episode['reference_keys'],episode['query_keys'],device,*norm)
            feat,ply,valid,*rest=args;keep=valid&(torch.rand(valid.shape,device=device)>=.20);keep[:,0]|=~keep.any(1)
            if torch.any(keep&~valid):raise ValueError('Invalid training mask')
            args=(feat,ply,keep,*rest);target=torch.tensor(episode['target_slots'],device=device,dtype=torch.long)
            for group in opt.param_groups:group['lr']=lr_at(step,cfg['max_steps'])
            opt.zero_grad(set_to_none=True);total,ce,aux,p=training_loss(model,args,target,device,precision)
            if not torch.isfinite(total):raise ValueError('Nonfinite training loss')
            if step==1:torch.testing.assert_close(p,torch.zeros_like(p),atol=0,rtol=0)
            total.backward();grad=float(torch.nn.utils.clip_grad_norm_(model.parameters(),1.))
            if not np.isfinite(grad):raise ValueError('Nonfinite gradient')
            opt.step();decay=update_ema(ema,model,step);state['step']=step
            if step%cfg['log_every']==0 or step==endpoint:
                row=dict(step=step,lr=lr_at(step,cfg['max_steps']),train_ce=float(ce.detach()),train_aux_ce=float(aux.detach()),total=float(total.detach()),grad_norm=grad,ema_decay=decay,wall_seconds=time.monotonic()-start);log.write(json.dumps(row)+'\n');log.flush();print(json.dumps(row),flush=True)
            if step%cfg['validate_every']==0 or step==endpoint:
                info=validate(ema,bank,plan,norm,device,precision);good=state['best'] is None or info['utility']>state['best'];low=state['best_ce'] is None or info['ce']<state['best_ce']
                if good:state.update(best=info['utility'],best_step=step,stale=0);atomic_pt(out/f'ema_{step:06d}.pt',dict(step=step,ema=ema.state_dict(),dev=info,config_sha256=provenance['config_sha256']))
                else:state['stale']+=1
                if low:state.update(best_ce=info['ce'],best_ce_step=step,ce_stale=0)
                else:state['ce_stale']+=1
                if step<=cfg['min_stop_step']:state['stale']=state['ce_stale']=0
                log.write(json.dumps(dict(step=step,early_stop=info,monitor=state))+'\n');log.flush()
            if step%cfg['save_every']==0 or step==endpoint:
                cp=dict(**state,model=model.state_dict(),ema=ema.state_dict(),optimizer=opt.state_dict(),episode_rng=rng.bit_generator.state,torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if device.type=='cuda' else None,provenance=provenance)
                atomic_pt(out/'last.pt',cp)
            if step>cfg['min_stop_step'] and min(state['stale'],state['ce_stale'])>=5:break
    (out/'result.json').write_text(json.dumps(dict(completed=True,step=state['step'],selected_step=state['best_step'],state=state,acceptance_eligible=False,purpose='archive-control'),indent=2),encoding='utf8')
    bank.close()

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',required=True);p.add_argument('--features');p.add_argument('--roles');p.add_argument('--output');p.add_argument('--normalizer');p.add_argument('--checkpoint');p.add_argument('--checkpoint-sha256');p.add_argument('--scratch',action='store_true');p.add_argument('--stop-after',type=int);p.add_argument('--device',default='cpu');p.add_argument('--precision',choices=('fp32','bf16'));p.add_argument('--torch-threads',type=int,default=2)
    p.add_argument('--purpose',choices=('acceptance','archive-control','synthetic-smoke'),default='acceptance')
    p.add_argument('--plan',action='store_true');p.add_argument('--coverage',action='store_true')
    result=run(p.parse_args())
    if result is not None:print(json.dumps(result,indent=2))
if __name__=='__main__':main()
