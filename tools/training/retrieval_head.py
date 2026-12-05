"""Fresh CPU training of the standalone human retrieval head from rebuilt aggregates."""
from __future__ import annotations
import argparse,copy,hashlib,json,math,os,platform,sys,uuid
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from .. import PROJECT_ROOT
from ..features.index import file_sha256
from ..modeling.retrieval_head import RetrievalHead,sets
from ..storage import require_capacity
from .retrieval_inputs import local
from .retrieval_stream import atomic_json,writer_lock,checked_state

DEFAULT_CONFIG=Path('models/training/standalone_human_retrieval.json')


def recipe(path):
    cfg=json.loads(local(path).read_text(encoding='utf8'))
    norm=cfg['normalization']
    if (cfg['systems']!=['EL_all','M_all'] or cfg['input_width']!=2304 or cfg['optimizer']['name']!='AdamW'
        or norm['accumulation']!='float64_two_pass' or norm['epsilon_after_sqrt']!=1e-6 or norm['storage']!='float32'
        or norm['shift']!='normalized_train_white_mean_minus_black_mean_torch_fp32'):
        raise ValueError('Unsupported source-training contract')
    return cfg


def column_stats(x,rows,block=16384):
    """Source two-pass FP64 variance; add epsilon after sqrt, then round to FP32."""
    if x.dtype!=np.float32 or not len(rows):raise ValueError('Nonempty FP32 source training rows required')
    s1=np.zeros(x.shape[1])
    for a in range(0,len(rows),block):s1+=x[rows[a:a+block]].astype(np.float64).sum(0)
    mu=s1/len(rows);s2=np.zeros(x.shape[1])
    for a in range(0,len(rows),block):
        d=x[rows[a:a+block]].astype(np.float64)-mu
        s2+=(d*d).sum(0)
    return mu.astype(np.float32),(np.sqrt(s2/len(rows))+1e-6).astype(np.float32)


def normalize(x,white,rows,block=16384):
    mu,sd=column_stats(x,rows,block)
    x-=mu;x/=sd
    tensor=torch.from_numpy(x);w=torch.from_numpy(np.asarray(white,np.float32));tr=torch.from_numpy(rows)
    train_white=w[tr]>0
    if not train_white.any() or train_white.all():raise ValueError('Both training colors required for initial shift')
    shift=tensor[tr[train_white]].mean(0)-tensor[tr[~train_white]].mean(0)
    return tensor,w,mu,sd,shift


def roles(frame,cfg,*,verify_masks=True):
    labels=frame.player_id.to_numpy();players,inv=np.unique(labels,return_inverse=True)
    index=[np.flatnonzero(inv==i) for i in range(len(players))]
    eligible=np.array([i for i,ix in enumerate(index) if len(ix)>=cfg['minimum_player_games']])
    rng=np.random.default_rng(cfg['dev_seed']);dev=rng.choice(eligible,cfg['dev_players'],replace=False)
    support=[];queries={n:[] for n in cfg['query_games']}
    for i in dev:
        pick=rng.permutation(index[i]);support.append(pick[:cfg['support_games']])
        for n in queries:queries[n].append(rng.choice(pick[cfg['support_games']:],n,replace=False))
    if verify_masks:
        if not np.array_equal(inv,frame.player_order):raise ValueError('Player-order axis differs')
        np.testing.assert_array_equal(frame.dev_player,np.isin(inv,dev))
        np.testing.assert_array_equal(frame.normalizer_train,~np.isin(inv,dev)&~frame.excluded_row.to_numpy())
        train=np.unique(inv[frame.episode_train_player.to_numpy()])
        if not set(train)<=set(np.setdiff1d(eligible,dev)):raise ValueError('Invalid episodic train players')
        np.testing.assert_array_equal(frame.episode_train_player,np.isin(inv,train))
        if (frame.excluded_row&frame.episode_train_player).any():raise ValueError('Excluded rows can enter episodes')
        norm=np.flatnonzero(frame.normalizer_train.to_numpy())
    else:
        train=np.setdiff1d(eligible,dev);norm=np.flatnonzero(~np.isin(inv,dev))
    return dict(index=index,train_players=train,normalizer_rows=norm,dev_support=np.asarray(support),
                dev_query={n:np.asarray(v) for n,v in queries.items()},dev_ids=players[dev],inv=inv)


def episode(rng,r,cfg):
    n=int(rng.choice(cfg['query_games']));chosen=rng.choice(r['train_players'],cfg['way'],replace=False)
    picks=np.array([rng.choice(r['index'][i],cfg['support_games']+n,replace=False) for i in chosen])
    return n,chosen,picks


def schedule_check(r,cfg):
    fingerprint=cfg['reconstructed_schedule_check'];h=hashlib.sha256()
    for label,values in [('support',r['dev_support'])]+[(str(n),r['dev_query'][n]) for n in cfg['query_games']]:
        values=np.asarray(values,dtype='<i8')
        h.update(json.dumps([label,list(values.shape)],separators=(',',':')).encode());h.update(values.tobytes())
    dev=h.hexdigest();h=hashlib.sha256();rng=np.random.default_rng(cfg['episode_seed'])
    for step in range(1,fingerprint['steps']+1):
        n,chosen,picks=episode(rng,r,cfg)
        h.update(np.array([step,n,cfg['way'],cfg['support_games']],dtype='<i8').tobytes())
        h.update(np.asarray(chosen,dtype='<i8').tobytes());h.update(np.asarray(picks,dtype='<i8').tobytes())
    result=dict(steps_checked=fingerprint['steps'],episode_sha256=h.hexdigest(),dev_schedule_sha256=dev,
                original_persisted_schedule=False,forces_training_stop=False)
    if result['episode_sha256']!=fingerprint['episode_sha256'] or dev!=fingerprint['dev_schedule_sha256']:
        raise ValueError('Reconstructed source schedule differs')
    return result


def verify_roster(path,cfg):
    path=local(path);pin=cfg['verified_roster']
    if file_sha256(path)!=pin['sha256']:raise ValueError('Source roster SHA differs')
    frame=pd.read_parquet(path)
    np.testing.assert_array_equal(frame.logical_row,np.arange(pin['rows']))
    r=roles(frame,cfg)
    if len(r['train_players'])!=pin['training_players'] or len(r['normalizer_rows'])!=pin['normalizer_rows']:
        raise ValueError('Source training roles differ')
    dev_sha=hashlib.sha256('|'.join(map(str,r['dev_ids'])).encode()).hexdigest()
    if dev_sha!=pin['dev_player_sha256']:raise ValueError('Dev-player SHA differs')
    return frame,r


def load_bank(folder,cfg,*,materialize=True):
    folder=local(folder);state=json.loads((folder/'state.json').read_text(encoding='utf8'))
    receipt=json.loads((folder/'complete.json').read_text(encoding='utf8'))
    if not receipt.get('complete') or receipt.get('smoke_only') or receipt.get('scope')!='all':
        raise ValueError('Complete full-roster raw-SGF stream required; smoke/archive banks are not training inputs')
    provenance=state['contract']
    if provenance['functional_family']!='standalone_human_retrieval' or provenance['archived_team_assets_allowed']:
        raise ValueError('Fresh aggregate provenance required')
    if provenance['checkpoint']['role']!='frozen_public_upstream_dependency':raise ValueError('Wrong frozen dependency role')
    binding_path=local(provenance['binding']['path'])
    if file_sha256(binding_path)!=provenance['binding']['sha256']:raise ValueError('Binding receipt changed')
    binding=json.loads(binding_path.read_text(encoding='utf8'))
    frame,r=verify_roster(binding['roster']['path'],cfg)
    selection=pd.read_parquet(folder/'selection.parquet')
    checked_state(folder,provenance,selection)
    for key in frame.columns:np.testing.assert_array_equal(frame[key],selection[key])
    if provenance['selected_logical_rows']!=frame.logical_row.tolist():raise ValueError('Full bank logical axis differs')
    x=None
    if materialize:
        x=np.empty((len(frame),cfg['input_width']),np.float32)
        for shard in state['shards']:
            with np.load(folder/shard['path'],allow_pickle=False) as z:x[shard['start']:shard['stop']]=z['inputs_fp16']
    return x,frame,r,dict(origin='raw_sgf_project',state_sha256=file_sha256(folder/'state.json'),
                         completion_sha256=file_sha256(folder/'complete.json'),schedule=schedule_check(r,cfg))


def synthetic_data(cfg):
    cfg=copy.deepcopy(cfg);cfg.update(way=3,support_games=2,query_games=[1,2],dev_players=2,minimum_player_games=4,threads=2)
    labels=np.repeat([f'synthetic-{i}' for i in range(6)],6);colors=np.tile(['B','W'],18)
    frame=pd.DataFrame(dict(logical_row=np.arange(36),player_id=labels,color=colors,excluded_row=False))
    r=roles(frame,cfg,verify_masks=False)
    frame['player_order']=r['inv'];frame['dev_player']=~np.isin(r['inv'],r['train_players'])
    frame['normalizer_train']=~frame.dev_player;frame['episode_train_player']=~frame.dev_player
    rng=np.random.default_rng(20261127)
    x=(rng.normal(0,.1,size=(6,2304))[r['inv']]+rng.normal(0,1.,size=(36,2304))+
       (colors=='W')[:,None]*np.linspace(-.2,.3,2304)).astype(np.float16)
    x[:,-1]=1.25
    return x.astype(np.float32),frame,roles(frame,cfg),cfg


def utility(scores,target):
    rank=(scores>scores[np.arange(len(target)),target][:,None]).sum(1)+1
    return float(np.where(rank<=5,np.exp(-(rank-1.)),0.).mean())


@torch.no_grad()
def evaluate(model,x,w,r,cfg):
    model.eval();support=cfg['support_games'];count=len(r['dev_ids'])
    proto=sets(model(x[r['dev_support'].ravel()],w[r['dev_support'].ravel()]).reshape(count,support,-1))
    values=[]
    for n in cfg['query_games']:
        ix=r['dev_query'][n].ravel()
        scores=(sets(model(x[ix],w[ix]).reshape(count,n,-1))@proto.T).numpy()
        values.append(utility(scores,np.arange(count)))
    return float(np.mean(values)),values


def checkpoint(out,payload,contract,state):
    name=f'step_{payload["step"]:06d}_{uuid.uuid4().hex}.pt';tmp=out/(name+'.pending')
    with tmp.open('wb') as f:torch.save(payload,f);f.flush();os.fsync(f.fileno())
    os.replace(tmp,out/name)
    state.update(contract=contract,step=payload['step'],checkpoint=name,checkpoint_sha256=file_sha256(out/name))
    atomic_json(out/'training_state.json',state)


def train(out,*,config=DEFAULT_CONFIG,bank=None,prepared=None,synthetic=False,smoke_steps=1,execute=False,max_new_steps=1):
    """Train the source projection with raw-SGF or prepared feature-bank inputs."""
    config=local(config);cfg=recipe(config)
    out=local(out);out.relative_to((PROJECT_ROOT/'models/retrained').resolve())
    if sum((synthetic,bank is not None,prepared is not None))!=1:
        raise ValueError('Choose the raw-SGF bank, prepared inputs or synthetic smoke')
    if max_new_steps<1 or not 1<=smoke_steps<=10:raise ValueError('Invalid bounded work budget')
    if synthetic:
        x,frame,r,cfg=synthetic_data(cfg);budget=smoke_steps
        source=dict(origin='synthetic',input_sha256=hashlib.sha256(x.tobytes()).hexdigest())
    else:
        x,frame,r,source=load_bank(bank,cfg,materialize=execute) if prepared is None else prepared
        budget=cfg['schedule']['horizon_steps']
    plan=dict(rows=len(frame),input_width=cfg['input_width'],normalizer_rows=len(r['normalizer_rows']),
              training_players=len(r['train_players']),dev_players=len(r['dev_ids']),step_budget=budget,
              smoke_only=synthetic,source=source,training_started=False)
    if not execute:return plan
    torch.set_num_threads(cfg['threads'])
    tensor,w,mu,sd,shift=normalize(x,frame.color.eq('W').to_numpy(),r['normalizer_rows'],cfg['normalization']['block_rows'])
    contract=dict(functional_family=cfg['functional_family'],config_sha256=file_sha256(config),settings=cfg,
        source=source,budget=budget,python=platform.python_version(),numpy=str(np.__version__),torch=str(torch.__version__),
        code={p.relative_to(PROJECT_ROOT).as_posix():file_sha256(p) for p in
              [Path(__file__),PROJECT_ROOT/'tools/modeling/retrieval_head.py']},smoke_only=synthetic,
        data_axis_sha256=hashlib.sha256(pd.util.hash_pandas_object(frame,index=False).to_numpy().tobytes()).hexdigest(),
        initialization='fresh_seeded',device='cpu',archived_weights_allowed=False)
    require_capacity(out,32*2**20,reserve_gib=12,margin_gib=.25);out.mkdir(parents=True,exist_ok=True)
    with writer_lock(out):
        torch.manual_seed(cfg['torch_seed']);rng=np.random.default_rng(cfg['episode_seed'])
        model=RetrievalHead(cfg['input_width'],cfg['projection_width'],shift)
        init_sha=hashlib.sha256(b''.join(v.detach().numpy().tobytes() for v in model.state_dict().values())).hexdigest()
        opt=torch.optim.AdamW(model.parameters(),lr=cfg['optimizer']['lr'],weight_decay=cfg['optimizer']['weight_decay'])
        horizon=cfg['schedule']['horizon_steps'];warmup=cfg['schedule']['warmup_steps']
        sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda s:min(1.,(s+1)/warmup)*(.5*(1+math.cos(math.pi*min(s,horizon)/horizon))))
        state=dict(status='incomplete',step=0,history=[],initial_state_sha256=init_sha)
        best=-1.;best_state=None;stale=0;stopped=False
        if (out/'training_state.json').exists():
            state=json.loads((out/'training_state.json').read_text(encoding='utf8'))
            if state['contract']!=contract:raise ValueError('Training resume contract differs')
            path=(out/state['checkpoint']).resolve();path.relative_to(out)
            if file_sha256(path)!=state['checkpoint_sha256']:raise ValueError('Own training checkpoint SHA differs')
            saved=torch.load(path,map_location='cpu',weights_only=False)
            if saved['producer']!=cfg['functional_family']+'_training' or saved['contract']!=contract:
                raise ValueError('Checkpoint is not from this fresh training run')
            for name,actual in [('mu',mu),('sd',sd),('initial_shift',shift.numpy())]:np.testing.assert_array_equal(saved[name],actual)
            model.load_state_dict(saved['model']);opt.load_state_dict(saved['optimizer']);sched.load_state_dict(saved['scheduler'])
            rng.bit_generator.state=saved['episode_rng'];torch.set_rng_state(saved['torch_rng'])
            best,best_state,stale,stopped=saved['best_score'],saved['best'],saved['stale'],saved['stopped']
            if file_sha256(out/'normalization.npz')!=state['normalization_sha256']:raise ValueError('Fresh normalizer SHA differs')
            if state['status']=='complete':return state
        else:
            if any(out.glob('*.pt')) or (out/'normalization.npz').exists():
                raise RuntimeError('Uncommitted training initialization; preserve it and use a new output')
            with (out/'normalization.npz').open('wb') as f:
                np.savez(f,mu=mu,sd=sd,initial_shift=shift.numpy(),normalizer_rows=r['normalizer_rows']);f.flush();os.fsync(f.fileno())
            state['normalization_sha256']=file_sha256(out/'normalization.npz')
        if file_sha256(out/'normalization.npz')!=state['normalization_sha256']:raise ValueError('Fresh normalizer SHA differs')
        start=state['step'];target=min(start+max_new_steps,budget)
        for step in range(start+1,target+1):
            model.train();n,chosen,picks=episode(rng,r,cfg)
            e=model(tensor[picks.ravel()],w[picks.ravel()]).reshape(cfg['way'],cfg['support_games']+n,-1)
            loss=nn.functional.cross_entropy(model.log_tau.exp()*sets(e[:,cfg['support_games']:])@sets(e[:,:cfg['support_games']]).T,
                                             torch.arange(cfg['way']))
            opt.zero_grad();loss.backward();opt.step();sched.step()
            if not torch.isfinite(loss):raise ValueError('Nonfinite training loss')
            item=dict(step=step,loss=float(loss.detach()),query_games=n,lr=opt.param_groups[0]['lr'],
                episode_sha256=hashlib.sha256(np.asarray(picks,dtype='<i8').tobytes()).hexdigest())
            if step%cfg['selection']['every']==0:
                score,per_n=evaluate(model,tensor,w,r,cfg);item.update(dev=score,by_n=per_n)
                stale=0 if score>best+cfg['selection']['stale_threshold'] else stale+1
                if score>best:best,best_state=score,{k:v.clone() for k,v in model.state_dict().items()}
                stopped=step>=cfg['selection']['minimum_steps'] and stale>=cfg['selection']['patience']
                if not synthetic:
                    print(json.dumps(dict(asset_name=cfg['functional_family'],**item)),flush=True)
            state['history'].append(item)
            if step==target or stopped or step%cfg['selection']['every']==0:
                state['status']='complete' if step==budget or stopped else 'incomplete'
                payload=dict(producer=cfg['functional_family']+'_training',contract=contract,step=step,model=model.state_dict(),
                    optimizer=opt.state_dict(),scheduler=sched.state_dict(),torch_rng=torch.get_rng_state(),episode_rng=rng.bit_generator.state,
                    mu=mu,sd=sd,initial_shift=shift.numpy(),best=best_state,best_score=best,stale=stale,stopped=stopped,
                    systems=tuple(cfg['systems']),width=cfg['projection_width'],way=cfg['way'],colour=False)
                checkpoint(out,payload,contract,state)
            if stopped:break
        if torch.cuda.is_initialized():raise RuntimeError('Unexpected CUDA initialization')
        atomic_json(out/'receipt.json',dict(functional_family=cfg['functional_family'],data_origin=source['origin'],
            initialization='fresh_seeded',smoke_only=synthetic,step=state['step'],status=state['status'],
            normalization_sha256=state['normalization_sha256'],training_state_sha256=file_sha256(out/'training_state.json'),
            acceptance_eligible=False,gpu_used=False,archived_weights_read=False,
            selection_complete=best_state is not None,scope='Training mechanics; independent validation and final CSV acceptance remain separate'))
        return state


def main():
    os.environ['CUDA_VISIBLE_DEVICES']='-1'
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',type=Path,default=DEFAULT_CONFIG)
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--roster',type=Path);g.add_argument('--bank',type=Path);g.add_argument('--synthetic-smoke',action='store_true')
    p.add_argument('--out',type=Path);p.add_argument('--execute',action='store_true')
    p.add_argument('--smoke-steps',type=int,default=1);p.add_argument('--max-new-steps',type=int,default=1)
    a=p.parse_args()
    if a.roster:
        if a.execute:p.error('Roster mode is read-only')
        cfg=recipe(a.config);frame,r=verify_roster(a.roster,cfg)
        result=dict(roster_rows=len(frame),normalizer_rows=len(r['normalizer_rows']),training_players=len(r['train_players']),
                    schedule=schedule_check(r,cfg),training_started=False)
    else:
        if a.out is None:p.error('--out required for bank/synthetic mode')
        state=train(a.out,config=a.config,bank=a.bank,synthetic=a.synthetic_smoke,smoke_steps=a.smoke_steps,
                    execute=a.execute,max_new_steps=a.max_new_steps)
        result={k:v for k,v in state.items() if k!='contract'}
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
