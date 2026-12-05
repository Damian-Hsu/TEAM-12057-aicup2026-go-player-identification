"""Refit and retrain the submitted strong pair residual heads on the source panel."""
import argparse
import json
import os
from pathlib import Path
import shutil

from filelock import FileLock
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .. import PROJECT_ROOT
from ..features.index import file_sha256
from ..storage import require_capacity
from .acceptance import validate_record
from .asset_registries import FROZEN_POLICY, candidate_records
from .portability import project_path
from .source_residual_bayes import OUTPUT as BAYES, source_panel
from .source_residual_relation import DEPENDENCIES, OUTPUT as PAIRS, rebuild as rebuild_pairs

OUTPUT = Path('models/retrained/frozen_library/strong_pair_residual')
NORMALIZER = 'strong_pair_residual::source_normalizer.npz'
NORMALIZERS = {NORMALIZER:'source_normalizer.npz',
    'residual_width_controls::source_normalizer.npz':'width_source_normalizer.npz',
    'matched_pair_control::source_normalizer.npz':'matched_source_normalizer.npz'}
RECIPES = (
    ('strong_pair_residual','pair',32,.001,(100,250)),
    ('strong_pair_residual','joint',32,.001,(100,)),
    ('residual_width_controls','joint',32,.0003,(500,)),
    ('residual_width_controls','joint',32,.001,(500,)),
    ('residual_width_controls','joint',64,.0003,(500,)),
    ('residual_width_controls','joint',64,.003,(25,100)),
    ('matched_pair_control','pair',64,.003,(25,100,250)),
)
EXTRA_RECIPES = (
    ('quality_factorial','bf1_depth',(250,),1843,None),
    ('single_query_specialist','q1_half',(500,),1843,None),
    ('negative_pair_residual','ce',(25,),1843,None),
    ('regularized_pair_residual','reg0.1',(25,100),1843,.1),
    ('regularized_pair_residual','reg1',(500,),1843,1.),
    ('independent_seed_pair_residual','reg0_seed20261121',(250,500),20261121,0.),
)
NORMALIZERS.update({f'{family}::source_normalizer.npz':f'{family}_source_normalizer.npz'
    for family,_,_,_,_ in EXTRA_RECIPES})


def checkpoint_name(family,arm,width,lr,step):
    suffix = f'{arm}_step{step}' if family=='strong_pair_residual' else f'{arm}_w{width}_lr{lr:g}_s{step}'
    return f'sourcehead::{family}::{suffix}'


CHECKPOINT_SETTINGS = {checkpoint_name(family,arm,width,lr,step):dict(arm=arm,width=width,lr=lr,step=step)
    for family,arm,width,lr,steps in RECIPES for step in steps}
for family,variant,steps,seed,penalty in EXTRA_RECIPES:
    for step in steps:
        name = checkpoint_name(family,variant,64,.003,step)
        CHECKPOINT_SETTINGS[name] = dict(arm='joint',width=64,lr=.003,step=step,initialization_seed=seed)
        if penalty is not None:
            CHECKPOINT_SETTINGS[name]['residual_penalty'] = penalty
        if variant=='bf1_depth':
            CHECKPOINT_SETTINGS[name]['quality_mode'] = variant
        elif variant=='q1_half':
            CHECKPOINT_SETTINGS[name]['source_sampling'] = variant
        elif variant=='ce':
            CHECKPOINT_SETTINGS[name]['negative_objective'] = variant
ASSETS = {**NORMALIZERS,**{name:name.rsplit('::',1)[1]+'.pt' for name in CHECKPOINT_SETTINGS}}
SCHEMA = 'frozen-strong-pair-residual.v1'
SEED = 1843
STEPS = 500


class ResidualHead(nn.Module):
    def __init__(self,width=32):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(515,width),nn.ReLU(),nn.Linear(width,1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.log_scale = nn.Parameter(torch.tensor(2.302585092994046))

    def correction(self,h,b,q,joint):
        if not joint:
            b = torch.zeros_like(b)
        x = torch.cat((h,b[...,None],b[...,None]*h,b[...,None]*q[:,None,:]),-1)
        return self.net(x).squeeze(-1).tanh()

    def forward(self,h,b,q,base,joint):
        return self.log_scale.exp().clamp(1,30)*(base+self.correction(h,b,q,joint))


def row_z(scores):
    scores = np.asarray(scores,np.float64)
    sd = scores.std(1,keepdims=True)
    return np.divide(scores-scores.mean(1,keepdims=True),sd,out=np.zeros_like(scores),where=sd>1e-14)


def fit(hidden, axes):
    total,squares = np.zeros(256),np.zeros(256)
    count = 0
    for first in range(0,len(hidden),40):
        values = np.asarray(hidden[first:first+40],np.float64).reshape(-1,256)
        total += values.sum(0)
        squares += (values*values).sum(0)
        count += len(values)
    mean = total/count
    quality = np.stack((axes['depth'],np.log1p(axes['turns'])),1)
    return dict(h_mean=mean,h_sd=np.sqrt(np.maximum(squares/count-mean**2,0)).clip(1e-6),
        quality_mean=quality.mean(0),quality_sd=quality.std(0).clip(1e-6),
        source_candidates=axes['candidates'],source_question_ids=axes['question_ids'])


def training_batches():
    order = np.random.default_rng(SEED)
    return [ix for _ in range(10) for ix in np.split(order.permutation(1000),50)]


def q1_half_batches(depth):
    draw = np.random.default_rng(SEED)
    q1,other = np.flatnonzero(depth==1),np.flatnonzero(depth!=1)
    return [draw.permutation(np.r_[draw.choice(q1,10,replace=False),draw.choice(other,10,replace=False)])
        for _ in range(STEPS)]


def train(hidden, native, axes, normal, device, save, *, recipes=RECIPES, extra_recipes=EXTRA_RECIPES):
    def tensor(v):
        return torch.as_tensor(v,dtype=torch.float32,device=device)
    h = tensor(np.array(hidden,copy=True))
    h = ((h-tensor(normal['h_mean']))/tensor(normal['h_sd'])).clamp(-8,8)
    b = tensor(row_z(axes['b']))
    q = np.stack((axes['depth'],np.log1p(axes['turns'])),1)
    q = tensor((q-normal['quality_mean'])/normal['quality_sd'])
    base = tensor(row_z(native))
    truth = torch.arange(250,device=device).repeat(4)
    batches = training_batches()
    runs = {}
    for family,arm,width,lr,steps in recipes:
        selected = runs.setdefault((arm,width,lr,SEED,None,'full','all'),{})
        for step in steps:
            selected.setdefault(step,[]).append(checkpoint_name(family,arm,width,lr,step))
    for family,variant,steps,seed,penalty in extra_recipes:
        quality = variant if variant=='bf1_depth' else 'full'
        sampling = variant if variant=='q1_half' else 'all'
        selected = runs.setdefault(('joint',64,.003,seed,penalty,quality,sampling),{})
        for step in steps:
            selected.setdefault(step,[]).append(checkpoint_name(family,variant,64,.003,step))
    for (arm,width,lr,seed,penalty,quality,sampling),selected in runs.items():
        torch.manual_seed(seed)
        model = ResidualHead(width).to(device).train()
        optimizer = torch.optim.AdamW([dict(params=model.net.parameters(),weight_decay=.01),
            dict(params=[model.log_scale],weight_decay=0)],lr=lr)
        quality_input = q
        if quality=='bf1_depth':
            quality_input = q.clone()
            quality_input[:,1] = 0
        ordered = q1_half_batches(axes['depth']) if sampling=='q1_half' else batches
        for step, ix in enumerate(ordered,1):
            optimizer.zero_grad(set_to_none=True)
            delta = model.correction(h[ix],b[ix],quality_input[ix],arm=='joint')
            logits = model.log_scale.exp().clamp(1,30)*(base[ix]+delta)
            loss = F.cross_entropy(logits,truth[ix])
            if penalty is not None:
                loss = loss+penalty*delta.square().mean()
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite source residual loss')
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1)
            optimizer.step()
            if step in selected:
                state = {k:v.detach().cpu() for k,v in model.state_dict().items()}
                for name in selected[step]:
                    save(name,state)


def inputs(root):
    records = candidate_records(FROZEN_POLICY,root=root)
    for name in DEPENDENCIES:
        validate_record(name,records[name],root=root,data_policy=FROZEN_POLICY)
    source,_,_,candidates,_,_ = source_panel(root)
    paths = {name:project_path(directory/filename,root=root) for name,directory,filename in (
        ('axes',BAYES,'source_bayes.npz'),('bayes_receipt',BAYES,'receipt.json'),('pair_receipt',PAIRS,'receipt.json'),
        ('native',PAIRS,'native_scores.npy'),('hidden',PAIRS,'pair_features.npy'))}
    bayes = json.loads(paths['bayes_receipt'].read_bytes())
    pairs = json.loads(paths['pair_receipt'].read_bytes())
    sha = {key:file_sha256(path) for key,path in paths.items()}
    if (bayes['source']!=source or pairs['source']!=source or sha['axes']!=bayes['output_sha256']
            or pairs['bayes_sha256']!=sha['axes'] or pairs['forward_precision']!='bf16'
            or pairs['dependencies']!={name:records[name] for name in DEPENDENCIES}
            or pairs['schema']!='source-residual-relation.v1' or pairs['historical_checkpoints_loaded'] is not False
            or any(pairs['outputs'][paths[k].name]!=sha[k] for k in ('native','hidden'))):
        raise ValueError('Strong pair input receipts differ from the verified source panel or rebuilt relation model')
    with np.load(paths['axes'],allow_pickle=False) as saved:
        axes = dict(saved)
    native = np.load(paths['native'],mmap_mode='r',allow_pickle=False)
    hidden = np.load(paths['hidden'],mmap_mode='r',allow_pickle=False)
    if (not np.array_equal(axes['candidates'],candidates) or not np.array_equal(axes['depth'],np.repeat([1,2,3,5],250))
            or hidden.shape!=(1000,250,256) or native.shape!=(1000,250) or axes['b'].shape!=native.shape
            or any(a.dtype!=np.float32 for a in (hidden,native,axes['b']))):
        raise ValueError('Strong pair input axes or storage precision differs')
    return sha,axes,native,hidden


def _train_and_publish(root,out,pending):
    if not torch.cuda.is_available():
        raise RuntimeError('Strong pair residual training requires CUDA')
    if not (root/PAIRS).exists():
        rebuild_pairs(root)
    require_capacity(root/'_features',8*2**20)
    sha,axes,native,hidden = inputs(root)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    normal = fit(hidden,axes)
    pending.mkdir()
    with (pending/'source_normalizer.npz').open('xb') as handle:
        np.savez(handle,**normal)
    for name,filename in NORMALIZERS.items():
        if name!=NORMALIZER:
            shutil.copyfile(pending/ASSETS[NORMALIZER],pending/filename)

    def save(name,state):
        with (pending/ASSETS[name]).open('xb') as handle:
            torch.save(dict(state=state,**CHECKPOINT_SETTINGS[name]),handle)

    train(hidden,native,axes,normal,'cuda:0',save)
    outputs = {name:dict(path=(OUTPUT/filename).as_posix(),sha256=file_sha256(pending/filename))
        for name,filename in ASSETS.items()}
    source = dict(schema=SCHEMA,data_origin=FROZEN_POLICY,inputs=sha,selected=CHECKPOINT_SETTINGS,
        completed_steps_per_arm=STEPS,model_seed=SEED,order_seed=SEED,device=torch.cuda.get_device_name(0),
        torch=str(torch.__version__),cuda=torch.version.cuda,training_precision='float32',
        historical_checkpoints_loaded=False,historical_statistics_loaded=False,
        source_code_sha256=file_sha256(Path(__file__)),outputs=outputs)
    manifest = pending/'source_manifest.json'
    manifest.write_text(json.dumps(source,indent=2)+'\n',encoding='utf8')
    manifest_sha = file_sha256(manifest)
    for name,filename in ASSETS.items():
        receipt = dict(asset_name=name,passed=True,complete=True,acceptance_eligible=True,data_origin=FROZEN_POLICY,
            data_policy=FROZEN_POLICY,source_selection_verified=True,full_input_provenance_bound=True,
            historical_feature_values_read=True,historical_checkpoints_loaded=False,historical_statistics_loaded=False,
            fresh_sgf_extraction=False,source_manifest=(OUTPUT/manifest.name).as_posix(),source_manifest_sha256=manifest_sha,
            output_sha256=outputs[name]['sha256'])
        (pending/(filename+'.receipt.json')).write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf8')
    for path in pending.iterdir():
        with path.open('r+b') as handle:
            os.fsync(handle.fileno())
    pending.rename(out)


def audit_inputs(manifest, *, root=PROJECT_ROOT):
    source = json.loads(manifest.read_bytes())
    if (manifest!=root/OUTPUT/'source_manifest.json' or source['schema']!=SCHEMA or source['data_origin']!=FROZEN_POLICY
            or source['completed_steps_per_arm']!=STEPS or source['model_seed']!=SEED or source['order_seed']!=SEED
            or source['selected']!=CHECKPOINT_SETTINGS
            or source['training_precision']!='float32' or source['historical_checkpoints_loaded'] is not False
            or source['historical_statistics_loaded'] is not False or set(source['outputs'])!=set(ASSETS)
            or source['source_code_sha256']!=file_sha256(root/'tools/training/strong_pair_residual.py')):
        raise ValueError('Strong pair publication provenance differs from the submitted source recipe')
    sha,_,_,_ = inputs(root)
    if sha!=source['inputs']:
        raise ValueError('Strong pair authenticated inputs changed')
    for name,filename in ASSETS.items():
        path = project_path(OUTPUT/filename,root=root)
        if source['outputs'][name]!=dict(path=(OUTPUT/filename).as_posix(),sha256=file_sha256(path)):
            raise ValueError('Strong pair selected artifact differs: '+name)
    if len({source['outputs'][name]['sha256'] for name in NORMALIZERS})!=1:
        raise ValueError('Residual controls must reuse the newly fitted source normalizer')
    return dict(source,passed=True)


def rebuild(root=PROJECT_ROOT):
    from .registry import register
    root = Path(root).resolve()
    records = candidate_records(FROZEN_POLICY,root=root)
    missing = set(DEPENDENCIES)-records.keys()
    if missing:
        raise FileNotFoundError('Publish the newly rebuilt relation inputs first: '+', '.join(sorted(missing)))
    out = project_path(OUTPUT,root=root,must_exist=False)
    pending = out.with_suffix('.pending')
    out.parent.mkdir(parents=True,exist_ok=True)
    with FileLock(str(out)+'.lock',timeout=0):
        if not out.exists():
            _train_and_publish(root,out,pending)
        for name,filename in ASSETS.items():
            register(name,OUTPUT/filename,OUTPUT/(filename+'.receipt.json'),root=root,data_policy=FROZEN_POLICY)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute',action='store_true')
    args = parser.parse_args()
    if args.execute:
        print(rebuild())
    else:
        records = candidate_records(FROZEN_POLICY)
        print(json.dumps(dict(missing=[name for name in DEPENDENCIES if name not in records],device='cuda',
            selected=CHECKPOINT_SETTINGS,completed_recipe_steps_per_arm=STEPS,training_started=False),indent=2))


if __name__=='__main__':
    main()
