"""Rebuild the three submitted quality-profile and full-capacity residual heads."""

import argparse
import json
import os
from pathlib import Path

from filelock import FileLock
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .. import PROJECT_ROOT
from ..features.index import file_sha256
from ..modeling.quality_pairs import game_bank, quality_pairs
from ..progress import track
from ..storage import require_capacity
from .acceptance import validate_record
from .asset_registries import FROZEN_POLICY, candidate_records
from .capacity_source_normalizers import OUTPUT as NORMALIZERS
from .portability import project_path
from .source_quality import DEPTHS, source_axes
from .source_quality_workflow import ASSETS as QUALITY_NORMALIZERS, _write, source as quality_source
from .source_residual_relation import OUTPUT as PAIRS, preflight as pair_preflight
from .strong_pair_residual import ResidualHead, SEED, row_z, training_batches, inputs as pair_inputs
from .weighted_pair_heads import FEATURES as WEIGHTED, feature_inputs


QUALITY = 'quality_skip_heads'
CONTROL = 'linear_capacity_control'
ASSETS = {
    'sourcehead::quality_skip_heads::skip_full_s25': dict(step=25, profile=True, skip=True),
    'sourcehead::quality_skip_heads::skip_masked_s50': dict(step=50, profile=False, skip=True),
    'sourcehead::linear_capacity_control::full_s500': dict(step=500, profile=False, skip=True, linear_only=False),
}
SCALES = (*QUALITY_NORMALIZERS, f'{QUALITY}::source_normalizer.npz', f'{CONTROL}::source_normalizer.npz')
SCHEMA = 'frozen-quality-skip-heads.v1'
OUTPUT = Path('models/retrained/frozen_library/quality_skip_heads')
RECIPE = dict(
    model_seed=SEED, order_seed=SEED, depth_order=list(DEPTHS), candidates=250, questions=1000,
    batch=20, updates_per_arm=500, width=[573,64,1], training_precision='float32',
    optimizer='AdamW', learning_rate=.003, weight_decay=.01, log_scale_weight_decay=0,
    correction_penalty=.1, grad_clip=1, cuda_matmul_allow_tf32=False,
    bayes_skip_channels=['original_uniform', 'ply80', 'sqrt_surprisal'],
    original_producer_sha256={
        QUALITY:'5ae6ae4be1cdbf88ce8b19fc8bb75f2423631c4eb4f8dc1317d1e7ecde93bc31',
        CONTROL:'ab109469bfc14661bef20021cdabfeb470463f7a0b140c245c5722d26dc2c19d',
        'model':'d5b8b6d9f4f415b90e89bcd481273f3aef1d308168a9f0c19e92fb0b3592d302',
    },
)


class QualitySkipHead(ResidualHead):
    """Apply the bounded MLP and the three unbounded Bayesian skip channels."""

    def __init__(self):
        """Copy the originally initialized 515 coefficients before adding quality inputs."""
        super().__init__(64)
        old = self.net[0]
        wide = nn.Linear(573,64)
        with torch.no_grad():
            wide.weight[:,:515].copy_(old.weight)
            wide.bias.copy_(old.bias)
        self.net[0] = wide
        self.skip_weight = nn.Parameter(torch.zeros(3))

    def correction(self, h, b, q, extra, multi, profile):
        """Zero all 58 profile columns for the matched masked arm."""
        if not profile:
            extra = torch.zeros_like(extra)
        x = torch.cat((h,b[...,None],b[...,None]*h,b[...,None]*q[:,None,:],extra), -1)
        return self.net(x).squeeze(-1).tanh() + (multi*self.skip_weight).sum(-1)


def train_arm(tensors, batches, *, profile, stop, save, device):
    """Apply the original AdamW updates for one of the two submitted trajectories."""
    h,b,q,extra,multi,base,labels = tensors
    torch.manual_seed(SEED)
    model = QualitySkipHead().to(device).train()
    optimizer = torch.optim.AdamW([
        dict(params=list(model.net.parameters())+[model.skip_weight],weight_decay=RECIPE['weight_decay']),
        dict(params=[model.log_scale],weight_decay=RECIPE['log_scale_weight_decay']),
    ],lr=RECIPE['learning_rate'])
    desc = 'Quality-profile head' if profile else 'Masked-profile capacity head'
    for step, indices in enumerate(track(batches[:stop],desc=desc,unit='step'),1):
        optimizer.zero_grad(set_to_none=True)
        delta = model.correction(h[indices],b[indices],q[indices],extra[indices],multi[indices],profile)
        logits = model.log_scale.exp().clamp(1,30)*(base[indices]+delta)
        loss = F.cross_entropy(logits,labels[indices])+RECIPE['correction_penalty']*delta.square().mean()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),RECIPE['grad_clip'])
        optimizer.step()
        save(step, model)


def preflight(*, root=PROJECT_ROOT):
    """Report the registered dependencies before any GPU work."""
    root = Path(root).resolve()
    records = candidate_records(FROZEN_POLICY,root=root)
    missing = [name for name in SCALES if name not in records] + pair_preflight(root)['missing']
    return dict(assets=list(ASSETS), ready=not missing, missing=missing, recipe=RECIPE,
                shared_normalizer_fit_exists=(root/NORMALIZERS/'source_manifest.json').is_file(),
                weighted_channels_prepared=(root/WEIGHTED/'receipt.json').is_file(),
                source_pair_bank_exists=(root/PAIRS/'receipt.json').is_file())


def _inputs(root, *, execute=False):
    records = candidate_records(FROZEN_POLICY,root=root)
    evidence = {name:records[name] for name in SCALES}
    for name, record in evidence.items():
        validate_record(name,record,root=root,data_policy=FROZEN_POLICY)
    scalers = {name:project_path(record['path'],root=root) for name,record in evidence.items()}
    if evidence[SCALES[2]]['sha256']!=evidence[SCALES[3]]['sha256']:
        raise ValueError('The two capacity families must use the same newly fitted source scale')
    pair,axes,native,hidden = pair_inputs(root)
    weighted,weights_proof = feature_inputs(root,execute=execute)
    proof = dict(normalizers=evidence, source_pair_bank=pair, weighted_channels=weights_proof)
    return proof, scalers, weighted, axes, native, hidden


def _quality(root, axes, scalers):
    _, (logp,turns,colours,candidates,owners,refs,nested) = quality_source(root, read_values=True)
    queries = source_axes(candidates,owners,refs,nested)
    np.testing.assert_array_equal(axes['candidates'],candidates)
    np.testing.assert_array_equal(axes['question_ids'],[f'{depth}/{owner}' for depth in DEPTHS for owner in candidates])
    profiles,counts = game_bank(logp,turns)
    with (np.load(scalers[SCALES[0]],allow_pickle=False) as game, np.load(scalers[SCALES[1]],allow_pickle=False) as pair):
        features,_ = quality_pairs(profiles,counts,(np.asarray(colours)=='W').astype(np.int64),refs,queries,game,pair)
    return features


def _training_tensors(root, scalers, weighted, axes, native, hidden, device):
    extra = _quality(root,axes,scalers)
    with np.load(weighted,allow_pickle=False) as channels:
        for key in ('candidates','question_ids'):
            np.testing.assert_array_equal(axes[key],channels[key])
        multi = np.stack((row_z(axes['b']),row_z(channels['ply80']),row_z(channels['sqrt_surprisal'])),axis=-1)
    with np.load(scalers[SCALES[2]],allow_pickle=False) as normal:
        h = torch.tensor(np.array(hidden,copy=True),device=device)
        hm = torch.tensor(normal['h_mean'],dtype=torch.float32,device=device)
        hs = torch.tensor(normal['h_sd'],dtype=torch.float32,device=device)
        q = np.stack((axes['depth'],np.log1p(axes['turns'])),axis=1)
        q = (q-normal['quality_mean'])/normal['quality_sd']
        h = ((h-hm)/hs).clamp(-8,8)
    b = torch.tensor(multi[:,:,0].copy(),dtype=torch.float32,device=device)
    inputs = [torch.tensor(value,dtype=torch.float32,device=device) for value in (q,extra,multi,row_z(native))]
    return h,b,*inputs,torch.arange(250,device=device).repeat(4)


def _filename(name):
    return name.rsplit('::',1)[1]+'.pt'


def _publish(root, out):
    proof, scalers, weighted, axes, native, hidden = _inputs(root,execute=True)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(.5,0)
    device = torch.device('cuda:0')
    tensors = _training_tensors(root,scalers,weighted,axes,native,hidden,device)
    batches = training_batches()
    pending = out.with_suffix('.pending')
    pending.mkdir()
    for profile in (True,False):
        selections = {settings['step']:name for name,settings in ASSETS.items() if settings['profile']==profile}

        def save(step, model):
            if step in selections:
                name = selections[step]
                state = {key:value.detach().cpu() for key,value in model.state_dict().items()}
                with (pending/_filename(name)).open('xb') as handle:
                    torch.save(dict(state=state,**ASSETS[name]),handle)
                    handle.flush()
                    os.fsync(handle.fileno())

        train_arm(tensors,batches,profile=profile,stop=RECIPE['updates_per_arm'],save=save,device=device)
    manifest = pending/'source_manifest.json'
    published = {name:dict(path=(OUTPUT/_filename(name)).as_posix(),sha256=file_sha256(pending/_filename(name))) for name in ASSETS}
    _write(manifest,dict(schema=SCHEMA,data_origin=FROZEN_POLICY,recipe=RECIPE,selected=ASSETS,inputs=proof,outputs=published,
        device=torch.cuda.get_device_name(device),torch=str(torch.__version__),cuda=torch.version.cuda,
        historical_checkpoints_loaded=False,historical_statistics_loaded=False,historical_scores_loaded=False,ab_labels_read=False,
        source_code_sha256=file_sha256(root/'tools/training/quality_skip_heads.py')))
    manifest_sha = file_sha256(manifest)
    for name, output in published.items():
        _write(pending/(_filename(name)+'.receipt.json'),dict(
            asset_name=name,passed=True,complete=True,acceptance_eligible=True,data_origin=FROZEN_POLICY,data_policy=FROZEN_POLICY,
            source_selection_verified=True,full_input_provenance_bound=True,historical_feature_values_read=True,
            historical_checkpoints_loaded=False,historical_statistics_loaded=False,fresh_sgf_extraction=False,
            completed_steps=RECIPE['updates_per_arm'],selected_checkpoint_step=ASSETS[name]['step'],output_sha256=output['sha256'],
            source_manifest=(OUTPUT/manifest.name).as_posix(),source_manifest_sha256=manifest_sha))
    pending.rename(out)


def audit_inputs(manifest, *, root=PROJECT_ROOT):
    """Authenticate the source-only schedules, fits, feature banks, and three outputs."""
    root = Path(root).resolve()
    info = json.loads(manifest.read_bytes())
    proof, *_ = _inputs(root)
    outputs = {name:dict(path=(OUTPUT/_filename(name)).as_posix(),sha256=file_sha256(root/OUTPUT/_filename(name))) for name in ASSETS}
    if (manifest!=root/OUTPUT/'source_manifest.json' or info['schema']!=SCHEMA or info['data_origin']!=FROZEN_POLICY
            or info['recipe']!=RECIPE or info['selected']!=ASSETS or info['inputs']!=proof or info['outputs']!=outputs
            or info['source_code_sha256']!=file_sha256(root/'tools/training/quality_skip_heads.py')):
        raise ValueError('Capacity head publication differs from the verified source-only recipe')
    return dict(info,passed=True)


def rebuild(*, root=PROJECT_ROOT):
    """Run the two source-only fits and register the three submitted snapshots."""
    from .registry import register

    root = Path(root).resolve()
    missing = preflight(root=root)['missing']
    if missing:
        raise FileNotFoundError('Build the relation source and register the capacity scales first: '+', '.join(missing))
    out = root/OUTPUT
    out.parent.mkdir(parents=True,exist_ok=True)
    with FileLock(str(out)+'.lock',timeout=0):
        if not out.exists():
            require_capacity(root/'_features',8*2**20,reserve_gib=12,margin_gib=1)
            _publish(root,out)
        for name in ASSETS:
            register(name,OUTPUT/_filename(name),OUTPUT/(_filename(name)+'.receipt.json'),root=root,data_policy=FROZEN_POLICY)
    return out


def main():
    """Inspect prerequisites or rebuild the submitted quality and capacity checkpoints."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute',action='store_true')
    args = parser.parse_args()
    print(rebuild() if args.execute else json.dumps(preflight(),indent=2))


if __name__=='__main__':
    main()
