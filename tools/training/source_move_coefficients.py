"""Fit the selected move-evidence readouts from verified compact source matrices."""

import argparse
import hashlib
import json
from pathlib import Path

from filelock import FileLock
import numpy as np
import torch
from torch.nn import functional as F

from .. import PROJECT_ROOT
from ..features.index import file_sha256
from ..modeling.residual_heads import rowz
from ..storage import require_capacity
from .asset_registries import FROZEN_POLICY, candidate_records
from .source_linear_heads import _native_inputs, source_rowz
from .source_quality_workflow import _write
from .source_residual_bayes import source_panel
from .source_residual_relation import DEPENDENCIES, OUTPUT as PAIRS


KC = 'later6::whitened_choice_linear_readouts::KC_evidence_s50_coefficients'
RAW = 'move_evidence::source_coefficients'
SCHEMA = 'frozen-source-move-readout-coefficients.v1'
OUTPUT = Path('models/retrained/frozen_library/source_move_coefficients')
COMPACT = Path('_features/recovery/source_move_training')
NORMALIZED_INPUT = COMPACT/'inputs.npz'
RAW_INPUT = COMPACT/'raw_inputs.npz'
STEPS = 500
SNAPSHOTS = (0,10,25,50,100,250,500)
ARMS = {
    'old7':tuple(range(7)), 'add3K':tuple(range(8)), 'add9D':(*range(7),8), 'addBoth':tuple(range(10)),
}
KC_COLUMNS = ('uniform_reference_bayes','retrieval_top100_mask','whitened_move_uniform',
              'whitened_move_ply120_surprisal','cohort_whitened_move_ply120_surprisal',
              'context_cohort_move_ply120_surprisal')
EXTRA_COLUMNS = ('played_3k_ply80_surprisal_minus_uniform','played_9d_ply120_surprisal_minus_uniform',
                 'played_dual_profile_ply80_surprisal_minus_uniform')
SPECS = {
    KC: dict(directory='whitened_move_evidence', columns=list(KC_COLUMNS),
             full_steps=STEPS,snapshot_steps=[50],active={'KC_evidence':list(range(6))},
             original_trainer_sha256='9e794ca85087a4a357c01aa8a4309b294edcdc56a8838c8ce7d1aa774ae579bf'),
    RAW: dict(directory='cross_profile_move_evidence', columns=[*KC_COLUMNS,'game_bayes',*EXTRA_COLUMNS],
              full_steps=STEPS,snapshot_steps=list(SNAPSHOTS),active={name:list(mask) for name,mask in ARMS.items()},
              original_trainer_sha256='23c6004faa1c4027ee4c75cf063edef0bac7d5ab555ecdf82b0c70404f4e614c'),
}


def _train_readout(features, base, active, steps, snapshots):
    device = features.device
    weights = torch.nn.Parameter(torch.tensor([.741177]+[0.]*(features.shape[-1]-1),dtype=torch.float32,device=device))
    logscale = torch.nn.Parameter(torch.tensor(np.log(2.64373756),dtype=torch.float32,device=device))
    mask = torch.zeros_like(weights)
    mask[list(active)] = 1
    target = torch.arange(base.shape[1],device=device).repeat(len(base)//base.shape[1])
    optimizer = torch.optim.Adam([weights,logscale],lr=.01)
    selected = {}
    for step in range(steps+1):
        if step:
            optimizer.zero_grad(set_to_none=True)
            scores = base+(features*(weights*mask)).sum(-1)
            loss = F.cross_entropy(logscale.exp().clamp(1,30)*scores,target)
            loss.backward()
            optimizer.step()
        if step in snapshots:
            selected[step] = (weights*mask).detach().cpu().tolist()
    return selected


def fit_kc(features6, base, *, device='cuda:0'):
    """Fit all six whitened-move columns and keep their selected step-50 weights."""
    features,base = [torch.as_tensor(values,dtype=torch.float32,device=device) for values in (features6,base)]
    model = _train_readout(features,base,range(6),STEPS,(50,))
    return dict(weights=model[50])


def fit_raw_move(features7, contrasts3, base, *, device='cuda:0'):
    """Fit four masked readouts and export all 28 ordered checkpoints consumed by inference."""
    extra = np.stack([rowz(contrasts3[...,i]) for i in range(3)],-1).astype(np.float32)
    features = np.concatenate((features7,extra),axis=-1)
    features,base = [torch.as_tensor(values,dtype=torch.float32,device=device) for values in (features,base)]
    models = []
    for arm,active in ARMS.items():
        snapshots = _train_readout(features,base,active,STEPS,SNAPSHOTS)
        models.extend(dict(id=f'{arm}_s{step}',weights=snapshots[step]) for step in SNAPSHOTS)
    return dict(models=models)


def preflight(name, *, root=PROJECT_ROOT):
    """Report which validated source inputs must be produced first."""
    records = candidate_records(FROZEN_POLICY,root=root)
    missing = [asset for asset in (*DEPENDENCIES,'standalone_human_retrieval') if asset not in records]
    bank_ready = (root/PAIRS/'receipt.json').is_file()
    normalized_ready = all((root/path).is_file() for path in (
        NORMALIZED_INPUT,COMPACT/'receipt.json','tools/training/source_kc_move_bank.py'))
    raw_ready = all((root/path).is_file() for path in (
        RAW_INPUT,COMPACT/'raw_receipt.json','tools/training/source_raw_move_bank.py'))
    ready = not missing and bank_ready and normalized_ready and (name==KC or raw_ready)
    return dict(asset_name=name,ready=ready,missing_assets=missing,original_pair_bank_ready=bank_ready,
                normalized_move_input_ready=normalized_ready,raw_move_contrast_ready=raw_ready,recipe=SPECS[name])


def _read_compact(path, panel, names):
    _,_,_,candidates,_,queries = panel
    depths = np.array([len(q) for q in queries])
    question_ids = np.array([f'{depth}/{owner}' for depth in (1,2,3,5) for owner in candidates])
    with np.load(path,allow_pickle=False) as arrays:
        for key, expected in [('candidates',candidates),('question_ids',question_ids),('depth',depths)]:
            np.testing.assert_array_equal(arrays[key],expected)
        return tuple(arrays[key] for key in names)


def _verified_inputs(name, root):
    from .source_kc_move_bank import feature_inputs

    panel = source_panel(root)
    native, relation = _native_inputs(root,panel[0])
    path, normalized = feature_inputs(root=root,execute=False)
    columns = ('features6',) if name==KC else ('features7',)
    arrays = _read_compact(path,panel,columns)
    proof = dict(source_axes_sha256=panel[0]['ordered_axes_sha256'],relation=relation,
                 normalized_source=dict(path=NORMALIZED_INPUT.as_posix(),sha256=file_sha256(path),receipt=normalized))
    if name==RAW:
        from .source_raw_move_bank import raw_feature_inputs

        path,raw = raw_feature_inputs(root=root,execute=False)
        arrays += _read_compact(path,panel,('contrasts3',))
        proof['raw_contrasts'] = dict(path=RAW_INPUT.as_posix(),sha256=file_sha256(path),receipt=raw)
    return proof,arrays,source_rowz(np.load(native,allow_pickle=False)).astype(np.float32)


def _source(name, root, proof, runtime, target):
    paths = ('tools/training/source_move_coefficients.py','tools/training/source_linear_heads.py',
             'tools/modeling/residual_heads.py')
    code = {name:hashlib.sha256((root/name).read_bytes().replace(b'\r\n',b'\n')).hexdigest() for name in paths}
    return dict(schema=SCHEMA,asset_name=name,data_origin=FROZEN_POLICY,recipe=SPECS[name],
                inputs=proof,runtime=runtime,code=code,output_sha256=file_sha256(target))


def audit_inputs(manifest, *, root=PROJECT_ROOT):
    """Authenticate source matrix, regenerated native offset, recipe and output hashes."""
    source = json.loads(manifest.read_bytes())
    name = source['asset_name']
    out = root/OUTPUT/SPECS[name]['directory']
    proof,*_ = _verified_inputs(name,root)
    runtime = source['runtime']
    if (manifest!=out/'source_manifest.json' or runtime['device']!='cuda' or runtime['precision']!='float32'
            or runtime['matmul_allow_tf32'] or source!=_source(name,root,proof,runtime,out/'coefficients.json')):
        raise ValueError('Published move-evidence coefficient provenance differs')
    return dict(source,passed=True)


def rebuild(name, *, root=PROJECT_ROOT):
    """Fit a source leaf and publish its selected coefficients from verified new inputs."""
    from .registry import register

    root = Path(root).resolve()
    report = preflight(name,root=root)
    if not report['ready']:
        raise FileNotFoundError('Prepare the verified source move inputs and rebuilt relation offset: '+json.dumps(report))
    directory = OUTPUT/SPECS[name]['directory']
    out = root/directory
    out.parent.mkdir(parents=True,exist_ok=True)
    with FileLock(str(out)+'.lock',timeout=0):
        if not out.exists():
            require_capacity(root/'_features',2**20,reserve_gib=12,margin_gib=1)
            proof,arrays,base = _verified_inputs(name,root)
            torch.set_num_threads(2)
            torch.backends.cuda.matmul.allow_tf32 = False
            if name==KC:
                torch.cuda.set_per_process_memory_fraction(.3,0)
                coefficients = fit_kc(*arrays,base)
            else:
                torch.backends.cudnn.allow_tf32 = False
                coefficients = fit_raw_move(*arrays,base)
            pending = out.with_suffix('.pending')
            pending.mkdir()
            target = pending/'coefficients.json'
            _write(target,coefficients)
            runtime = dict(device='cuda',gpu=torch.cuda.get_device_name(0),torch=str(torch.__version__),
                           cuda=torch.version.cuda,precision='float32',matmul_allow_tf32=False)
            source = _source(name,root,proof,runtime,target)
            manifest = pending/'source_manifest.json'
            _write(manifest,source)
            _write(pending/'receipt.json',dict(
                asset_name=name,passed=True,complete=True,acceptance_eligible=True,data_origin=FROZEN_POLICY,
                data_policy=FROZEN_POLICY,full_input_provenance_bound=True,source_selection_verified=True,
                historical_feature_values_read=True,historical_statistics_loaded=False,historical_checkpoints_loaded=False,
                historical_scores_loaded=False,fresh_sgf_extraction=False,completed_steps_per_arm=STEPS,
                checkpoint_steps=SPECS[name]['snapshot_steps'],output_sha256=source['output_sha256'],
                source_manifest=(directory/manifest.name).as_posix(),source_manifest_sha256=file_sha256(manifest),
            ))
            pending.rename(out)
        register(name,directory/'coefficients.json',directory/'receipt.json',root=root,data_policy=FROZEN_POLICY)
    return out


def main():
    """Display verified input requirements or fit a selected move-evidence asset."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--asset',choices=SPECS,required=True)
    parser.add_argument('--execute',action='store_true')
    args = parser.parse_args()
    print(rebuild(args.asset) if args.execute else json.dumps(preflight(args.asset),indent=2))


if __name__=='__main__':
    main()
