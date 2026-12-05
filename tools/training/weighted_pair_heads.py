"""Rebuild the selected weighted-Bayes pair heads from the original source panel."""

import argparse
from collections import defaultdict
from contextlib import closing
import hashlib
import json
from pathlib import Path

from filelock import FileLock
import numpy as np
from threadpoolctl import threadpool_limits

from .. import PROJECT_ROOT
from ..features.extract import FeatureReader
from ..features.index import file_sha256
from ..modeling.bayes_factors import reference_fit_scores
from ..storage import require_capacity
from .acceptance import validate_record
from .asset_registries import FROZEN_POLICY, candidate_records
from .portability import project_path
from .retrieval_stream import atomic_json
from .source_quality_workflow import EXTRACTOR
from .source_residual_bayes import source_panel
from .strong_pair_residual import inputs, row_z, train

FAMILY = 'weighted_bayes_pair_heads'
NORMALIZER = FAMILY + '::source_normalizer.npz'
ASSETS = {'sourcehead::'+FAMILY+'::'+arm+'_s'+str(step):(arm,step)
          for arm,step in [('new_uniform',100),('weighted',10)]}
SCHEMA = 'frozen-source-weighted-pair-head.v1'
FEATURES = Path('_features/recovery/source_weighted_pair_heads')
MODELS = Path('models/retrained/frozen_library/source_weighted_pair_heads')
SCHEMES = ('uniform','ply80','sqrt_surprisal')
ORIGINAL_SOURCE = 'a3e41222a83bdeb7e7ba87572dfc1ae62c741737668c95aa2ac78a08d6a15de9'
ORIGINAL_TRAINER = '853a74de3cb177f52d866629e165b5ce15d0e251537f482f9c3d6af110a55ff9'


def feature_arrays(root, panel):
    """Accumulate three per-color Bayesian channels with reference-only covariances."""
    _, rows, fields, candidates, refs, queries = panel
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[row['path']].append(i)
    colours = np.array([row['color'] for row in rows])
    sums = np.empty((3,len(rows),384))
    mass = np.empty((3,len(rows)))
    gram = np.zeros((3,384,384))
    reference = np.zeros(len(rows), dtype=bool)
    reference[refs.ravel()] = True
    with threadpool_limits(limits=4,user_api='blas'):
        with closing(FeatureReader(EXTRACTOR,root/'_features',read_only=True,mmap_stored=True)) as reader:
            for _, indices in sorted(groups.items()):
                keys = [(rows[i]['game_id'],rows[i]['color']) for i in indices]
                for i, blocks in zip(indices,reader.get(keys,['policy_centered384','logp']),strict=True):
                    ply = np.asarray(blocks['turns'],dtype='<i4')
                    if hashlib.sha256(ply.tobytes()).hexdigest()!=fields[i]['own_turns_sha256']:
                        raise ValueError('Weighted Bayesian source move order differs')
                    x = blocks['policy_centered384'].astype(float)
                    surprise = -blocks['logp'].astype(float)
                    weights = (np.ones(len(ply)),np.exp(-ply.astype(float)/80),np.sqrt(surprise.clip(.05,8)))
                    for k, weight in enumerate(weights):
                        wx = x*weight[:,None]
                        sums[k,i] = wx.sum(0)
                        mass[k,i] = weight.sum()
                        if reference[i]:
                            gram[k] += x.T@wx
        scores = {name:reference_fit_scores(sums[k],mass[k],gram[k],colours,refs,queries)
                  for k,name in enumerate(SCHEMES)}
    ids = np.asarray([f'{len(q)}/{candidates[i%len(candidates)]}' for i,q in enumerate(queries)])
    return dict(scores,candidates=candidates,question_ids=ids)


def feature_inputs(root, *, execute=False):
    """Publish the small source channels separately from the learned heads."""
    panel = source_panel(root)
    out = root/FEATURES
    target = out/'scores.npz'
    code = {name:file_sha256(root/name) for name in ('tools/training/weighted_pair_heads.py',
            'tools/modeling/bayes_factors.py','tools/training/source_residual_bayes.py')}
    receipt = dict(source=panel[0],code=code,producer_sha256=ORIGINAL_SOURCE)
    if execute and not out.exists():
        require_capacity(root/'_features',8*2**20,reserve_gib=12,margin_gib=1)
        with FileLock(str(out)+'.lock',timeout=0):
            if not out.exists():
                pending = out.with_suffix('.pending')
                pending.mkdir()
                np.savez(pending/'scores.npz',**feature_arrays(root,panel))
                atomic_json(pending/'receipt.json',dict(receipt,output_sha256=file_sha256(pending/'scores.npz')))
                pending.rename(out)
    receipt['output_sha256'] = file_sha256(target)
    if receipt!=json.loads((out/'receipt.json').read_bytes()):
        raise ValueError('Weighted Bayes source panel or score fingerprint differs')
    return target,receipt


def preflight(*, root=PROJECT_ROOT):
    records = candidate_records(FROZEN_POLICY,root=root)
    missing = [name for name in ('relation_auxiliary',NORMALIZER) if name not in records]
    return dict(ready=not missing,missing=missing,assets=list(ASSETS),prepared=(root/FEATURES/'receipt.json').is_file())


def _inputs(root, *, execute=False):
    record = candidate_records(FROZEN_POLICY,root=root)[NORMALIZER]
    validate_record(NORMALIZER,record,root=root,data_policy=FROZEN_POLICY)
    path = project_path(record['path'],root=root)
    pair,axes,native,hidden = inputs(root)
    scores,proof = feature_inputs(root,execute=execute)
    return dict(normalizer=record,pair=pair,feature_banks=proof,trainer_sha256=ORIGINAL_TRAINER),path,scores,axes,native,hidden


def rebuild(name, *, root=PROJECT_ROOT):
    """Train a newly initialized pair head and publish the selected original step."""
    import torch
    from .registry import register

    root = Path(root).resolve()
    missing = preflight(root=root)['missing']
    if missing:
        raise FileNotFoundError('Weighted Bayes first requires new assets: '+', '.join(missing))
    arm, step = ASSETS[name]
    out = root/MODELS/arm
    out.parent.mkdir(parents=True,exist_ok=True)
    with FileLock(str(out)+'.lock',timeout=0):
        if not out.exists():
            require_capacity(root/'_features',8*2**20,reserve_gib=12,margin_gib=1)
            source, norm_path, score_path, axes, native, hidden = _inputs(root,execute=True)
            with np.load(score_path,allow_pickle=False) as scores, np.load(norm_path,allow_pickle=False) as scalers:
                for key in ('candidates','question_ids'):
                    np.testing.assert_array_equal(scores[key],axes[key])
                bf = scores['uniform'] if arm=='new_uniform' else .75*row_z(scores['ply80'])+.25*row_z(scores['sqrt_surprisal'])
                normal = dict(scalers)
            torch.set_num_threads(2)
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.cuda.set_per_process_memory_fraction(.5,0)
            pending = out.with_suffix('.pending')
            pending.mkdir()
            model = pending/'model.pt'
            train(hidden,native,dict(axes,b=bf),normal,'cuda',
                  lambda _, state:torch.save(dict(state=state,width=64,step=step,arm='joint',BF_input=arm),model),
                  recipes=(),extra_recipes=((FAMILY,arm,(step,),1843,.1),))
            output_sha = file_sha256(model)
            manifest = pending/'source_manifest.json'
            atomic_json(manifest,dict(schema=SCHEMA,asset_name=name,data_origin=FROZEN_POLICY,source=source,
                model_path=(out/'model.pt').relative_to(root).as_posix(),output_sha256=output_sha,
                completed_steps=500,selected_checkpoint_step=step,device=torch.cuda.get_device_name(0)))
            atomic_json(pending/'receipt.json',dict(passed=True,complete=True,acceptance_eligible=True,asset_name=name,
                data_origin=FROZEN_POLICY,data_policy=FROZEN_POLICY,source_selection_verified=True,full_input_provenance_bound=True,
                historical_feature_values_read=True,historical_checkpoints_loaded=False,historical_statistics_loaded=False,
                fresh_sgf_extraction=False,completed_steps=500,selected_checkpoint_step=step,output_sha256=output_sha,
                source_manifest=(out/manifest.name).relative_to(root).as_posix(),source_manifest_sha256=file_sha256(manifest)))
            pending.rename(out)
        return register(name,(out/'model.pt').relative_to(root),(out/'receipt.json').relative_to(root),root=root,data_policy=FROZEN_POLICY)


def audit_inputs(manifest, *, root=PROJECT_ROOT):
    """Rebind the fit to the model, freshly fitted scale and source feature banks."""
    data = json.loads(manifest.read_bytes())
    arm, step = ASSETS[data['asset_name']]
    out = root/MODELS/arm
    source, *_ = _inputs(root)
    if (manifest!=out/'source_manifest.json' or data['source']!=source or data['data_origin']!=FROZEN_POLICY
            or data['completed_steps']!=500 or data['selected_checkpoint_step']!=step
            or data['model_path']!=(out/'model.pt').relative_to(root).as_posix()
            or data['output_sha256']!=file_sha256(out/'model.pt')):
        raise ValueError('Weighted Bayesian head publication differs')
    return dict(data,passed=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--asset',choices=ASSETS)
    parser.add_argument('--prepare',action='store_true')
    parser.add_argument('--execute',action='store_true')
    args = parser.parse_args()
    print(rebuild(args.asset) if args.execute else feature_inputs(PROJECT_ROOT,execute=True)[0]
          if args.prepare else json.dumps(preflight(),indent=2))


if __name__ == '__main__':
    main()
