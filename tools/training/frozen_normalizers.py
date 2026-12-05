"""Refit CNN normalization from verified frozen features without archived parameters."""
import argparse
import json
import os
import platform
from pathlib import Path

from filelock import FileLock
import numpy as np
import psutil

from .. import PROJECT_ROOT
from ..features.index import file_sha256
from ..storage import require_capacity
from .cnn_normalizer_bank import bound_frames
from .cnn_normalizers import CONFIG as FORMULA_CONFIG,fit,preflight as formula_preflight
from .frozen_normalizer_bank import FrozenNormalizerBank,POLICY,RECIPES
from .portability import checked_record,project_path,comparison_output

CONFIG='_features/recovery/rosters/cnn_normalizer_sources/fit_config.json'
SCHEMA='frozen-cnn-normalizer-inputs.v1'
CODE=('training/frozen_normalizers.py','training/frozen_normalizer_bank.py','training/cnn_normalizers.py',
      'training/cnn_normalizer_inputs.py','features/extract.py','features/shard_arrays.py','features/index.py')


def _code(root):return {'tools/'+name:file_sha256(root/'tools'/name) for name in CODE}


def _inputs(name,config,root):
    if name not in RECIPES:raise ValueError('Unknown CNN normalizer family')
    path=project_path(config,root=root);settings=json.loads(path.read_bytes())
    canonical=formula_preflight(FORMULA_CONFIG,root=root)
    if settings.get('schema')!='cnn-normalizer-recipes.v1' or settings['recipes']!=canonical['recipes'] or not settings.get('source_binding'):
        raise ValueError('The original CNN reduction recipe and a verified source roster are required')
    _,frames=bound_frames(settings['source_binding'],root=root)
    return path,settings,frames[name]


def preflight(name,config=CONFIG,*,root=PROJECT_ROOT):
    root=Path(root).resolve();path,_,frame=_inputs(name,config,root)
    try:
        with FrozenNormalizerBank(frame,name,root=root) as bank:
            return dict(ready=True,asset_name=name,config_sha256=file_sha256(path),
                **bank.summary,neural_values_read=False,new_statistics_fitted=False,planned_disk_peak_bytes=4*2**20,gpu=False)
    except LookupError as error:
        return dict(ready=False,asset_name=name,policy=POLICY,reason=str(error),
            new_statistics_fitted=False,neural_values_read=False,gpu=False)


def run(name,output,config=CONFIG,*,root=PROJECT_ROOT):
    root=Path(root).resolve();out=project_path(output,root=root,must_exist=False)
    out.relative_to(root/'models/retrained/frozen_library')
    if comparison_output(out,root=root):raise ValueError('Frozen-library rebuilds cannot publish into comparison runs')
    pending=out.with_name(out.name+'.pending')
    if out.exists() or pending.exists():raise FileExistsError(out if out.exists() else pending)
    config_path,settings,frame=_inputs(name,config,root)
    config_sha=file_sha256(config_path);code=_code(root)
    with FrozenNormalizerBank(frame,name,root=root,progress_every=5000) as bank:
        capacity=require_capacity(root/'_features',4*2**20)
        if psutil.virtual_memory().available<2*2**30:raise MemoryError('CNN normalization requires at least 2 GiB available host memory')
        out.parent.mkdir(parents=True,exist_ok=True)
        with FileLock(str(out)+'.lock',timeout=0):
            if out.exists() or pending.exists():raise FileExistsError(out if out.exists() else pending)
            fingerprint=bank.fingerprint();arrays,counts=fit(bank,name)
            if (not bank.completed or bank.verified_views!=len(frame) or counts['games']!=len(frame)
                    or counts['positions']!=int(frame.n_positions.sum())):
                raise ValueError('Frozen normalization did not consume all source-training views')
            if code!=_code(root) or file_sha256(config_path)!=config_sha:
                raise ValueError('Normalization implementation or settings changed while fitting')
            pending.mkdir(exist_ok=False)
            target=pending/'normalization.npz'
            with target.open('xb') as handle:np.savez(handle,**arrays);handle.flush();os.fsync(handle.fileno())
            source=dict(schema=SCHEMA,asset_name=name,data_origin=POLICY,complete=True,
                source_selection_verified=True,source_binding=settings['source_binding'],
                fit_config=dict(path=config_path.relative_to(root).as_posix(),sha256=config_sha),
                feature_fingerprint=fingerprint,counts=counts,all_reader_views_verified=True,
                historical_feature_values_read=True,historical_statistics_loaded=False,historical_checkpoints_loaded=False,
                fresh_sgf_extraction=False,source_code_sha256=code,
                runtime=dict(python=platform.python_version(),numpy=np.__version__))
            manifest=pending/'source_manifest.json';manifest.write_text(json.dumps(source,indent=2)+'\n',encoding='utf8')
            receipt=dict(passed=True,complete=True,asset_name=name,data_origin=POLICY,data_policy=POLICY,
                acceptance_eligible=True,full_input_provenance_bound=True,source_selection_verified=True,
                historical_feature_values_read=True,historical_checkpoints_loaded=False,historical_statistics_loaded=False,
                fresh_sgf_extraction=False,source_manifest=(out/'source_manifest.json').relative_to(root).as_posix(),
                source_manifest_sha256=file_sha256(manifest),output_sha256=file_sha256(target),
                source_code_sha256=code,counts=counts,verified_reader_views=bank.verified_views,capacity=capacity,gpu=False)
            (pending/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf8')
            for path in pending.iterdir():
                with path.open('r+b') as handle:os.fsync(handle.fileno())
            pending.rename(out)
    return receipt


def audit_inputs(manifest,*,root=PROJECT_ROOT):
    root=Path(root).resolve();path=Path(manifest).resolve();path.relative_to(root/'models/retrained/frozen_library')
    source=json.loads(path.read_bytes());name=source.get('asset_name')
    if (source.get('schema')!=SCHEMA or name not in RECIPES or source.get('data_origin')!=POLICY
            or any(source.get(key) is not True for key in ('complete','source_selection_verified','all_reader_views_verified','historical_feature_values_read'))
            or any(source.get(key) is not False for key in ('historical_statistics_loaded','historical_checkpoints_loaded','fresh_sgf_extraction'))
            or source.get('source_code_sha256')!=_code(root)):
        raise ValueError('Frozen-library normalization provenance or implementation differs')
    config=checked_record(source['fit_config'],root=root)
    _,settings,frame=_inputs(name,config.relative_to(root),root)
    if settings['source_binding']!=source['source_binding']:raise ValueError('Frozen source roster binding differs')
    with FrozenNormalizerBank(frame,name,root=root) as bank:
        if bank.fingerprint()!=source['feature_fingerprint']:raise ValueError('Frozen primary-library source fingerprint differs')
        if (source['counts']['games']!=len(frame) or source['counts']['positions']!=int(frame.n_positions.sum())
                or source['counts']['input_dtype']!=str(bank.dtype) or source['counts']['accumulation_dtype']!='float64'):
            raise ValueError('Frozen fitted source counts or precision differ')
        for shard in bank.shards:bank.verify_shard(shard)
    return dict(passed=True,asset_name=name,data_origin=POLICY,manifest_sha256=file_sha256(path),
        source_selection_verified=True,full_input_provenance_bound=True)


def rebuild(name,output,config=CONFIG,*,root=PROJECT_ROOT):
    from .registry import register
    root=Path(root).resolve();out=project_path(output,root=root,must_exist=False)
    if not out.exists():run(name,output,config,root=root)
    else:
        source=json.loads((out/'source_manifest.json').read_bytes())
        if source.get('asset_name')!=name or checked_record(source['fit_config'],root=root)!=project_path(config,root=root):
            raise ValueError('Existing frozen normalization output differs; preserve the completed run')
    return register(name,(out/'normalization.npz').relative_to(root),(out/'receipt.json').relative_to(root),root=root,data_policy=POLICY)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--asset',required=True,choices=sorted(RECIPES));parser.add_argument('--config',default=CONFIG)
    parser.add_argument('--output');parser.add_argument('--execute',action='store_true');args=parser.parse_args()
    if args.execute:
        output=args.output or 'models/retrained/frozen_library/'+args.asset
        print(rebuild(args.asset,output,args.config))
    else:print(json.dumps(preflight(args.asset,args.config),indent=2))


if __name__=='__main__':main()
