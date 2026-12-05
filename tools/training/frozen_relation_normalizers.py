"""Fit relation normalization from canonical gradient games in the frozen primary library."""
import argparse
import hashlib
import json
import os
import platform
from pathlib import Path
import time

from filelock import FileLock
import numpy as np

from .. import PROJECT_ROOT
from ..features.index import file_sha256
from ..modeling.frozen_relation_source_bank import FrozenRelationSourceBank,POLICY,preflight as bank_preflight
from ..storage import require_capacity
from .portability import checked_record,comparison_output,project_path

SCHEMA='frozen-relation-normalizer-inputs.v1'
NAMES={'relation_auxiliary_normalizer','relation_main_normalizer'}
FORMULA='FP64 sum/squares over every gradient row in native order, variance floor 1e-10, sqrt then FP32'
READER=dict(mode='ram_deflate_checkpoints',checkpoint_budget_bytes=1342177280,checkpoint_interval_bytes=2097152)


def _config(name,root):
    if name not in NAMES:raise ValueError('Unknown relation normalizer asset')
    path=project_path('models/training/'+name.removesuffix('_normalizer')+'.json',root=root)
    cfg=json.loads(path.read_bytes())
    if cfg.get('normalizer')!=FORMULA:raise ValueError('Original relation normalizer reduction required')
    return path,cfg


def _fingerprint(bank):
    return dict(input_pins=bank.pins,sources=bank.sources,extractors=bank.extractors,counts=bank.summary['counts'])


def _code(root):
    return file_sha256(project_path('tools/training/frozen_relation_normalizers.py',root=root))


def preflight(name,*,root=PROJECT_ROOT):
    root=Path(root).resolve();config,cfg=_config(name,root)
    report=bank_preflight(config.relative_to(root),data_policy=POLICY,root=root)
    return dict(report,asset_name=name,fit_games=cfg['expected_source']['gradient_games'],
        fit_positions=cfg['expected_source']['normalizer_positions'],formula=FORMULA,
        reader=READER,planned_output_peak_bytes=4*2**20,new_statistics_fitted=False)


def fit(bank,expected):
    keys=bank.frame.loc[bank.frame.hs_role.eq('gradient'),'key'].tolist()
    if len(keys)!=expected['gradient_games']:raise ValueError('Relation gradient scope differs')
    observed=[];positions=0;original=bank.game
    def read(key):
        nonlocal positions
        result=original(key);observed.append(key);positions+=len(result[0])
        if len(observed)%5000==0:print('relation normalizer',len(observed),'/',len(keys),'gradient games',flush=True)
        return result
    bank.game=read
    try:mu,sd=bank.normalizer(keys)
    finally:bank.game=original
    if observed!=keys or positions!=expected['normalizer_positions']:
        raise ValueError('Relation normalizer did not consume its full ordered gradient scope')
    if any(x.shape!=(768,) or x.dtype!=np.float32 or not np.isfinite(x).all() for x in (mu,sd)) or np.any(sd<=0):
        raise ValueError('Invalid newly fitted relation normalization')
    counts=dict(games=len(keys),positions=positions,input_dtype='float16',accumulation_dtype='float64',output_dtype='float32',
        ordered_gradient_keys_sha256=hashlib.sha256(json.dumps(keys,separators=(',',':')).encode()).hexdigest())
    return dict(mu=mu,sd=sd),counts


def run(name,*,root=PROJECT_ROOT):
    root=Path(root).resolve();config,cfg=_config(name,root)
    out=root/'models/retrained/frozen_library'/name;pending=out.with_name(out.name+'.pending')
    if comparison_output(out,root=root):raise ValueError('Relation normalization cannot publish comparison outputs')
    if out.exists() or pending.exists():raise FileExistsError(out if out.exists() else pending)
    with FrozenRelationSourceBank(config.relative_to(root),data_policy=POLICY,root=root,reader=READER) as bank:
        capacity=require_capacity(root/'_features',4*2**20,reserve_gib=12,margin_gib=.25)
        code=_code(root);fingerprint=_fingerprint(bank);config_sha=file_sha256(config)
        out.parent.mkdir(parents=True,exist_ok=True)
        with FileLock(str(out)+'.lock',timeout=0):
            if out.exists() or pending.exists():raise FileExistsError(out if out.exists() else pending)
            started=time.perf_counter();arrays,counts=fit(bank,cfg['expected_source']);seconds=time.perf_counter()-started
            if _code(root)!=code or file_sha256(config)!=config_sha:raise ValueError('Relation normalization settings changed during fit')
            for reference,sha in bank.pins.items():
                if '/' in reference and file_sha256(project_path(reference,root=root))!=sha:
                    raise ValueError('Relation normalization source input changed during fit')
            pending.mkdir(exist_ok=False)
            target=pending/'normalization.npz'
            with target.open('xb') as handle:np.savez(handle,**arrays);handle.flush();os.fsync(handle.fileno())
            source=dict(schema=SCHEMA,asset_name=name,data_origin=POLICY,complete=True,formula=FORMULA,
                config=dict(path=config.relative_to(root).as_posix(),sha256=config_sha),reader=READER,
                feature_fingerprint=fingerprint,counts=counts,all_gradient_views_verified=True,
                fit_source_sha256=code,normalization_sha256=file_sha256(target),
                runtime=dict(python=platform.python_version(),numpy=str(np.__version__),device='cpu'))
            manifest=pending/'source_manifest.json'
            manifest.write_text(json.dumps(source,indent=2)+'\n',encoding='utf8')
            receipt=dict(passed=True,complete=True,asset_name=name,data_origin=POLICY,data_policy=POLICY,
                acceptance_eligible=True,full_input_provenance_bound=True,source_selection_verified=True,
                historical_feature_values_read=True,historical_statistics_loaded=False,historical_checkpoints_loaded=False,
                fresh_sgf_extraction=False,source_manifest=(out/'source_manifest.json').relative_to(root).as_posix(),
                source_manifest_sha256=file_sha256(manifest),output_sha256=file_sha256(target),counts=counts,
                runtime=source['runtime'],seconds=seconds,capacity=capacity,gpu=False)
            (pending/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf8')
            for p in pending.iterdir():
                with p.open('r+b') as handle:os.fsync(handle.fileno())
            pending.rename(out)
    return receipt


def audit_inputs(manifest,*,root=PROJECT_ROOT):
    from .relation_reader_migration import same_normalizer_fit, same_reader_pins

    root=Path(root).resolve();manifest=Path(manifest).resolve();source=json.loads(manifest.read_bytes())
    name=source.get('asset_name');expected=root/'models/retrained/frozen_library'/str(name)
    recorded_fit=source['fit_source_sha256']
    fit_equivalent=recorded_fit==_code(root) or same_normalizer_fit(recorded_fit,root/'tools/training/frozen_relation_normalizers.py')
    if (source.get('schema')!=SCHEMA or name not in NAMES or manifest!=expected/'source_manifest.json'
            or source.get('data_origin')!=POLICY or source.get('complete') is not True
            or source.get('all_gradient_views_verified') is not True or source.get('formula')!=FORMULA
            or source.get('reader')!=READER or not fit_equivalent):
        raise ValueError('Frozen relation normalization provenance differs')
    config,cfg=_config(name,root)
    if checked_record(source['config'],root=root)!=config:raise ValueError('Relation normalization config differs')
    with FrozenRelationSourceBank(config.relative_to(root),data_policy=POLICY,root=root,reader=READER) as bank:
        current=_fingerprint(bank)
        recorded=dict(source['feature_fingerprint'])
        previous_pins=recorded.pop('input_pins')
        current_pins=current.pop('input_pins')
        if recorded!=current or not same_reader_pins(cfg['name'],previous_pins,current_pins,root=root):
            raise ValueError('Relation normalization library fingerprint differs')
        bank.audit();keys=bank.frame.loc[bank.frame.hs_role.eq('gradient'),'key'].tolist()
        counts=dict(games=len(keys),positions=cfg['expected_source']['normalizer_positions'],input_dtype='float16',
            accumulation_dtype='float64',output_dtype='float32',
            ordered_gradient_keys_sha256=hashlib.sha256(json.dumps(keys,separators=(',',':')).encode()).hexdigest())
        if source['counts']!=counts:raise ValueError('Relation normalization fit counts/order differ')
    target=expected/'normalization.npz'
    if file_sha256(target)!=source['normalization_sha256']:raise ValueError('Relation normalization output SHA differs')
    with np.load(target,allow_pickle=False) as z:
        if set(z.files)!={'mu','sd'} or any(z[k].shape!=(768,) or z[k].dtype!=np.float32 or not np.isfinite(z[k]).all() for k in z.files) or np.any(z['sd']<=0):
            raise ValueError('Relation normalization output layout differs')
    return dict(passed=True,asset_name=name,data_origin=POLICY,normalization_path=target.relative_to(root).as_posix(),
        counts=counts,source_selection_verified=True,full_input_provenance_bound=True,
        equivalent_reader_revision=previous_pins!=current_pins)


def rebuild(name,*,root=PROJECT_ROOT):
    from .registry import register
    root=Path(root).resolve();out=root/'models/retrained/frozen_library'/name
    if not out.exists():run(name,root=root)
    return register(name,(out/'normalization.npz').relative_to(root),(out/'receipt.json').relative_to(root),root=root,data_policy=POLICY)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--asset',required=True,choices=sorted(NAMES))
    p.add_argument('--execute',action='store_true');a=p.parse_args()
    print(rebuild(a.asset) if a.execute else json.dumps(preflight(a.asset),indent=2))


if __name__=='__main__':main()
