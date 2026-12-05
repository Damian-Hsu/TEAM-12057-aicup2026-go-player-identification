"""Publish and audit source CNN normalizers fitted only from fresh indexed games."""
import json
import os
import platform
from pathlib import Path

from filelock import FileLock
import numpy as np

from .. import PROJECT_ROOT
from ..features.index import file_sha256
from ..features.provenance import validate_indexed
from ..storage import require_capacity
from .cnn_normalizer_bank import FreshNormalizerBank,bound_frames,RECIPES
from .cnn_normalizers import CONFIG,fit,preflight
from .portability import project_path,checked_record,comparison_output

SCHEMA='raw-sgf-cnn-normalizer-inputs.v1'
CODE=('cnn_normalizer_run.py','cnn_normalizers.py','cnn_normalizer_bank.py','cnn_normalizer_inputs.py')


def _code(root):
    return {'tools/training/'+name:file_sha256(root/'tools/training'/name) for name in CODE}


def _fingerprint(bank):
    return dict(summary=bank.summary,shards=[dict(path=path,sha256=digest,fresh_receipt_sha256=receipt)
        for path,digest,receipt in sorted(bank.shards.values())])


def _inputs(config,name,root):
    report=preflight(config,root=root)
    if name not in RECIPES:
        raise ValueError('Unknown source CNN normalizer')
    if not report.get('source_selection_bound') or not report['fresh_banks'][name]['ready']:
        raise ValueError('Fresh CNN normalization inputs are incomplete: '+json.dumps(report.get('fresh_banks',{}),sort_keys=True))
    path=project_path(config,root=root);settings=json.loads(path.read_bytes())
    proof,frames=bound_frames(settings['source_binding'],root=root)
    return report,settings,proof,frames[name],path


def run(name,output,config=CONFIG,*,root=PROJECT_ROOT):
    root=Path(root).resolve()
    out=project_path(output,root=root,must_exist=False);out.relative_to(root/'models/retrained')
    if comparison_output(out,root=root) or any(out.is_relative_to(root/'models/retrained'/part) for part in ('smoke','comparison')):
        raise ValueError('Formal CNN normalization output must be separate from smoke/comparison runs')
    pending=out.with_name(out.name+'.pending')
    if out.exists() or pending.exists():
        raise FileExistsError(out if out.exists() else pending)
    report,settings,_,frame,config_path=_inputs(config,name,root)
    code=_code(root)
    capacity=require_capacity(root/'_features',4*2**20)
    out.parent.mkdir(parents=True,exist_ok=True)
    with FileLock(str(out)+'.lock',timeout=0):
        if out.exists() or pending.exists():
            raise FileExistsError(out if out.exists() else pending)
        with FreshNormalizerBank(frame,name,root=root) as bank:
            fingerprint=_fingerprint(bank)
            arrays,counts=fit(bank,name)
            if (not bank.completed or counts['games']!=bank.summary['games']
                    or counts['positions']!=bank.summary['positions']):
                raise ValueError('Source normalization did not consume the complete training roster')
        if _code(root)!=code or file_sha256(config_path)!=report['config_sha256']:
            raise ValueError('CNN normalization implementation or settings changed during fitting')
        pending.mkdir(exist_ok=False)
        target=pending/'normalization.npz'
        with target.open('xb') as handle:
            np.savez(handle,**arrays);handle.flush();os.fsync(handle.fileno())
        manifest=dict(schema=SCHEMA,asset_name=name,data_origin='raw_sgf_project',complete=True,
            source_selection_verified=True,source_binding=settings['source_binding'],
            fit_config=dict(path=config_path.relative_to(root).as_posix(),sha256=file_sha256(config_path)),
            source_fingerprint=fingerprint,counts=counts,feature_values_verified=True,
            historical_feature_values_read=False,historical_statistics_loaded=False,historical_checkpoints_loaded=False,
            source_code_sha256=code,runtime=dict(python=platform.python_version(),numpy=np.__version__))
        source_path=pending/'source_manifest.json'
        source_path.write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf8')
        receipt=dict(passed=True,complete=True,asset_name=name,data_origin='raw_sgf_project',
            acceptance_eligible=True,full_input_provenance_bound=True,source_selection_verified=True,
            historical_checkpoints_loaded=False,historical_statistics_loaded=False,
            source_manifest=(out/'source_manifest.json').relative_to(root).as_posix(),
            source_manifest_sha256=file_sha256(source_path),output_sha256=file_sha256(target),
            source_code_sha256=manifest['source_code_sha256'],counts=counts,capacity=capacity,
            planned_disk_peak_bytes=4*2**20,gpu=False)
        (pending/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf8')
        for path in pending.iterdir():
            with path.open('r+b') as handle:os.fsync(handle.fileno())
        pending.rename(out)
    return receipt


def audit_inputs(manifest,*,root=PROJECT_ROOT):
    root=Path(root).resolve();path=Path(manifest).resolve();path.relative_to(root/'models/retrained')
    spec=json.loads(path.read_bytes());name=spec.get('asset_name')
    if (spec.get('schema')!=SCHEMA or name not in RECIPES or spec.get('data_origin')!='raw_sgf_project'
            or any(spec.get(flag) is not True for flag in ('complete','source_selection_verified','feature_values_verified'))
            or any(spec.get(flag) is not False for flag in ('historical_feature_values_read','historical_statistics_loaded','historical_checkpoints_loaded'))
            or spec.get('source_code_sha256')!=_code(root)):
        raise ValueError('CNN normalization source contract or implementation differs')
    config=checked_record(spec['fit_config'],root=root)
    _,settings,_,frame,_=_inputs(config.relative_to(root),name,root)
    if settings['source_binding']!=spec['source_binding']:
        raise ValueError('CNN normalization source binding differs')
    with FreshNormalizerBank(frame,name,root=root) as bank:
        if _fingerprint(bank)!=spec['source_fingerprint']:
            raise ValueError('CNN normalization primary source fingerprint differs')
        counts=spec['counts']
        if (counts['games']!=len(frame) or counts['positions']!=int(frame.n_positions.sum())
                or counts['input_dtype']!=bank.summary['input_dtype'] or counts['accumulation_dtype']!='float64'):
            raise ValueError('CNN normalization fitted counts or precision differ')
        for shard in bank.shards:
            validate_indexed(bank.reader.index,shard,root/'_features',root=root,cache=bank.reader._fresh_dependencies)
    return dict(passed=True,manifest_sha256=file_sha256(path),asset_name=name,
        data_origin='raw_sgf_project',source_selection_verified=True,full_input_provenance_bound=True)


def rebuild(name,output,config=CONFIG,*,root=PROJECT_ROOT):
    from .registry import register
    root=Path(root).resolve();out=project_path(output,root=root,must_exist=False)
    if not out.exists():
        run(name,output,config,root=root)
    else:
        source=json.loads((out/'source_manifest.json').read_bytes())
        expected=project_path(config,root=root)
        if source.get('asset_name')!=name or checked_record(source['fit_config'],root=root)!=expected:
            raise ValueError('Existing CNN normalization output differs from the requested family/settings')
    return register(name,(out/'normalization.npz').relative_to(root),
        (out/'receipt.json').relative_to(root),root=root)
