"""Fit new source-subspace statistics from verified frozen per-game feature blocks."""
import argparse
import json
import os
from pathlib import Path
import platform
import time

from filelock import FileLock
import numpy as np
import psutil
from threadpoolctl import threadpool_info,threadpool_limits

from .. import PROJECT_ROOT
from ..features.index import file_sha256
from ..modeling.frozen_game_aggregate_bank import FrozenGameAggregateBank,POLICY
from ..storage import require_capacity
from .portability import checked_record
from .source_subspaces import summarize

SCHEMA='frozen-game-source-subspace.v1'
CONFIG='models/training/frozen_source_subspaces.json'
BLOCKS={'early_late':'EL_all','mean':'M_all','sampled_distribution':'MS'}
NAMES={f'source_subspace_{family}_{suffix}':(family,block) for family in ('human','standard') for suffix,block in BLOCKS.items()}


def _code(root):
    names=['tools/training/frozen_source_subspaces.py','tools/modeling/frozen_game_aggregate_bank.py',
        'tools/features/aggregate_archive_inputs.py','tools/features/game_aggregates.py',
        'tools/training/source_subspaces.py','tools/modeling/bayesian/lda.py',
        'tools/features/extract.py','tools/features/index.py','tools/features/shard_arrays.py']
    return {n:file_sha256(root/n) for n in names}


def _inputs(name,root):
    family,block=NAMES[name];path=root/CONFIG;spec=json.loads(path.read_bytes())
    if spec.get('schema')!='frozen-source-subspaces.v1' or spec.get('data_policy')!=POLICY:
        raise ValueError('Explicit frozen source statistics settings required')
    intake=checked_record(spec['families'][family]['intake'],root=root)
    return path,intake,family,block


def preflight(name,*,root=PROJECT_ROOT):
    root=Path(root).resolve();config,intake,family,block=_inputs(name,root)
    with FrozenGameAggregateBank(intake,root=root,data_policy=POLICY) as bank:
        n,d=bank.matrix(block).shape;classes=int(bank.frame.player_id.nunique())
        if not 0<classes<n:raise ValueError('Repeated source-training identities required')
        return dict(ready=True,name=name,family=family,block=block,games=n,classes=classes,width=d,
            data_policy=POLICY,planned_disk_peak_bytes=16*d*d+classes*128+2**20,
            planned_memory_bytes=32*d*d+24*8192*d+8*classes*d,
            full_values_file_written=False,gpu=False,model_weights_loaded=False)


def run(name,*,root=PROJECT_ROOT):
    root=Path(root).resolve();report=preflight(name,root=root);config,intake,family,block=_inputs(name,root)
    out=root/'models/retrained/frozen_library'/name;pending=out.with_name(out.name+'.pending')
    if out.exists() or pending.exists():raise FileExistsError('Existing completed or unfinished source statistics retained')
    out.parent.mkdir(parents=True,exist_ok=True)
    with FileLock(str(out)+'.lock',timeout=0):
        if out.exists() or pending.exists():raise FileExistsError(out)
        with FrozenGameAggregateBank(intake,root=root,data_policy=POLICY) as bank:
            fingerprint=bank.audit();code=_code(root);config_sha=file_sha256(config)
            capacity=require_capacity(root/'_features',report['planned_disk_peak_bytes'],reserve_gib=12,margin_gib=.25)
            available=psutil.virtual_memory().available
            if available<report['planned_memory_bytes']+4*2**30:raise MemoryError('Source fit must preserve 4 GiB available RAM')
            labels=bank.frame.player_id.to_numpy(str);started=time.monotonic()
            with threadpool_limits(limits=1):
                runtime=dict(python=platform.python_version(),numpy=str(np.__version__),device='cpu',blas_threads=1,
                    threadpools=[{k:v for k,v in p.items() if k!='filepath'} for p in threadpool_info()])
                statistics=summarize(bank.matrix(block),labels)
            seconds=time.monotonic()-started
            if bank.audit()!=fingerprint or _code(root)!=code or file_sha256(config)!=config_sha:
                raise ValueError('Source inputs or fit code changed during reduction')
            pending.mkdir(exist_ok=False)
            target=pending/'statistics.npz'
            with target.open('xb') as handle:np.savez(handle,**statistics);handle.flush();os.fsync(handle.fileno())
            source=dict(schema=SCHEMA,space=name,data_origin=POLICY,complete=True,family=family,block=block,
                config=dict(path=CONFIG,sha256=config_sha),intake=dict(path=intake.relative_to(root).as_posix(),sha256=file_sha256(intake)),
                feature_fingerprint=fingerprint,fit_source_sha256=code,games=report['games'],classes=report['classes'],width=report['width'],
                reduction_block=8192,normalization='FP64 population column std + 1e-6',runtime=runtime,
                roster_generation_rebuilt=bank.spec.get('provenance',{}).get('original_roster_generation_rebuilt',False),
                output_sha256=file_sha256(target))
            manifest=pending/'source_manifest.json';manifest.write_text(json.dumps(source,indent=2)+'\n',encoding='utf8')
            receipt=dict(passed=True,complete=True,space=name,data_origin=POLICY,data_policy=POLICY,acceptance_eligible=True,
                full_input_provenance_bound=True,source_selection_verified=True,historical_feature_values_read=True,
                historical_statistics_loaded=False,historical_checkpoints_loaded=False,fresh_sgf_extraction=False,
                source_manifest=(out/'source_manifest.json').relative_to(root).as_posix(),source_manifest_sha256=file_sha256(manifest),
                output_sha256=source['output_sha256'],roster_generation_rebuilt=source['roster_generation_rebuilt'],
                games=report['games'],classes=report['classes'],seconds=seconds,capacity=capacity,
                memory_available_before_bytes=available,planned_memory_bytes=report['planned_memory_bytes'],gpu=False)
            (pending/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf8')
            for path in pending.iterdir():
                with path.open('r+b') as handle:os.fsync(handle.fileno())
            pending.rename(out)
    return receipt


def audit_inputs(manifest,*,root=PROJECT_ROOT):
    root=Path(root).resolve();manifest=Path(manifest).resolve();spec=json.loads(manifest.read_bytes());name=spec.get('space')
    if name not in NAMES:raise ValueError('Unknown source subspace family')
    out=root/'models/retrained/frozen_library'/name;config,intake,family,block=_inputs(name,root)
    if (manifest!=out/'source_manifest.json' or spec.get('schema')!=SCHEMA or spec.get('data_origin')!=POLICY
            or spec.get('complete') is not True or spec.get('family')!=family or spec.get('block')!=block
            or spec.get('reduction_block')!=8192 or spec.get('normalization')!='FP64 population column std + 1e-6'
            or spec.get('fit_source_sha256')!=_code(root) or checked_record(spec['config'],root=root)!=config
            or checked_record(spec['intake'],root=root)!=intake):
        raise ValueError('Frozen source subspace provenance differs')
    with FrozenGameAggregateBank(intake,root=root,data_policy=POLICY) as bank:
        if bank.audit()!=spec['feature_fingerprint']:raise ValueError('Source aggregate fingerprint differs')
        ids=np.unique(bank.frame.player_id.to_numpy(str));n=len(bank.frame);d=bank.matrix(block).shape[1]
        if (spec['games'],spec['classes'],spec['width'])!=(n,len(ids),d):raise ValueError('Source fit extent differs')
    target=out/'statistics.npz'
    if file_sha256(target)!=spec['output_sha256']:raise ValueError('New source subspace output SHA differs')
    with np.load(target,allow_pickle=False) as z:
        expected={'schema_version','mu','sd','n','classes','sum_z','within_numerator','between_numerator','source_player_ids'}
        if (set(z.files)!=expected or str(z['schema_version'])!='source-subspace-statistics.v1'
                or int(z['n'])!=n or int(z['classes'])!=len(ids) or not np.array_equal(z['source_player_ids'],ids)):
            raise ValueError('New source subspace schema or labels differ')
        for key in ('mu','sd','sum_z','within_numerator','between_numerator'):
            shape=(d,d) if key.endswith('numerator') else (d,)
            if z[key].shape!=shape or z[key].dtype!=np.float64 or not np.isfinite(z[key]).all():
                raise ValueError('New source subspace numeric layout differs')
        if np.any(z['sd']<=0):raise ValueError('Source subspace scale must be positive')
    return dict(passed=True,space=name,data_origin=POLICY,statistics_path=target.relative_to(root).as_posix(),games=n,classes=len(ids))


def rebuild(name,*,root=PROJECT_ROOT):
    from .registry import register
    root=Path(root).resolve();out=root/'models/retrained/frozen_library'/name
    if not out.exists():run(name,root=root)
    return register(name,(out/'statistics.npz').relative_to(root),(out/'receipt.json').relative_to(root),root=root,data_policy=POLICY)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--asset',choices=sorted(NAMES),required=True)
    parser.add_argument('--execute',action='store_true');args=parser.parse_args()
    print(rebuild(args.asset) if args.execute else json.dumps(preflight(args.asset),indent=2))


if __name__=='__main__':main()
