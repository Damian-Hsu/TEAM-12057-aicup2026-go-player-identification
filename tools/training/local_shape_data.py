"""Fit source-only local-shape vocabularies and vectors from raw training SGFs."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import inspect
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import time

import numpy as np

from .. import PROJECT_ROOT
from ..features.index import file_sha256
from ..modeling.bayesian import local_shapes
from ..modeling.statistical_components import dense_features
from ..preprocessing.rosters.source_sgfs import bind_raw
from ..storage import require_capacity
from . import geometric_behavior
from .portability import checked_record,project_path

SPACE='source_subspace_local_shapes'
SETTINGS='models/training/local_shapes.json'


def feature_code():
    return dict(tokens_sha256=file_sha256(Path(local_shapes.__file__)),
        dense_features_sha256=hashlib.sha256(inspect.getsource(dense_features).encode()).hexdigest(),
        vocabulary_sha256=hashlib.sha256(inspect.getsource(vocabulary).encode()).hexdigest())


def vocabulary(tokens,size=512):
    frequency=np.zeros(local_shapes.WIDTH,np.int64)
    for row in tokens:
        frequency[np.unique(row)]+=1
    return np.lexsort((np.arange(len(frequency)),-frequency))[:size]


def _tokens(pair):
    return local_shapes.game_tokens(*pair)


def plan(config,*,smoke_players=None,games_per_player=8,workers=1,root=PROJECT_ROOT):
    if not 1<=workers<=4:
        raise ValueError('CPU workers must be between one and four')
    root=Path(root).resolve()
    settings_path=project_path(SETTINGS,root=root)
    settings=json.loads(settings_path.read_text(encoding='utf8'))
    if (settings['schema']!='local-shape-source.v1' or settings['patch_sizes']!=[3,5]
            or settings['vocabulary_size']!=512 or settings['feature_code']!=feature_code()):
        raise ValueError('Local-shape recipe differs from the pinned implementation')
    report=geometric_behavior.plan(config,smoke_players=smoke_players,
        games_per_player=games_per_player,root=root)
    if report['ready']:
        report.update(width=1024,feature_code=feature_code(),
            recipe=dict(path=SETTINGS,sha256=file_sha256(settings_path)),
            feature_matrix_bytes=report['games']*1024*4,
            planned_disk_peak_bytes=report['games']*(1024*4+512)+8*2**20,
            planned_memory_bytes=report['planned_memory_bytes']+workers*512*2**20+report['games']*4096,
            workers=workers)
    return report


def prepare(config,*,output,smoke_players=None,games_per_player=8,workers=1,root=PROJECT_ROOT):
    root=Path(root).resolve()
    p=plan(config,smoke_players=smoke_players,games_per_player=games_per_player,workers=workers,root=root)
    if not p['ready']:
        raise FileNotFoundError('Missing source-training membership')
    out=project_path(output,root=root,must_exist=False)
    if not (out.is_relative_to(root/'_features/inference') or out.is_relative_to(root/'_features/audits')):
        raise ValueError('Source aggregates belong under inference or audits')
    pending=out.with_name(out.name+'.pending')
    if out.exists() or pending.exists():
        raise FileExistsError(out if out.exists() else pending)
    report={key:value for key,value in p.items() if not key.startswith('_')}
    report['capacity']=require_capacity(root/'_features',p['planned_disk_peak_bytes'])
    started=time.monotonic()
    bound=bind_raw(p['_rows'],p['_paths'],root)
    report['raw_binding_seconds']=time.monotonic()-started
    pairs=list(zip(bound.sgf_content,bound.color))
    started=time.monotonic()
    if workers==1:
        tokens=list(map(_tokens,pairs))
    else:
        with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('spawn')) as pool:
            tokens=list(pool.map(_tokens,pairs,chunksize=32))
    report['token_seconds']=time.monotonic()-started
    pending.mkdir(parents=True,exist_ok=False)
    vocabularies=[vocabulary([row[j] for row in tokens]) for j in range(2)]
    values=np.concatenate([dense_features([row[j] for row in tokens],v) for j,v in enumerate(vocabularies)],axis=1)
    np.save(pending/'values.npy',values,allow_pickle=False)
    for side,v in zip((3,5),vocabularies):
        np.save(pending/f'shape{side}_vocabulary.npy',v,allow_pickle=False)
    np.savez(pending/'layout.npz',role=np.array('source_training'),labels=bound.player_id.to_numpy(dtype=str),
        training=np.arange(len(bound)))
    bound.drop(columns='sgf_content').to_parquet(pending/'source_rows.parquet',index=False)
    names=('values.npy','layout.npz','source_rows.parquet','shape3_vocabulary.npy','shape5_vocabulary.npy')
    files={name:dict(path=name,sha256=file_sha256(pending/name),bytes=(pending/name).stat().st_size) for name in names}
    report.update(schema='raw-sgf-source-aggregates.v1',complete=not p['smoke_only'],space=SPACE,
        data_origin='raw_sgf_project',raw_sources=p['_raw_sources'],files=files,
        source_config=dict(path=project_path(config,root=root).relative_to(root).as_posix(),sha256=p['config_sha256']),
        source_code_sha256=file_sha256(Path(__file__)),extraction_started=True,acceptance_eligible=False)
    (pending/'manifest.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
    fit=dict(source_manifest=dict(path=(out/'manifest.json').relative_to(root).as_posix(),sha256=file_sha256(pending/'manifest.json')),
        spaces={SPACE:dict(inputs={name:dict(path=(out/filename).relative_to(root).as_posix(),sha256=files[filename]['sha256'])
            for name,filename in [('values','values.npy'),('layout','layout.npz')]})})
    (pending/'fit_settings.json').write_text(json.dumps(fit,indent=2)+'\n',encoding='utf8')
    for path in pending.iterdir():
        with path.open('r+b') as handle:
            os.fsync(handle.fileno())
    pending.rename(out)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='_features/recovery/rosters/geometric_behavior_full_delivery.json')
    parser.add_argument('--output',default='_features/inference/source_training/local_shapes')
    parser.add_argument('--smoke-players',type=int)
    parser.add_argument('--workers',type=int,default=1)
    parser.add_argument('--execute',action='store_true')
    args=parser.parse_args()
    result=(prepare(args.config,output=args.output,smoke_players=args.smoke_players,workers=args.workers) if args.execute
        else plan(args.config,smoke_players=args.smoke_players,workers=args.workers))
    print(json.dumps({k:v for k,v in result.items() if not k.startswith('_')},indent=2))


if __name__=='__main__':
    main()
