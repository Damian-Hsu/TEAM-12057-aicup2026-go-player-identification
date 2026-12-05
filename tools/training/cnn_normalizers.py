"""Fit the source CNN normalizers with their original reductions."""
import argparse
import json
import os
from pathlib import Path

import numpy as np

from .. import PROJECT_ROOT
from ..features.index import file_sha256
from ..storage import require_capacity
from .portability import project_path

CONFIG='models/training/cnn_normalizers.json'


def fit(games,name,*,width=768):
    if name not in {'human_normalizer','standard_normalizer'}:
        raise ValueError('Unknown CNN normalization recipe: '+name)
    human=name=='human_normalizer'
    dtype=np.dtype('float16' if human else 'float32')
    total=np.zeros(width,np.float64);square=np.zeros_like(total);positions=0;count=0
    buffer=np.empty((32768,width),dtype) if human else None
    used=0

    def consume(x):
        nonlocal positions
        block=x.astype(np.float64)
        total[:]+=block.sum(0)
        square[:]+=np.square(block).sum(0)
        positions+=len(block)

    for value in games:
        x=np.asarray(value)
        if x.ndim!=2 or x.shape[1]!=width or x.dtype!=dtype or not np.isfinite(x).all():
            raise ValueError('CNN normalizer requires finite ordered raw games with the original width and precision')
        count+=1
        if human:
            start=0
            while start<len(x):
                size=min(len(x)-start,len(buffer)-used)
                buffer[used:used+size]=x[start:start+size];used+=size;start+=size
                if used==len(buffer):
                    consume(buffer);used=0
        else:
            total+=x.sum(0,dtype=np.float64)
            square+=np.square(x,dtype=np.float64).sum(0)
            positions+=len(x)
    if human and used:
        consume(buffer[:used])
    if not positions:
        raise ValueError('CNN normalization requires nonempty source-training positions')
    average=total/positions
    variance=np.maximum(square/positions-average**2,1e-12 if human else 0)
    scale=np.sqrt(variance) if human else np.maximum(np.sqrt(variance),1e-4)
    arrays=dict(mean=average.astype(np.float32),std=scale.astype(np.float32))
    if not human:
        arrays['positions']=np.array(positions,np.int64)
    if not all(np.isfinite(x).all() for x in arrays.values()):
        raise FloatingPointError('Nonfinite source CNN normalization')
    return arrays,dict(games=count,positions=positions,input_dtype=str(dtype),accumulation_dtype='float64')


def preflight(config=CONFIG,*,root=PROJECT_ROOT):
    root=Path(root).resolve();path=project_path(config,root=root)
    settings=json.loads(path.read_text(encoding='utf8'))
    if settings['schema']!='cnn-normalizer-recipes.v1':
        raise ValueError('Unknown CNN normalization contract')
    expected={
        'human_normalizer':dict(input_dtype='float16',width=768,accumulation='global_ordered_chunks',
            chunk_rows=32768,variance_floor=1e-12,std_floor=None),
        'standard_normalizer':dict(input_dtype='float32',width=768,accumulation='ordered_games',
            chunk_rows=None,variance_floor=0.0,std_floor=1e-4)}
    if set(settings['recipes'])!=set(expected):
        raise ValueError('Both distinct CNN normalization recipes are required')
    for name,fields in expected.items():
        if any(settings['recipes'][name][key]!=value for key,value in fields.items()):
            raise ValueError('CNN normalization settings differ from the verified formula: '+name)
    source={}
    banks={}
    if settings.get('source_binding'):
        from .cnn_normalizer_bank import bound_frames,preflight as bank_preflight
        source,frames=bound_frames(settings['source_binding'],root=root)
        banks={name:bank_preflight(frame,name,root=root) for name,frame in frames.items()}
    blockers=[] if source else ['Bind ordered regenerated source rosters to independently extracted raw feature recipes']
    blockers.extend(name+': fresh primary-index coverage or source receipts are incomplete'
                    for name,bank in banks.items() if not bank['ready'])
    return dict(ready=bool(source) and not blockers,formula_contract_verified=True,source_selection_bound=bool(source),
        source_binding_proof=source,
        config_sha256=file_sha256(path),recipes=settings['recipes'],fresh_banks=banks,
        blockers=blockers,
        full_fit_started=False,acceptance_eligible=False,gpu=False)


def smoke(output,config=CONFIG,*,root=PROJECT_ROOT):
    root=Path(root).resolve();out=project_path(output,root=root,must_exist=False)
    contract=preflight(config,root=root)
    out.relative_to(root/'models/retrained/smoke')
    pending=out.with_name(out.name+'.pending')
    if out.exists() or pending.exists():
        raise FileExistsError(out if out.exists() else pending)
    capacity=require_capacity(root/'_features',2*2**20)
    rng=np.random.default_rng(20261129)
    games=[rng.normal(size=(length,768)).astype(np.float32) for length in (17000,16000,31)]
    for x in games:
        x[:,0]=3
    pending.mkdir(parents=True,exist_ok=False)
    fitted={}
    for name in ('human_normalizer','standard_normalizer'):
        values=[x.astype(np.float16) for x in games] if name=='human_normalizer' else games
        arrays,counts=fit(values,name)
        path=pending/(name+'.npz');np.savez(path,**arrays)
        fitted[name]=dict(**counts,sha256=file_sha256(path),first_column_std=float(arrays['std'][0]))
    receipt=dict(passed=True,complete=True,synthetic_smoke=True,seed=20261129,capacity=capacity,
        config_sha256=contract['config_sha256'],
        source_code_sha256=file_sha256(Path(__file__)),fitted=fitted,acceptance_eligible=False,
        historical_checkpoints_loaded=False,historical_statistics_loaded=False,gpu=False)
    (pending/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf8')
    for path in pending.iterdir():
        with path.open('r+b') as handle:
            os.fsync(handle.fileno())
    pending.rename(out)
    return receipt


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default=CONFIG)
    parser.add_argument('--synthetic-smoke',action='store_true')
    parser.add_argument('--output')
    parser.add_argument('--asset',choices=['human_normalizer','standard_normalizer'])
    parser.add_argument('--execute',action='store_true')
    args=parser.parse_args()
    if args.execute:
        if not args.asset or not args.output or args.synthetic_smoke:
            parser.error('--execute requires --asset and a formal --output; it cannot be combined with --synthetic-smoke')
        from .cnn_normalizer_run import rebuild
        print(rebuild(args.asset,args.output,args.config))
        return
    if args.asset:
        parser.error('--asset requires --execute')
    if args.synthetic_smoke and not args.output:
        parser.error('--synthetic-smoke requires a new --output under models/retrained/smoke')
    print(json.dumps(smoke(args.output,args.config) if args.synthetic_smoke else preflight(args.config),indent=2))


if __name__=='__main__':
    main()
