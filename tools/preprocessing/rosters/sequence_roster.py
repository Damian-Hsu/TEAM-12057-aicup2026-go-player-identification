"""Rebuild deep sequence-training rows and move indices without reading feature banks."""
import argparse
import json
import os
from pathlib import Path
import uuid

import numpy as np
import pandas as pd

from ... import PROJECT_ROOT
from ...features.index import file_sha256
from ...features.katago import own_turns
from ...storage import require_capacity
from ...training.portability import project_path
from .generate import checked_path
from .raw_catalog import source_plan
from .run_binding import bind as bind_run
from .selection import RANKS,extension_training_roles
from .source_sgfs import bind_raw


def training_rows(parent,selected,catalog):
    """Keep the base axis; append extra games in the source trainer's class/key order."""
    if (not parent.source_order.is_unique or not parent.row_id.is_unique
            or not parent.role.isin(['train','validation']).all()):
        raise ValueError('Parent source order or roles are ambiguous')
    parent=parent.sort_values('source_order').reset_index(drop=True)
    if not np.array_equal(parent.source_order,np.arange(len(parent))):
        raise ValueError('Parent source order is not contiguous')
    roles=extension_training_roles(selected,parent[['player_id','class_id']])
    extra=selected.copy()
    extra['class_id']=extra.player_id.map(parent.drop_duplicates('player_id').set_index('player_id').class_id)
    extra['key']='deep50:'+extra.row_id.astype(str)
    extra=extra.sort_values(['class_id','key']).reset_index(drop=True)
    if not np.array_equal(roles.sort_values(['class_id','key']).key,extra.key):
        raise ValueError('Extra class/key axis differs from generated roles')
    ordered=pd.concat([parent[['row_id','class_id','role']],extra[['row_id','class_id']].assign(role='train')],ignore_index=True)
    if not ordered.row_id.is_unique or not catalog.row_id.is_unique:
        raise ValueError('Training source perspectives repeat')
    source=catalog.set_index('row_id').reindex(ordered.row_id).reset_index()
    if source[['player_id','rank','color','game_id','sgf_sha256_v11']].isna().any(axis=None):
        raise ValueError('Training source is missing from the raw catalog')
    metadata=['row_id','player_id','rank','game_id','color','sgf_sha256','sgf_sha256_v11','hd']
    expected=pd.concat([parent[metadata],extra[metadata]],ignore_index=True)
    for name in metadata:
        if not np.array_equal(expected[name],source[name]):
            raise ValueError('Training source metadata differs from generated membership: '+name)
    source['class_index']=ordered.class_id.to_numpy(np.int64)
    source['role']=ordered.role.replace({'validation':'holdout'}).to_numpy()
    source['row']=np.arange(len(source),dtype=np.int64)
    source['training_order']=np.where(source.role.eq('train'),source.role.eq('train').cumsum()-1,-1).astype(np.int64)
    return source


def epoch_schedule(rows,*,seed=20261702,epochs=15,batch=40):
    training=rows[rows.role.eq('train')].sort_values('training_order').row.to_numpy(np.int64)
    steps=len(training)//batch
    if steps<1:raise ValueError('Source roster cannot supply one complete batch')
    rng=np.random.default_rng(seed)
    return np.stack([rng.permutation(training)[:steps*batch].reshape(steps,batch) for _ in range(epochs)])


def build(*,config=None,output=None,execute=False,project_root=PROJECT_ROOT):
    root=Path(project_root).resolve()
    config=project_path(config or 'models/training/deep_sequence_roster.json',root=root)
    settings=json.loads(config.read_bytes())
    if (settings['schema']!='deep-sequence-source-roster.v1'
            or settings['schedule']!={'seed':20261702,'epochs':15,'batch':40}):
        raise ValueError('Unknown sequence roster recipe')
    pins=settings['inputs']
    paths={k:checked_path(v,root) for k,v in pins.items()}
    binding=json.loads(paths['source_binding'].read_bytes())
    fresh=bind_run(family='deep_extension',receipt=binding['generated_receipt']['path'],
                  contracts=binding['contract']['path'],project_root=root)['binding']
    if binding!=fresh or not binding['code_matches_current_tree']:
        raise ValueError('Sequence source binding differs from its verified generation')
    receipt=json.loads((root/binding['generated_receipt']['path']).read_bytes())
    if receipt['inputs']['raw_catalog']!=pins['raw_catalog']:
        raise ValueError('Sequence source raw catalog differs')
    raw_paths=source_plan(receipt['raw_sources'],root,RANKS)
    source=lambda name:checked_path(binding['source_outputs'][name],root)
    parent=pd.read_parquet(source('parent_keys.parquet'))
    selected=pd.read_parquet(source('selection.parquet'))
    rows=training_rows(parent,selected,pd.read_parquet(paths['raw_catalog']))
    if (len(rows)!=100229 or rows.role.eq('train').sum()!=96229
            or rows.role.eq('holdout').sum()!=4000 or rows.class_index.nunique()!=2000):
        raise ValueError('Deep source training/holdout dimensions differ')
    result=dict(mode='plan',config_sha256=file_sha256(config),inputs=pins,
        source_generation_binding=binding,games=len(rows),training_games=96229,holdout_games=4000,
        physical_order='base source_order, then extra games sorted by class_index and string key',
        training_order='base 50000, then extra class/key order; holdout excluded',
        raw_sources=receipt['raw_sources'],planned_disk_peak_bytes=256*2**20,
        positions_upper_bound=int(rows.n_moves.sum()),historical_roster_used_as_generation_input=False,
        learned_features_read=False,historical_weights_read=False,sqlite_written=False,gpu=False,acceptance_eligible=False,
        source_code_sha256={p.name:file_sha256(p) for p in [Path(__file__),
            Path(__file__).with_name('selection.py'),Path(__file__).with_name('source_sgfs.py')]},
        replay_turn_source_sha256=file_sha256(Path(__file__).parents[2]/'features/katago.py'))
    if not execute:return result
    if output is None:raise ValueError('A new recovery roster output directory is required')
    out=project_path(output,root=root,must_exist=False)
    out.relative_to(root/'_features/recovery/rosters')
    if out.exists():raise FileExistsError(out)
    require_capacity(root/'_features',result['planned_disk_peak_bytes'])
    bound=bind_raw(rows,raw_paths,root)
    turns=[np.asarray(own_turns(s,r.color),dtype=np.int32) for s,r in zip(bound.sgf_content,rows.itertuples(),strict=True)]
    if any(len(t)==0 for t in turns):raise ValueError('Training game has no own moves')
    roster=rows[['row','role','class_index','rank','game_id','color','player_id']].copy()
    roster['sgf_sha256']=rows.sgf_sha256_v11.to_numpy()
    roster['turns']=turns
    roster['training_order']=rows.training_order.to_numpy()
    schedule=epoch_schedule(rows,**settings['schedule'])
    counts=np.asarray(list(map(len,turns)),dtype=np.int64)
    pending=out.with_name(out.name+'.pending-'+uuid.uuid4().hex)
    pending.mkdir(parents=True,exist_ok=False)
    roster.to_parquet(pending/'roster.parquet',index=False,compression='zstd')
    rows.to_parquet(pending/'source_rows.parquet',index=False)
    with (pending/'schedule.npy').open('xb') as handle:np.save(handle,schedule,allow_pickle=False)
    np.savez(pending/'layout.npz',bounds=np.r_[0,counts.cumsum()],labels=rows.class_index.to_numpy(np.int64),
        training=rows.loc[rows.role.eq('train'),'row'].to_numpy(np.int64),
        holdout=rows.loc[rows.role.eq('holdout'),'row'].to_numpy(np.int64))
    names=['roster.parquet','source_rows.parquet','schedule.npy','layout.npz']
    for name in names:
        with (pending/name).open('r+b') as handle:os.fsync(handle.fileno())
    result.update(mode='generated',complete=True,positions=int(counts.sum()),
        raw768_fp16_payload_bytes=int(counts.sum())*768*2,
        schedule_shape=list(schedule.shape),training_games_dropped_per_epoch=96229-int(schedule.shape[1])*40,
        output_neural_feature_bytes=0,outputs={name:dict(sha256=file_sha256(pending/name),bytes=(pending/name).stat().st_size) for name in names})
    with (pending/'receipt.json').open('xb') as handle:
        handle.write((json.dumps(result,indent=2)+'\n').encode());handle.flush();os.fsync(handle.fileno())
    if out.exists():raise FileExistsError(out)
    pending.rename(out)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config')
    parser.add_argument('--output')
    parser.add_argument('--execute',action='store_true')
    print(json.dumps(build(**vars(parser.parse_args())),indent=2))


if __name__=='__main__':main()
