"""Rebuild shared reference-training roles and game slots from generated raw metadata."""
import argparse
import hashlib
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
from .shared_reference_selection import color_counts,freeze_roles,select_games


def generated_outputs(paths,receipt_name,items,flag):
    path=paths[receipt_name];r=json.loads(path.read_bytes())
    if (r.get('complete') is not True or r.get(flag) is not False
            or r.get('learned_features_read') is not False or r.get('historical_weights_read') is not False
            or r.get('sqlite_written') is not False or r.get('gpu') is not False):
        raise ValueError('Reference source ancestry is incomplete or reads learned inputs')
    for key,name in items.items():
        p=paths[key]
        if p!=(path.parent/name).resolve() or r['outputs'][name]['sha256']!=file_sha256(p):
            raise ValueError('Reference source output differs from its generation receipt')
    return r


def build(*,config=None,output=None,execute=False,project_root=PROJECT_ROOT):
    root=Path(project_root).resolve()
    config=project_path(config or 'models/training/shared_reference_inputs.json',root=root)
    settings=json.loads(config.read_bytes())
    if settings['schema']!='shared-reference-source-inputs.v1' or settings['seeds']!=[20261585,20261586]:
        raise ValueError('Unknown shared reference source recipe')
    paths={k:checked_path(v,root) for k,v in settings['inputs'].items()}
    for p in paths.values():
        if any(x in p.relative_to(root).parts for x in ('audits','_scripts','_logs')):
            raise ValueError('Reference sources cannot depend on private audit/script paths')
    seq=generated_outputs(paths,'sequence_receipt',dict(sequence_roster='roster.parquet',sequence_rows='source_rows.parquet'),
                          'historical_roster_used_as_generation_input')
    move=generated_outputs(paths,'move_receipt',dict(move_labels='labels.parquet',move_part0='part0/games_trainm_00.parquet',
                           move_part1='part1/games_trainm_00.parquet'),'historical_labels_or_sgfs_used_as_generation_inputs')
    internal=generated_outputs(paths,'internal_receipt',dict(internal_games='games.parquet'),
                               'historical_games_or_questions_used_as_generation_inputs')
    for inputs in (seq['inputs'],move['input_pins'],internal['inputs']):
        if inputs['raw_catalog']!=settings['inputs']['raw_catalog']:raise ValueError('Reference sources use different raw catalogs')
    catalog=pd.read_parquet(paths['raw_catalog']).set_index('row_id')
    native=pd.read_parquet(paths['sequence_roster']).iloc[:54000]
    rows=pd.read_parquet(paths['sequence_rows']).iloc[:54000].reset_index(drop=True)
    for key in ('role','class_index','color','player_id','training_order'):
        if not np.array_equal(native[key],rows[key]):raise ValueError('Reference base sequence axis differs')
    base=rows[rows.role.eq('train')].copy()
    base['key']='balanced_source:'+base.row_id.astype(str)
    base['n_moves']=np.asarray([len(t) for t in native.loc[native.role.eq('train'),'turns']],dtype=np.int64)
    labels=pd.read_parquet(paths['move_labels'])
    trainm=labels.assign(row_id=labels.key.astype(np.int64)).reset_index(drop=True)
    if not trainm.row_id.is_unique:raise ValueError('Move-training source identities repeat')
    raw=catalog.reindex(trainm.row_id).reset_index()
    for key in ('player_id','color','hd'):
        if not np.array_equal(trainm[key],raw[key]):raise ValueError('Move-training source differs from raw catalog')
    games=pd.concat([pd.read_parquet(paths['move_part0']),pd.read_parquet(paths['move_part1'])],ignore_index=True).set_index('key')
    if not games.index.is_unique or set(games.index)!=set(trainm.key):raise ValueError('Move-training SGF coverage differs')
    games=games.reindex(trainm.key)
    if not np.array_equal(games.color,trainm.color):raise ValueError('Move-training source SGF color differs')
    counts=[]
    for text,row in zip(games.sgf_content,raw.itertuples(),strict=True):
        if hashlib.sha256(text.encode()).hexdigest()!=row.sgf_sha256:raise ValueError('Move-training SGF hash differs')
        counts.append(len(own_turns(text,row.color)))
    trainm['n_moves']=np.asarray(counts,dtype=np.int64)
    blocked=set(pd.read_parquet(paths['internal_games'],columns=['player_id']).player_id)
    for name in ('pool_A','pool_B'):blocked.update(pd.read_csv(paths[name],dtype=str).player_id)
    e,t=color_counts(base,blocked),color_counts(trainm,blocked)
    dimensions=(len(e),len(t),len(set(e.index)&set(t.index)),len(set(e.index)|set(t.index)))
    if dimensions!=(1777,1505,384,2898):raise ValueError('Shared reference source eligibility differs')
    roles=freeze_roles(base,trainm,blocked,seed=settings['seeds'][0])
    common=select_games(base,trainm,roles,seed=settings['seeds'][1])
    fields=['key','row_id','player_id','hs_role','source','game_slot','color','hd','n_moves']
    common=common[fields]
    if (len(common)!=34776 or common.hs_role.eq('gradient').sum()!=32976
            or common.hs_role.eq('early_stop_only').sum()!=1800 or common.n_moves.min()<1):
        raise ValueError('Shared reference role or position counts differ')
    result=dict(mode='plan',config_sha256=file_sha256(config),inputs=settings['inputs'],seeds=settings['seeds'],
        eligible_source_players=dict(balanced=len(e),move=len(t),intersection=dimensions[2],union=dimensions[3]),
        excluded_players=len(blocked),players=len(roles),games=len(common),positions=int(common.n_moves.sum()),
        role_games=common.hs_role.value_counts().to_dict(),planned_disk_peak_bytes=32*2**20,
        legacy_archive_locator_fields_generated=False,historical_common_keys_used_as_generation_input=False,
        historical_availability_metadata_used=True,historical_run_source_revision='unknown',
        learned_features_read=False,historical_weights_read=False,sqlite_written=False,gpu=False,acceptance_eligible=False,
        source_code_sha256={p.name:file_sha256(p) for p in (Path(__file__),Path(__file__).with_name('shared_reference_selection.py'))})
    if not execute:return result
    if output is None:raise ValueError('A new recovery roster output directory is required')
    out=project_path(output,root=root,must_exist=False)
    out.relative_to(root/'_features/recovery/rosters')
    if out.exists():raise FileExistsError(out)
    require_capacity(root/'_features',result['planned_disk_peak_bytes'])
    pending=out.with_name(out.name+'.pending-'+uuid.uuid4().hex);pending.mkdir(parents=True,exist_ok=False)
    for name,frame in [('roles.parquet',roles),('common_keys.parquet',common)]:
        frame.to_parquet(pending/name,index=False)
        with (pending/name).open('r+b') as handle:os.fsync(handle.fileno())
    result.update(mode='generated',complete=True,outputs={name:dict(sha256=file_sha256(pending/name),bytes=(pending/name).stat().st_size)
        for name in ('roles.parquet','common_keys.parquet')})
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
