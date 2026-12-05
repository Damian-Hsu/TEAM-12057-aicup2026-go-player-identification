"""Generate the auxiliary relation source contract from rebuilt roster and raw SGF metadata."""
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
from .capped_reference_contract import assemble
from .deep_source_inputs import source_path
from .shared_reference_inputs import generated_outputs


def sequence_source(rows,native,source,prefix):
    result=rows[['row_id','player_id','color','hd']].reset_index(drop=True).copy()
    result['raw_row_id']=result.row_id
    result['key']=prefix+':'+result.row_id.astype(str)
    result['source']=source
    turns=[np.asarray(t,dtype='<i4') for t in native.turns]
    result['n_moves']=np.asarray(list(map(len,turns)),dtype=np.int64)
    result['ply_sha256']=[hashlib.sha256(t.tobytes()).hexdigest() for t in turns]
    return result


def build(*,config=None,output=None,execute=False,project_root=PROJECT_ROOT):
    root=Path(project_root).resolve()
    config=project_path(config or 'models/training/capped_reference_inputs.json',root=root)
    settings=json.loads(config.read_bytes())
    if (settings['schema']!='capped-reference-inputs.v1' or settings['seed']!=20261760
            or settings['cap']!=50 or settings['minimum_games']!=12):
        raise ValueError('Unknown capped reference source recipe')
    paths={k:source_path(v,root) for k,v in settings['inputs'].items()}
    for receipt,items,flag in [
        ('sequence_receipt',dict(sequence_roster='roster.parquet',sequence_rows='source_rows.parquet'),'historical_roster_used_as_generation_input'),
        ('common_receipt',dict(common='common_keys.parquet'),'historical_common_keys_used_as_generation_input'),
        ('deep_receipt',dict(deep_contract='common_keys.parquet'),'historical_contract_used_as_generation_input'),
        ('extra_receipt',dict(extra_selection='selection.parquet',extra_games='games.parquet'),'historical_selection_used_as_generation_input'),
        ('move_receipt',dict(move_part0='part0/games_trainm_00.parquet',move_part1='part1/games_trainm_00.parquet'),
         'historical_labels_or_sgfs_used_as_generation_inputs')]:
        generated_outputs(paths,receipt,items,flag)
    common=pd.read_parquet(paths['common']);mid=pd.read_parquet(paths['deep_contract'])
    early=mid[mid.hs_role.eq('early_stop_only')].copy()
    cols=list(common.columns)
    if not common[common.hs_role.eq('early_stop_only')].reset_index(drop=True).equals(early[cols].reset_index(drop=True)):
        raise ValueError('Shared and intermediate early-stop membership differs')
    result=dict(mode='plan',config_sha256=file_sha256(config),inputs=settings['inputs'],seed=settings['seed'],
        cap=settings['cap'],minimum_games=settings['minimum_games'],planned_disk_peak_bytes=64*2**20,
        source_priority=['balanced_train','move_train','deep_source_and_wide_reference','base_extra','reference_extra'],
        duplicate_rule='First logical row_id, then first key, in source priority order',
        historical_contract_used_as_generation_input=False,legacy_archive_locator_fields_generated=False,
        learned_features_read=False,historical_weights_read=False,sqlite_written=False,gpu=False,
        historical_run_source_revision='unknown',acceptance_eligible=False,
        source_code_sha256={p.name:file_sha256(p) for p in (Path(__file__),Path(__file__).with_name('capped_reference_contract.py'))})
    if not execute:return result
    if output is None:raise ValueError('A new recovery roster output directory is required')
    out=project_path(output,root=root,must_exist=False);out.relative_to(root/'_features/recovery/rosters')
    if out.exists():raise FileExistsError(out)
    capacity=require_capacity(root/'_features',result['planned_disk_peak_bytes'])
    rows=pd.read_parquet(paths['sequence_rows']);native=pd.read_parquet(paths['sequence_roster'])
    if len(rows)!=100229 or len(native)!=len(rows) or not rows.row_id.is_unique:
        raise ValueError('Sequence reference axis differs')
    for name in ('role','class_index','color','player_id','training_order'):
        if not np.array_equal(rows[name],native[name]):raise ValueError('Sequence reference metadata differs: '+name)
    base=sequence_source(rows.iloc[:54000],native.iloc[:54000],'balanced_train','balanced_source')
    additional=sequence_source(rows.iloc[54000:],native.iloc[54000:],'base_extra','base_extra').sort_values('key')
    moves=common[common.source.eq('move_train')].copy()
    move_sgfs=pd.concat([pd.read_parquet(paths['move_part0']),pd.read_parquet(paths['move_part1'])],ignore_index=True)
    if not move_sgfs.key.is_unique:raise ValueError('Move reference SGF keys repeat')
    move_sgfs=move_sgfs.set_index('key').reindex(moves.key)
    if move_sgfs.isna().any(axis=None) or not np.array_equal(move_sgfs.color,moves.color):
        raise ValueError('Move reference SGF coverage or color differs')
    turns=[np.asarray(own_turns(s,c),dtype='<i4') for s,c in zip(move_sgfs.sgf_content,moves.color,strict=True)]
    if not np.array_equal(np.asarray(list(map(len,turns))),moves.n_moves):raise ValueError('Move reference turn counts differ')
    moves['raw_row_id']=moves.row_id
    moves['ply_sha256']=[hashlib.sha256(t.tobytes()).hexdigest() for t in turns]
    extra=pd.read_parquet(paths['extra_selection'])
    game=pd.read_parquet(paths['extra_games']).set_index('row_id')
    if not game.index.is_unique or set(game.index)!=set(extra.row_id):raise ValueError('Additional reference SGF axis differs')
    aligned=game.reindex(extra.row_id)
    if not np.array_equal(aligned.player_id,extra.player_id) or not np.array_equal(aligned.color,extra.color):
        raise ValueError('Additional reference owner or color differs')
    extra=extra[['row_id','player_id','color','hd']].copy()
    for name in ('key','n_moves','ply_sha256'):extra[name]=aligned[name].to_numpy()
    extra['raw_row_id']=extra.row_id;extra['source']='reference_extra';extra=extra.sort_values('key')
    contract=assemble([base,moves,mid[mid.hs_role.eq('gradient')],additional,extra],early,
        seed=settings['seed'],cap=settings['cap'],minimum=settings['minimum_games'])
    gradient=contract[contract.hs_role.eq('gradient')]
    if len(contract)!=175954 or len(gradient)!=174154 or gradient.player_id.nunique()!=4485 or early.player_id.nunique()!=150:
        raise ValueError('Capped reference source counts differ from the pinned recipe')
    pending=out.with_name(out.name+'.pending-'+uuid.uuid4().hex);pending.mkdir(parents=True,exist_ok=False)
    target=pending/'common_keys.parquet';contract.to_parquet(target,index=False)
    with target.open('r+b') as handle:os.fsync(handle.fileno())
    result.update(mode='generated',complete=True,capacity=capacity,players=int(contract.player_id.nunique()),
        gradient_players=int(gradient.player_id.nunique()),gradient_games=len(gradient),early_stop_games=len(early),
        games=len(contract),positions=int(contract.n_moves.sum()),source_games=contract.source.value_counts().to_dict(),
        outputs={'common_keys.parquet':dict(sha256=file_sha256(target),bytes=target.stat().st_size)})
    with (pending/'receipt.json').open('xb') as handle:
        handle.write((json.dumps(result,indent=2)+'\n').encode());handle.flush();os.fsync(handle.fileno())
    if out.exists():raise FileExistsError(out)
    pending.rename(out)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config');parser.add_argument('--output');parser.add_argument('--execute',action='store_true')
    print(json.dumps(build(**vars(parser.parse_args())),indent=2))


if __name__=='__main__':main()
