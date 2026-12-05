"""Rebuild non-base reference additions from raw SGFs and generated membership on CPU."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import uuid

import numpy as np
import pandas as pd
import psutil

from ... import PROJECT_ROOT
from ...features.index import file_sha256
from ...features.katago import own_turns
from ...storage import require_capacity
from ...training.portability import project_path
from .deep_source_inputs import source_path
from .limited_reference_selection import candidates,select_games
from .raw_catalog import FIELDS
from .raw_source_screen import load_context,bind_candidates,screen_d4,audit_official
from .selection import balanced_parent_keys
from .shared_reference_inputs import generated_outputs


def build(*,config=None,output=None,execute=False,project_root=PROJECT_ROOT):
    root=Path(project_root).resolve()
    config=project_path(config or 'models/training/limited_reference_inputs.json',root=root)
    settings=json.loads(config.read_bytes())
    if (settings['schema']!='limited-reference-inputs.v1' or settings['seed']!=20261752
            or settings['cap']!=50 or settings['minimum_games']!=12):
        raise ValueError('Unknown limited reference recipe')
    paths={k:source_path(v,root) for k,v in settings['inputs'].items()}
    for receipt,items,flag in [
        ('common_receipt',dict(common='common_keys.parquet'),'historical_common_keys_used_as_generation_input'),
        ('move_receipt',dict(move_labels='labels.parquet'),'historical_labels_or_sgfs_used_as_generation_inputs'),
        ('wide_receipt',dict(wide_selection='selection.parquet'),'historical_selection_used_as_generation_input'),
        ('deep_receipt',dict(deep_selection='selection.parquet'),'historical_selection_used_as_generation_input')]:
        generated_outputs(paths,receipt,items,flag)
    context=load_context(paths['source_config'],root)
    source_settings=json.loads(paths['source_config'].read_bytes())
    parent=balanced_parent_keys(json.loads(source_path(source_settings['inputs']['cohort'],root).read_bytes()),context.catalog)
    common=pd.read_parquet(paths['common'])
    labels=pd.read_parquet(paths['move_labels'])
    wide=pd.read_parquet(paths['wide_selection']);deep=pd.read_parquet(paths['deep_selection'])
    ext=set(common.row_id.astype(int))|set(labels.key.astype(int))|set(wide.row_id.astype(int))|set(deep.row_id.astype(int))
    used=set(parent.row_id)|ext
    owners=context.catalog.set_index('row_id').player_id.reindex(sorted(ext))
    if owners.isna().any():raise ValueError('Existing reference identity is absent from raw catalog')
    have=owners.value_counts().to_dict()
    excluded=set(parent.player_id)|set(common.loc[common.hs_role.eq('early_stop_only'),'player_id'])
    excluded.update(context.catalog.set_index('row_id').loc[context.protected_rows.row_id,'player_id'])
    for record in source_settings['protected_sources']:
        if not record['name'].startswith('move_part'):
            excluded.update(pd.read_parquet(source_path(record['games'],root),columns=['player_id']).player_id)
    raw=candidates(context.catalog,excluded,used,context.protected_hashes)
    memory=dict(estimated_peak_rss_bytes=6*2**30,system_margin_bytes=2*2**30,
        current_rss_bytes=psutil.Process().memory_info().rss,available_bytes=psutil.virtual_memory().available)
    memory['ready']=memory['available_bytes']>=max(0,memory['estimated_peak_rss_bytes']-memory['current_rss_bytes'])+memory['system_margin_bytes']
    result=dict(mode='plan',config_sha256=file_sha256(config),inputs=settings['inputs'],seed=settings['seed'],
        cap=settings['cap'],minimum_games=settings['minimum_games'],candidate_rows=len(raw),
        candidate_players=int(raw.player_id.nunique()),excluded_players=len(excluded),existing_distinct_games=len(ext),
        used_distinct_games=len(used),memory=memory,planned_disk_peak_bytes=128*2**20,
        historical_selection_used_as_generation_input=False,historical_availability_metadata_used=True,
        historical_run_source_revision='unknown',learned_features_read=False,historical_weights_read=False,
        sqlite_written=False,gpu=False,acceptance_eligible=False,
        source_code_sha256={p.name:file_sha256(p) for p in (Path(__file__),Path(__file__).with_name('limited_reference_selection.py'),
            Path(__file__).with_name('raw_source_screen.py'))})
    if not execute:return result
    if not memory['ready']:raise MemoryError('Reference additions require planned RAM and OS margin')
    if output is None:raise ValueError('A new recovery roster output directory is required')
    out=project_path(output,root=root,must_exist=False);out.relative_to(root/'_features/recovery/rosters')
    if out.exists():raise FileExistsError(out)
    capacity=require_capacity(root/'_features',result['planned_disk_peak_bytes'])
    bound,protected=bind_candidates(context,raw)
    eligible,d4=screen_d4(bound,protected)
    selected=select_games(eligible,have,seed=settings['seed'],cap=settings['cap'],minimum=settings['minimum_games'])
    audit_official(selected,context.official_paths)
    selection=selected[FIELDS+['d4_sha256']]
    games=selected[['player_id','sgf_content','color','row_id']].copy()
    games['key']='reference_extra:'+games.row_id.astype(str)
    turns=[np.asarray(own_turns(s,c),dtype='<i4') for s,c in zip(games.sgf_content,games.color,strict=True)]
    if any(len(t)<1 for t in turns):raise ValueError('Reference addition has no own moves')
    games['n_moves']=np.asarray(list(map(len,turns)),dtype=np.int64)
    games['ply_sha256']=[hashlib.sha256(t.tobytes()).hexdigest() for t in turns]
    pending=out.with_name(out.name+'.pending-'+uuid.uuid4().hex);pending.mkdir(parents=True,exist_ok=False)
    for name,frame in [('selection.parquet',selection),('games.parquet',games)]:
        frame.to_parquet(pending/name,index=False)
        with (pending/name).open('r+b') as handle:os.fsync(handle.fileno())
    result.update(mode='generated',complete=True,capacity=capacity,d4_screen=d4,eligible_rows=len(eligible),
        selected_players=int(selection.player_id.nunique()),selected_games=len(selection),own_moves=int(games.n_moves.sum()),
        official_exact_and_d4_clean=True,output_neural_feature_bytes=0,
        outputs={name:dict(sha256=file_sha256(pending/name),bytes=(pending/name).stat().st_size)
            for name in ('selection.parquet','games.parquet')})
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
