"""Rebuild twenty-to-twenty-five-game source extensions from raw protected inputs."""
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
from .generate import checked_path
from .raw_catalog import FIELDS
from .raw_source_screen import load_context,candidate_rows,bind_candidates,screen_d4,audit_official
from .deep_source_selection import candidates,select_games


def build(*,config=None,output=None,execute=False,project_root=PROJECT_ROOT):
    root=Path(project_root).resolve()
    config=project_path(config or 'models/training/deep_source_extension.json',root=root)
    settings=json.loads(config.read_bytes())
    if (settings['schema']!='deep-source-extension.v1' or settings['seed']!=20261704
            or settings['cap']!=25 or settings['minimum_games']!=20):
        raise ValueError('Unknown deep source extension recipe')
    source_config=checked_path(settings['source_config'],root)
    prior_path=checked_path(settings['prior_slate'],root)
    receipt_path=checked_path(settings['prior_receipt'],root)
    receipt=json.loads(receipt_path.read_bytes())
    if (receipt.get('complete') is not True or receipt.get('historical_selection_used_as_generation_input') is not False
            or receipt.get('learned_features_read') is not False or receipt.get('historical_weights_read') is not False
            or receipt.get('gpu') is not False or receipt.get('sqlite_written') is not False
            or receipt['source_config']!=settings['source_config']
            or prior_path!=receipt_path.parent/'selection.parquet'
            or receipt['outputs']['selection.parquet']['sha256']!=file_sha256(prior_path)):
        raise ValueError('Prior source slate is not bound to independently generated raw inputs')
    context=load_context(source_config,root)
    prior=pd.read_parquet(prior_path)
    if not prior.row_id.is_unique or set(prior.player_id)&context.excluded_players:
        raise ValueError('Prior source slate overlaps excluded players or repeats raw identities')
    indexed=context.catalog.set_index('row_id').reindex(prior.row_id)
    for name in FIELDS:
        values=indexed.index.to_numpy() if name=='row_id' else indexed[name].to_numpy()
        if not np.array_equal(values,prior[name]):raise ValueError('Prior raw source metadata differs: '+name)
    raw=candidates(candidate_rows(context),minimum=settings['minimum_games'])
    memory=dict(estimated_peak_rss_bytes=6*2**30,system_margin_bytes=2*2**30,
        current_rss_bytes=psutil.Process().memory_info().rss,available_bytes=psutil.virtual_memory().available)
    memory['ready']=memory['available_bytes']>=max(0,memory['estimated_peak_rss_bytes']-memory['current_rss_bytes'])+memory['system_margin_bytes']
    result=dict(mode='plan',config_sha256=file_sha256(config),source_config=settings['source_config'],
        prior_slate=settings['prior_slate'],prior_receipt=settings['prior_receipt'],seed=settings['seed'],
        cap=settings['cap'],minimum_games=settings['minimum_games'],candidate_rows=len(raw),
        candidate_players=int(raw.player_id.nunique()),prior_players=int(prior.player_id.nunique()),
        memory=memory,planned_disk_peak_bytes=128*2**20,
        historical_selection_used_as_generation_input=False,learned_features_read=False,
        historical_weights_read=False,sqlite_written=False,gpu=False,acceptance_eligible=False,
        prior_flag_scope='Membership in the prior raw slate only; does not certify feature extraction',
        historical_run_source_revision='unknown',
        source_code_sha256={p.name:file_sha256(p) for p in (Path(__file__),Path(__file__).with_name('deep_source_selection.py'),
            Path(__file__).with_name('raw_source_screen.py'))})
    if not execute:return result
    if not memory['ready']:raise MemoryError('Deep source extension requires planned RAM and OS margin')
    if output is None:raise ValueError('A new recovery roster output directory is required')
    out=project_path(output,root=root,must_exist=False)
    out.relative_to(root/'_features/recovery/rosters')
    if out.exists():raise FileExistsError(out)
    capacity=require_capacity(root/'_features',result['planned_disk_peak_bytes'])
    bound,protected=bind_candidates(context,raw)
    eligible,d4=screen_d4(bound,protected)
    selected=select_games(eligible,prior,seed=settings['seed'],cap=settings['cap'],minimum=settings['minimum_games'])
    audit_official(selected,context.official_paths)
    selection=selected[FIELDS+['d4_sha256','in_prior_slate']]
    new=selected[~selected.in_prior_slate].sort_values('row_id').reset_index(drop=True)
    games=new[['player_id','game_id','rank','color','sgf_content','row_id']].copy()
    turns=[np.asarray(own_turns(s,c),dtype='<i4') for s,c in zip(games.sgf_content,games.color,strict=True)]
    if any(len(t)<1 for t in turns):raise ValueError('Deep source game has no own moves')
    games['n_own_moves']=np.asarray(list(map(len,turns)),dtype=np.int64)
    games['ply_sha256']=[hashlib.sha256(t.tobytes()).hexdigest() for t in turns]
    games['key']='deep_source:'+games.row_id.astype(str)
    pending=out.with_name(out.name+'.pending-'+uuid.uuid4().hex);pending.mkdir(parents=True,exist_ok=False)
    for name,frame in [('selection.parquet',selection),('games.parquet',games)]:
        frame.to_parquet(pending/name,index=False)
        with (pending/name).open('r+b') as handle:os.fsync(handle.fileno())
    result.update(mode='generated',complete=True,capacity=capacity,d4_screen=d4,eligible_rows=len(eligible),
        selected_players=int(selection.player_id.nunique()),selected_games=len(selection),
        games_in_prior_slate=int(selection.in_prior_slate.sum()),new_games=len(games),
        own_moves_in_new_games=int(games.n_own_moves.sum()),official_exact_and_d4_clean=True,
        output_neural_feature_bytes=0,outputs={name:dict(sha256=file_sha256(pending/name),bytes=(pending/name).stat().st_size)
            for name in ('selection.parquet','games.parquet')})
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
