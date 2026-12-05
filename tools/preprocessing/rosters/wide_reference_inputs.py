"""Rebuild the wide fifteen-game source slate from raw SGFs and generated protection pools."""
import argparse
import json
import os
from pathlib import Path
import uuid

import psutil

from ... import PROJECT_ROOT
from ...features.index import file_sha256
from ...storage import require_capacity
from ...training.portability import project_path
from .generate import checked_path
from .raw_catalog import FIELDS
from .raw_source_screen import load_context,candidate_rows,bind_candidates,screen_d4,audit_official
from .wide_reference_selection import capacities,freeze


def build(*,config=None,output=None,execute=False,project_root=PROJECT_ROOT):
    root=Path(project_root).resolve()
    config=project_path(config or 'models/training/wide_reference_inputs.json',root=root)
    settings=json.loads(config.read_bytes())
    if settings['schema']!='wide-reference-raw-inputs.v1' or settings['seed']!=20261781:
        raise ValueError('Unknown wide reference source recipe')
    source_config=checked_path(settings['source_config'],root)
    context=load_context(source_config,root)
    candidates=candidate_rows(context)
    _,upper=capacities(candidates)
    memory=dict(estimated_peak_rss_bytes=6*2**30,system_margin_bytes=2*2**30,
        current_rss_bytes=psutil.Process().memory_info().rss,available_bytes=psutil.virtual_memory().available)
    memory['ready']=memory['available_bytes']>=max(0,memory['estimated_peak_rss_bytes']-memory['current_rss_bytes'])+memory['system_margin_bytes']
    result=dict(mode='plan',config_sha256=file_sha256(config),source_config=settings['source_config'],
        candidate_rows=len(candidates),excluded_players=len(context.excluded_players),protected_frames=13,
        metadata_capacity=upper,memory=memory,planned_disk_peak_bytes=128*2**20,
        common_membership_rule='Common players are a subset of parent and move-source players; count union already contains them',
        historical_selection_used_as_generation_input=False,learned_features_read=False,
        historical_weights_read=False,sqlite_written=False,gpu=False,acceptance_eligible=False,
        historical_run_source_revision='unknown',
        source_code_sha256={p.name:file_sha256(p) for p in (Path(__file__),Path(__file__).with_name('raw_source_screen.py'),
            Path(__file__).with_name('wide_reference_selection.py'))})
    if not execute:return result
    if not memory['ready']:raise MemoryError('Wide reference raw selection requires planned RAM and OS margin')
    if upper['balanced_per_rank']<50:raise ValueError('Raw metadata cannot supply the original wide reference quota')
    if output is None:raise ValueError('A new recovery roster output directory is required')
    out=project_path(output,root=root,must_exist=False)
    out.relative_to(root/'_features/recovery/rosters')
    if out.exists():raise FileExistsError(out)
    capacity=require_capacity(root/'_features',result['planned_disk_peak_bytes'])
    raw,protected=bind_candidates(context,candidates)
    eligible,d4_counts=screen_d4(raw,protected)
    pairs,actual=capacities(eligible)
    quota=100 if actual['balanced_per_rank']>=100 else 50 if actual['balanced_per_rank']>=50 else 0
    if not quota:raise ValueError('D4-clean sources cannot supply the wide reference quota')
    selected=freeze(eligible,pairs,quota,seed=settings['seed'])
    audit_official(selected,context.official_paths)
    slate=selected[FIELDS+['d4_sha256']]
    games=selected[['player_id','game_id','rank','color','sgf_content','row_id']].copy()
    games['key']='wide_reference:'+games.row_id.astype(str)
    pending=out.with_name(out.name+'.pending-'+uuid.uuid4().hex);pending.mkdir(parents=True,exist_ok=False)
    for name,frame in [('selection.parquet',slate),('games.parquet',games)]:
        frame.to_parquet(pending/name,index=False)
        with (pending/name).open('r+b') as handle:os.fsync(handle.fileno())
    result.update(mode='generated',complete=True,capacity=capacity,d4_capacity=actual,d4_screen=d4_counts,
        eligible_rows=len(eligible),protected_unique_sgfs=len(protected),quota_per_rank=quota,
        players=int(slate.player_id.nunique()),games=len(slate),official_exact_and_d4_clean=True,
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
