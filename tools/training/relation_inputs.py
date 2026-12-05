"""Preflight rebuilt relation-training rosters and comparison-only indexed coverage."""
import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd

from .. import PROJECT_ROOT
from ..features.index import file_sha256
from ..storage import require_capacity
from .portability import checked_record,project_path


ARCHIVE_RECIPES = dict(balanced_train='historical_human_raw_base',
    base_extra='historical_human_raw_additional',move_train='historical_human_raw_training_cutouts')


def source_contract(cfg,root):
    paths={name:checked_record(record,root=root) for name,record in cfg['source'].items()}
    r=json.loads(paths['receipt'].read_bytes());producer=json.loads(paths['producer_config'].read_bytes())
    if (r.get('complete') is not True or r.get('mode')!='generated'
            or r.get('config_sha256')!=file_sha256(paths['producer_config'])
            or r.get('inputs')!=producer['inputs'] or r.get('historical_contract_used_as_generation_input') is not False
            or any(r.get(k) is not False for k in ('learned_features_read','historical_weights_read','sqlite_written','gpu'))
            or paths['contract']!=paths['receipt'].parent/'common_keys.parquet'
            or r['outputs']['common_keys.parquet']['sha256']!=file_sha256(paths['contract'])):
        raise ValueError('Relation source contract is not bound to independent roster generation')
    for record in producer['inputs'].values():checked_record(record,root=root)
    f=pd.read_parquet(paths['contract'])
    if (not f.key.is_unique or not f.row_id.is_unique or not f.raw_row_id.is_unique
            or not f.hs_role.isin(['gradient','early_stop_only']).all()
            or not f.groupby('player_id').hs_role.nunique().eq(1).all()
            or not f.n_moves.gt(0).all() or not f.color.isin(['B','W']).all()):
        raise ValueError('Relation source roles, identities or move counts differ')
    gradient=f[f.hs_role.eq('gradient')];held=f[f.hs_role.eq('early_stop_only')]
    counts=gradient.groupby('player_id').size();people=set(counts[counts.ge(cfg['episode_minimum_games'])].index)
    actual=dict(games=len(f),gradient_players=len(counts),gradient_games=len(gradient),
        episode_players=len(people),episode_games=int(gradient.player_id.isin(people).sum()),
        early_stop_players=int(held.player_id.nunique()),early_stop_games=len(held),
        positions=int(f.n_moves.sum()),normalizer_positions=int(gradient.n_moves.sum()))
    if actual!=cfg['expected_source']:raise ValueError('Relation source population differs from its recipe')
    for _,group in f.groupby(['hs_role','player_id'],sort=False):
        if not np.array_equal(group.game_slot,np.arange(len(group))):raise ValueError('Relation game slots differ from native order')
    if not held.groupby('player_id').size().eq(12).all():raise ValueError('Early-stop players require twelve original games')
    return f,actual,paths


def archive_coverage(frame,catalog,index):
    """Count ID/SHA matches only; no arrays, runtime certification or acceptance promotion."""
    catalog=catalog.set_index('row_id').reindex(frame.raw_row_id)
    if catalog.isna().any(axis=None):raise ValueError('Relation raw source identity is absent')
    for name in ('player_id','color','hd'):
        if not np.array_equal(frame[name],catalog[name]):raise ValueError('Relation raw metadata differs: '+name)
    recipes=sorted(set(ARCHIVE_RECIPES.values()))
    with closing(sqlite3.connect(index.as_uri()+'?mode=ro',uri=True)) as db:
        rows=db.execute('''SELECT g.sgf_sha256,f.color,e.name FROM features f
            JOIN games g USING(game_id) JOIN extractors e USING(extractor_id)
            WHERE e.name IN (?,?,?)''',recipes).fetchall()
    available=set(rows);by_source={}
    for row,raw in zip(frame.itertuples(),catalog.itertuples(),strict=True):
        recipe=ARCHIVE_RECIPES.get(row.source)
        found=bool(recipe and ((raw.sgf_sha256,row.color,recipe) in available or (raw.sgf_sha256_v11,row.color,recipe) in available))
        counts=by_source.setdefault(row.source,dict(required=0,indexed_archive_views=0,missing=0,recipe=recipe))
        counts['required']+=1;counts['indexed_archive_views']+=int(found);counts['missing']+=int(not found)
    return dict(by_source=by_source,indexed_archive_views=sum(v['indexed_archive_views'] for v in by_source.values()),
        missing=sum(v['missing'] for v in by_source.values()),array_values_read=False,
        metadata_identity_only=True,archive_coverage_is_acceptance_evidence=False)


def preflight(config,*,coverage=False,root=PROJECT_ROOT):
    root=Path(root).resolve();path=project_path(config,root=root);cfg=json.loads(path.read_bytes())
    if (cfg['schema']!='relation-source-training.v1' or cfg['name'] not in ('relation_main','relation_auxiliary')
            or cfg.get('historical_resume_required') is not False or cfg['initialization']!='fresh'
            or cfg['episode_seed']!=20261591 or cfg['model_seed']!=20261592 or cfg['early_seed']!=20261593
            or cfg['max_steps']!=80000 or cfg['ways']!=32):
        raise ValueError('Unknown relation source-training recipe')
    expected=('r10',60000,15) if cfg['name']=='relation_main' else ('hs50',0,12)
    if (cfg['episode_profile'],cfg['min_stop_step'],cfg['episode_minimum_games'])!=expected:
        raise ValueError('Relation episode or stopping profile differs')
    frame,counts,paths=source_contract(cfg,root)
    blockers=[]
    if cfg['inputs']['fresh_bank_manifest'] is None:blockers.append('fresh_project_bank_manifest_unbound')
    else:
        manifest=project_path(cfg['inputs']['fresh_bank_manifest'],root=root,must_exist=False)
        if not manifest.is_file():blockers.append('fresh_project_bank_manifest_missing')
        else:blockers.append('fresh_primary_index_bank_reader_and_provenance_validation_pending')
    result=dict(ready=not blockers,source_roster_ready=True,blockers=blockers,name=cfg['name'],
        config_sha256=file_sha256(path),source_pins=cfg['source'],populations=counts,
        fresh_raw_fp16_payload_bytes=counts['positions']*768*2,
        payload_estimate_excludes_shard_headers_indexes_and_temporary_files=True,
        planned_training_checkpoint_peak_bytes=128*2**20,initialization='fresh',
        normalizer_scope='All gradient rows in native source-contract order; before episode filtering',
        historical_weights_loaded=False,neural_arrays_read=False,sqlite_written=False,gpu=False,
        large_allocation_started=False,acceptance_eligible=False)
    if coverage:
        catalog_path=checked_record(cfg['raw_catalog'],root=root)
        index=project_path('_features/index.sqlite',root=root)
        result['archive_control_coverage']=archive_coverage(frame,pd.read_parquet(catalog_path),index)
    budget=require_capacity(root/'_features',0)
    safety=int((budget['reserve_gib']+budget['margin_gib'])*2**30)
    full=result['fresh_raw_fp16_payload_bytes']+result['planned_training_checkpoint_peak_bytes']+safety
    result['capacity']=dict(**budget,checkpoint_write_ready=budget['free_bytes']>=safety+result['planned_training_checkpoint_peak_bytes'],
        full_fresh_payload_and_checkpoint_lower_bound_bytes=full,
        full_fresh_payload_capacity_ready=budget['free_bytes']>=full,
        additional_free_bytes_needed_for_lower_bound=max(0,full-budget['free_bytes']),
        planned_allocation_started=False)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='models/training/relation_main.json')
    parser.add_argument('--coverage',action='store_true')
    print(json.dumps(preflight(**vars(parser.parse_args())),indent=2))


if __name__=='__main__':main()
