"""Rebuild the first deep-player extension from raw SGFs and generated source pools."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import time
import uuid

import pandas as pd
import psutil

from ... import PROJECT_ROOT
from ...features.index import file_sha256
from ...storage import require_capacity
from .generate import checked_path
from .raw_catalog import FIELDS,source_plan
from .selection import (RANKS,balanced_parent_keys,deep_player_extension,
                        extension_candidates,extension_training_roles)
from .source_sgfs import bind_raw,source_rows


def source_path(record,root):
    path=checked_path(record,root)
    relative=path.relative_to(root)
    if any(x in relative.parts for x in ('audits','_scripts','_logs')):
        raise ValueError('Deep source inputs must not depend on private audit or script paths')
    return path


def generated_source(record,root,raw_catalog):
    """Require a complete, raw-generated source receipt bound to this output."""
    games=source_path(record['games'],root)
    receipt=source_path(record['receipt'],root)
    r=json.loads(receipt.read_bytes())
    output=r.get('outputs',{}).get(record['output'],{})
    if (r.get('complete') is not True or r.get(record['generation_flag']) is not False
            or r.get('learned_features_read') is not False or r.get('gpu') is not False
            or games != (receipt.parent/record['output']).resolve()
            or output.get('sha256')!=record['games']['sha256']
            or r.get('input_pins',r.get('inputs',{})).get('raw_catalog')!=raw_catalog):
        raise ValueError('Deep protection source is not bound to completed raw generation')
    return games


def official_sgfs(paths):
    for path in paths:
        with path.open(encoding='utf-8-sig',newline='') as handle:
            for row in csv.DictReader(handle):
                if 'sgf_content' in row:
                    yield row['sgf_content']
                else:
                    for i in range(1,int(row['num_games'])+1):
                        yield row[f'sgf_{i}']


def build(*,config=None,output=None,execute=False,project_root=PROJECT_ROOT):
    root=Path(project_root).resolve()
    config=Path(config or root/'models/training/deep_source_inputs.json').resolve()
    config.relative_to(root)
    settings=json.loads(config.read_bytes())
    if (settings['schema']!='deep-player-raw-sources.v1' or settings['seed']!=20261750
            or settings['extra_per_player']!=25 or len(settings['protected_sources'])!=8):
        raise ValueError('Unknown deep-player source recipe')
    paths={k:source_path(v,root) for k,v in settings['inputs'].items()}
    parent_receipt=json.loads(paths['cohort_receipt'].read_bytes())
    if (parent_receipt.get('mode')!='generated'
            or parent_receipt.get('protection_selection_rebuilt') is not True
            or parent_receipt.get('historical_roster_used_as_selection_input') is not False
            or parent_receipt['config_sha256']!=settings['inputs']['parent_settings']['sha256']
            or parent_receipt['roster_sha256']!=settings['inputs']['cohort']['sha256']
            or paths['cohort'].parent!=paths['cohort_receipt'].parent):
        raise ValueError('Deep parent cohort differs from regenerated selection')
    parent_settings=json.loads(paths['parent_settings'].read_bytes())
    catalog_receipt=json.loads(paths['catalog_receipt'].read_bytes())
    if (catalog_receipt.get('complete') is not True
            or catalog_receipt.get('historical_index_used_as_input') is not False
            or catalog_receipt['catalog_sha256']!=settings['inputs']['raw_catalog']['sha256']
            or catalog_receipt['raw_sources']!=parent_settings['raw_sources']
            or paths['raw_catalog'].parent!=paths['catalog_receipt'].parent):
        raise ValueError('Raw catalog does not match pinned raw CSV generation')
    raw_paths=source_plan(parent_settings['raw_sources'],root,RANKS)
    names={'move_part0','move_part1','internal','simulation','conditional','research_a','research_b','research_c'}
    if {r['name'] for r in settings['protected_sources']}!=names:
        raise ValueError('Deep protection source families repeat or are missing')
    protection=[generated_source(r,root,settings['inputs']['raw_catalog']) for r in settings['protected_sources']]
    official=[source_path(r,root) for r in settings['official_sources']]
    if len(official)!=8 or len(set(official))!=8:
        raise ValueError('All eight official candidate/query CSVs must be pinned')
    rss=psutil.Process().memory_info().rss
    memory=dict(estimated_peak_rss_bytes=6*2**30,system_margin_bytes=2*2**30,
                current_rss_bytes=rss,available_bytes=psutil.virtual_memory().available)
    memory['ready']=memory['available_bytes']>=max(0,memory['estimated_peak_rss_bytes']-rss)+memory['system_margin_bytes']
    capacity=require_capacity(root/'_features',256*2**20)
    result=dict(mode='plan',config_sha256=file_sha256(config),inputs=settings['inputs'],
        protected_sources=settings['protected_sources'],official_sources=settings['official_sources'],
        raw_sources=parent_settings['raw_sources'],protected_frames=13,seed=settings['seed'],
        extra_per_player=settings['extra_per_player'],capacity=capacity,memory=memory,
        planned_disk_peak_bytes=256*2**20,full_raw_cache_written=False,
        source_selection_rebuilt=True,historical_availability_metadata_used=True,
        historical_selection_or_features_used_as_generation_inputs=False,learned_features_read=False,
        historical_weights_read=False,sqlite_written=False,gpu=False,acceptance_eligible=False,
        source_code_sha256={p:file_sha256(Path(__file__).with_name(p)) for p in
            ('deep_source_inputs.py','selection.py','source_sgfs.py','raw_catalog.py','generate.py')})
    if not execute:return result
    if not memory['ready']:raise MemoryError('Deep source selection requires the planned RAM plus OS margin')
    if output is None:raise ValueError('A new recovery roster output directory is required')
    out=Path(output).resolve()
    out.relative_to(root/'_features/recovery/rosters')
    if out.exists():raise FileExistsError(out)
    started=time.monotonic()
    catalog=pd.read_parquet(paths['raw_catalog'])
    parent=balanced_parent_keys(json.loads(paths['cohort'].read_bytes()),catalog)
    proxy=[source_rows(catalog,pool=name,roster=pd.read_csv(paths['pool_'+name],dtype=str)) for name in ('A','B')]
    held=pd.concat([parent[['row_id','sgf_sha256']],*[p[['row_id','sgf_sha256']] for p in proxy]],ignore_index=True)
    protected_sgfs=list(dict.fromkeys(s for p in protection for s in pd.read_parquet(p,columns=['sgf_content']).sgf_content))
    blocked_hashes=set(held.sgf_sha256)|{hashlib.sha256(s.encode()).hexdigest() for s in protected_sgfs}
    candidates=extension_candidates(catalog,parent,blocked_hashes)
    wanted=set(candidates.row_id)|set(held.row_id)
    bound=bind_raw(catalog[catalog.row_id.isin(wanted)],raw_paths,root).set_index('row_id',drop=False)
    protected_sgfs=list(dict.fromkeys([*protected_sgfs,*bound.loc[held.row_id,'sgf_content']]))
    print('Deep source candidates',len(candidates),'protected SGFs',len(protected_sgfs),flush=True)
    raw=bound.loc[candidates.row_id,FIELDS+['sgf_content']].reset_index(drop=True)
    selected=deep_player_extension(raw,parent,protected_sgfs,official_sgfs(official),
        seed=settings['seed'],extra=settings['extra_per_player'])
    roles=extension_training_roles(selected,parent[['player_id','class_id']])
    selection=selected[FIELDS+['d4_sha256']]
    games=selected[['player_id','sgf_content','color','row_id']].copy()
    games['key']='deep50:'+games.row_id.astype(str)
    tables={'selection.parquet':selection,'games.parquet':games,'training_roles.parquet':roles,
            'parent_keys.parquet':parent}
    pending=out.with_name(out.name+'.pending-'+uuid.uuid4().hex)
    pending.mkdir(parents=True,exist_ok=False)
    for name,frame in tables.items():
        p=pending/name
        frame.to_parquet(p,index=False)
        with p.open('r+b') as handle:os.fsync(handle.fileno())
    result.update(mode='generated',complete=True,base_players=int(parent.player_id.nunique()),
        candidate_rows=len(candidates),protected_unique_sgfs=len(protected_sgfs),
        selected_players=int(selected.player_id.nunique()),selected_games=len(selected),
        official_exact_and_d4_clean=True,seconds=time.monotonic()-started,
        observed_peak_rss_bytes=psutil.Process().memory_info().peak_wset if os.name=='nt' else None,
        outputs={name:dict(sha256=file_sha256(pending/name),bytes=(pending/name).stat().st_size) for name in tables})
    p=pending/'receipt.json'
    with p.open('xb') as handle:
        handle.write((json.dumps(result,indent=2)+'\n').encode());handle.flush();os.fsync(handle.fileno())
    if out.exists():raise FileExistsError(out)
    pending.rename(out)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--execute',action='store_true')
    args=parser.parse_args()
    print(json.dumps(build(config=args.config,output=args.output,execute=args.execute),indent=2))


if __name__=='__main__':main()
