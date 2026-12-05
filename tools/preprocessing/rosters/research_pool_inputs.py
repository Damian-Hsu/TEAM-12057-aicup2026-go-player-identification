"""Rebuild the three research source pools from regenerated membership and packet order."""
import argparse
import json
import os
from pathlib import Path
import re
import uuid

import numpy as np
import pandas as pd

from ... import PROJECT_ROOT
from ...features.index import file_sha256
from ...storage import require_capacity
from .generate import checked_path
from .raw_catalog import source_plan
from .research_pool_selection import reserve_pool
from .selection import RANKS,sequence_fingerprint
from .source_pool_inputs import read_template
from .source_roles import STRATA,candidate_demands
from .source_sgfs import bind_raw


def _counts(rows):
    totals=rows.groupby(['player_id','color']).size().unstack(fill_value=0)
    eligible=rows[rows.player_id.isin(totals.index[totals.min(axis=1).ge(10)])]
    counts=eligible.groupby(['player_id','color','hd']).size().unstack(['color','hd'],fill_value=0).reindex(columns=STRATA,fill_value=0)
    return eligible,counts


def _pool_frames(rows,pool,name):
    players,support,query,targets=pool
    flat=np.concatenate([support.ravel(),*query])
    games=rows.loc[flat].copy()
    if len(games)!=7100 or not games.sgf_sha256.is_unique:
        raise ValueError('Research candidate/query games overlap or have wrong dimensions')
    if not np.array_equal(rows.loc[support.ravel(),'player_id'],np.repeat(players,10)):
        raise ValueError('Research candidate ownership differs from its source axis')
    for indices,target in zip(query,targets,strict=True):
        if not rows.loc[indices,'player_id'].eq(players[target]).all():
            raise ValueError('Research query ownership differs from its source target')
    q=pd.DataFrame(dict(question_id=[f'{name}_q_{i:04d}' for i in range(400)],
        player_id=players[targets],num_games=list(map(len,query)),official=True,
        row_ids=[json.dumps(rows.loc[ix,'row_id'].tolist()) for ix in query],target=targets))
    return games,q


def _training(rows,excluded,*,allowed_rows=None):
    keep=~rows.player_id.isin(excluded)
    if allowed_rows is not None:keep &= rows.row_id.isin(allowed_rows)
    train=rows[keep]
    train=train[~train.sgf_sha256.isin(rows.loc[rows.player_id.isin(excluded),'sgf_sha256'])]
    return train[train.groupby('player_id').row_id.transform('size').ge(15)]


def build(*,config=None,output=None,execute=False,project_root=PROJECT_ROOT):
    root=Path(project_root).resolve()
    config=Path(config or root/'models/training/research_source_pools.json').resolve()
    config.relative_to(root)
    settings=json.loads(config.read_bytes())
    if settings['schema']!='research-source-pools.v1' or settings['seeds']!=[20261286,20261303]:
        raise ValueError('Unknown research source pool recipe')
    paths={k:checked_path(v,root) for k,v in settings['inputs'].items()}
    expansion=json.loads(paths['expansion_receipt'].read_bytes())
    existing=json.loads(paths['existing_receipt'].read_bytes())
    lineage=json.loads(paths['role_receipt'].read_bytes())
    if (expansion.get('complete') is not True or existing.get('complete') is not True
            or lineage.get('complete') is not True or lineage.get('role_selection_rebuilt') is not True
            or expansion.get('historical_rows_or_packet_keys_used_as_generation_inputs') is not False
            or expansion.get('learned_features_read') is not False
            or existing['training_rows_sha256']!=file_sha256(paths['existing_rows'])
            or expansion['inputs']['existing_rows']!=settings['inputs']['existing_rows']
            or expansion['inputs']['player_roles']!=settings['inputs']['player_roles']
            or lineage['inputs']['raw_catalog']!=settings['inputs']['raw_catalog']):
        raise ValueError('Research source ancestry was not independently regenerated')
    for key,name in [('expansion_rows','rows.parquet'),('packet_order','packet_order.npy')]:
        if (paths[key].parent!=paths['expansion_receipt'].parent
                or expansion['outputs'][name]['sha256']!=file_sha256(paths[key])):
            raise ValueError('Research source expansion output differs from its receipt')
    role_path=paths['player_roles']
    if (role_path.parent!=paths['role_receipt'].parent
            or lineage['files'][role_path.name]['sha256']!=file_sha256(role_path)):
        raise ValueError('Research source roles differ from generated lineage')
    for family in ('internal','simulation','conditional'):
        p=paths[family+'_receipt'];r=json.loads(p.read_bytes());g=paths[family+'_games']
        if (r.get('complete') is not True or r.get('pool')!=family
                or r.get('historical_games_or_questions_used_as_generation_inputs') is not False
                or r.get('learned_features_read') is not False or r.get('gpu') is not False
                or g.parent!=p.parent or r['outputs']['games.parquet']['sha256']!=file_sha256(g)):
            raise ValueError('Research exclusion pool differs from its raw generation receipt')
    raw_paths=source_plan(settings['raw_sources'],root,RANKS)
    template=read_template(paths['candidate_template'],paths['query_template'])
    result=dict(mode='plan',config_sha256=file_sha256(config),inputs=settings['inputs'],
        raw_sources=settings['raw_sources'],seeds=settings['seeds'],planned_disk_peak_bytes=128*2**20,
        source_membership_and_packet_order_rebuilt=True,historical_availability_metadata_used=True,
        historical_research_pools_used_as_generation_inputs=False,learned_features_read=False,
        historical_weights_read=False,models_fitted=False,sqlite_written=False,gpu=False,acceptance_eligible=False,
        source_code_sha256={p:file_sha256(Path(__file__).with_name(p)) for p in
            ('research_pool_inputs.py','research_pool_selection.py','source_pool_inputs.py','selection.py',
             'source_sgfs.py','raw_catalog.py','source_roles.py')})
    if not execute:return result
    if output is None:raise ValueError('A new recovery roster output directory is required')
    out=Path(output).resolve()
    out.relative_to(root/'_features/recovery/rosters')
    if out.exists():raise FileExistsError(out)
    require_capacity(root/'_features',result['planned_disk_peak_bytes'])
    original=pd.read_parquet(paths['existing_rows']).sort_values('row_id')
    extra=pd.read_parquet(paths['expansion_rows']).set_index('row_id')
    order=np.load(paths['packet_order'],allow_pickle=False)
    if (order.ndim!=1 or order.dtype.kind not in 'iu' or len(np.unique(order))!=len(order)
            or not np.array_equal(np.sort(order),np.sort(extra.index.to_numpy()))):
        raise ValueError('Regenerated research packet order is not a permutation of expansion rows')
    rows=pd.concat([original,extra.loc[order].reset_index()],ignore_index=True)
    if not rows.row_id.is_unique or not rows.hd.isin([0,1]).all():
        raise ValueError('Research source game index contains repeated or invalid perspectives')
    roles=pd.read_parquet(role_path)
    confirmed=set(roles.loc[roles.role.eq('confirm'),'player_id'])
    if len(confirmed)!=600:raise ValueError('Regenerated source confirmation candidate count differs')
    seen=set(confirmed)
    for family in ('internal','simulation','conditional'):
        seen.update(pd.read_parquet(paths[family+'_games'],columns=['player_id']).player_id)
    eligible=rows[~rows.player_id.isin(seen)].drop_duplicates('sgf_sha256',keep=False)
    eligible,counts=_counts(eligible)
    handicap=lambda s:int(re.search(r'HD\[(\d+)\]',s).group(1))
    shape=(candidate_demands(template.candidates).to_numpy(),
           [list(zip(q.colors,map(handicap,q.sgfs))) for q in template.questions.itertuples()])
    rng=np.random.default_rng(settings['seeds'][0])
    a=reserve_pool(eligible,counts,shape,rng)
    b=reserve_pool(eligible,counts.drop(index=a[0]),shape,rng)
    ga,qa=_pool_frames(rows,a,'a');gb,qb=_pool_frames(rows,b,'b')
    excluded=set(a[0])|set(b[0])
    if len(excluded)!=1200 or excluded&seen:raise ValueError('Research role assignments overlap')
    frozen=_training(rows,excluded)
    a_support=ga.iloc[:6000]
    candidate_shape=a_support.groupby(['player_id','color','hd']).size().unstack(['color','hd'],fill_value=0).reindex(columns=STRATA,fill_value=0).to_numpy()
    by_row=ga.set_index('row_id')
    query_shape=[list(by_row.loc[json.loads(ids),['color','hd']].itertuples(index=False,name=None)) for ids in qa.row_ids]
    available=rows[rows.row_id.isin(frozen.row_id)].drop_duplicates('sgf_sha256',keep=False)
    available,calibration_counts=_counts(available)
    c=reserve_pool(available,calibration_counts,(candidate_shape,query_shape),np.random.default_rng(settings['seeds'][1]))
    gc,qc=_pool_frames(rows,c,'c')
    if set(a[0])&set(c[0]):raise ValueError('Calibration source players overlap the first research pool')
    before_background=_training(rows,set(c[0]),allowed_rows=frozen.row_id)
    pools={'a':(ga,qa),'b':(gb,qb),'c':(gc,qc)}
    combined=pd.concat([g for g,_ in pools.values()],ignore_index=True)
    if not combined.row_id.is_unique:raise ValueError('Research source pool raw rows overlap')
    catalog=pd.read_parquet(paths['raw_catalog']).set_index('row_id')
    raw=catalog.loc[combined.row_id].reset_index()
    binding=combined.copy()
    for name in ('player_id','color','sgf_sha256','hd'):
        if not np.array_equal(raw[name].to_numpy(),combined[name].to_numpy()):
            raise ValueError('Research source identity differs from raw catalog')
    for name in ('rank','game_id','source_file','source_row','sgf_sha256_v11'):
        binding[name]=raw[name].to_numpy()
    bound=bind_raw(binding,raw_paths,root)
    offset=0;fingerprints={}
    for name,(g,q) in pools.items():
        g=g.copy();g['sgf_content']=bound.sgf_content.iloc[offset:offset+len(g)].to_numpy();offset+=len(g)
        fingerprints[name]={sequence_fingerprint(s) for s in g.sgf_content}
        if len(fingerprints[name])!=7100:raise ValueError('Research source pool contains D4-equivalent games')
        g['use']=np.repeat(['candidate','query'],[6000,1100]);pools[name]=(g,q)
    if fingerprints['a']&fingerprints['b']:raise ValueError('Research pools share D4-equivalent games')
    pending=out.with_name(out.name+'.pending-'+uuid.uuid4().hex);pending.mkdir(parents=True,exist_ok=False)
    for name,(g,q) in pools.items():
        g.to_parquet(pending/(name+'_games.parquet'),index=False);q.to_parquet(pending/(name+'_questions.parquet'),index=False)
    frozen[['row_id','player_id','sgf_sha256']].to_parquet(pending/'training_rows.parquet',index=False)
    before_background[['row_id','player_id','sgf_sha256']].to_parquet(pending/'training_rows_before_background.parquet',index=False)
    result.update(mode='generated',complete=True,source_games=len(rows),excluded_source_players=len(seen),
        eligible_research_players=len(counts),research_training_games=len(frozen),
        research_training_players=int(frozen.player_id.nunique()),
        calibration_background_training_complete=False,
        pools={name:dict(games=len(g),questions=len(q),players=int(g.player_id.nunique())) for name,(g,q) in pools.items()},
        outputs={p.name:dict(sha256=file_sha256(p),bytes=p.stat().st_size) for p in pending.iterdir()})
    with (pending/'receipt.json').open('xb') as handle:handle.write((json.dumps(result,indent=2)+'\n').encode())
    for path in pending.iterdir():
        with path.open('r+b') as handle:os.fsync(handle.fileno())
    pending.rename(out)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path);parser.add_argument('--output',type=Path);parser.add_argument('--execute',action='store_true')
    print(json.dumps(build(**vars(parser.parse_args())),indent=2))


if __name__=='__main__':main()
