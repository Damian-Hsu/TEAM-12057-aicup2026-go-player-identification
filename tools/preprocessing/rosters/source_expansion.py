"""Rebuild capped source expansion and deterministic packet ordering from raw metadata."""
import argparse
import json
import os
from pathlib import Path
import uuid

import numpy as np
import pandas as pd

from ... import PROJECT_ROOT
from ...features.index import file_sha256
from ...storage import require_capacity
from .generate import checked_path
from .source_roles import checked_roles,clean_catalog


def eligible_rows(catalog,roles):
    roles=checked_roles(roles)
    rows=clean_catalog(catalog)[['row_id','player_id','color','sgf_sha256','hd']]
    rows=rows.merge(roles[['player_id','role']],on='player_id',validate='many_to_one')
    return rows[rows.role.isin(['train','previous_confirm'])].sort_values('row_id').reset_index(drop=True)


def expand_rows(rows,existing,*,seed=20261237,cap=32,parts=3):
    if cap<1 or parts<1:raise ValueError('Positive source cap and part count required')
    if (not rows.row_id.is_unique or not existing.row_id.is_unique or not rows.sgf_sha256.is_unique
            or not rows.role.isin(['train','previous_confirm']).all()
            or not existing.row_id.isin(rows.row_id).all()):
        raise ValueError('Source expansion membership is ambiguous or outside eligible rows')
    raw=rows.set_index('row_id').loc[existing.row_id]
    for name in ('player_id','color','sgf_sha256','hd'):
        if not np.array_equal(raw[name].to_numpy(),existing[name].to_numpy()):
            raise ValueError('Existing source identity differs from eligible raw metadata')
    rows=rows[rows.groupby('player_id').row_id.transform('size')>=4]
    rng=np.random.default_rng(seed)
    old=set(existing.row_id)
    add=[]
    for _,group in rows.groupby(['player_id','color'],sort=True):
        ids=group.row_id.to_numpy()
        kept=np.isin(ids,list(old))
        room=cap-int(kept.sum())
        rest=ids[~kept]
        if room>0 and len(rest):
            add.extend(rng.choice(rest,min(room,len(rest)),replace=False).tolist())
    new=rows[rows.row_id.isin(add)].sort_values('row_id').reset_index(drop=True)
    if (set(new.row_id)&old or not new.sgf_sha256.is_unique
            or set(new.sgf_sha256)&set(existing.sgf_sha256)):
        raise ValueError('New expansion source games overlap existing membership')
    permutation=np.random.default_rng(seed+1).permutation(len(new))
    split=np.array_split(permutation,parts)
    order=np.concatenate([new.row_id.iloc[np.sort(indices)].to_numpy(np.int64) for indices in split])
    bounds=np.r_[0,np.cumsum([len(p) for p in split],dtype=np.int64)]
    return new,order,bounds


def build(*,config=None,output=None,execute=False,project_root=PROJECT_ROOT):
    root=Path(project_root).resolve()
    config=Path(config or root/'models/training/source_expansion_roster.json').resolve()
    config.relative_to(root)
    settings=json.loads(config.read_bytes())
    if settings['schema']!='capped-source-expansion.v1' or settings['seed']!=20261237:
        raise ValueError('Unknown source expansion recipe')
    paths={k:checked_path(v,root) for k,v in settings['inputs'].items()}
    lineage=json.loads(paths['role_receipt'].read_bytes())
    membership=json.loads(paths['existing_receipt'].read_bytes())
    if (lineage.get('complete') is not True or lineage.get('role_selection_rebuilt') is not True
            or lineage['inputs']['raw_catalog']!=settings['inputs']['raw_catalog']
            or paths['player_roles'].parent!=paths['role_receipt'].parent
            or lineage['files'][paths['player_roles'].name]['sha256']!=file_sha256(paths['player_roles'])
            or membership.get('complete') is not True
            or membership['training_rows_sha256']!=file_sha256(paths['existing_rows'])):
        raise ValueError('Source expansion role or existing-membership ancestry differs')
    result=dict(mode='plan',config_sha256=file_sha256(config),inputs=settings['inputs'],
        seed=settings['seed'],cap=settings['cap'],parts=settings['parts'],planned_disk_peak_bytes=32*2**20,
        historical_rows_or_packet_keys_used_as_generation_inputs=False,
        role_assignment_rebuilt=True,historical_availability_metadata_used=True,
        learned_features_read=False,historical_weights_read=False,sqlite_written=False,gpu=False,acceptance_eligible=False,
        source_code_sha256={p:file_sha256(Path(__file__).with_name(p)) for p in ('source_expansion.py','source_roles.py')})
    if not execute:return result
    if output is None:raise ValueError('A new recovery roster output directory is required')
    out=Path(output).resolve()
    out.relative_to(root/'_features/recovery/rosters')
    if out.exists():raise FileExistsError(out)
    require_capacity(root/'_features',result['planned_disk_peak_bytes'])
    catalog=pd.read_parquet(paths['raw_catalog'])
    roles=pd.read_parquet(paths['player_roles'])
    existing=pd.read_parquet(paths['existing_rows'])
    rows=eligible_rows(catalog,roles)
    new,order,bounds=expand_rows(rows,existing,seed=settings['seed'],cap=settings['cap'],parts=settings['parts'])
    pending=out.with_name(out.name+'.pending-'+uuid.uuid4().hex)
    pending.mkdir(parents=True,exist_ok=False)
    new.to_parquet(pending/'rows.parquet',index=False)
    for name,values in [('packet_order.npy',order),('part_bounds.npy',bounds)]:
        with (pending/name).open('xb') as handle:np.save(handle,values,allow_pickle=False)
    result.update(mode='generated',complete=True,existing_games=len(existing),new_games=len(new),
        new_players=int(new.player_id.nunique()),total_players=len(set(new.player_id)|set(existing.player_id)),
        games_per_part=np.diff(bounds).tolist(),roles=new.role.value_counts().to_dict(),
        outputs={p.name:dict(sha256=file_sha256(p),bytes=p.stat().st_size) for p in pending.iterdir()})
    with (pending/'receipt.json').open('xb') as handle:handle.write((json.dumps(result,indent=2)+'\n').encode())
    for path in pending.iterdir():
        with path.open('r+b') as handle:os.fsync(handle.fileno())
    pending.rename(out)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--execute',action='store_true')
    print(json.dumps(build(**vars(parser.parse_args())),indent=2))


if __name__=='__main__':main()
