"""Rebuild rank-stratified player roles from raw catalog metadata only."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from ... import PROJECT_ROOT
from ...features.index import file_sha256
from ...storage import require_capacity
from .generate import code_receipt
from .selection import RANKS


def player_roles(catalog, *, seed=20261025, ranks=RANKS, per_rank=40,
                 pool_size=400, minimum_black_games=120):
    required = ['row_id','player_id','rank','color']
    if (catalog[required].isna().any(axis=None) or not catalog.row_id.is_unique
            or not catalog.color.isin(['B','W']).all() or not catalog['rank'].isin(ranks).all()):
        raise ValueError('Invalid raw player-role metadata')
    if min(per_rank,pool_size,minimum_black_games) < 1:
        raise ValueError('Role quotas must be positive')
    index = catalog.sort_values('row_id')
    black = index.loc[index.color.eq('B')]
    per = black.groupby('player_id').agg(n=('row_id','size'),rank=('rank','first'))
    eligible = per.loc[per.n.ge(minimum_black_games)].sort_index()
    rng = np.random.default_rng(seed)
    pools = {'internal':[], 'dev':[]}
    leftovers = []
    for rank in ranks:
        ids = eligible.index[eligible['rank'].eq(rank)].to_numpy()
        ids = ids[rng.permutation(len(ids))]
        take = min(2*per_rank,len(ids)-len(ids)%2)
        pools['internal'].extend(ids[:take:2])
        pools['dev'].extend(ids[1:take:2])
        leftovers.extend(ids[take:])
    leftovers = np.array(sorted(leftovers))
    leftovers = leftovers[rng.permutation(len(leftovers))]
    for name in ('internal','dev'):
        need = pool_size-len(pools[name])
        if need < 0 or len(leftovers) < need:
            raise ValueError('Raw supply cannot fill disjoint role quotas')
        pools[name].extend(leftovers[:need])
        leftovers = leftovers[need:]
    assigned = {p:name for name,ids in pools.items() for p in ids}
    if len(assigned) != 2*pool_size:
        raise ValueError('Player-role pools are not disjoint')
    all_players = index.groupby('player_id')['rank'].first()
    roles = pd.DataFrame(dict(player_id=all_players.index,rank=all_players.to_numpy()))
    roles['role'] = roles.player_id.map(assigned).fillna('train')
    return roles


def build(catalog, *, output=None, execute=False, config=None, project_root=PROJECT_ROOT):
    root = Path(project_root).resolve()
    catalog = Path(catalog).resolve()
    config = Path(config or root/'models/training/roster_generation.json').resolve()
    for path in (catalog,config):
        path.relative_to(root)
        if not path.is_file():
            raise FileNotFoundError(path)
    recipe = json.loads(config.read_text(encoding='utf8'))['families']['validation_player_roles']
    result = dict(mode='plan',inputs={p.relative_to(root).as_posix():file_sha256(p) for p in (catalog,config)},
        recipe=recipe,scope='Player roles only; cache-priority game selection and question generation are not reconstructed',
        historical_roles_used_as_input=False,learned_features_read=False,sqlite_written=False,gpu=False,
        planned_disk_peak_bytes=16*2**20,**code_receipt())
    result['source_code_sha256'][Path(__file__).name] = file_sha256(Path(__file__))
    if not execute:
        return result
    if output is None:
        raise ValueError('A new project-contained output directory is required')
    out = Path(output).resolve()
    out.relative_to(root)
    if out.exists():
        raise FileExistsError(out)
    require_capacity(root,result['planned_disk_peak_bytes'],reserve_gib=12,margin_gib=.25)
    frame = pd.read_parquet(catalog,columns=['row_id','player_id','rank','color'])
    roles = player_roles(frame,**{k:recipe[k] for k in
        ('seed','per_rank','pool_size','minimum_black_games')})
    out.mkdir(parents=True,exist_ok=False)
    target,pending = out/'player_roles.parquet',out/'player_roles.pending.parquet'
    roles.to_parquet(pending,index=False)
    with pending.open('r+b') as handle:
        os.fsync(handle.fileno())
    pending.replace(target)
    result.update(mode='generated',players=len(roles),roles=roles.role.value_counts().to_dict(),
        player_roles_sha256=file_sha256(target),player_roles_bytes=target.stat().st_size,complete=True)
    (out/'receipt.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--catalog',type=Path,required=True)
    parser.add_argument('--config',type=Path)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--execute',action='store_true')
    args = parser.parse_args()
    print(json.dumps(build(args.catalog,config=args.config,output=args.output,execute=args.execute),indent=2))


if __name__ == '__main__':
    main()
