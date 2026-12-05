"""Merge ordered source memberships and apply the source-training game cap."""
import numpy as np
import pandas as pd

from .reference_contract import FIELDS


def assemble(sources,early,*,seed=20261760,cap=50,minimum=12):
    if not sources or early.empty or not early.hs_role.eq('early_stop_only').all():
        raise ValueError('Ordered sources and the unchanged early-stop panel are required')
    if not early.key.is_unique or not early.row_id.is_unique or not early.raw_row_id.is_unique:
        raise ValueError('Early-stop source identities repeat')
    g=pd.concat(sources,ignore_index=True)
    if g[['key','row_id','raw_row_id','player_id','color','hd','n_moves','ply_sha256']].isna().any(axis=None):
        raise ValueError('Reference source metadata is incomplete')
    if not g.n_moves.gt(0).all() or not g.color.isin(['B','W']).all() or cap<minimum or minimum<1:
        raise ValueError('Invalid reference source shape or training budget')
    g=g[~g.player_id.isin(set(early.player_id))].drop_duplicates('row_id').drop_duplicates('key')
    rng=np.random.default_rng(seed);keep=[]
    for _,group in g.groupby('player_id'):
        if len(group)<minimum:continue
        keep.append(group.iloc[np.sort(rng.choice(len(group),min(len(group),cap),replace=False))] if len(group)>cap else group)
    if not keep:raise ValueError('No eligible reference-training players')
    g=pd.concat(keep,ignore_index=True).sort_values(['player_id','row_id']).reset_index(drop=True)
    g['hs_role']='gradient';g['game_slot']=g.groupby('player_id').cumcount()
    result=pd.concat([g[FIELDS],early[FIELDS]],ignore_index=True)
    if not result.raw_row_id.is_unique or not result.key.is_unique or not result.row_id.is_unique:
        raise ValueError('Merged reference identities repeat')
    return result
