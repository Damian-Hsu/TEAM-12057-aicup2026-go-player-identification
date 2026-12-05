"""Build an ordered reference contract while keeping raw and logical identities separate."""
import numpy as np
import pandas as pd


FIELDS = ['key','row_id','raw_row_id','player_id','hs_role','source','game_slot','color','hd','n_moves','ply_sha256']


def deep_contract(selection,common,metrics):
    for frame in (selection,common,metrics):
        if not frame.row_id.is_unique or frame.row_id.isna().any():
            raise ValueError('Reference source row identities must be unique')
    if (selection.empty or not selection.in_prior_slate.isin([True,False]).all()
            or selection.row_id.lt(0).any() or selection.row_id.ge(20_000_000).any()):
        raise ValueError('Invalid deep reference source identities or membership')
    early=common[common.hs_role.eq('early_stop_only')].copy()
    if early.empty or set(early.player_id)&set(selection.player_id):
        raise ValueError('Deep reference sources overlap or omit the early-stop panel')
    g=selection.sort_values(['player_id','row_id']).reset_index(drop=True).copy()
    g['raw_row_id']=g.row_id
    g['source']=np.where(g.in_prior_slate,'wide_reference','deep_source')
    g['key']=g.source+':'+g.raw_row_id.astype(str)
    g['row_id']=20_000_000+g.raw_row_id
    g['hs_role']='gradient'
    g['game_slot']=g.groupby('player_id').cumcount()
    early['raw_row_id']=early.row_id
    out=pd.concat([g,early],ignore_index=True)
    if not out.key.is_unique or not out.row_id.is_unique or not out.raw_row_id.is_unique:
        raise ValueError('Reference contract identities repeat')
    m=metrics.set_index('row_id').reindex(out.raw_row_id)
    if m.isna().any(axis=None) or not m.n_moves.gt(0).all():
        raise ValueError('Raw SGF move metadata is missing')
    if not np.array_equal(m.loc[early.raw_row_id,'n_moves'],early.n_moves):
        raise ValueError('Early-stop move counts differ from the shared source')
    out['n_moves']=m.n_moves.to_numpy()
    out['ply_sha256']=m.ply_sha256.to_numpy()
    return out[FIELDS]
