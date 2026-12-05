"""Extend single-rank source players while preserving their prior fifteen-game slate."""
import numpy as np
import pandas as pd


def candidates(rows,*,minimum=20):
    if (not rows.row_id.is_unique or rows[['player_id','rank','color']].isna().any(axis=None)
            or not rows.color.isin(['B','W']).all() or minimum<1):
        raise ValueError('Invalid deep source metadata')
    counts=rows.groupby('player_id').agg(n=('row_id','size'),ranks=('rank','nunique'))
    keep=counts.index[counts.ranks.eq(1)&counts.n.ge(minimum)]
    return rows[rows.player_id.isin(keep)].sort_values('row_id').reset_index(drop=True)


def select_games(eligible,prior,*,seed=20261704,cap=25,minimum=20):
    if cap<minimum or minimum<12 or not eligible.row_id.is_unique or not prior.row_id.is_unique:
        raise ValueError('Invalid deep source cap or repeated raw identities')
    if not eligible.row_id.is_monotonic_increasing:raise ValueError('Deep source rows must retain increasing raw IDs')
    prior_rows=set(prior.row_id.astype(int))
    rng=np.random.default_rng(seed);chosen=[]
    for player,g in eligible.groupby('player_id'):
        if g['rank'].nunique()!=1:raise ValueError('Deep source player spans multiple ranks')
        if g.color.eq('B').sum()<6 or g.color.eq('W').sum()<6 or len(g)<minimum:continue
        have=g[g.row_id.isin(prior_rows)];rest=g[~g.row_id.isin(prior_rows)]
        if len(have)>cap:raise ValueError('Prior source games exceed the requested cap')
        take=rest.iloc[np.sort(rng.choice(len(rest),min(len(rest),cap-len(have)),replace=False))] if len(rest) else rest
        chosen.append(pd.concat([have.assign(in_prior_slate=True),take.assign(in_prior_slate=False)]))
    if not chosen:raise ValueError('No eligible deep source players')
    result=pd.concat(chosen,ignore_index=True)
    if not result.row_id.is_unique or not result.groupby('player_id').size().between(minimum,cap).all():
        raise ValueError('Deep source count or identity contract differs')
    return result
