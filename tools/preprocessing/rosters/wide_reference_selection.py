"""Allocate globally distinct players and freeze rank-balanced fifteen-game slates."""
import networkx as nx
import numpy as np
import pandas as pd

from .selection import RANKS


def _pairs(eligible):
    pairs=eligible[['rank','player_id']]
    if (pairs.isna().any(axis=None) or pairs.duplicated().any() or not pairs['rank'].isin(RANKS).all()):
        raise ValueError('Eligible rank/player pairs are incomplete, repeated or unknown')
    return pairs


def balanced_capacity(eligible):
    pairs=_pairs(eligible)
    if pairs.empty:return 0
    source,target=object(),object()
    network=nx.DiGraph()
    network.add_edges_from((source,('player',p),{'capacity':1}) for p in eligible.player_id.unique())
    network.add_edges_from((('player',p),('rank',r),{'capacity':1}) for r,p in pairs.itertuples(index=False,name=None))
    low,high=0,int(eligible.groupby('rank').size().reindex(RANKS,fill_value=0).min())
    while low<high:
        trial=(low+high+1)//2
        network.add_edges_from((('rank',r),target,{'capacity':trial}) for r in RANKS)
        if nx.maximum_flow_value(network,source,target)==trial*len(RANKS):low=trial
        else:high=trial-1
    return low


def allocate_players(eligible,quota):
    pairs=_pairs(eligible)
    if not isinstance(quota,int) or quota<0:raise ValueError('Rank quota must be a nonnegative integer')
    if quota==0:return pairs.iloc[:0]
    edges=sorted(pairs.itertuples(index=False,name=None))
    source,sink='source','sink'
    network=nx.DiGraph()
    network.add_edges_from((source,('player',p),{'capacity':1}) for p in sorted(eligible.player_id.unique()))
    network.add_edges_from((('player',p),('rank',r),{'capacity':1}) for r,p in edges)
    network.add_edges_from((('rank',r),sink,{'capacity':quota}) for r in RANKS)
    flow,allocation=nx.maximum_flow(network,source,sink,flow_func=nx.algorithms.flow.edmonds_karp)
    if flow!=quota*len(RANKS):raise ValueError('Rank allocation cannot meet the certified quota')
    return pd.DataFrame([(r,p) for r,p in edges if allocation[('player',p)][('rank',r)]],columns=['rank','player_id'])


def capacities(rows):
    if (rows[['rank','player_id','color']].isna().any(axis=None)
            or not rows['rank'].isin(RANKS).all() or not rows.color.isin(['B','W']).all()):
        raise ValueError('Invalid rank/player/color capacity rows')
    n=rows.groupby(['rank','player_id','color'],observed=True).size().unstack(fill_value=0)
    n=n.reindex(columns=['B','W'],fill_value=0)
    good=n[n.min(axis=1).ge(8)].reset_index()
    return good,dict(distinct_players=int(good.player_id.nunique()),
        per_rank_upper={r:int(v) for r,v in good.groupby('rank').size().reindex(RANKS,fill_value=0).items()},
        balanced_per_rank=balanced_capacity(good) if len(good) else 0)


def freeze(rows,eligible,quota,*,seed=20261781):
    if quota<2 or quota%2:raise ValueError('Fifteen-game rank/color balance requires a positive even quota')
    if not rows.row_id.is_unique:raise ValueError('Wide reference raw row IDs repeat')
    picks=allocate_players(eligible,quota).sort_values(['rank','player_id']).reset_index(drop=True)
    picks['required_B']=7+(picks.groupby('rank').cumcount().mod(2)==0).astype(int)
    by_player=rows.merge(picks,on=['rank','player_id'],validate='many_to_one')
    groups=by_player.sort_values('row_id').groupby(['rank','player_id','color'],sort=True)
    rng=np.random.default_rng(seed);row_ids=[]
    for (_,_,color),g in groups:
        count=int(g.required_B.iloc[0]);count=count if color=='B' else 15-count
        if len(g)<count:raise ValueError('Wide reference player cannot supply the color quota')
        row_ids.extend(rng.choice(g.row_id.to_numpy(),count,replace=False).tolist())
    slate=by_player.drop(columns='required_B').set_index('row_id').loc[sorted(row_ids)].reset_index()
    per_rank=slate.groupby(['rank','color']).size().unstack()
    per_player=slate.groupby('player_id').size()
    if (len(per_player)!=quota*len(RANKS) or not per_player.eq(15).all()
            or not all(slate[c].is_unique for c in ['row_id','d4_sha256','sgf_sha256','sgf_sha256_v11'])
            or not per_rank.eq(15*quota//2).all().all()):
        raise ValueError('Wide reference identity/game uniqueness or rank/color balance differs')
    return slate
