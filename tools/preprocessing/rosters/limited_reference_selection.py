"""Select additional reference games against each player's existing game budget."""
import numpy as np
import pandas as pd


def candidates(catalog,excluded_players,used_rows,protected_hashes):
    if not catalog.row_id.is_unique or catalog.row_id.isna().any():
        raise ValueError('Raw reference identities must be unique')
    raw=catalog.sort_values('row_id')
    raw=raw[~raw.player_id.isin(excluded_players)&raw.hd.le(1)&~raw.row_id.isin(used_rows)
        &~raw.sgf_sha256.isin(protected_hashes)&~raw.sgf_sha256_v11.isin(protected_hashes)]
    return raw.drop_duplicates('sgf_sha256').drop_duplicates('sgf_sha256_v11').sort_values('row_id').reset_index(drop=True)


def select_games(eligible,have,*,seed=20261752,cap=50,minimum=12):
    if (not eligible.row_id.is_unique or not eligible.row_id.is_monotonic_increasing
            or cap<minimum or minimum<1 or any(not isinstance(n,(int,np.integer)) or n<0 for n in have.values())):
        raise ValueError('Invalid ordered reference candidates or existing game counts')
    rng=np.random.default_rng(seed);chosen=[]
    for player,group in eligible.groupby('player_id'):
        existing=have.get(str(player),0)
        available=cap-existing
        if available<=0 or len(group)+existing<minimum:continue
        chosen.append(group.iloc[np.sort(rng.choice(len(group),min(len(group),available),replace=False))])
    if not chosen:raise ValueError('No eligible reference additions')
    return pd.concat(chosen,ignore_index=True).sort_values('row_id').reset_index(drop=True)
