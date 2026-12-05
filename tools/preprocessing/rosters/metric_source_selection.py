"""Select color-balanced source episodes before applying later training-role exclusions."""
import numpy as np


def select_sources(catalog,parent_roles,available_rows,*,seed=20261121,per_color=20,minimum_per_color=10):
    required=['row_id','player_id','color','sgf_sha256','hd']
    if (not set(required)<=set(catalog) or catalog[required].isna().any(axis=None)
            or not catalog.row_id.is_unique or catalog.row_id.dtype.kind not in 'iu'
            or not catalog.color.isin(['B','W']).all() or (catalog.row_id<0).any()
            or parent_roles[['player_id','role']].isna().any(axis=None) or not parent_roles.player_id.is_unique
            or not 1<=minimum_per_color<=per_color):
        raise ValueError('Unique raw row identities, colors and parent training roles required')
    available=np.asarray(available_rows)
    if available.ndim!=1 or available.dtype.kind not in 'iu' or len(np.unique(available))!=len(available) or np.any(available<0):
        raise ValueError('Unique explicit feature-availability row identities required')
    rows=catalog.loc[catalog.hd.le(1)].drop_duplicates('sgf_sha256',keep=False)
    rows=rows.loc[rows.player_id.isin(parent_roles.loc[parent_roles.role.eq('train'),'player_id'])]
    rows=rows.loc[rows.row_id.isin(available)]
    counts=rows.groupby(['player_id','color']).size().unstack(fill_value=0).reindex(columns=['B','W'],fill_value=0)
    eligible=counts.index[counts.min(axis=1).ge(minimum_per_color)]
    rng=np.random.default_rng(seed);chosen=[]
    for _,group in rows.loc[rows.player_id.isin(eligible)].groupby(['player_id','color'],sort=True):
        chosen.extend(rng.choice(group.row_id.to_numpy(),min(per_color,len(group)),replace=False).tolist())
    return rows.loc[rows.row_id.isin(chosen)].sort_values('row_id').reset_index(drop=True)


def filter_later_roles(rows,roles):
    if (roles[['player_id','role']].isna().any(axis=None) or not roles.player_id.is_unique
            or not rows.row_id.is_unique or not rows.row_id.is_monotonic_increasing):
        raise ValueError('Ordered initial selection and unique later player roles required')
    return rows.loc[rows.player_id.isin(roles.loc[roles.role.eq('train'),'player_id'])].reset_index(drop=True)
