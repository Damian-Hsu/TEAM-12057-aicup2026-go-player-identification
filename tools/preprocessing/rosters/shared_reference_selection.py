"""Freeze disjoint source roles and balanced game slots for reference-set training."""
import numpy as np
import pandas as pd

BASE='balanced_train'
MOVE='move_train'


def color_counts(rows,blocked):
    required=['row_id','player_id','color','hd']
    if (rows[required].isna().any(axis=None) or not rows.row_id.is_unique
            or not pd.api.types.is_integer_dtype(rows.row_id) or (rows.row_id<0).any()):
        raise ValueError('Source rows require unique complete raw identities')
    eligible=rows[rows.hd.le(1)&~rows.player_id.isin(blocked)]
    if not eligible.color.isin(['B','W']).all():raise ValueError('Invalid source color')
    both=eligible.groupby(['player_id','color']).size().unstack(fill_value=0).reindex(columns=['B','W'],fill_value=0)
    return both[both.sum(axis=1).ge(12)&both.min(axis=1).gt(0)]


def freeze_roles(base,move,blocked,*,seed=20261585,held_base=92,held_move=58):
    e,t=color_counts(base,blocked),color_counts(move,blocked)
    ei,ti=set(e.index),set(t.index)
    if len(ei)<held_base or len(ti-ei)<held_move:
        raise ValueError('Source families cannot supply the held-player roles')
    rng=np.random.default_rng(seed)
    rows=[]
    for source,counts,players,number in ((BASE,e,ei,held_base),(MOVE,t,ti-ei,held_move)):
        ordered=sorted(players)
        held=set(rng.choice(np.array(ordered,dtype=str),number,replace=False))
        for player in ordered:
            rows.append((player,source,'early_stop_only' if player in held else 'gradient',
                         int(counts.at[player,'B']),int(counts.at[player,'W'])))
    result=pd.DataFrame(rows,columns=['player_id','preferred_source','hs_role','available_B','available_W']).sort_values('player_id')
    if not result.player_id.is_unique or set(result.player_id)&set(blocked):
        raise ValueError('Reference source roles overlap excluded identities')
    return result.reset_index(drop=True)


def select_games(base,move,roles,*,seed=20261586):
    if (not roles.player_id.is_unique or not roles.preferred_source.isin([BASE,MOVE]).all()
            or not roles.hs_role.isin(['gradient','early_stop_only']).all()):
        raise ValueError('Reference source roles repeat or use unknown families')
    sources={BASE:base,MOVE:move}
    for rows in sources.values():
        color_counts(rows,set())
        if rows.key.isna().any() or not rows.key.is_unique:raise ValueError('Source game keys repeat or are missing')
    groups={name:{player:rows.sort_values('row_id') for player,rows in source.groupby('player_id',sort=False)}
            for name,source in sources.items()}
    rng=np.random.default_rng(seed)
    chosen=[]
    for role in roles.itertuples(index=False):
        if role.player_id not in groups[role.preferred_source]:raise ValueError('Reference role player has no source games')
        a=groups[role.preferred_source][role.player_id]
        if (not a.hd.le(1).all() or a.color.nunique()!=2
                or len(a)<12 or role.preferred_source==MOVE and len(a)!=12):
            raise ValueError('Reference role games cannot supply the original selection')
        if role.preferred_source==BASE:
            ix=np.concatenate([rng.permutation(np.flatnonzero(a.color.eq(color)))[:6] for color in ('B','W')])
            if len(ix)<12:
                ix=np.r_[ix,rng.permutation(np.setdiff1d(np.arange(len(a)),ix))[:12-len(ix)]]
            a=a.iloc[ix].sort_values('row_id')
        chosen.append(a.assign(hs_role=role.hs_role,source=role.preferred_source,game_slot=np.arange(12)))
    if not chosen:raise ValueError('No reference source roles')
    result=pd.concat(chosen,ignore_index=True)
    if not result.key.is_unique or not result.row_id.is_unique:raise ValueError('Selected reference source games overlap')
    return result
