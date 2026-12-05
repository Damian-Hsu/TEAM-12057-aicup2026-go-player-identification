"""Reserve research candidates and queries while preserving source-index and RNG order."""
from collections import Counter

import numpy as np

from .source_roles import STRATA


def reserve_pool(rows, counts, template, rng):
    candidates,questions = template
    candidates = np.asarray(candidates)
    if (candidates.ndim != 2 or candidates.shape[1] != len(STRATA)
            or candidates.dtype.kind not in 'iu' or (candidates<0).any()
            or not np.all(candidates.sum(axis=1)==10) or not len(candidates)):
        raise ValueError('Research candidate template must provide ten games over the four strata')
    if (list(counts.columns) != STRATA or not counts.index.is_unique
            or counts.to_numpy().dtype.kind not in 'iu' or (counts.to_numpy()<0).any()
            or not rows.index.is_unique or rows.index.dtype.kind not in 'iu'
            or not rows.row_id.is_unique or rows[['player_id','color','hd']].isna().any(axis=None)):
        raise ValueError('Research supply counts or source row axes differ')
    actual = rows.groupby(['player_id','color','hd']).size().unstack(['color','hd'],fill_value=0).reindex(columns=STRATA,fill_value=0)
    if not np.array_equal(actual.reindex(counts.index).to_numpy(),counts.to_numpy()):
        raise ValueError('Research declared supply differs from actual source rows')
    supplies = counts.to_numpy()
    players = counts.index.to_numpy()
    demand_order = sorted(range(len(candidates)),key=lambda i:np.all(supplies>=candidates[i],axis=1).sum())
    available = np.ones(len(players),dtype=bool)
    assigned = []
    for i in demand_order:
        options = np.flatnonzero(available & np.all(supplies>=candidates[i],axis=1))
        if not len(options):raise ValueError('No research player supplies candidate template '+str(i))
        pick = rng.choice(options)
        available[pick] = False
        assigned.append((players[pick],candidates[i]))
    assigned.sort(key=lambda row:row[0])
    chosen = [p for p,_ in assigned]
    source = rows[rows.player_id.isin(chosen)]
    have = {key:rng.permutation(group.index.to_numpy()).tolist()
            for key,group in source.groupby(['player_id','color','hd'],sort=True)}
    support = np.empty((len(candidates),10),dtype=np.int64)
    for i,(player,needs) in enumerate(assigned):
        collected = []
        for (color,hd),need in zip(STRATA,needs,strict=True):
            games = have.setdefault((player,color,hd),[])
            collected.extend(games[:need])
            del games[:need]
        support[i] = collected
    query,targets = [],[]
    for specs in questions:
        specs = list(map(tuple,specs))
        if not specs or any(k not in STRATA for k in specs):
            raise ValueError('Invalid research query stratum template')
        needs = Counter(specs)
        options = [i for i,p in enumerate(chosen) if all(len(have[p,*k])>=n for k,n in needs.items())]
        if not options:raise ValueError('No research player supplies query template '+str(len(query)))
        target = int(rng.choice(options))
        targets.append(target)
        query.append(np.array([have[chosen[target],*spec].pop() for spec in specs]))
    flat = np.concatenate([support.ravel(),*query])
    if len(set(flat)) != len(flat):raise ValueError('Research reference/query source rows overlap')
    return np.array(chosen),support,query,np.array(targets)
