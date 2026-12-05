"""Select disjoint source games for mixed-color validation pool templates."""
from collections import Counter
import json

import numpy as np
import pandas as pd

from .source_roles import STRATA, assign_candidate_profiles


def _metadata(index):
    columns = ['row_id','player_id','color','sgf_sha256','n_moves','hd']
    if (not set(columns) <= set(index) or index[columns].isna().any(axis=None)
            or not index.row_id.is_unique or not index.sgf_sha256.is_unique
            or not index.color.isin(['B','W']).all() or not index.hd.isin([0,1]).all()):
        raise ValueError('Pool source metadata must have unique clean game identities')
    return index[columns]


def _frames(index, records, questions, expected_candidates, expected_queries):
    games = pd.DataFrame(records,columns=['player_id','row_id','use','slot'])
    games = games.merge(index.drop(columns='player_id'),on='row_id',validate='one_to_one')
    q = pd.DataFrame(questions,columns=['question_id','player_id','num_games','official','row_ids','target'])
    if (len(games) != expected_candidates+expected_queries or not games.row_id.is_unique
            or not games.sgf_sha256.is_unique or not games.hd.le(1).all()
            or not games.use.eq('candidate').sum() == expected_candidates):
        raise ValueError('Candidate and query source games overlap or differ from template size')
    return games,q


def color_pool(index, players, candidate_black_counts, query_colors, *, seed):
    """Shuffle reference color quotas, then pop unused query games in template order."""
    index = _metadata(index)
    rng = np.random.default_rng(seed)
    players = np.array(sorted(players),dtype=str)
    n_black = np.asarray(candidate_black_counts).copy()
    if len(set(players)) != len(players) or len(n_black) != len(players):
        raise ValueError('Candidate player supply differs from template')
    if n_black.dtype.kind not in 'iu' or np.any((n_black<0)|(n_black>10)):
        raise ValueError('Reference template must provide ten games per candidate')
    rng.shuffle(n_black)
    available = {(p,c):rng.permutation(g.row_id.to_numpy()).tolist()
                 for (p,c),g in index[index.player_id.isin(players)].groupby(['player_id','color'],sort=True)}
    records,questions,constrained = [],[],0
    for player,nb in zip(players,n_black,strict=True):
        chosen = []
        for color,count in [('B',int(nb)),('W',10-int(nb))]:
            pool = available.get((player,color),[])
            if len(pool)<count:
                raise ValueError('Insufficient source reference color games')
            chosen += pool[:count]
            del pool[:count]
        records.extend((player,r,'candidate',j) for j,r in enumerate(chosen))
    for i,colors in enumerate(query_colors):
        if not colors or any(c not in ('B','W') for c in colors):
            raise ValueError('Invalid query color template')
        needs = Counter(colors)
        valid = [p for p in players if all(len(available.get((p,c),[]))>=n for c,n in needs.items())]
        if not valid:
            raise ValueError('Insufficient unused source query games')
        constrained += len(valid) != len(players)
        player = str(rng.choice(valid))
        rows = [int(available[player,color].pop()) for color in colors]
        records.extend((player,r,'query',j) for j,r in enumerate(rows))
        questions.append((f'q_{i:04d}',player,len(colors),True,json.dumps(rows),int(np.searchsorted(players,player))))
    games,q = _frames(index,records,questions,len(players)*10,sum(map(len,query_colors)))
    return games,q,constrained


def matched_pool(index, eligible, demands, query_specs, *, seed=None, rng=None, answer_players=None):
    """Continue profile-assignment RNG through reference and globally unique query selection."""
    index = _metadata(index)
    eligible = _metadata(eligible)
    if rng is None:
        if seed is None:
            raise ValueError('An explicit source pool seed or RNG is required')
        rng = np.random.default_rng(seed)
    if not set(eligible.row_id) <= set(index.row_id):
        raise ValueError('Eligible source rows are outside the canonical raw index')
    canonical = index.set_index('row_id').loc[eligible.row_id]
    for name in ('player_id','color','sgf_sha256','n_moves','hd'):
        if not np.array_equal(canonical[name].to_numpy(),eligible[name].to_numpy()):
            raise ValueError('Eligible source identities differ from canonical raw metadata')
    counts = eligible.groupby(['player_id','color','hd']).size().unstack(['color','hd'],fill_value=0).reindex(columns=STRATA,fill_value=0)
    assigned = assign_candidate_profiles(counts,demands,rng)
    chosen = sorted(assigned.values())
    have = {(p,c,int(h)):rng.permutation(g.row_id.to_numpy()).tolist()
            for (p,c,h),g in eligible[eligible.player_id.isin(chosen)].groupby(['player_id','color','hd'],sort=True)}
    for player in chosen:
        for color,hd in STRATA:
            have.setdefault((player,color,hd),[])
    records,questions,availability = [],[],[]
    for template_player,player in sorted(assigned.items()):
        rows = []
        for (color,hd),n in zip(STRATA,demands.loc[template_player].to_numpy(),strict=True):
            rows += have[player,color,hd][:int(n)]
            del have[player,color,hd][:int(n)]
        records.extend((player,int(r),'candidate',j) for j,r in enumerate(rows))
    answer_order = chosen if answer_players is None else list(answer_players)
    if not set(answer_order) <= set(chosen) or len(set(answer_order)) != len(answer_order):
        raise ValueError('Answer-eligible source accounts must be unique selected candidates')
    for i,specs in enumerate(query_specs):
        if not specs or any(tuple(spec) not in STRATA for spec in specs):
            raise ValueError('Invalid query color/handicap template')
        specs = list(map(tuple,specs))
        needs = Counter(specs)
        options = [p for p in answer_order if all(len(have[p,*k])>=n for k,n in needs.items())]
        if not options:
            raise ValueError('Insufficient unused source query strata')
        availability.append(len(options))
        player = str(rng.choice(options))
        rows = [int(have[player,*spec].pop()) for spec in specs]
        records.extend((player,r,'query',j) for j,r in enumerate(rows))
        questions.append((f'q_{i:04d}',player,len(specs),True,json.dumps(rows),chosen.index(player)))
    games,q = _frames(index,records,questions,int(demands.to_numpy().sum()),sum(map(len,query_specs)))
    return games,q,dict(assigned=assigned,query_available_players=availability)
