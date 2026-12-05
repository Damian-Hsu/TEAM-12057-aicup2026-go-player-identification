"""Source roster selection, independent of feature extraction and model training."""
import hashlib
import re
from collections import defaultdict
from functools import cache

import numpy as np
import pandas as pd

RANKS = ('D','C','B','A','1D','2D','3D','4D','5D','6D')
_COMPACT = re.compile(r'\(\s*;\s*SZ\[19\]\s*HD\[\d+\]\s*((?:;\s*[BW]\[(?:[a-s]{2})?\]\s*)+)\)')
_MOVE = re.compile(r';\s*([BW])\[([^\]]*)\]')
_LETTERS = 'abcdefghijklmnopqrs'
_TRANSFORMS = [
    {a+b:_LETTERS[(18-x) if flip_x else x]+_LETTERS[(18-y) if flip_y else y]
     for i,a in enumerate(_LETTERS) for j,b in enumerate(_LETTERS)
     for x,y in [(j,i) if swap else (i,j)]} | {'':'..'}
    for swap in (False,True) for flip_x in (False,True) for flip_y in (False,True)]


def match_signature(sgf, handicap):
    parsed = _COMPACT.fullmatch(sgf.strip())
    if parsed is None:
        return None
    moves = _MOVE.findall(parsed[1])
    canonical = min(''.join(color+transform[point] for color,point in moves) for transform in _TRANSFORMS)
    return handicap, hashlib.sha256(canonical.encode('ascii')).digest()


def balanced_candidates(source_order, available_keys, protected, excluded_players, ranks=RANKS):
    cached = set(map(tuple,available_keys))
    blocked_ids = {(k[0],k[2]) for k in protected}
    grouped = {rank:defaultdict(lambda:{'B':[],'W':[]}) for rank in ranks}
    for key in map(tuple,source_order):
        rank,player,_,color = key
        if key in cached and player not in excluded_players and (rank,key[2]) not in blocked_ids:
            grouped[rank][player][color].append(key)
    proposed = {rank:{p:c for p,c in players.items()
        if c['B'] and c['W'] and len(c['B'])+len(c['W'])>=27}
        for rank,players in grouped.items()}
    required = set(protected)
    required.update(k for players in proposed.values() for colors in players.values()
                    for games in colors.values() for k in games)
    return proposed, required


def balanced_source(source_order, available_keys, protected, excluded_players, signatures,
                    *, ranks=RANKS, per_rank=200):
    proposed,_ = balanced_candidates(source_order,available_keys,protected,excluded_players,ranks)
    if set(protected)-signatures.keys():
        raise ValueError('Protected source games lack auditable raw-SGF signatures')
    occupied = {signatures[k] for k in protected}
    blocked_ids = {(k[0],k[2]) for k in protected}
    for players in proposed.values():
        for pools in players.values():
            local = set()
            for color,games in pools.items():
                unique = []
                for key in games:
                    sig = signatures.get(key)
                    if sig is not None and sig not in occupied and sig not in local:
                        local.add(sig)
                        unique.append(key)
                pools[color] = unique
    capacity = {rank:sum(len(c['B'])>=14 and len(c['W'])>=13 for c in players.values())
                for rank,players in proposed.items()}
    assigned = {rank:[] for rank in ranks}
    owners = set()
    for rank in sorted(ranks,key=capacity.get):
        for black in sorted(range(26),key=lambda n:(abs(n-13),-n)):
            needed = {'B':black+1,'W':26-black}
            for player,pools in proposed[rank].items():
                if player in owners:
                    continue
                chosen = {color:[k for k in pools[color] if signatures[k] not in occupied
                    and (k[0],k[2]) not in blocked_ids][:count] for color,count in needed.items()}
                if any(len(chosen[c])!=n for c,n in needed.items()):
                    continue
                pick = chosen['B']+chosen['W']
                if len({(k[0],k[2]) for k in pick})!=27:
                    continue
                owners.add(player)
                occupied.update(signatures[k] for k in pick)
                blocked_ids.update((k[0],k[2]) for k in pick)
                assigned[rank].append(dict(rank=rank,player=player,
                    train=chosen['B'][1:]+chosen['W'][1:],validation=[chosen['B'][0],chosen['W'][0]]))
                if len(assigned[rank])==per_rank:
                    break
            if len(assigned[rank])==per_rank:
                break
        if len(assigned[rank])!=per_rank:
            raise ValueError(f'Source supply cannot fill rank {rank}: {len(assigned[rank])}/{per_rank}')
    return [row for rank in ranks for row in assigned[rank]]


def balanced_parent_keys(cohort, catalog):
    """Project regenerated balanced roles onto raw row IDs and cohort-order classes."""
    identity = ['rank','player_id','game_id','color']
    required = {'row_id',*identity,'sgf_sha256','sgf_sha256_v11','hd'}
    if not required <= set(catalog) or catalog[list(required)].isna().any(axis=None):
        raise ValueError('Raw catalog lacks complete source identities and hash scopes')
    if (not catalog.row_id.is_unique or catalog.duplicated(identity).any()
            or not pd.api.types.is_integer_dtype(catalog.row_id) or (catalog.row_id < 0).any()):
        raise ValueError('Raw row IDs and source identities must be unique nonnegative integers')
    players = [entry['player'] for entry in cohort]
    if not players or len(set(players)) != len(players):
        raise ValueError('Balanced cohort player classes must be unique')
    index = catalog.set_index(identity)
    rows, used = [], set()
    for role, count in (('train',25),('validation',2)):
        for class_id, entry in enumerate(cohort):
            keys = entry[role]
            if len(keys) != count or (role=='validation' and {k[3] for k in keys} != {'B','W'}):
                raise ValueError('Balanced role count or held-out colors differ')
            for key in keys:
                if (len(key) != 4 or list(key[:2]) != [entry['rank'],entry['player']]
                        or key[3] not in ('B','W') or tuple(key) in used):
                    raise ValueError('Balanced source identity or perspective is repeated')
                if tuple(key) not in index.index:
                    raise ValueError('Balanced source game is absent from raw catalog')
                raw = index.loc[tuple(key)]
                used.add(tuple(key))
                rows.append(dict(key=f"balanced_source:{int(raw.row_id)}",row_id=int(raw.row_id),
                    source_order=len(rows),class_id=class_id,role=role,
                    rank=key[0],player_id=key[1],game_id=key[2],color=key[3],
                    sgf_sha256=raw.sgf_sha256,sgf_sha256_v11=raw.sgf_sha256_v11,hd=int(raw.hd)))
    result = pd.DataFrame(rows)
    if not result.row_id.is_unique:
        raise ValueError('Balanced roles reuse the same raw game')
    return result


@cache
def sequence_transform_table():
    table = np.full((8,362),361,np.uint16)
    transforms = [lambda x,y:(x,y),lambda x,y:(18-y,x),lambda x,y:(18-x,18-y),lambda x,y:(y,18-x),
                  lambda x,y:(18-x,y),lambda x,y:(x,18-y),lambda x,y:(y,x),lambda x,y:(18-y,18-x)]
    for i,transform in enumerate(transforms):
        for point in range(361):
            x,y = transform(point%19,point//19)
            table[i,point] = y*19+x
    table.setflags(write=False)
    return table


def sequence_fingerprint(sgf):
    """Colored full-sequence D4 hash, preserving passes and ignoring root HD."""
    moves = re.findall(r';([BW])\[([a-s]{2})?\]',sgf)
    if not moves:
        raise ValueError('Cannot fingerprint a game without moves')
    colors = np.fromiter((c=='W' for c,p in moves),dtype=np.uint16)*362
    points = np.array([361 if not p else (ord(p[1])-97)*19+ord(p[0])-97 for c,p in moves],np.int64)
    table = sequence_transform_table()
    canonical = min(row.astype('>u2',copy=False).tobytes() for row in table[:,points]+colors[None,:])
    return hashlib.sha256(canonical).digest()


def extension_candidates(indexed_raw_games, base_keys, protected_hashes):
    """Apply the original metadata screens before binding raw SGF contents."""
    idx = indexed_raw_games.sort_values('row_id')
    players = set(base_keys.player_id)
    used = set(base_keys.key.str.split(':').str[1].astype(int))
    raw = idx.loc[idx.player_id.astype(str).isin(players)&idx.hd.le(1)&~idx.row_id.isin(used)
        &~idx.sgf_sha256.isin(protected_hashes)&~idx.sgf_sha256_v11.isin(protected_hashes)]
    return raw.drop_duplicates('sgf_sha256').drop_duplicates('sgf_sha256_v11').sort_values('row_id').reset_index(drop=True)


def deep_player_extension(indexed_raw_games, base_keys, protected_sgfs, official_sgfs,
                          *, seed=20261750, extra=25):
    """Recreate the first per-player extra-game tranche from raw source rows."""
    required = {'row_id','player_id','rank','color','game_id','sgf_content','sgf_sha256','sgf_sha256_v11','hd'}
    if not required<=set(indexed_raw_games):
        raise ValueError('Raw source rows require pinned row IDs and both historical SGF hash scopes')
    if not indexed_raw_games.row_id.is_unique:
        raise ValueError('Historical source row_id is not unique')
    protected = {hashlib.sha256(s.encode()).hexdigest() for s in protected_sgfs}
    raw = extension_candidates(indexed_raw_games,base_keys,protected)
    blocked = {sequence_fingerprint(s) for s in protected_sgfs}
    seen,accepted,hashes = set(),[],[]
    for i,row in enumerate(raw.itertuples(index=False)):
        if hashlib.sha256(row.sgf_content.encode()).hexdigest()!=row.sgf_sha256:
            raise ValueError('Raw SGF does not match its historical source index')
        value = sequence_fingerprint(row.sgf_content)
        if value not in blocked and value not in seen:
            seen.add(value)
            accepted.append(i)
            hashes.append(value.hex())
    eligible = raw.iloc[accepted].assign(d4_sha256=hashes)
    rng = np.random.default_rng(seed)
    chosen = [g.iloc[np.sort(rng.choice(len(g),min(len(g),extra),replace=False))]
              for player,g in eligible.groupby('player_id')]
    if not chosen:
        raise ValueError('No eligible extra games')
    selected = pd.concat(chosen,ignore_index=True).sort_values('row_id').reset_index(drop=True)
    exact = set(selected.sgf_sha256)|set(selected.sgf_sha256_v11)
    d4 = {bytes.fromhex(s) for s in selected.d4_sha256}
    for sgf in official_sgfs:
        if hashlib.sha256(sgf.encode()).hexdigest() in exact or sequence_fingerprint(sgf) in d4:
            raise ValueError('Generated selection overlaps an official pool')
    return selected


def extension_training_roles(selected, parent_classes, *, key_prefix='deep50:'):
    """Bind newly selected source rows to the parent cohort's existing class order."""
    classes = parent_classes[['player_id','class_id']].drop_duplicates()
    if not classes.player_id.is_unique or not classes.class_id.is_unique or classes.isna().any().any():
        raise ValueError('Parent cohort must have one unambiguous class per player')
    if not selected.row_id.is_unique:
        raise ValueError('Repeated selected source row')
    ordered = selected[['row_id','player_id']].sort_values('row_id').reset_index(drop=True)
    labels = ordered.player_id.map(classes.set_index('player_id').class_id)
    if labels.isna().any():
        raise ValueError('Selected player is absent from the parent class order')
    return pd.DataFrame(dict(key=key_prefix+ordered.row_id.astype(str),
        player_id=ordered.player_id,class_id=labels.astype(np.int64)))


def per_move_source_roles(training_rows, *, players=2000, games=12, seed=20261410):
    """Select training players and per-player games, preserving the original source row order."""
    required = ['row_id','player_id','color','hd']
    if (training_rows[required].isna().any(axis=None) or not training_rows.row_id.is_unique
            or not pd.api.types.is_integer_dtype(training_rows.row_id)
            or (training_rows.row_id < 0).any()
            or not training_rows.color.isin(['B','W']).all()):
        raise ValueError('Incomplete or repeated move-source training identities')
    if players < 2 or players%2 or games < 1:
        raise ValueError('An even player count and positive games per player are required')
    rng = np.random.default_rng(seed)
    counts = training_rows.groupby('player_id').size()
    eligible = np.sort(counts.index[counts.ge(games)].to_numpy())
    if len(eligible) < players:
        raise ValueError('Training source cannot supply the required players')
    chosen = np.sort(rng.choice(eligible,players,replace=False))
    picked = []
    for player in chosen:
        rows = training_rows.loc[training_rows.player_id.eq(player)]
        picked.append(rows.iloc[rng.choice(len(rows),games,replace=False)])
    selected = pd.concat(picked,ignore_index=True)
    selected['key'] = selected.row_id.astype(str)
    labels = selected[['key','player_id','color','hd']].copy()
    halves = [selected.loc[selected.player_id.isin(group)].reset_index(drop=True)
              for group in (chosen[:players//2],chosen[players//2:])]
    return selected,labels,halves


def geometric_behavior_sources(catalog, player_roles, *, seed=20261121, per_color=8, minimum_games=4):
    """Select full-game source rows with the original player/color RNG schedule."""
    index = catalog[['row_id', 'player_id', 'color', 'sgf_sha256', 'hd']]
    index = index[index.hd.le(1)].drop_duplicates('sgf_sha256', keep=False)
    index = index[index.player_id.isin(player_roles.loc[player_roles.role.eq('train'), 'player_id'])]
    rng, rows = np.random.default_rng(seed), []
    for _, group in index.groupby('player_id', sort=True):
        if len(group) < minimum_games:
            continue
        for _, color_group in group.groupby('color', sort=True):
            rows.extend(rng.choice(color_group.row_id.to_numpy(), min(per_color, len(color_group)), replace=False).tolist())
    return index[index.row_id.isin(rows)].sort_values('row_id').reset_index(drop=True)
