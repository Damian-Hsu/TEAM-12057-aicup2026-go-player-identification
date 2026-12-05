"""Pure source-ordered panel and training-depth selection with D4 match exclusions."""
from collections import Counter, defaultdict

from .known_player_selection import source_keys
from .selection import RANKS


def cross_color_candidates(source_order, protected, *, per_rank=60):
    previous = {tuple(row['key']) for row in protected}
    accounts = {key[1] for key in previous}
    groups = defaultdict(lambda: defaultdict(list))
    for key in source_keys(source_order):
        if key[1] not in accounts:
            groups[key[:2]][key[3]].append(key)
    prepool, counts = {}, Counter()
    for group, colors in groups.items():
        if min(len(colors['B']), len(colors['W'])) >= 10 and counts[group[0]] < per_rank+20:
            prepool[group] = [colors[color][:10] for color in ('B', 'W')]
            counts[group[0]] += 1
    return prepool


def cross_color_source(prepool, protected, signatures, *, per_rank=60):
    previous_keys = {tuple(row['key']) for row in protected}
    previous = {signatures[k] for k in previous_keys if k in signatures}
    wanted = {k for colors in prepool.values() for games in colors for k in games}
    resolved = {k: signatures[k] for k in wanted-previous_keys if k in signatures}
    duplicates = Counter(resolved.values())
    selected, players, counts = [], set(), Counter()
    for (rank, player), colors in prepool.items():
        if player in players or counts[rank] >= per_rank:
            continue
        available = [[k for k in games if k in resolved and resolved[k] not in previous
                      and duplicates[resolved[k]] == 1] for games in colors]
        if min(map(len, available)) >= 7:
            selected.extend(k for games in available for k in games[:7])
            players.add(player)
            counts[rank] += 1
    if set(counts) != set(RANKS) or set(counts.values()) != {per_rank}:
        raise ValueError('Insufficient source-ordered cross-color accounts: '+str(dict(counts)))
    return [dict(key=list(k), role='reference' if i % 7 < 5 else 'query') for i,k in enumerate(selected)]


def depth_candidates(source_order, known, protected, *, prepool_per_rank=145, candidate_games=23):
    previous = {tuple(row['key']) for row in [*known, *protected]}
    labels = {row['key'][1]: label for label,row in enumerate(known[::10])}
    if len(labels)*10 != len(known):
        raise ValueError('Known-player classes must contain ten contiguous source games')
    for label, start in enumerate(range(0,len(known),10)):
        if any(r['key'][1] != known[start]['key'][1] for r in known[start:start+10]):
            raise ValueError('Known-player source class order differs')
    extras = defaultdict(list)
    for key in source_keys(source_order):
        label = labels.get(key[1])
        if label is not None and key not in previous:
            extras[label].append(key)
    prepool, counts = {}, Counter()
    for label,row in enumerate(known[::10]):
        rank = row['key'][0]
        if len(extras[label]) >= candidate_games and counts[rank] < prepool_per_rank:
            prepool[label] = extras[label][:candidate_games]
            counts[rank] += 1
    return prepool


def depth_source(prepool, known, protected, signatures, *, per_rank=100, games_per_player=17):
    previous_keys = {tuple(row['key']) for row in [*known, *protected]}
    previous = {signatures[k] for k in previous_keys if k in signatures}
    wanted = {k for keys in prepool.values() for k in keys}
    resolved = {k: signatures[k] for k in wanted-previous_keys if k in signatures}
    duplicates = Counter(resolved.values())
    selected, extras, counts = [], [], Counter()
    for label,keys in prepool.items():
        rank = known[label*10]['key'][0]
        if counts[rank] >= per_rank:
            continue
        available = [k for k in keys if k in resolved and resolved[k] not in previous
                     and duplicates[resolved[k]] == 1]
        if len(available) >= games_per_player:
            selected.append(label)
            extras.extend(dict(key=list(k), old_class=label) for k in available[:games_per_player])
            counts[rank] += 1
    if set(counts) != set(RANKS) or set(counts.values()) != {per_rank}:
        raise ValueError('Insufficient source-ordered training-depth accounts: '+str(dict(counts)))
    return dict(selected_old_classes=selected, additional_games=extras)


def extension_candidates(source_order, bank, historical):
    accounts = {tuple(row['key'][:2]) for row in bank}
    fixed = {tuple(row['key']) for row in [*bank, *historical]}
    fixed_ids = {key[2] for key in fixed}
    candidates = defaultdict(list)
    for key in source_keys(source_order):
        if key[:2] in accounts:
            candidates[key[0],key[1],key[3]].append(key)
    unused = {k for group in candidates.values() for k in group if k[2] not in fixed_ids}
    return candidates, unused, fixed


def extend_queries(source_order, bank, historical, signatures):
    candidates, unused, fixed = extension_candidates(source_order, bank, historical)
    previous = {tuple(row['key']) for row in bank}
    if previous-signatures.keys():
        raise ValueError('Unresolved original panel match keys')
    forbidden = {signatures[k] for k in fixed if k in signatures}
    duplicates = Counter(signatures[k] for k in unused if k in signatures)
    extra = {}
    for group,keys in candidates.items():
        for key in keys:
            signature = signatures.get(key)
            if key in unused and signature not in forbidden and duplicates[signature] == 1:
                extra[group] = dict(key=list(key),role='query')
                break
    accounts = {tuple(row['key'][:2]) for row in bank}
    missing = [(r,p,c) for r,p in sorted(accounts) for c in ('B','W') if (r,p,c) not in extra]
    if missing:
        raise ValueError('Missing query color slots: '+str(missing))
    if len(bank) % 7:
        raise ValueError('Original panel source layout is not divisible into seven-game blocks')
    extended = []
    for start in range(0,len(bank),7):
        block = bank[start:start+7]
        rank,player,_,color = block[0]['key']
        if (any((r['key'][0],r['key'][1],r['key'][3]) != (rank,player,color) for r in block)
                or [r['role'] for r in block] != ['reference']*5+['query']*2):
            raise ValueError('Unexpected original panel source layout')
        extended.extend([*block,extra[rank,player,color]])
    unresolved = sorted({tuple(row['key']) for row in historical}-signatures.keys())
    return extended, unresolved
