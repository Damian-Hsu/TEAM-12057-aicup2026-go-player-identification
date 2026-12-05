"""Ordered source selection for known-player training and disjoint validation."""
from collections import defaultdict
import hashlib

from .selection import RANKS


def source_keys(values):
    keys = [tuple(value) for value in values]
    if any(len(k) != 4 or k[0] not in RANKS or k[3] not in ('B', 'W')
           or any(not isinstance(v, str) or not v for v in k) for k in keys):
        raise ValueError('Malformed source game identity')
    if len(set(keys)) != len(keys):
        raise ValueError('Repeated source game identity')
    return keys


def exclusion_players(players, targets, *, per_rank=30):
    """Take the first source-ordered accounts of each rank before global exclusion."""
    if len(players) != len(targets) or per_rank < 1:
        raise ValueError('Invalid source exclusion axes')
    groups = [[] for _ in RANKS]
    for player, target in zip(players, targets, strict=True):
        if not isinstance(player, str) or not player or type(target) is not int or not 0 <= target < len(RANKS):
            raise ValueError('Invalid source player or target')
        groups[target].append(player)
    if len(set(players)) != len(players) or any(len(g) < per_rank for g in groups):
        raise ValueError('Insufficient unique source exclusion accounts')
    return {p for group in groups for p in group[:per_rank]}


def _ordered_players(groups, rank, minimum):
    return sorted({p for (r, p, _), games in groups.items() if r == rank and len(games) >= minimum},
                  key=lambda p: hashlib.sha256(('10887' + p).encode()).hexdigest())


def _color_rows(groups, rank, player, minimum):
    return sorted(((key, games) for key, games in groups.items()
                   if key[:2] == (rank, player) and len(games) >= minimum),
                  key=lambda item: (-len(item[1]), item[0][2]))[0][1]


def training_keys(source_order, excluded, *, per_rank=200, games_per_player=10):
    """Hash-order players; choose their longest eligible color, breaking ties B first."""
    if per_rank < 1 or games_per_player < 1:
        raise ValueError('Invalid source quota')
    keys = source_keys(source_order)
    groups = defaultdict(list)
    for key in keys:
        if key[1] not in excluded:
            groups[key[0], key[1], key[3]].append(key)
    selected, used = [], set()
    for rank in RANKS:
        count = 0
        for player in _ordered_players(groups, rank, games_per_player):
            if player in used:
                continue
            selected.extend(_color_rows(groups, rank, player, games_per_player)[:games_per_player])
            used.add(player)
            count += 1
            if count == per_rank:
                break
        if count != per_rank:
            raise ValueError(f'Insufficient unique training players for {rank}: {count}/{per_rank}')
    return [dict(key=list(k), role='train', file_group=0) for k in selected]


def development_keys(validation_order, *, per_role_per_rank=10, games_per_player=10):
    """Split disjoint hash-ordered validation accounts, preserving within-color order."""
    keys = source_keys(validation_order)
    groups = defaultdict(list)
    for key in keys:
        groups[key[0], key[1], key[3]].append(key)
    selected = []
    for role, start in (('dev', 0), ('test', per_role_per_rank)):
        for rank in RANKS:
            players = _ordered_players(groups, rank, games_per_player)[start:start+per_role_per_rank]
            if len(players) != per_role_per_rank:
                raise ValueError('Insufficient disjoint validation players for ' + rank)
            for player in players:
                selected.extend(dict(key=list(k), role=role, file_group=1) for k in
                                _color_rows(groups, rank, player, games_per_player)[:games_per_player])
    source_keys([r['key'] for r in selected])
    role_players = {role: {r['key'][1] for r in selected if r['role'] == role} for role in ('dev', 'test')}
    if role_players['dev'] & role_players['test']:
        raise ValueError('Development and test source accounts overlap across ranks')
    return selected


def transfer_keys(validation_rows, protected, *, expected_players=774, games_per_player=20):
    """Retain source-ordered validation groups after account and dual-hash exclusions."""
    source_keys([r['key'] for r in validation_rows])
    source_keys([r['key'] for r in protected])
    players = {r['key'][1] for r in protected}
    hashes = {field: {r[field] for r in protected} for field in ('sha_v10', 'sha_v11')}
    groups = defaultdict(list)
    for row in validation_rows:
        if row['key'][1] not in players and all(row[f] not in h for f, h in hashes.items()):
            groups[row['key'][1]].append(row)
    if len(groups) != expected_players or any(len(g) != games_per_player for g in groups.values()):
        raise ValueError('Unexpected eligible transfer player groups')
    rows = [r for g in groups.values() for r in g]
    if any(len({r[f] for r in rows}) != len(rows) for f in hashes):
        raise ValueError('Duplicate transfer source hashes')
    return [dict(key=r['key'], sha_v11=r['sha_v11'],
                 role='reference' if i % games_per_player < games_per_player // 2 else 'query')
            for i, r in enumerate(rows)]
