"""Regenerate parent account exclusions from raw identities and validation membership."""
from collections import defaultdict
import hashlib

import numpy as np

from .known_player_selection import source_keys
from .selection import RANKS


def _order(namespace, *values):
    return hashlib.sha256('|'.join((namespace, '10887', *values)).encode()).hexdigest()


def rebuild(source_order, catalog, validation_rows, *, protected_per_rank=60,
            minimum_protection_games=20, players_per_rank=100, games_per_player=10):
    """Apply the original account/hash seal, then select the same-color parent pool."""
    if min(protected_per_rank, minimum_protection_games, players_per_rank, games_per_player) < 1:
        raise ValueError('Source lineage quotas must be positive')
    keys = source_keys(source_order)
    source_keys([r['key'] for r in validation_rows])
    identity = ['rank', 'player_id', 'game_id', 'color']
    fields = identity + ['sgf_sha256', 'sgf_sha256_v11']
    if not set(fields) <= set(catalog) or catalog[fields].isna().any(axis=None):
        raise ValueError('Raw catalog lacks complete source identity and dual hashes')
    if catalog.duplicated(identity).any():
        raise ValueError('Raw catalog source identities are repeated')
    indexed = catalog.set_index(identity)
    try:
        rows = indexed.loc[keys]
    except KeyError as exc:
        raise ValueError('Clean source keys are missing from raw catalog') from exc
    v11 = rows.sgf_sha256_v11.to_numpy()
    v10 = rows.sgf_sha256.to_numpy()
    for row in validation_rows:
        raw = indexed.loc[tuple(row['key'])]
        if (row['sha_v11'], row['sha_v10']) != (raw.sgf_sha256_v11, raw.sgf_sha256):
            raise ValueError('Validation source dual hashes disagree with raw catalog')
    groups = defaultdict(lambda: defaultdict(list))
    for i, (rank, player, _, color) in enumerate(keys):
        groups[rank, player][color].append(i)
    protected = set()
    for rank in RANKS:
        eligible = [p for (r, p), colors in groups.items() if r == rank
                    and any(len(g) >= minimum_protection_games for g in colors.values())]
        selected = sorted(eligible, key=lambda p: (_order('r144', 'player', p), p))[:protected_per_rank]
        if len(selected) != protected_per_rank:
            raise ValueError('Insufficient protection source accounts for ' + rank)
        protected.update(selected)
    if len(protected) != protected_per_rank*len(RANKS):
        raise ValueError('Protected accounts repeat across ranks')
    forbidden_hashes = {r[f] for r in validation_rows for f in ('sha_v10', 'sha_v11')}
    for field in ('sgf_sha256', 'sgf_sha256_v11'):
        forbidden_hashes.update(catalog.loc[catalog.player_id.isin(protected), field])
    keep = np.fromiter((key[1] not in protected and v11[i] not in forbidden_hashes
                        and v10[i] not in forbidden_hashes for i, key in enumerate(keys)),
                       dtype=bool, count=len(keys))
    pools = defaultdict(lambda: defaultdict(list))
    for i in np.flatnonzero(keep):
        rank, player, _, color = keys[i]
        pools[rank, player][color].append(int(i))
    eligible = defaultdict(dict)
    for (rank, player), colors in pools.items():
        for color, indices in colors.items():
            if len(indices) < games_per_player:
                continue
            chosen, seen = [], set()
            for i in sorted(indices, key=lambda i: (_order('r147', 'game', player, v11[i]), v11[i])):
                hashes = {v11[i], v10[i]}
                if seen & hashes:
                    continue
                seen.update(hashes)
                chosen.append(i)
                if len(chosen) == games_per_player:
                    eligible[rank].setdefault(player, {})[color] = chosen
                    break
    players, targets, selected_groups = [], [], []
    for target, rank in enumerate(RANKS):
        chosen = sorted(eligible[rank], key=lambda p: (_order('r147', 'player', p), p))[:players_per_rank]
        if len(chosen) != players_per_rank:
            raise ValueError('Insufficient sealed same-color parent accounts for ' + rank)
        for player in chosen:
            colors = eligible[rank][player]
            color = min(colors, key=lambda c: (_order('r147', 'color', player, c), c))
            players.append(player)
            targets.append(target)
            selected_groups.append(dict(rank=rank, player=player, color=color,
                games=[dict(key=list(keys[i]), sha_v11=v11[i], sha_v10=v10[i], source_row=i)
                       for i in colors[color]]))
    if len(players) != len(set(players)):
        raise ValueError('Selected parent source accounts repeat across ranks')
    return dict(players=players, targets=targets), keep, selected_groups, sorted(protected)
