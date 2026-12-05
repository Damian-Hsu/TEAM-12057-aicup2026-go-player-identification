"""Restore original standard-statistics replay batches from the official CSVs."""
from pathlib import Path

from ..preprocessing.official import official_members
from .index import FeatureIndex, sgf_sha256

POOLS = ('pub2', 'priv2')
GAMES_PER_SHARD = 500
CNN_GAMES_PER_SHARD = 64


def jobs(data_root):
    """Yield (pool, original row ID, SGF SHA, SGF text, color) in producer order."""
    previous = set()
    row_id = 0
    for pool in POOLS:
        pool_rows = []
        for member in official_members(Path(data_root), pool):
            sgf = member.sgf.strip()
            color = member.color.strip()
            digest = sgf_sha256(sgf)
            key = digest, color
            if key in previous:
                raise ValueError(f'Unexpected repeated official game/color in {pool}')
            previous.add(key)
            pool_rows.append((pool, row_id, digest, sgf, color))
            row_id += 1
        if len(pool_rows) != 7100:
            raise ValueError(f'Expected 7,100 official games in {pool}')
        yield from pool_rows


def replay_groups(data_root):
    """Keep every 500-game replay group inside its original official lane."""
    group = []
    for job in jobs(data_root):
        if group and (len(group) == GAMES_PER_SHARD or job[0] != group[0][0]):
            yield group
            group = []
        group.append(job)
    if group:
        yield group


def indexed_groups(data_root, features_dir):
    """Bind legal source SGFs to their official feature IDs, preserving packet order."""
    with FeatureIndex(Path(features_dir)/'index.sqlite', read_only=True) as index:
        rows = index.db.execute("""
            SELECT m.pool,g.sgf_sha256,m.color,m.game_id FROM memberships m
            JOIN games g USING(game_id)
            WHERE m.dataset='official' AND m.pool IN ('pub2','priv2')
        """).fetchall()
    indexed = {(pool, sha, color): (game, color) for pool, sha, color, game in rows}
    if len(indexed) != len(rows) or len(indexed) != 14200:
        raise ValueError('Expected 14,200 unique indexed official game/color identities')
    return [tuple(indexed[pool, sha, color] for pool, _, sha, _, color in group)
            for group in replay_groups(data_root)]


def indexed_cnn_groups(features_dir):
    """Restore the original reference-first 64-game handicap-aware packets."""
    from ..inference.pools import load_pool
    result = []
    for pool in POOLS:
        roles = load_pool(pool, features_dir)
        if len(roles.views) != 7100 or roles.axes['reference_rows'].shape != (600, 10):
            raise ValueError(f'Invalid standard CNN roles: {pool}')
        result.extend(tuple(roles.views[i:i+CNN_GAMES_PER_SHARD])
                      for i in range(0, len(roles.views), CNN_GAMES_PER_SHARD))
    return result
