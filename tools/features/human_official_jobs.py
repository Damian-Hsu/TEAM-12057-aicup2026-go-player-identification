"""Rebuild official HumanSL packet boundaries from the ordered legal SGFs."""
from .katago import own_turns
from .standard_official_jobs import POOLS

MAX_POSITIONS = 8192
PARTITIONS = 3


def indexed_human_groups(data_root, features_dir):
    from ..inference.pools import game_sgfs, load_pool

    packets = []
    for pool in POOLS:
        roles = load_pool(pool, features_dir)
        if len(roles.views) != 7100 or roles.axes['reference_rows'].shape != (600, 10):
            raise ValueError(f'Invalid official HumanSL roles: {pool}')
        sgfs = game_sgfs(pool, features_dir, data_root=data_root)
        counts = [len(own_turns(sgf, color)) for (_, color), sgf in zip(roles.views, sgfs, strict=True)]
        width, extra = divmod(len(roles.views), PARTITIONS)
        start = 0
        for part in range(PARTITIONS):
            stop = start + width + int(part < extra)
            packet, used = [], 0
            for view, count in zip(roles.views[start:stop], counts[start:stop], strict=True):
                if not 0 < count <= MAX_POSITIONS:
                    raise ValueError(f'Official HumanSL move count outside packet cap: {pool}/{view}')
                if used + count > MAX_POSITIONS:
                    packets.append(tuple(packet))
                    packet, used = [], 0
                packet.append(view)
                used += count
            if packet:
                packets.append(tuple(packet))
            start = stop
    return packets
