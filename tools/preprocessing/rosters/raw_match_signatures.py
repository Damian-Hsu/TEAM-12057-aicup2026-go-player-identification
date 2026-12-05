"""Read requested raw SGFs and compute full colored D4 match identities only."""
import csv
import re

from .known_player_selection import source_keys
from .selection import match_signature


def read_matches(paths, requested):
    wanted = set(source_keys(requested))
    seen, signatures = set(), {}
    csv.field_size_limit(1 << 30)
    for path in paths:
        with path.open(encoding='utf-8-sig', newline='') as handle:
            for row in csv.DictReader(handle):
                key = row['rank'], row['player_id'], row['game_id'], row['color']
                if key not in wanted:
                    continue
                if key in seen:
                    raise ValueError('Repeated raw source identity for match audit')
                seen.add(key)
                sgf = row['sgf_content']
                found = re.findall(r'HD\[([0-9]+)\]', sgf)
                if len(found) == 1:
                    signature = match_signature(sgf, int(found[0]))
                    if signature is not None:
                        signatures[key] = signature
        print(path.name, 'raw D4 signatures', len(signatures), '/', len(wanted), flush=True)
    return signatures, sorted(wanted-seen), sorted(seen-signatures.keys())
