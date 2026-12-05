"""Bind archived validation keys to canonical raw-SGF identities without reading vectors."""
import csv
import hashlib
import json
from pathlib import Path
import re
from collections import Counter

import numpy as np

from ..validate.registration import plan as validation_plan
from .index import file_sha256
from .katago import own_turns


def bind(source, pool, *, features_dir, roster=None):
    source = Path(source).resolve()
    manifest_path, index_path = source/'manifest.json', source/'game_index.csv'
    manifest = json.loads(manifest_path.read_text(encoding='utf8'))
    if manifest['lane'] != pool or file_sha256(index_path) != manifest['game_index_sha256']:
        raise ValueError('Validation axis pool or checksum differs')
    vp = validation_plan(pool, features_dir=features_dir, roster=roster)
    canonical = {(vp['games'][row['game_id']]['sgf_sha256'], row['color']):row for row in vp['memberships']}
    if len(canonical) != len(vp['memberships']):
        raise ValueError('Ambiguous validation SGF/color identities')
    with index_path.open(encoding='utf8', newline='') as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != len(canonical) or len(rows) != manifest['games']:
        raise ValueError('Validation axis coverage differs')
    depths = Counter(row['item_id'] for row in vp['memberships'] if row['role']=='query')
    mapping, turns, aliases, seen = {}, {}, {}, set()
    packed = 0
    for i, row in enumerate(rows):
        identity = row['sgf_hd_sha256'], row['color']
        member = canonical[identity]
        key, gid = row['key'], member['game_id']
        if key in mapping or identity in seen or int(row['ordered_game_index']) != i:
            raise ValueError('Duplicate or unordered validation axis')
        if row['role'] != member['role'] or int(row['role_slot_0based']) != member['slot']:
            raise ValueError('Validation role or slot differs from canonical IDs')
        alias = row['reference_candidate_alias'] if row['role']=='reference' else row['question_alias']
        axis = row['role'], alias
        if not alias or aliases.setdefault(axis, member['item_id']) != member['item_id']:
            raise ValueError('Validation alias mixes canonical identities')
        if row['role']=='query' and (alias != member['item_id'] or int(row['question_depth']) != depths[member['item_id']]):
            raise ValueError('Validation question identity or depth differs')
        sgf = vp['_sgfs'][gid]
        if (hashlib.sha256(re.sub(r'HD\[\d+\]', '', sgf).encode()).hexdigest() != row['sgf_sha256']
                or int(row['handicap']) != vp['games'][gid]['handicap']):
            raise ValueError('Validation stripped SGF hash or handicap differs')
        expected = np.asarray(own_turns(sgf, member['color']), np.int32)
        if (int(row['packed_offset_start']) != packed or int(row['packed_offset_stop_exclusive']) != packed+len(expected)
                or int(row['own_move_length']) != len(expected)):
            raise ValueError('Validation packed offsets or own-turn counts differ')
        packed += len(expected)
        mapping[key], turns[key] = dict(member), expected
        seen.add(identity)
    if packed != manifest['own_plies']:
        raise ValueError('Validation total own-turn count differs')
    for role in ('reference', 'query'):
        values = [value for (kind, _), value in aliases.items() if kind==role]
        if len(values) != len(set(values)):
            raise ValueError('Validation aliases are not one-to-one')
    provenance = dict(scope='SGF/color/role axis only; no numerical archive data read',
        source=str(source), manifest_sha256=file_sha256(manifest_path), index_sha256=file_sha256(index_path),
        roster=vp['roster'], roster_sha256=vp['roster_sha256'])
    return mapping, turns, vp['games'], provenance
