"""Verify and standardize historical official-pool raw HumanSL 9D packets on CPU."""
from __future__ import annotations

import argparse
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import sqlite3

import numpy as np

from .. import FEATURES_DIR
from ..inference.pools import game_sgfs, load_pool
from .import_raw_validation_archive import BLOCKS, NAME, convert as convert_standard, read_shard
from .index import file_sha256
from .katago import own_turns


def canonical_roles(pool, root):
    if pool not in ('pub2', 'priv2'):
        raise ValueError('Only the two updated official pools are supported')
    project = root.parent
    roles = load_pool(pool, root)
    sgfs = dict(zip(roles.views, game_sgfs(pool, root, data_root=project), strict=True))
    with closing(sqlite3.connect((root/'index.sqlite').as_uri()+'?mode=ro', uri=True)) as db:
        db.row_factory = sqlite3.Row
        members = [dict(row) for row in db.execute('''SELECT dataset,pool,role,item_id,slot,
            game_id,color,player_id,rank FROM memberships WHERE dataset='official' AND pool=?
            ORDER BY role,item_id,slot''', (pool,))]
        games = {row['game_id']: dict(row) for row in db.execute('''SELECT DISTINCT g.* FROM games g
            JOIN memberships m USING(game_id) WHERE m.dataset='official' AND m.pool=?''', (pool,))}
    expected, sources = {}, {}
    for member in members:
        gid, color = member['game_id'], member['color']
        game, sgf = games[gid], sgfs[(gid, color)]
        if hashlib.sha256(sgf.encode()).hexdigest() != game['sgf_sha256']:
            raise ValueError('Canonical raw SGF differs from the primary index')
        key = (f"c|{member['player_id']}|{member['item_id']}" if member['role'] == 'reference'
               else f"q|{member['item_id']}|{member['slot']-1}")
        if key in expected:
            raise ValueError('Duplicate official packet identity')
        expected[key] = dict(game_id=gid, color=color)
        source = (project/game['source_file']).resolve()
        source.relative_to(project)
        if game['source_file'] not in sources:
            sources[game['source_file']] = file_sha256(source)
    roster_bytes = (json.dumps(dict(pool=pool, source_csv_sha256=sources, memberships=members),
                              sort_keys=True, indent=2)+'\n').encode()
    roster = root/'recovery/raw_official_import'/pool/'canonical_roles.json'
    return dict(pool=pool, roster=roster.relative_to(project).as_posix(),
        roster_sha256=hashlib.sha256(roster_bytes).hexdigest(),
        memberships=members, games=games, _root=root,
        _roster_bytes=roster_bytes, _expected=expected, _sgfs=sgfs)


def plan(source, pool, *, features_dir=FEATURES_DIR, packet_root):
    root = Path(features_dir).resolve()
    source, packets = Path(source).resolve(), Path(packet_root).resolve()
    vp = canonical_roles(pool, root)
    expected, sgfs = vp['_expected'], vp['_sgfs']
    turns = {key: np.array(own_turns(sgfs[(row['game_id'], row['color'])], row['color']), np.int32)
             for key, row in expected.items()}
    verified = json.loads((source/'VERIFIED.json').read_text(encoding='utf8'))
    jobs, seen, contracts, payload, total = [], set(), set(), 0, 0
    header_pins = {name: file_sha256(source/name) for name in ('VERIFIED.json', 'DONE.json', 'INDEX.json')}
    if json.loads((source/'INDEX.json').read_text(encoding='utf8'))['complete'] is not True:
        raise ValueError('Historical official source is incomplete')
    for path in sorted(source.glob('*.npz')):
        receipt_path = path.with_suffix('.json')
        if not receipt_path.is_file():
            continue
        receipt = json.loads(receipt_path.read_text(encoding='utf8'))
        sha = file_sha256(path)
        if (sha != receipt['output_sha256'] or path.stat().st_size != receipt['output_bytes']
                or receipt['packet'] != path.stem):
            raise ValueError('Official historical output checksum or size differs')
        packet = packets/path.stem/'packet.npz'
        packet_sha = file_sha256(packet)
        if packet_sha != receipt['input_sha256']:
            raise ValueError('Official historical packet checksum differs')
        protocol = receipt['protocol']
        if (protocol['profiles'] != {'9d': 1} or receipt['rank'] != 1
                or protocol['checkpoint_sha256'] != 'f5fcac3335d032e14aa2a0a7afaaf13b819d4ea97b2f1f38c596387122a54a58'
                or protocol['batch'] != 32 or protocol['tf32'] is not False
                or protocol['precision'] != 'BF16 forward/FP32 global-mean+played-point/FP16 raw768 stored'
                or protocol['representation'] != 'raw768_global_mean_then_played_point_pass_uses_mean'):
            raise ValueError('Historical receipt does not bind the official raw9D recipe')
        contract = {k: protocol[k] for k in ('checkpoint_sha256', 'code_sha256', 'representation',
                                           'batch', 'precision', 'tf32')}
        contracts.add(json.dumps(contract, sort_keys=True))
        with np.load(path, allow_pickle=False) as z, np.load(packet, allow_pickle=False) as p:
            for name in ('key', 'offsets', 'turns'):
                np.testing.assert_array_equal(z[name], p[name])
            keys, offsets = z['key'], z['offsets']
        rows = []
        for i, key in enumerate(keys.astype(str)):
            if key not in expected or key in seen:
                raise ValueError('Cross-pool, duplicate or unknown official packet key')
            seen.add(key)
            lo, hi = map(int, offsets[i:i+2])
            rows.append(dict(key=key, **expected[key], shard_offset_start=lo,
                shard_offset_stop_exclusive=hi, own_move_length=hi-lo))
        values = read_shard(path, rows, turns)
        if len(values['turns']) != receipt['positions']:
            raise ValueError('Receipt and raw source position counts differ')
        size = sum(v.nbytes for v in values.values())+8192
        payload += size
        total += len(values['turns'])
        jobs.append(dict(path=str(path), sha256=sha, rows=rows, receipt=receipt,
            receipt_sha256=file_sha256(receipt_path), packet_sha256=packet_sha, payload_bytes=size))
    if (seen != set(expected) or len(jobs) != verified['verified_shards']
            or total != int(verified['rank_positions']['1']) or len(contracts) != 1):
        raise ValueError('Official source coverage, count or recipe differs')
    recipe = dict(name=NAME, profile='inverse_rank_1', origin='historical_import',
        available_blocks=BLOCKS, tail_padding='unknown', **json.loads(next(iter(contracts))))
    config_sha = hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()
    with closing(sqlite3.connect((root/'index.sqlite').as_uri()+'?mode=ro', uri=True)) as db:
        existing = db.execute('SELECT profile,weights_sha256,config_sha256 FROM extractors WHERE name=?', (NAME,)).fetchone()
    if existing and tuple(existing) != (recipe['profile'], recipe['checkpoint_sha256'], config_sha):
        raise ValueError('Historical official recipe conflicts with the registered raw9D recipe')
    archive_manifest = (json.dumps(dict(headers=header_pins,
        packets=[dict(file=Path(j['path']).name, output=j['sha256'],
                      receipt=j['receipt_sha256'], packet=j['packet_sha256'])
                 for j in jobs]), sort_keys=True, indent=2)+'\n').encode()
    source_signature = hashlib.sha256(archive_manifest).hexdigest()
    peak = payload+2*(root/'index.sqlite').stat().st_size+max(j['payload_bytes'] for j in jobs)+128*2**20
    return dict(dataset='official', pool=pool, views=len(seen), positions=total, jobs=jobs,
        recipe=recipe, config_sha256=config_sha, payload_bytes=payload, planned_disk_peak_bytes=peak,
        manifest_sha256=source_signature, game_index_sha256=vp['roster_sha256'],
        source_header_sha256=header_pins, acceptance_eligible=False,
        _archive_manifest_bytes=archive_manifest, _registration=vp, _turns=turns, _root=root)


def convert(p):
    vp = p['_registration']
    roster = p['_root'].parent/vp['roster']
    for path, payload in [(roster, vp['_roster_bytes']),
                          (roster.parent/'archive_manifest.json', p['_archive_manifest_bytes'])]:
        if path.exists():
            if path.read_bytes() != payload:
                raise ValueError('Official archive metadata changed; preserve the previous import')
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            pending = path.with_suffix(path.suffix+'.pending')
            with pending.open('xb') as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            pending.replace(path)
    return convert_standard(p)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--packet-root', required=True, type=Path)
    parser.add_argument('--pool', required=True, choices=['pub2', 'priv2'])
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--report', type=Path)
    args = parser.parse_args()
    p = plan(args.source, args.pool, packet_root=args.packet_root)
    report = {k: v for k, v in p.items() if not k.startswith('_') and k != 'jobs'}
    if args.execute:
        report['conversion'] = convert(p)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_bytes((json.dumps(report, indent=2)+'\n').encode())
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
