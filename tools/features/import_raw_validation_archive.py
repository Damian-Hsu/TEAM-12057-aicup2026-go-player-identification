"""Verify and losslessly standardize raw-only HumanSL validation archives on CPU."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import uuid
from collections import defaultdict
from pathlib import Path

import numpy as np
from filelock import FileLock

from .. import FEATURES_DIR
from ..storage import require_capacity
from ..validate.registration import plan as validation_plan
from .import_humansl_archive import assert_equal
from .index import FeatureIndex, FeatureRows, file_sha256
from .katago import own_turns

NAME = 'historical_human_raw_9d'
BLOCKS = ['turns', 'board_mean384', 'played384']


def read_shard(path, rows, expected_turns):
    with np.load(path, allow_pickle=False) as z:
        if set(z.files) != {'key','offsets','turns','feats'}:
            raise ValueError('Raw-only archive has unexpected blocks')
        keys, offsets, turns, raw = (z[k] for k in ('key','offsets','turns','feats'))
    if (offsets.dtype.kind not in 'iu' or turns.dtype.kind not in 'iu'
            or len(offsets) != len(keys)+1 or offsets[0] != 0
            or offsets[-1] != len(turns) or np.any(np.diff(offsets) <= 0)
            or raw.shape != (len(turns),768) or raw.dtype != np.float16
            or not np.isfinite(raw).all()):
        raise ValueError('Invalid raw-only arrays, offsets or storage')
    physical = sorted(rows, key=lambda r:int(r['shard_offset_start']))
    if len(keys) != len(physical) or len(set(map(str,keys))) != len(keys):
        raise ValueError('Duplicate or uncovered physical keys')
    for i, row in enumerate(physical):
        key = row['key']
        lo, hi = map(int, offsets[i:i+2])
        if (str(keys[i]) != key or lo != int(row['shard_offset_start'])
                or hi != int(row['shard_offset_stop_exclusive'])
                or hi-lo != int(row['own_move_length'])):
            raise ValueError('Physical key/offset differs from game index')
        if not np.array_equal(turns[lo:hi], expected_turns[key]):
            raise ValueError('Historical turns differ from raw SGF/color')
    return dict(game_id=np.asarray([r['game_id'] for r in physical],np.int64),
        color=np.asarray([r['color'] for r in physical]),offsets=offsets.astype(np.int64),
        turns=turns.astype(np.int32),board_mean384=raw[:,:384],played384=raw[:,384:])


def plan(source, pool, *, features_dir=FEATURES_DIR, roster=None):
    source = Path(source).resolve()
    manifest_path, index_path = source/'manifest.json', source/'game_index.csv'
    manifest = json.loads(manifest_path.read_text(encoding='utf8'))
    if manifest['lane'] != pool or manifest['profile'] != 'inverse_rank_1':
        raise ValueError('Historical pool/profile differs')
    if manifest.get('centered384') is not False or manifest.get('logp') is not False:
        raise ValueError('Expected a raw-only archive')
    if file_sha256(index_path) != manifest['game_index_sha256']:
        raise ValueError('Historical game index checksum differs')
    vp = validation_plan(pool, features_dir=features_dir, roster=roster)
    root = vp['_root']
    canonical = {(vp['games'][r['game_id']]['sgf_sha256'],r['color']):r
                 for r in vp['memberships']}
    if len(canonical) != len(vp['memberships']):
        raise ValueError('Ambiguous canonical SGF/color')
    with index_path.open(encoding='utf8', newline='') as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != manifest['games'] or len(rows) != len(canonical):
        raise ValueError('Historical roster coverage differs')
    groups, turns, seen_keys, seen_views, aliases = defaultdict(list), {}, set(), set(), {}
    total = 0
    depths = defaultdict(int)
    for member in vp['memberships']:
        if member['role'] == 'query':
            depths[member['item_id']] += 1
    for i, row in enumerate(rows):
        identity = (row['sgf_hd_sha256'], row['color'])
        if identity not in canonical:
            raise ValueError('Archive SGF/color is outside canonical pool')
        member = canonical[identity]
        gid, key = member['game_id'], row['key']
        if key in seen_keys or identity in seen_views or int(row['ordered_game_index']) != i:
            raise ValueError('Duplicate or unordered archive perspective')
        if row['role'] != member['role'] or int(row['role_slot_0based']) != member['slot']:
            raise ValueError('Historical role/slot differs from canonical IDs')
        alias = row['reference_candidate_alias'] if row['role']=='reference' else row['question_alias']
        axis = (row['role'],alias)
        if not alias or aliases.setdefault(axis,member['item_id']) != member['item_id']:
            raise ValueError('Historical alias mixes canonical identities')
        if row['role']=='query' and (alias != member['item_id']
                or int(row['question_depth']) != depths[member['item_id']]):
            raise ValueError('Historical query ID/depth differs')
        game = vp['games'][gid]
        sgf = vp['_sgfs'][gid]
        legacy = re.sub(r'HD\[\d+\]', '', sgf)
        if (hashlib.sha256(legacy.encode()).hexdigest() != row['sgf_sha256']
                or int(row['handicap']) != game['handicap']):
            raise ValueError('Historical handicap or stripped SGF hash differs')
        expected = np.asarray(own_turns(sgf,member['color']),np.int32)
        n = len(expected)
        if (int(row['packed_offset_start']) != total
                or int(row['packed_offset_stop_exclusive']) != total+n):
            raise ValueError('Historical packed ordering differs')
        total += n
        turns[key] = expected
        row['game_id'] = gid
        groups[row['shard']].append(row)
        seen_keys.add(key)
        seen_views.add(identity)
    for role in ('reference','query'):
        mapped = [value for (kind,_),value in aliases.items() if kind==role]
        if len(set(mapped)) != len(mapped):
            raise ValueError('Several aliases map to one canonical identity')
    if set(groups) != {s['file'] for s in manifest['shards'].values()}:
        raise ValueError('Manifest shard coverage differs')
    jobs, contracts, payload = [], set(), 0
    for name, group in groups.items():
        path = (source/name).resolve()
        path.relative_to(source)
        spec = manifest['shards'][path.name]
        if file_sha256(path) != spec['sha256'] or path.stat().st_size != spec['bytes']:
            raise ValueError('Historical shard checksum/size differs')
        receipt_path = Path(spec['source_receipt_path'])
        if file_sha256(receipt_path) != spec['source_receipt_sha256']:
            raise ValueError('Historical source receipt checksum differs')
        receipt = json.loads(receipt_path.read_text(encoding='utf8'))
        protocol = receipt['protocol']
        if (receipt['output_sha256'] != spec['sha256'] or receipt['output_bytes'] != spec['bytes']
                or receipt['rank'] != 1 or protocol['profiles'] != {'9d':1}
                or protocol['checkpoint_sha256'] != manifest['backbone_sha256']
                or protocol['batch'] != 32 or protocol['tf32'] is not False
                or protocol['precision'] != 'BF16 forward/FP32 global-mean+played-point/FP16 raw768 stored'
                or protocol['representation'] != 'raw768_global_mean_then_played_point_pass_uses_mean'):
            raise ValueError('Receipt does not bind the raw 9D batch32 recipe')
        contract = {k:protocol[k] for k in ('checkpoint_sha256','code_sha256',
            'representation','batch','precision','tf32')}
        contracts.add(json.dumps(contract,sort_keys=True))
        values = read_shard(path,group,turns)
        if len(values['turns']) != receipt['positions'] or len(values['turns']) != spec['positions']:
            raise ValueError('Receipt position count differs')
        size = sum(v.nbytes for v in values.values())+4096
        payload += size
        jobs.append(dict(path=str(path),sha256=spec['sha256'],rows=group,
            receipt=receipt,receipt_sha256=spec['source_receipt_sha256'],payload_bytes=size))
    if len(contracts) != 1 or total != manifest['own_plies']:
        raise ValueError('Mixed recipe or inconsistent total positions')
    recipe = dict(name=NAME,profile='inverse_rank_1',origin='historical_import',
        available_blocks=BLOCKS,tail_padding='unknown',**json.loads(next(iter(contracts))))
    digest = hashlib.sha256(json.dumps(recipe,sort_keys=True).encode()).hexdigest()
    peak = payload+2*(root/'index.sqlite').stat().st_size+max(j['payload_bytes'] for j in jobs)+128*2**20
    return dict(pool=pool,views=len(rows),positions=total,jobs=jobs,recipe=recipe,
        config_sha256=digest,payload_bytes=payload,planned_disk_peak_bytes=peak,
        manifest_sha256=file_sha256(manifest_path),game_index_sha256=file_sha256(index_path),
        acceptance_eligible=False,_validation=vp,_turns=turns,_root=root)


def convert(p):
    root = p['_root']
    dataset = p.get('dataset', 'validate')
    allowed = {'validate': ('A', 'B'), 'official': ('pub2', 'priv2')}
    if dataset not in allowed or p['pool'] not in allowed[dataset]:
        raise ValueError('Historical destination dataset/pool differs')
    category = 'official' if dataset == 'official' else 'validation'
    recovery = 'raw_official_import' if dataset == 'official' else 'raw_validation_import'
    source_index = (root/'recovery'/recovery/p['pool']/'source.sqlite').resolve()
    folder = (root/'katago_humansl_9d'/category/p['pool']/NAME/'bf16_fp16').resolve()
    source_index.relative_to(root)
    folder.relative_to(root)
    require_capacity(root,p['planned_disk_peak_bytes'],reserve_gib=12,margin_gib=.25)
    lock = root/'recovery/main_index_registration.lock'
    lock.parent.mkdir(parents=True,exist_ok=True)
    vp = p['_registration'] if dataset == 'official' else p['_validation']
    identity = {k:p[k] for k in ('pool','manifest_sha256','game_index_sha256','config_sha256')}
    identity.update(roster_sha256=vp['roster_sha256'],memberships=vp['memberships'])
    signature = hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    with FileLock(str(lock),timeout=0):
        with FeatureIndex(source_index) as index:
            old = index.db.execute("SELECT value FROM meta WHERE key='import_signature'").fetchone()
            if old and old[0] != signature:
                raise ValueError('Import identity changed; retain this attempt')
            if not old:
                meta = dict(origin='historical_import',acceptance_eligible=False,import_complete=False,
                    destination_dataset=dataset,destination_pool=p['pool'],shard_path_base='features_root',
                    available_blocks=BLOCKS,source_manifest_sha256=p['manifest_sha256'],
                    game_index_sha256=p['game_index_sha256'],recipe=p['recipe'],
                    roster=vp['roster'],roster_sha256=vp['roster_sha256'],
                    source_receipts=[dict(sha256=j['receipt_sha256'],receipt=j['receipt']) for j in p['jobs']])
                with index.db:
                    index.db.executemany('INSERT INTO games VALUES (?,?,?,?,?,?,?)',
                        [tuple(g.values()) for g in vp['games'].values()])
                    index.db.executemany('INSERT INTO memberships VALUES (?,?,?,?,?,?,?,?,?)',
                        [tuple(m.values()) for m in vp['memberships']])
                    index.db.executemany('INSERT INTO meta VALUES (?,?)',[(k,json.dumps(v)) for k,v in meta.items()])
                    index.db.execute('INSERT INTO meta VALUES (?,?)',('import_signature',signature))
            eid = index.extractor_id(NAME,p['recipe']['profile'],p['recipe']['checkpoint_sha256'],p['config_sha256'])
            folder.mkdir(parents=True,exist_ok=True)
            for i, job in enumerate(p['jobs']):
                if file_sha256(Path(job['path'])) != job['sha256']:
                    raise ValueError('Historical shard changed after plan')
                values = read_shard(job['path'],job['rows'],p['_turns'])
                target = folder/f'part-{i:05}.npz'
                if not target.exists():
                    pending = target.with_suffix('.pending-'+uuid.uuid4().hex)
                    with pending.open('xb') as handle:
                        np.savez(handle,**values)
                        handle.flush()
                        os.fsync(handle.fileno())
                    pending.replace(target)
                assert_equal(target,values)
                found = index.db.execute('SELECT sha256 FROM shards WHERE path=?',
                    (target.relative_to(root).as_posix(),)).fetchone()
                if found and found[0] != file_sha256(target):
                    raise ValueError('Indexed archive checksum differs')
                if not found:
                    offsets = values['offsets']
                    rows = [FeatureRows(int(g),str(c),int(offsets[j]),int(offsets[j+1]-offsets[j]))
                        for j,(g,c) in enumerate(zip(values['game_id'],values['color']))]
                    protocol = job['receipt']['protocol']
                    provenance = dict(gpu=protocol.get('device'),torch=protocol.get('torch'),
                        cuda=protocol.get('cuda'),cudnn=str(protocol['cudnn']) if 'cudnn' in protocol else None,
                        cudnn_benchmark=protocol.get('cudnn_benchmark'),batch_positions=32,
                        forward_precision='bf16',storage=json.dumps({k:str(v.dtype) for k,v in values.items() if k in BLOCKS}))
                    index.commit_shard(eid,root,target,rows,provenance)
                print(p['pool'],i+1,'/',len(p['jobs']),'raw-only shards verified',flush=True)
            actual = index.db.execute('SELECT count(*),sum(n_rows) FROM features').fetchone()
            if tuple(actual) != (p['views'],p['positions']):
                raise ValueError('Source-index coverage differs')
            with index.db:
                index.db.execute("UPDATE meta SET value='true' WHERE key='import_complete' AND value!='true'")
    return dict(pool=p['pool'],views=p['views'],positions=p['positions'],shards=len(p['jobs']),
        source_index=source_index.relative_to(root).as_posix(),primary_index_written=False,
        original_files_changed=False,acceptance_eligible=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--pool',choices=('A','B'),required=True)
    parser.add_argument('--features-dir',type=Path,default=FEATURES_DIR)
    parser.add_argument('--roster',type=Path)
    parser.add_argument('--execute',action='store_true')
    parser.add_argument('--report',type=Path)
    args = parser.parse_args()
    p = plan(args.source,args.pool,features_dir=args.features_dir,roster=args.roster)
    summary = {k:v for k,v in p.items() if not k.startswith('_') and k!='jobs'}
    summary['shards'] = len(p['jobs'])
    if args.execute:
        summary['conversion'] = convert(p)
    if args.report:
        args.report.parent.mkdir(parents=True,exist_ok=True)
        args.report.write_text(json.dumps(summary,indent=2)+'\n',encoding='utf8')
    print(json.dumps(summary,indent=2))


if __name__ == '__main__':
    main()
