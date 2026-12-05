"""Plan or losslessly standardize receipt-bound historical HumanSL packets on CPU."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
import uuid
from pathlib import Path

import numpy as np
from filelock import FileLock

from .. import FEATURES_DIR
from ..inference.pools import game_sgfs, load_pool
from ..storage import require_capacity
from .extract import FeatureReader
from .index import FeatureIndex, FeatureRows, file_sha256
from .katago import own_turns

NAME = 'historical_human_centered_3k'
BLOCKS = ['board_mean384', 'played384', 'policy_centered384', 'logp']
STORAGE = {k:'float16' for k in BLOCKS}


def ro(path):
    db = sqlite3.connect(Path(path).resolve().as_uri()+'?mode=ro', uri=True)
    db.row_factory = sqlite3.Row
    return db


def bind_pool(root, pool, *, data_root=None):
    """Bind keys and own turns using the index in root and the official SGFs in data_root."""
    roles = load_pool(pool, root)
    sgfs = dict(zip(roles.views, game_sgfs(pool, root, data_root=data_root), strict=True))
    db = ro(root/'index.sqlite')
    try:
        game_rows = {row['game_id']: dict(row) for row in db.execute(
            "SELECT * FROM games WHERE game_id IN "
            "(SELECT game_id FROM memberships WHERE dataset='official' AND pool=?)", (pool,))}
        rows = db.execute("SELECT * FROM memberships WHERE dataset='official' AND pool=?", (pool,))
        mapping, turns, games = {}, {}, {}
        for row in rows:
            gid, color = row['game_id'], row['color']
            key = (f"c|{row['player_id']}|{row['item_id']}" if row['role']=='reference'
                   else f"q|{row['item_id']}|{row['slot']-1}")
            if key in mapping:
                raise ValueError('Repeated canonical packet key')
            mapping[key] = dict(row)
            game = game_rows[gid]
            sgf = sgfs[(gid,color)]
            if hashlib.sha256(sgf.encode()).hexdigest()!=game['sgf_sha256']:
                raise ValueError('Canonical source SGF checksum differs')
            games[gid] = game
            turns[key] = np.asarray(own_turns(sgf,color),np.int32)
        return mapping, turns, games
    finally:
        db.close()


def read_job(path, expected, mapping):
    with np.load(path,allow_pickle=False) as z:
        if set(z.files)!={'key','offsets','turns','feats','centered','logp'}:
            raise ValueError('Unexpected historical packet blocks')
        keys, offsets, turns = z['key'], z['offsets'], z['turns']
        raw, centered, logp = z['feats'], z['centered'], z['logp']
    n = len(turns)
    if (len(offsets)!=len(keys)+1 or offsets[0]!=0 or offsets[-1]!=n
            or np.any(np.diff(offsets)<=0) or len(set(map(str,keys)))!=len(keys)):
        raise ValueError('Malformed or duplicate packet views')
    if (raw.shape!=(n,768) or centered.shape!=(n,384) or logp.shape!=(n,)
            or any(x.dtype!=np.float16 for x in (raw,centered,logp))
            or turns.dtype.kind not in 'iu'
            or not all(np.isfinite(x).all() for x in (raw,centered,logp))):
        raise ValueError('Historical shape, storage precision or finite-value contract differs')
    views = []
    for i, key in enumerate(map(str,keys)):
        if key not in mapping:
            raise ValueError('Historical key is outside the selected official pool')
        lo, hi = offsets[i:i+2]
        if not np.array_equal(turns[lo:hi],expected[key]):
            raise ValueError('Historical turn sequence differs from raw SGF/color')
        views.append((mapping[key]['game_id'],mapping[key]['color']))
    return dict(game_id=np.asarray([g for g,c in views],np.int64),
        color=np.asarray([c for g,c in views]),offsets=offsets.astype(np.int64),
        turns=turns.astype(np.int32),board_mean384=raw[:,:384],played384=raw[:,384:],
        policy_centered384=centered,logp=logp)


def plan(source_root, pattern, pool, *, features_dir=FEATURES_DIR, data_root=None, limit_shards=None,
         validation_axis=None, roster=None):
    root = Path(features_dir).resolve()
    if pool not in ('pub2','priv2','A','B'):
        raise ValueError('Choose a canonical updated official or validation pool')
    if limit_shards is not None and limit_shards<1:
        raise ValueError('limit_shards must be positive')
    dataset = 'validate' if pool in ('A','B') else 'official'
    axis = None
    if dataset=='validate':
        from .validation_axes import bind
        if validation_axis is None:
            raise ValueError('A/B import requires a checksum-bound validation axis directory')
        mapping, turns, games, axis = bind(validation_axis,pool,features_dir=root,roster=roster)
    else:
        mapping, turns, games = bind_pool(root,pool,data_root=data_root)
    paths = sorted(Path(source_root).resolve().glob(pattern))
    if not paths:
        raise FileNotFoundError('No historical jobs matched')
    selected = paths[:limit_shards] if limit_shards is not None else paths
    jobs, seen, contract = [], set(), None
    for job in selected:
        receipt_path = job/'compute.json'
        receipt = json.loads(receipt_path.read_text(encoding='utf8'))
        required = dict(batch=32,precision='bf16',dtype='float16',profile='inverse_rank_12')
        if any(receipt.get(k)!=v for k,v in required.items()):
            raise ValueError('Historical receipt does not match the supported batch32 recipe')
        current = {k:receipt[k] for k in ('worker_sha256','config_sha256','leo_clean_checkpoint_sha256','profile')}
        if contract is not None and contract!=current:
            raise ValueError('Mixed historical worker/checkpoint/profile/config')
        contract = current
        feature = job/'features.npz'
        packet = job/'packet.npz'
        if file_sha256(feature)!=receipt['sha256'] or file_sha256(packet)!=receipt['input_sha256']:
            raise ValueError('Historical feature/input receipt checksum differs')
        values = read_job(feature,turns,mapping)
        with np.load(packet,allow_pickle=False) as original:
            with np.load(feature,allow_pickle=False) as output:
                for key in ('key','offsets','turns'):
                    if not np.array_equal(original[key],output[key]):
                        raise ValueError('Input and output packet axes differ')
                keys = list(map(str,output['key']))
        views = set(zip(map(int,values['game_id']),map(str,values['color'])))
        if seen & views:
            raise ValueError('Repeated game/color across historical packets')
        seen.update(views)
        jobs.append(dict(feature=str(feature),feature_sha256=receipt['sha256'],
            input_sha256=receipt['input_sha256'],receipt=receipt,
            receipt_sha256=file_sha256(receipt_path),keys=keys,
            views=len(views),positions=len(values['turns']),
            payload_bytes=sum(x.nbytes for x in values.values())))
    if limit_shards is None and seen!=set((x['game_id'],x['color']) for x in mapping.values()):
        raise ValueError('Historical full-pool coverage is incomplete')
    recipe = dict(origin='historical_import',name=NAME,available_blocks=BLOCKS,
        storage=STORAGE,batch_positions=32,forward_precision='bf16',**contract)
    digest = hashlib.sha256(json.dumps(recipe,sort_keys=True).encode()).hexdigest()
    payload = sum(j['payload_bytes']+4096 for j in jobs)
    peak = payload+2*(root/'index.sqlite').stat().st_size+2*max(j['payload_bytes'] for j in jobs)+64*2**20
    result = dict(pool=pool,jobs=jobs,recipe=recipe,config_sha256=digest,
        scope='full_pool' if limit_shards is None else 'sample',
        payload_bytes=payload,planned_disk_peak_bytes=peak,acceptance_eligible=False,
        _mapping=mapping,_turns=turns,_games=games,_root=root,_dataset=dataset)
    if axis is not None:
        result['validation_axis'] = axis
    return result


def public_plan(p):
    return {k:v for k,v in p.items() if not k.startswith('_')}


def assert_equal(path, values):
    with np.load(path,allow_pickle=False) as actual:
        if set(actual.files)!=set(values):
            raise ValueError('Published archive blocks differ')
        for key,value in values.items():
            if actual[key].dtype!=value.dtype or actual[key].tobytes()!=value.tobytes():
                raise ValueError('Published archive is not bitwise lossless: '+key)


def convert(p, *, sample_dir=None):
    root = p['_root']
    if p['scope']=='sample':
        if sample_dir is None:
            raise ValueError('A new project-contained sample directory is required')
        output = Path(sample_dir).resolve()
        output.relative_to(root/'audits')
        source_index = output/'index.sqlite'
    else:
        output = root
        source_index = root/'recovery/historical_human_import'/p['pool']/'source.sqlite'
    category = 'validation' if p['_dataset']=='validate' else 'official'
    folder = output/'katago_humansl_3k'/category/p['pool']/NAME/'bf16_fp16'
    folder.resolve().relative_to(output)
    source_index.resolve().relative_to(root)
    require_capacity(root,p['planned_disk_peak_bytes'],reserve_gib=12,margin_gib=.25)
    lock_path = root/'recovery/main_index_registration.lock'
    lock_path.parent.mkdir(parents=True,exist_ok=True)
    with FileLock(str(lock_path),timeout=0):
        source_index.parent.mkdir(parents=True,exist_ok=True)
        identity = {k:v for k,v in public_plan(p).items() if k!='planned_disk_peak_bytes'}
        signature = hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
        with FeatureIndex(source_index) as index:
            old = index.db.execute("SELECT value FROM meta WHERE key='import_signature'").fetchone()
            if old and old[0]!=signature:
                raise ValueError('Import inputs changed; preserve this attempt and use a new sample directory')
            if not old:
                meta = dict(origin='historical_import',acceptance_eligible=False,
                    import_complete=False,
                    destination_dataset=p['_dataset'],destination_pool=p['pool'],
                    shard_path_base='source_directory' if p['scope']=='sample' else 'features_root',available_blocks=BLOCKS,
                    source_plan=public_plan(p))
                with index.db:
                    for game in p['_games'].values():
                        index.db.execute('INSERT INTO games VALUES (?,?,?,?,?,?,?)',tuple(game.values()))
                    for row in p['_mapping'].values():
                        index.db.execute('INSERT INTO memberships VALUES (?,?,?,?,?,?,?,?,?)',tuple(row.values()))
                    index.db.executemany('INSERT INTO meta VALUES (?,?)',[(k,json.dumps(v)) for k,v in meta.items()])
                    index.db.execute('INSERT INTO meta VALUES (?,?)',('import_signature',signature))
            eid = index.extractor_id(NAME,p['recipe']['profile'],p['recipe']['leo_clean_checkpoint_sha256'],p['config_sha256'])
            folder.mkdir(parents=True,exist_ok=True)
            for i, job in enumerate(p['jobs']):
                feature = Path(job['feature'])
                if file_sha256(feature)!=job['feature_sha256']:
                    raise ValueError('Historical source changed after preflight')
                values = read_job(feature,p['_turns'],p['_mapping'])
                target = folder/f'part-{i:05}.npz'
                if target.exists():
                    assert_equal(target,values)
                else:
                    temporary = target.with_suffix('.pending-'+uuid.uuid4().hex)
                    with temporary.open('xb') as handle:
                        np.savez(handle,**values)
                        handle.flush()
                        os.fsync(handle.fileno())
                    temporary.replace(target)
                    assert_equal(target,values)
                record = index.db.execute('SELECT sha256 FROM shards WHERE path=?',(target.relative_to(output).as_posix(),)).fetchone()
                if record:
                    if record[0]!=file_sha256(target):
                        raise ValueError('Indexed archive checksum differs')
                else:
                    offsets = values['offsets']
                    rows = [FeatureRows(int(g),str(c),int(offsets[j]),int(offsets[j+1]-offsets[j]))
                            for j,(g,c) in enumerate(zip(values['game_id'],values['color']))]
                    index.commit_shard(eid,output,target,rows,dict(batch_positions=32,
                        forward_precision='bf16',storage=json.dumps(STORAGE)))
                print(p['pool'],i+1,'/',len(p['jobs']),'historical packets verified',flush=True)
    checked = 0
    if p['scope']=='sample':
        reader = FeatureReader(NAME,output,cache_shards=1,read_only=True)
        try:
            for job in p['jobs']:
                values = read_job(Path(job['feature']),p['_turns'],p['_mapping'])
                actual = reader.get(list(zip(map(int,values['game_id']),map(str,values['color']))))
                for i, blocks in enumerate(actual):
                    lo,hi = values['offsets'][i:i+2]
                    for key in ['turns',*BLOCKS]:
                        expected = values[key][lo:hi]
                        if blocks[key].dtype!=expected.dtype or blocks[key].tobytes()!=expected.tobytes():
                            raise ValueError('Formal Reader sample differs: '+key)
                    if set(blocks)!={'turns',*BLOCKS}:
                        raise ValueError('Unexpected Reader block')
                    checked += 1
        finally:
            reader.close()
    with FileLock(str(lock_path),timeout=0):
        with FeatureIndex(source_index) as index:
            views, positions = index.db.execute('SELECT count(*),sum(n_rows) FROM features').fetchone()
            if (views,positions)!=(sum(j['views'] for j in p['jobs']),sum(j['positions'] for j in p['jobs'])):
                raise ValueError('Incomplete source-index coverage')
            with index.db:
                index.db.execute("UPDATE meta SET value='true' WHERE key='import_complete' AND value!='true'")
    result = dict(source_index=str(source_index.relative_to(root).as_posix()),
        scope=p['scope'],pool=p['pool'],shards=len(p['jobs']),
        views=sum(j['views'] for j in p['jobs']),reader_checks=checked,
        acceptance_eligible=False,original_files_changed=False,
        primary_index_written=False,import_complete=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root',type=Path,required=True)
    parser.add_argument('--job-pattern',required=True)
    parser.add_argument('--pool',choices=('pub2','priv2','A','B'),required=True)
    parser.add_argument('--validation-axis',type=Path)
    parser.add_argument('--roster',type=Path)
    parser.add_argument('--features-dir',type=Path,default=FEATURES_DIR)
    parser.add_argument('--data-root',type=Path,help='Root of the indexed official SGF source files')
    parser.add_argument('--limit-shards',type=int)
    parser.add_argument('--sample-dir',type=Path)
    parser.add_argument('--execute',action='store_true')
    parser.add_argument('--report',type=Path)
    args = parser.parse_args()
    p = plan(args.source_root,args.job_pattern,args.pool,features_dir=args.features_dir,limit_shards=args.limit_shards,
             data_root=args.data_root,validation_axis=args.validation_axis,roster=args.roster)
    result = dict(plan=public_plan(p))
    if args.execute:
        result['conversion'] = convert(p,sample_dir=args.sample_dir)
    if args.report:
        args.report.parent.mkdir(parents=True,exist_ok=True)
        args.report.write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    print(json.dumps({k:v for k,v in result.items() if k!='plan'},indent=2))
    print(json.dumps({k:v for k,v in public_plan(p).items() if k!='jobs'},indent=2))


if __name__ == '__main__':
    main()
