"""Import real 9D policy measurements without duplicating registered raw vectors."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import uuid

import numpy as np
from filelock import FileLock

from .. import FEATURES_DIR
from ..storage import require_capacity
from .extract import FeatureReader
from .import_humansl_archive import assert_equal, public_plan, ro
from .index import FeatureIndex, FeatureRows, file_sha256
from .validation_axes import bind

NAME = 'historical_human_policy_9d'
PARENT = 'historical_human_raw_9d'
SCALARS = ('logp_9d','entropy_9d','maxp_9d','win_9d','score_9d')
BLOCKS = ['turns','policy_centered384','scalars5']
STORAGE = dict(policy_centered384='float16',scalars5='float32')


def read_job(path, mapping, turns):
    with np.load(path,allow_pickle=False) as z:
        if set(z.files)!={'key','offsets','turns','centered_9d',*SCALARS}:
            raise ValueError('Unexpected native policy archive blocks')
        keys,offsets,ply,centered=(z[k] for k in ('key','offsets','turns','centered_9d'))
        scalar_columns=[z[k] for k in SCALARS]
    n=len(ply)
    if (offsets.dtype.kind not in 'iu' or ply.dtype.kind not in 'iu'
            or len(offsets)!=len(keys)+1 or offsets[0]!=0 or offsets[-1]!=n or np.any(np.diff(offsets)<=0)
            or len(set(map(str,keys)))!=len(keys) or centered.shape!=(n,384) or centered.dtype!=np.float16
            or any(v.shape!=(n,) or v.dtype!=np.float32 for v in scalar_columns)
            or not np.isfinite(centered).all() or not all(np.isfinite(v).all() for v in scalar_columns)):
        raise ValueError('Native policy shape, axis, precision or finite values differ')
    views=[]
    for i,key in enumerate(map(str,keys)):
        member=mapping[key]
        np.testing.assert_array_equal(ply[offsets[i]:offsets[i+1]],turns[key])
        views.append((member['game_id'],member['color']))
    return dict(game_id=np.asarray([g for g,c in views],np.int64),color=np.asarray([c for g,c in views]),
        offsets=offsets.astype(np.int64),turns=ply.astype(np.int32),
        policy_centered384=centered,scalars5=np.column_stack(scalar_columns))


def plan(source,pool,*,features_dir=FEATURES_DIR,axis_source=None,roster=None,limit_shards=None):
    source=Path(source).resolve();root=Path(features_dir).resolve()
    axis_source=Path(axis_source or source.parent).resolve()
    mapping,turns,games,axis=bind(axis_source,pool,features_dir=root,roster=roster)
    global_path=axis_source.parent/'FUSED_9D_V1_INTAKE.json'
    global_intake=json.loads(global_path.read_text(encoding='utf8'))
    local_path=source/'INTAKE.json';local=json.loads(local_path.read_text(encoding='utf8'))
    verified_path=Path(global_intake['source_evidence'])
    verified=json.loads(verified_path.read_text(encoding='utf8'));protocol=verified['protocol']
    intake_path=verified_path.parent/'INTAKE_SOURCE.json'
    intake_source=json.loads(intake_path.read_text(encoding='utf8'))
    if (global_intake['result']!='PASS' or local['lane']!=pool
            or intake_source['closed_verified'] is not True
            or intake_source['verified_sha256']!=file_sha256(verified_path)
            or intake_source['release_sha256']!=local['release_sha256']
            or local['source_verified_sha256']!=file_sha256(verified_path)
            or global_intake['source_verified_sha256']!=file_sha256(verified_path)
            or local['release_sha256']!=global_intake['source_release_sha256']):
        raise ValueError('Policy archive verification chain differs')
    lane=global_intake['lanes'][pool]
    if (lane['raw_manifest_sha256']!=axis['manifest_sha256'] or lane['raw_index_sha256']!=axis['index_sha256']
            or protocol['profile']!=1 or protocol['batch']!=32 or protocol['tf32'] is not False
            or protocol['precision']!='bf16_forward_fp32_policy_stats_fp16_centered'):
        raise ValueError('Policy source axis or extraction recipe differs')
    db=ro(root/'index.sqlite')
    try:
        parent=dict(db.execute('SELECT * FROM extractors WHERE name=?',(PARENT,)).fetchone())
    finally:
        db.close()
    if (parent['profile']!='inverse_rank_1' or parent['weights_sha256']!=protocol['model_sha256']):
        raise ValueError('Policy measurements differ from the registered raw parent profile or weights')
    raw_manifest=json.loads((axis_source/'manifest.json').read_text(encoding='utf8'))
    names=sorted(local['file_pins'])
    if len(names)!=lane['packets'] or set(names)!={Path(s['file']).name for s in raw_manifest['shards'].values()}:
        raise ValueError('Policy packet roster differs from raw source axis')
    selected=names[:limit_shards] if limit_shards is not None else names
    jobs,seen,payload=[],set(),0
    by_view={(member['game_id'],member['color']):key for key,member in mapping.items()}
    reader=FeatureReader(PARENT,root,cache_shards=1,read_only=True)
    try:
        for name in selected:
            path=source/name;key=path.stem;proof=verified['packets'][key]
            if (file_sha256(path)!=local['file_pins'][name] or proof['sha256']!=local['file_pins'][name]
                    or proof['lane']!=pool or proof['rank']!=1
                    or global_intake['source_verified_sha256']!=local['source_verified_sha256']):
                raise ValueError('Policy packet SHA or lane proof differs')
            raw_pin=raw_manifest['shards'][name]['sha256']
            if intake_source['raw_windows_sha256'][key]!=raw_pin:
                raise ValueError('Policy intake does not bind the original raw packet')
            values=read_job(path,mapping,turns)
            views=list(zip(map(int,values['game_id']),map(str,values['color'])))
            if seen.intersection(views):raise ValueError('Repeated policy archive view')
            seen.update(views)
            parents=reader.get(views,['turns'])
            for i,parent_value in enumerate(parents):
                np.testing.assert_array_equal(parent_value['turns'],values['turns'][values['offsets'][i]:values['offsets'][i+1]])
            if len(views)!=proof['games'] or len(values['turns'])!=proof['moves']:
                raise ValueError('Verified policy packet count differs')
            size=sum(v.nbytes for v in values.values())+4096
            payload+=size
            jobs.append(dict(path=str(path),sha256=local['file_pins'][name],proof=proof,
                keys=[by_view[view] for view in views],
                views=len(views),positions=len(values['turns']),payload_bytes=size))
    finally:
        reader.close()
    if limit_shards is None and seen!={(row['game_id'],row['color']) for row in mapping.values()}:
        raise ValueError('Policy full-pool coverage is incomplete')
    recipe=dict(name=NAME,origin='historical_import',profile='inverse_rank_1',supplemental_to=PARENT,
        available_blocks=BLOCKS,storage=STORAGE,protocol=protocol,scalar_columns=list(SCALARS),
        tail_padding='unknown',cudnn_benchmark=None)
    config_sha=hashlib.sha256(json.dumps(recipe,sort_keys=True).encode()).hexdigest()
    proofs={str(p):file_sha256(p) for p in (global_path,local_path,verified_path,intake_path)}
    peak=payload+2*(root/'index.sqlite').stat().st_size+2*max(j['payload_bytes'] for j in jobs)+128*2**20
    return dict(pool=pool,jobs=jobs,recipe=recipe,config_sha256=config_sha,source_proofs=proofs,
        validation_axis=axis,scope='sample' if limit_shards is not None else 'full_pool',
        payload_bytes=payload,planned_disk_peak_bytes=peak,acceptance_eligible=False,
        _root=root,_mapping=mapping,_turns=turns,_games=games)


def convert(p,*,sample_dir=None):
    root=p['_root']
    if p['scope']=='sample':
        output=Path(sample_dir).resolve();output.relative_to(root/'audits')
        side=output/'index.sqlite'
    else:
        output=root;side=root/'recovery/historical_policy9d_import'/p['pool']/'source.sqlite'
    folder=output/'katago_humansl_9d/validation'/p['pool']/NAME/'bf16_fp16_fp32'
    require_capacity(root,p['planned_disk_peak_bytes'],reserve_gib=12,margin_gib=.25)
    signature=hashlib.sha256(json.dumps({k:v for k,v in public_plan(p).items() if k!='planned_disk_peak_bytes'},sort_keys=True).encode()).hexdigest()
    lock=root/'recovery/main_index_registration.lock';lock.parent.mkdir(parents=True,exist_ok=True)
    with FileLock(str(lock),timeout=0):
        for path,sha in p['source_proofs'].items():
            if file_sha256(Path(path))!=sha:raise ValueError('Policy source metadata changed after plan')
        with FeatureIndex(side) as index:
            old=index.db.execute("SELECT value FROM meta WHERE key='import_signature'").fetchone()
            if old and old[0]!=signature:raise ValueError('Policy import signature differs')
            if not old:
                meta=dict(origin='historical_import',acceptance_eligible=False,import_complete=False,
                    destination_dataset='validate',destination_pool=p['pool'],shard_path_base='features_root' if output==root else 'source_directory',
                    available_blocks=BLOCKS,supplemental_to=PARENT,source_plan=public_plan(p))
                with index.db:
                    index.db.executemany('INSERT INTO games VALUES (?,?,?,?,?,?,?)',[tuple(g.values()) for g in p['_games'].values()])
                    index.db.executemany('INSERT INTO memberships VALUES (?,?,?,?,?,?,?,?,?)',[tuple(row.values()) for row in p['_mapping'].values()])
                    index.db.executemany('INSERT INTO meta VALUES (?,?)',[(k,json.dumps(v)) for k,v in meta.items()])
                    index.db.execute('INSERT INTO meta VALUES (?,?)',('import_signature',signature))
            eid=index.extractor_id(NAME,'inverse_rank_1',p['recipe']['protocol']['model_sha256'],p['config_sha256'])
            folder.mkdir(parents=True,exist_ok=True)
            for i,job in enumerate(p['jobs']):
                if file_sha256(Path(job['path']))!=job['sha256']:raise ValueError('Policy source packet changed after plan')
                values=read_job(job['path'],p['_mapping'],p['_turns']);target=folder/f'part-{i:05}.npz'
                if not target.exists():
                    pending=target.with_suffix('.pending-'+uuid.uuid4().hex)
                    with pending.open('xb') as handle:
                        np.savez(handle,**values);handle.flush();os.fsync(handle.fileno())
                    pending.replace(target)
                assert_equal(target,values)
                hit=index.db.execute('SELECT sha256 FROM shards WHERE path=?',(target.relative_to(output).as_posix(),)).fetchone()
                if hit and hit[0]!=file_sha256(target):raise ValueError('Policy indexed shard SHA differs')
                if not hit:
                    offsets=values['offsets'];protocol=p['recipe']['protocol']
                    rows=[FeatureRows(int(g),str(c),int(offsets[j]),int(offsets[j+1]-offsets[j])) for j,(g,c) in enumerate(zip(values['game_id'],values['color']))]
                    index.commit_shard(eid,output,target,rows,dict(gpu=protocol.get('gpu'),torch=protocol.get('torch'),
                        cuda=protocol.get('cuda'),cudnn=str(protocol['cudnn']) if 'cudnn' in protocol else None,
                        batch_positions=protocol['batch'],forward_precision='bf16',storage=json.dumps(STORAGE)))
                print(p['pool'],i+1,'/',len(p['jobs']),'policy-only packets verified',flush=True)
            count=index.db.execute('SELECT count(*),sum(n_rows) FROM features').fetchone()
            if tuple(count)!=(sum(j['views'] for j in p['jobs']),sum(j['positions'] for j in p['jobs'])):
                raise ValueError('Policy side-index coverage differs')
            with index.db:index.db.execute("UPDATE meta SET value='true' WHERE key='import_complete'")
    return dict(source_index=side.relative_to(root).as_posix(),pool=p['pool'],shards=len(p['jobs']),
        views=sum(j['views'] for j in p['jobs']),positions=sum(j['positions'] for j in p['jobs']),
        supplemental_to=PARENT,raw_bytes_copied=0,acceptance_eligible=False,original_files_changed=False)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True);parser.add_argument('--pool',choices=('A','B'),required=True)
    parser.add_argument('--features-dir',type=Path,default=FEATURES_DIR);parser.add_argument('--roster',type=Path)
    parser.add_argument('--limit-shards',type=int);parser.add_argument('--sample-dir',type=Path)
    parser.add_argument('--execute',action='store_true');parser.add_argument('--report',type=Path)
    args=parser.parse_args();p=plan(args.source,args.pool,features_dir=args.features_dir,roster=args.roster,limit_shards=args.limit_shards)
    result=dict(plan=public_plan(p))
    if args.execute:result['conversion']=convert(p,sample_dir=args.sample_dir)
    if args.report:
        args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    print(json.dumps({k:v for k,v in result.items() if k!='plan'},indent=2))
    print(json.dumps({k:v for k,v in public_plan(p).items() if k!='jobs'},indent=2))


if __name__=='__main__':main()
