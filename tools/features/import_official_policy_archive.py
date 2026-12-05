"""Stream verified official 9D policy measurements into independent supplemental shards."""
import argparse
from contextlib import closing
import hashlib
import io
import json
import os
from pathlib import Path
import uuid

from filelock import FileLock
import numpy as np

from .. import PROJECT_ROOT,FEATURES_DIR
from ..storage import require_capacity
from ..training.portability import checked_record
from .extract import FeatureReader
from .import_game_aggregate_archive import source_handle
from .import_humansl_archive import assert_equal
from .import_official_raw_archive import canonical_roles
from .import_policy_validation_archive import read_job,BLOCKS,SCALARS,PARENT
from .index import FeatureIndex,FeatureRows,file_sha256
from .katago import own_turns
from .register_archive import ro

NAME='historical_human_policy_9d_official'
STORAGE=dict(turns='int32',policy_centered384='float16',scalars5='float32')
LANES={'pub2':'public2','priv2':'private2'}


def plan(config,pool,*,project_root=PROJECT_ROOT,features_dir=FEATURES_DIR):
    project=Path(project_root).resolve();root=Path(features_dir).resolve();root.relative_to(project)
    config=Path(config).resolve();config.relative_to(project);spec=json.loads(config.read_bytes())
    if pool not in LANES or spec.get('schema')!='historical-official-policy9d-intake.v1':raise ValueError('Official 9D intake settings required')
    verified_path=checked_record(spec['verified'],root=project);verified=json.loads(verified_path.read_bytes());protocol=verified['protocol']
    if (protocol!=spec['protocol'] or protocol['profile']!=1 or protocol['batch']!=32 or protocol['tf32'] is not False
            or protocol['precision']!='bf16_forward_fp32_policy_stats_fp16_centered'
            or protocol['gate']['center_fp16_exact'] is not True or protocol['gate']['all_scalar_fp32_exact'] is not True):
        raise ValueError('Original official policy forward/precision contract differs')
    vp=canonical_roles(pool,root);mapping=vp['_expected']
    turns={k:np.asarray(own_turns(vp['_sgfs'][(v['game_id'],v['color'])],v['color']),np.int32) for k,v in mapping.items()}
    db=ro(root/'index.sqlite')
    try:
        parent=db.execute('SELECT * FROM extractors WHERE name=?',(PARENT,)).fetchone()
        if parent is None or (parent['profile'],parent['weights_sha256'])!=('inverse_rank_1',protocol['model_sha256']):
            raise ValueError('Policy profile/weights differ from registered raw9D parent')
        original=db.execute('SELECT metadata_json FROM historical_sources WHERE source_path=?',('recovery/raw_official_import/'+pool+'/source.sqlite',)).fetchone()
        if original is None:raise ValueError('Official raw parent input receipt chain is missing')
        meta={k:json.loads(v) for k,v in json.loads(original[0]).items() if k!='import_signature'}
        if (meta.get('origin')!='historical_import' or meta.get('destination_dataset')!='official'
                or meta.get('destination_pool')!=pool or meta.get('roster_sha256')!=vp['roster_sha256']):
            raise ValueError('Policy canonical SGF roster differs from verified raw source')
        receipts={r['receipt']['packet']:r['receipt'] for r in meta['source_receipts']}
    finally:db.close()
    jobs=[]
    for identifier,proof in verified['packets'].items():
        if proof['lane']!=LANES[pool]:continue
        filename=Path(proof['path']).name;packet=Path(filename).stem;r=receipts.get(packet)
        if (r is None or proof['rank']!=1 or proof['source_input_sha256']!=r['input_sha256']
                or proof['moves']!=r['positions'] or r['rank']!=1
                or r['protocol']['profiles']!={'9d':1} or r['protocol']['checkpoint_sha256']!=protocol['model_sha256']):
            raise ValueError('Policy source input does not bind the original raw SGF packet')
        jobs.append(dict(id=identifier,filename=filename,sha256=proof['sha256'],source_input_sha256=proof['source_input_sha256'],
            wire_output_sha256=proof['wire_output_sha256'],views=proof['games'],positions=proof['moves'],
            payload_bytes=proof['moves']*(384*2+5*4+4)+proof['games']*32+8192))
    jobs.sort(key=lambda j:j['filename'])
    if (not jobs or {Path(j['filename']).stem for j in jobs}!=set(receipts)
            or sum(j['views'] for j in jobs)!=len(mapping) or sum(j['positions'] for j in jobs)!=sum(map(len,turns.values()))):
        raise ValueError('Official policy archive packet or full-pool coverage differs')
    recipe=dict(name=NAME,profile='inverse_rank_1',origin='historical_import',supplemental_to=PARENT,
        available_blocks=BLOCKS,storage=STORAGE,protocol=protocol,scalar_columns=list(SCALARS),tail_padding='unknown',cudnn_benchmark=None)
    recipe_sha=hashlib.sha256(json.dumps(recipe,sort_keys=True).encode()).hexdigest()
    with closing(FeatureReader(PARENT,root,read_only=True)) as reader:
        views=[(v['game_id'],v['color']) for v in mapping.values()]
        counts=[n for _,_,n in reader.index.locate(reader.extractor_id,views)]
        if counts!=[len(turns[k]) for k in mapping]:raise ValueError('Raw parent turn coverage differs')
    payload=sum(j['payload_bytes'] for j in jobs)
    if any(proof['lane'] not in LANES.values() for proof in verified['packets'].values()):raise ValueError('Unexpected official archive lane')
    all_payload=sum(proof['moves']*(384*2+5*4+4)+proof['games']*32+8192 for proof in verified['packets'].values())
    summary=dict(pool=pool,views=len(mapping),positions=sum(map(len,turns.values())),jobs=jobs,recipe=recipe,config_sha256=recipe_sha,
        verified=spec['verified'],config=dict(path=config.relative_to(project).as_posix(),sha256=file_sha256(config)),
        roster_sha256=vp['roster_sha256'],payload_bytes=payload,
        total_archive_payload_bytes=all_payload,
        planned_disk_peak_bytes=all_payload+2*(root/'index.sqlite').stat().st_size+192*2**20+2*max(j['payload_bytes'] for j in jobs),
        source_packet_receipt_matches=len(jobs),origin='historical_import',acceptance_eligible=False,raw_vectors_copied=0)
    return dict(summary=summary,_root=root,_project=project,_vp=vp,_mapping=mapping,_turns=turns)


def convert(p,opener,*,sample_dir=None,limit_packets=None):
    s=p['summary'];root=p['_root'];sample=sample_dir is not None
    if (limit_packets is not None and not sample) or (sample and (limit_packets is None or not 1<=limit_packets<=len(s['jobs']))):
        raise ValueError('Bounded sample needs an isolated audit directory and packet limit')
    output=Path(sample_dir).resolve() if sample else root
    if sample:output.relative_to(root/'audits')
    jobs=s['jobs'][:limit_packets] if sample else s['jobs']
    side=output/'index.sqlite' if sample else root/'recovery/historical_policy9d_official_import'/s['pool']/'source.sqlite'
    needed=2*max(j['payload_bytes'] for j in jobs)+16*2**20 if sample else s['planned_disk_peak_bytes']
    require_capacity(root,needed,reserve_gib=12,margin_gib=.25)
    signature=hashlib.sha256(json.dumps(s,sort_keys=True).encode()).hexdigest()
    lock=root/'recovery/main_index_registration.lock';lock.parent.mkdir(parents=True,exist_ok=True)
    with FileLock(str(lock),timeout=0),FeatureIndex(side) as index:
        for record in (s['verified'],s['config']):checked_record(record,root=p['_project'])
        old=index.db.execute("SELECT value FROM meta WHERE key='import_signature'").fetchone()
        if old and old[0]!=signature:raise ValueError('Official policy resume contract differs')
        if not old:
            meta=dict(origin='historical_import',acceptance_eligible=False,import_complete=False,destination_dataset='official',
                destination_pool=s['pool'],shard_path_base='source_directory' if sample else 'features_root',
                available_blocks=BLOCKS,supplemental_to=PARENT,source_plan=s,conversion_source_sha256=file_sha256(Path(__file__)))
            with index.db:
                index.db.executemany('INSERT INTO games VALUES (?,?,?,?,?,?,?)',[tuple(g.values()) for g in p['_vp']['games'].values()])
                index.db.executemany('INSERT INTO memberships VALUES (?,?,?,?,?,?,?,?,?)',[tuple(m.values()) for m in p['_vp']['memberships']])
                index.db.executemany('INSERT INTO meta VALUES (?,?)',[(k,json.dumps(v)) for k,v in meta.items()])
                index.db.execute('INSERT INTO meta VALUES (?,?)',('import_signature',signature))
        protocol=s['recipe']['protocol'];eid=index.extractor_id(NAME,'inverse_rank_1',protocol['model_sha256'],s['config_sha256']);seen=set();positions=0
        with closing(FeatureReader(PARENT,root,read_only=True,cache_shards=1)) as parent:
            for job in jobs:
                with opener(job) as (handle,finish):
                    payload=handle.read(64*2**20+1)
                    if len(payload)>64*2**20 or hashlib.sha256(payload).hexdigest()!=job['sha256']:raise ValueError('Official policy packet SHA/size differs')
                    if finish:finish()
                values=read_job(io.BytesIO(payload),p['_mapping'],p['_turns'])
                views=list(zip(map(int,values['game_id']),map(str,values['color']),strict=True))
                if seen.intersection(views) or len(views)!=job['views'] or len(values['turns'])!=job['positions']:raise ValueError('Official policy view axis differs')
                seen.update(views);positions+=len(values['turns'])
                for i,raw in enumerate(parent.get(views,['turns'])):
                    np.testing.assert_array_equal(raw['turns'],values['turns'][values['offsets'][i]:values['offsets'][i+1]])
                folder=output/'katago_humansl_9d/official'/s['pool']/NAME;folder.mkdir(parents=True,exist_ok=True)
                target=folder/job['filename']
                if not target.exists():
                    pending=target.with_suffix('.pending-'+uuid.uuid4().hex)
                    with pending.open('xb') as out:np.savez_compressed(out,**values);out.flush();os.fsync(out.fileno())
                    pending.replace(target)
                assert_equal(target,values)
                hit=index.db.execute('SELECT sha256 FROM shards WHERE path=?',(target.relative_to(output).as_posix(),)).fetchone()
                if hit and hit[0]!=file_sha256(target):raise ValueError('Existing policy shard changed')
                if not hit:
                    offsets=values['offsets'];rows=[FeatureRows(g,c,int(offsets[i]),int(offsets[i+1]-offsets[i])) for i,(g,c) in enumerate(views)]
                    index.commit_shard(eid,output,target,rows,dict(gpu=protocol['gpu'],torch=protocol['torch'],cuda=protocol['cuda'],
                        cudnn=str(protocol['cudnn']),batch_positions=32,forward_precision='bf16',storage=json.dumps(STORAGE)))
        if not sample and seen!={(v['game_id'],v['color']) for v in p['_mapping'].values()}:raise ValueError('Official policy full coverage differs')
        if tuple(index.db.execute('SELECT count(*),sum(n_rows) FROM features').fetchone())!=(len(seen),positions):raise ValueError('Official policy index coverage differs')
        for record in (s['verified'],s['config']):checked_record(record,root=p['_project'])
        with index.db:index.db.execute("UPDATE meta SET value=? WHERE key='import_complete'",(json.dumps(not sample),))
    return dict(source_index=side.relative_to(root).as_posix(),views=len(seen),positions=positions,shards=len(jobs),
        supplemental_to=PARENT,import_complete=not sample,primary_written=False,raw_vectors_copied=0,acceptance_eligible=False)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--pool',choices=LANES,required=True);parser.add_argument('--execute',action='store_true')
    parser.add_argument('--source-map',type=Path);parser.add_argument('--sample-dir',type=Path);parser.add_argument('--limit-packets',type=int)
    parser.add_argument('--report',type=Path);args=parser.parse_args();p=plan(args.config,args.pool);result=dict(plan=p['summary'])
    if args.execute:
        if args.source_map is None:raise ValueError('Explicit source transport map required')
        mapping=json.loads(args.source_map.read_bytes())
        result['conversion']=convert(p,lambda j:source_handle(j,mapping),sample_dir=args.sample_dir,limit_packets=args.limit_packets)
    if args.report:
        args.report.parent.mkdir(parents=True,exist_ok=True)
        with args.report.open('x',encoding='utf8') as out:out.write(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result.get('conversion',p['summary']),indent=2))


if __name__=='__main__':main()
