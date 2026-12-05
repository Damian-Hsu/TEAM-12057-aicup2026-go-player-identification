"""Stream historical raw HumanSL banks into bounded standard shards, without source cache copies."""
import argparse
import hashlib
import json
from pathlib import Path
import os
import subprocess
import uuid

from filelock import FileLock
import numpy as np

from .. import FEATURES_DIR,PROJECT_ROOT
from ..storage import require_capacity
from .human_archive_axes import bind,BLOCKS
from .import_humansl_archive import assert_equal
from .index import FeatureIndex,FeatureRows,file_sha256

STORAGE=dict(turns='int32',board_mean384='float16',played384='float16')


def plan(config,*,features_dir=FEATURES_DIR,project_root=PROJECT_ROOT,games_per_shard=200,limit_views=None):
    if games_per_shard<1:raise ValueError('Positive games-per-shard required')
    bound=bind(config,features_dir=features_dir,project_root=project_root);rows=bound['rows']
    full_views=len(rows)
    if limit_views is not None:
        if not 1<=limit_views<=full_views:raise ValueError('Invalid view limit')
        rows=rows.iloc[:limit_views].copy()
    jobs=[]
    for lo in range(0,len(rows),games_per_shard):
        group=rows.iloc[lo:lo+games_per_shard]
        count=int(group.n_moves.sum());span=int(group.source_stop.iloc[-1]-group.source_start.iloc[0])
        if span*1536>256*2**20:raise MemoryError('Source packet exceeds the bounded 256 MiB read span')
        jobs.append(dict(first=lo,last=lo+len(group),positions=count,source_start=int(group.source_start.iloc[0]),
            source_stop=int(group.source_stop.iloc[-1]),span_bytes=span*1536,payload_bytes=count*1540+len(group)*32+8192))
    root=Path(features_dir).resolve()
    summary=dict(name=bound['spec']['name'],family=bound['spec']['family'],views=len(rows),full_views=full_views,
        full_selection=len(rows)==full_views,positions=int(rows.n_moves.sum()),jobs=jobs,
        bank_bytes=bound['spec']['bank_bytes'],bank_sha256=bound['spec']['bank_sha256'],
        header_hex=bound['header'].hex(),source_proofs=bound['source_proofs'],recipe=bound['recipe'],
        recipe_sha256=bound['recipe_sha256'],origin='historical_import',acceptance_eligible=False,
        canonical_contract_rows=rows.contract_row.tolist(),bank_archive_rows=rows.archive_row.tolist(),
        primary_index_written=False,source_cache_duplicated=False,source_values_normalized=False)
    summary['planned_disk_peak_bytes']=sum(j['payload_bytes'] for j in jobs)+2*(root/'index.sqlite').stat().st_size+2*max(j['payload_bytes'] for j in jobs)+256*2**20
    return dict(summary=summary,_bound=bound,_rows=rows,_root=root,_project_root=Path(project_root).resolve())


def read_exact(handle,n,digest,*,retain=True):
    data=bytearray(n) if retain else None;offset=0
    while offset<n:
        part=handle.read(min(n-offset,8<<20))
        if not part:raise EOFError('Original raw bank stream is incomplete')
        digest.update(part)
        if retain:data[offset:offset+len(part)]=part
        offset+=len(part)
    return data


def convert(p,handle,*,sample_dir=None,finish=None):
    root=p['_root'];project=p['_project_root'];s=p['summary'];bound=p['_bound'];rows=p['_rows']
    if not s['full_selection'] and sample_dir is None:raise ValueError('Partial intake requires an isolated audit sample')
    output=Path(sample_dir).resolve() if sample_dir else root;output.relative_to(root)
    if sample_dir:output.relative_to(root/'audits')
    side=output/'index.sqlite' if sample_dir else root/'recovery/historical_relation_import'/s['name']/'source.sqlite'
    signature=hashlib.sha256(json.dumps({k:v for k,v in s.items() if k!='planned_disk_peak_bytes'},sort_keys=True).encode()).hexdigest()
    lock=root/'recovery/main_index_registration.lock';lock.parent.mkdir(parents=True,exist_ok=True)
    digest=hashlib.sha256();checks=0;cursor=0
    with FileLock(str(lock),timeout=0):
        require_capacity(root,s['planned_disk_peak_bytes'],reserve_gib=12,margin_gib=.25)
        for path,pin in s['source_proofs'].items():
            if file_sha256(project/path)!=pin:raise ValueError('Source metadata changed after intake planning')
        head=read_exact(handle,len(bound['header']),digest)
        if bytes(head)!=bound['header']:raise ValueError('Actual source bank header differs')
        with FeatureIndex(side) as index:
            old=index.db.execute("SELECT value FROM meta WHERE key='import_signature'").fetchone()
            if old and old[0]!=signature:raise ValueError('Historical import resume contract differs')
            recipe=s['recipe'];eid=index.extractor_id(recipe['name'],recipe['profile'],recipe['weights_sha256'],s['recipe_sha256'])
            if not old:
                meta=dict(origin='historical_import',acceptance_eligible=False,import_complete=False,
                    destination_dataset='training',destination_pool='train',available_blocks=BLOCKS,
                    shard_path_base='source_directory' if sample_dir else 'features_root',source_plan=s,
                    conversion_source_sha256={
                        'tools/features/import_human_raw_bank.py':file_sha256(Path(__file__)),
                        'tools/features/human_archive_axes.py':file_sha256(Path(__file__).with_name('human_archive_axes.py'))},
                    conversion_numpy_version=np.__version__)
                with index.db:
                    selected=set(rows.primary_game_id)
                    index.db.executemany('INSERT INTO games VALUES (?,?,?,?,?,?,?)',[tuple(g.values()) for gid,g in bound['games'].items() if gid in selected])
                    index.db.executemany('INSERT INTO memberships VALUES (?,?,?,?,?,?,?,?,?)',[tuple(m.values()) for key,m in bound['members'].items() if key[0] in selected])
                    index.db.executemany('INSERT INTO meta VALUES (?,?)',[(k,json.dumps(v)) for k,v in meta.items()])
                    index.db.execute('INSERT INTO meta VALUES (?,?)',('import_signature',signature))
                    index.db.execute('''CREATE TABLE archive_rows(archive_row INTEGER PRIMARY KEY,game_id INTEGER,color TEXT,
                        extractor_id INTEGER,source_key TEXT,original_source_key TEXT,raw_row_id INTEGER,canonical_contract_row INTEGER,
                        player_id TEXT,hs_role TEXT,game_slot INTEGER,source_start INTEGER,source_stop INTEGER,original_ply_sha256 TEXT)''')
                    for r in rows.itertuples():
                        index.db.execute('INSERT INTO archive_rows VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
                            (int(r.archive_row),int(r.primary_game_id),r.color,eid,r.key,r.original_source_key,int(r.raw_row_id),
                             int(r.contract_row),r.player_id,r.hs_role,int(r.game_slot),int(r.source_start),int(r.source_stop),r.ply_sha256))
            for i,job in enumerate(s['jobs']):
                group=rows.iloc[job['first']:job['last']]
                if job['source_start']<cursor:raise ValueError('Source bank jobs are not ordered')
                read_exact(handle,(job['source_start']-cursor)*1536,digest,retain=False)
                span=np.frombuffer(read_exact(handle,job['span_bytes'],digest),dtype='<f2').reshape(-1,768)
                raw=np.concatenate([span[int(r.source_start-job['source_start']):int(r.source_stop-job['source_start'])] for r in group.itertuples()])
                cursor=job['source_stop']
                if raw.shape!=(job['positions'],768) or not np.isfinite(raw).all():raise ValueError('Historical raw payload differs')
                offsets=np.r_[0,np.cumsum(group.n_moves.to_numpy(np.int64))]
                values=dict(game_id=group.primary_game_id.to_numpy(np.int64),color=group.color.to_numpy(str),offsets=offsets,
                    turns=np.concatenate(group.turns.to_numpy()).astype('<i4'),board_mean384=raw[:,:384],played384=raw[:,384:])
                folder=output/'katago_humansl_3k/training';folder.mkdir(parents=True,exist_ok=True)
                target=folder/f"{s['name']}.raw.fp16.{signature[:12]}.part-{i:05}.npz"
                require_capacity(root,job['payload_bytes']*2+2*(root/'index.sqlite').stat().st_size+256*2**20,reserve_gib=12,margin_gib=.25)
                if not target.exists():
                    pending=target.with_suffix('.pending-'+uuid.uuid4().hex)
                    with pending.open('xb') as out:np.savez(out,**values);out.flush();os.fsync(out.fileno())
                    pending.replace(target)
                assert_equal(target,values)
                hit=index.db.execute('SELECT sha256 FROM shards WHERE path=?',(target.relative_to(output).as_posix(),)).fetchone()
                if hit and hit[0]!=file_sha256(target):raise ValueError('Previously indexed archive shard changed')
                if not hit:
                    refs=[FeatureRows(int(g),str(c),int(offsets[n]),int(offsets[n+1]-offsets[n])) for n,(g,c) in enumerate(zip(values['game_id'],values['color'],strict=True))]
                    index.commit_shard(eid,output,target,refs,dict(storage=json.dumps(STORAGE)))
                checks+=len(group)
                print(s['name'],i+1,'/',len(s['jobs']),'raw training shards verified',flush=True)
            remaining=s['bank_bytes']-len(bound['header'])-cursor*1536
            if remaining<0:raise ValueError('Source read exceeded original bank')
            read_exact(handle,remaining,digest,retain=False)
            if handle.read(1) or digest.hexdigest()!=s['bank_sha256']:raise ValueError('Full source bank SHA or EOF differs')
            if finish is not None:finish()
            if tuple(index.db.execute('SELECT count(*),sum(n_rows) FROM features').fetchone())!=(s['views'],s['positions']):
                raise ValueError('Historical source index is incomplete')
            with index.db:index.db.execute("UPDATE meta SET value=? WHERE key='import_complete'",(json.dumps(bool(s['full_selection'] and sample_dir is None)),))
    return dict(source_index=side.relative_to(root).as_posix(),views=checks,positions=s['positions'],shards=len(s['jobs']),
        full_source_bank_sha256=digest.hexdigest(),source_bank_bytes_consumed=s['bank_bytes'],source_files_modified_by_converter=False,
        primary_index_written=False,acceptance_eligible=False,import_complete=bool(s['full_selection'] and sample_dir is None))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True);parser.add_argument('--features-dir',type=Path,default=FEATURES_DIR)
    parser.add_argument('--games-per-shard',type=int,default=200);parser.add_argument('--limit-views',type=int)
    parser.add_argument('--sample-dir',type=Path);parser.add_argument('--execute',action='store_true');parser.add_argument('--report',type=Path)
    source=parser.add_mutually_exclusive_group();source.add_argument('--source-npy',type=Path);source.add_argument('--stream-command-json',type=Path)
    args=parser.parse_args();p=plan(args.config,features_dir=args.features_dir,games_per_shard=args.games_per_shard,limit_views=args.limit_views)
    result=dict(plan=p['summary'])
    if args.execute:
        if args.source_npy:
            with args.source_npy.open('rb') as handle:result['conversion']=convert(p,handle,sample_dir=args.sample_dir)
        elif args.stream_command_json:
            command_path=args.stream_command_json.resolve();command_path.relative_to(PROJECT_ROOT)
            command=json.loads(command_path.read_bytes())
            if not isinstance(command,list) or not command or not all(isinstance(v,str) for v in command):raise ValueError('Explicit stream argv list required')
            process=subprocess.Popen(command,stdout=subprocess.PIPE)
            def finish():
                if process.wait()!=0:raise RuntimeError('Historical source transport failed')
            try:result['conversion']=convert(p,process.stdout,sample_dir=args.sample_dir,finish=finish)
            finally:
                process.stdout.close()
                if process.poll() is None:process.terminate()
                process.wait()
        else:raise ValueError('Explicit local bank or source stream required')
    if args.report:
        args.report.parent.mkdir(parents=True,exist_ok=True)
        with args.report.open('x',encoding='utf8') as out:out.write(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result.get('conversion',{}),indent=2))


if __name__=='__main__':main()
