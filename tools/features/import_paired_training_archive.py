"""Stream a verified historical raw paired bank into bounded standard NPZ shards."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import uuid

from filelock import FileLock
import numpy as np

from .. import PROJECT_ROOT, FEATURES_DIR
from ..storage import require_capacity
from .index import FeatureIndex, FeatureRows, file_sha256
from .import_humansl_archive import assert_equal
from .paired_training_axes import bind

NAME='historical_human_raw_paired_9d'
BLOCKS=['turns','board_mean384','played384']
STORAGE=dict(turns='int32',board_mean384='float16',played384='float16')


def plan(metadata,catalog,archive,*,features_dir=FEATURES_DIR,project_root=PROJECT_ROOT,
         games_per_shard=300,limit_shards=None):
    if games_per_shard<1:raise ValueError('Positive games-per-shard required')
    p=bind(metadata,catalog,archive,features_dir=features_dir,project_root=project_root)
    rows=p['rows'];chunks=[]
    for lo in range(0,len(rows),games_per_shard):
        hi=min(lo+games_per_shard,len(rows));group=rows.iloc[lo:hi]
        positions=int(group.end_row.iloc[-1]-group.start_row.iloc[0])
        chunks.append(dict(first_game=lo,last_game=hi,views=hi-lo,positions=positions,
            start_row=int(group.start_row.iloc[0]),end_row=int(group.end_row.iloc[-1]),
            payload_bytes=positions*1540+(hi-lo)*32+8192))
    full=True
    if limit_shards is not None:
        if not 1<=limit_shards<=len(chunks):raise ValueError('Invalid shard limit')
        chunks=chunks[:limit_shards];full=chunks[-1]['last_game']==len(rows)
    root=Path(features_dir).resolve()
    summary=dict(p['summary'],chunks=chunks,full_bank=full,views=sum(c['views'] for c in chunks),
        positions=sum(c['positions'] for c in chunks),payload_bytes=sum(c['payload_bytes'] for c in chunks),
        source_proofs=p['source_proofs'],recipe=p['manifest']['recipe'],header_hex=p['header'].hex())
    summary['planned_disk_peak_bytes']=summary['payload_bytes']+2*(root/'index.sqlite').stat().st_size+2*max(c['payload_bytes'] for c in chunks)+256*2**20
    return dict(summary=summary,_bound=p,_root=root)


def read_exact(handle,n,digest):
    data=bytearray(n);view=memoryview(data);offset=0
    while offset<n:
        part=handle.read(min(n-offset,8<<20))
        if not part:raise EOFError('Historical bank stream ended before the declared boundary')
        view[offset:offset+len(part)]=part;digest.update(part);offset+=len(part)
    return data


def convert(p,handle,*,sample_dir=None,finish=None):
    root=p['_root'];s=p['summary'];bound=p['_bound'];rows=bound['rows']
    if not s['full_bank'] and sample_dir is None:raise ValueError('Partial banks require an isolated audit sample directory')
    output=Path(sample_dir).resolve() if sample_dir else root
    output.relative_to(root)
    side=output/'source.sqlite' if sample_dir else root/'recovery/historical_paired9d_import/source.sqlite'
    folder=output/'katago_humansl_9d/training'/NAME/'fp16'
    signature=hashlib.sha256(json.dumps({k:v for k,v in s.items() if k!='planned_disk_peak_bytes'},sort_keys=True).encode()).hexdigest()
    lock=root/'recovery/main_index_registration.lock';lock.parent.mkdir(parents=True,exist_ok=True)
    with FileLock(str(lock),timeout=0):
        remaining=sum(c['payload_bytes'] for i,c in enumerate(s['chunks']) if not (folder/f'part-{i:05}.npz').exists())
        overhead=2*(root/'index.sqlite').stat().st_size+2*max(c['payload_bytes'] for c in s['chunks'])+256*2**20
        require_capacity(root,remaining+overhead,reserve_gib=12,margin_gib=.25)
        for path,digest in s['source_proofs'].items():
            if file_sha256(Path(path))!=digest:raise ValueError('Paired metadata changed after plan')
        with FeatureIndex(side) as index:
            old=index.db.execute("SELECT value FROM meta WHERE key='import_signature'").fetchone()
            if old and old[0]!=signature:raise ValueError('Paired import signature differs')
            eid=index.extractor_id(NAME,'inverse_rank_1',s['recipe']['checkpoint_sha256'],s['recipe_sha256'])
            if not old:
                meta=dict(origin='historical_import',acceptance_eligible=False,import_complete=False,
                    destination_dataset='training',destination_pool='train',available_blocks=BLOCKS,
                    shard_path_base='source_directory' if sample_dir else 'features_root',source_plan=s)
                with index.db:
                    index.db.executemany('INSERT INTO games VALUES (?,?,?,?,?,?,?)',[tuple(g.values()) for g in bound['games'].values()])
                    index.db.executemany('INSERT INTO memberships VALUES (?,?,?,?,?,?,?,?,?)',[tuple(m.values()) for m in bound['members'].values()])
                    index.db.executemany('INSERT INTO meta VALUES (?,?)',[(k,json.dumps(v)) for k,v in meta.items()])
                    index.db.execute('INSERT INTO meta VALUES (?,?)',('import_signature',signature))
                    index.db.execute('''CREATE TABLE archive_rows(archive_row INTEGER PRIMARY KEY,game_id INTEGER,
                        color TEXT,extractor_id INTEGER,source_key TEXT,feature_key TEXT,player_label INTEGER,
                        source_split TEXT,source_start INTEGER,source_stop INTEGER,original_ply_sha256 TEXT,
                        linked_training_archive_row INTEGER)''')
                    for r in rows.iloc[:s['chunks'][-1]['last_game']].itertuples():
                        index.db.execute('INSERT INTO archive_rows VALUES (?,?,?,?,?,?,?,?,?,?,?,?)',
                            (int(r.game_order),int(r.primary_game_id),r.color,eid,r.source_key,r.feature_key,
                             int(r.player_label),r.split,int(r.start_row),int(r.end_row),r.ply_sha256,int(r.archive_row)))
            digest=hashlib.sha256()
            if bytes(read_exact(handle,len(bound['header']),digest))!=bound['header']:
                raise ValueError('Streamed NPY header differs from verified metadata')
            folder.mkdir(parents=True,exist_ok=True)
            for i,c in enumerate(s['chunks']):
                group=rows.iloc[c['first_game']:c['last_game']]
                raw=np.frombuffer(read_exact(handle,c['positions']*1536,digest),dtype='<f2').reshape(c['positions'],768)
                if not np.isfinite(raw).all():raise ValueError('Nonfinite paired raw features')
                values=dict(game_id=group.primary_game_id.to_numpy(np.int64),color=group.color.to_numpy(str),
                    offsets=np.r_[0,group.end_row.to_numpy(np.int64)-c['start_row']],
                    turns=np.concatenate(group.turns.to_numpy()).astype(np.int32),
                    board_mean384=raw[:,:384],played384=raw[:,384:])
                if len(values['turns'])!=c['positions']:raise ValueError('Paired turns/positions differ')
                target=folder/f'part-{i:05}.npz'
                if not target.exists():
                    require_capacity(root,c['payload_bytes']*2+overhead,reserve_gib=12,margin_gib=.25)
                    pending=target.with_suffix('.pending-'+uuid.uuid4().hex)
                    with pending.open('xb') as output_file:
                        np.savez(output_file,**values);output_file.flush();os.fsync(output_file.fileno())
                    pending.replace(target)
                assert_equal(target,values)
                hit=index.db.execute('SELECT sha256 FROM shards WHERE path=?',(target.relative_to(output).as_posix(),)).fetchone()
                if hit and hit[0]!=file_sha256(target):raise ValueError('Paired indexed shard changed')
                if not hit:
                    offsets=values['offsets']
                    refs=[FeatureRows(int(g),str(color),int(offsets[n]),int(offsets[n+1]-offsets[n]))
                        for n,(g,color) in enumerate(zip(values['game_id'],values['color'],strict=True))]
                    index.commit_shard(eid,output,target,refs,dict(storage=json.dumps(STORAGE)))
                print(i+1,'/',len(s['chunks']),'paired training shards verified',flush=True)
            full_verified=False
            if s['full_bank']:
                if handle.read(1):raise ValueError('Extra bytes after declared paired bank')
                if digest.hexdigest()!=s['bank_sha256']:raise ValueError('Full streamed bank SHA differs')
                if finish is not None:finish()
                full_verified=True
            count=index.db.execute('SELECT count(*),sum(n_rows) FROM features').fetchone()
            if tuple(count)!=(s['views'],s['positions']):raise ValueError('Paired side-index coverage differs')
            with index.db:
                index.db.execute("UPDATE meta SET value=? WHERE key='import_complete'",(json.dumps(full_verified),))
                index.db.execute('INSERT OR REPLACE INTO meta VALUES (?,?)',('streamed_bank_sha256',json.dumps(digest.hexdigest())))
    return dict(source_index=side.relative_to(root).as_posix(),shards=len(s['chunks']),views=s['views'],positions=s['positions'],
        full_bank_sha_verified=full_verified,streamed_sha256=digest.hexdigest(),source_bank_duplicated=False,
        original_files_changed=False,acceptance_eligible=False)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('metadata','catalog','archive'):parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--features-dir',type=Path,default=FEATURES_DIR)
    parser.add_argument('--games-per-shard',type=int,default=300);parser.add_argument('--limit-shards',type=int)
    parser.add_argument('--sample-dir',type=Path);parser.add_argument('--report',type=Path)
    transport=parser.add_mutually_exclusive_group();transport.add_argument('--source-npy',type=Path)
    transport.add_argument('--stream-command-json',type=Path)
    parser.add_argument('--execute',action='store_true');a=parser.parse_args()
    p=plan(a.metadata,a.catalog,a.archive,features_dir=a.features_dir,games_per_shard=a.games_per_shard,limit_shards=a.limit_shards)
    result=dict(plan=p['summary'])
    if a.execute:
        if a.source_npy:
            with a.source_npy.open('rb') as handle:result['conversion']=convert(p,handle,sample_dir=a.sample_dir)
        elif a.stream_command_json:
            command_path=a.stream_command_json.resolve();command_path.relative_to(PROJECT_ROOT)
            command=json.loads(command_path.read_text(encoding='utf8'))
            if not isinstance(command,list) or not command or not all(isinstance(v,str) for v in command):
                raise ValueError('Stream command must be an explicit argv list')
            process=subprocess.Popen(command,stdout=subprocess.PIPE)
            def finish():
                if process.wait()!=0:raise RuntimeError('Historical stream transport failed')
            try:result['conversion']=convert(p,process.stdout,sample_dir=a.sample_dir,finish=finish)
            finally:
                process.stdout.close()
                if process.poll() is None:process.terminate()
                process.wait()
        else:raise ValueError('Explicit local bank or stream transport required for execute')
    if a.report:
        a.report.parent.mkdir(parents=True,exist_ok=True);a.report.write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    print(json.dumps(result.get('conversion',{}),indent=2))


if __name__=='__main__':main()
