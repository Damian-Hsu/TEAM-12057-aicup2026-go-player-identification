"""Import SHA-bound deterministic game aggregates, preserving original precision and source order."""
import argparse
from contextlib import ExitStack,contextmanager
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import uuid

from filelock import FileLock
import numpy as np

from .. import PROJECT_ROOT,FEATURES_DIR
from ..storage import require_capacity
from .aggregate_archive_inputs import bind
from .game_aggregates import WIDTHS,metadata
from .import_human_raw_bank import read_exact
from .import_humansl_archive import assert_equal
from .index import FeatureIndex,FeatureRows,file_sha256


def plan(config,*,project_root=PROJECT_ROOT,features_dir=FEATURES_DIR,games_per_shard=200):
    if not 1<=games_per_shard<=1000:raise ValueError('Bounded 1..1000 games per shard required')
    schema=json.loads(Path(config).read_bytes()).get('schema')
    binder=bind
    if schema=='historical-sampled-mean-intake.v1':
        from .sampled_mean_inputs import bind as binder
    bound=binder(config,project_root=project_root,features_dir=features_dir);s=bound['spec'];root=bound['root']
    payload=s['views']*(sum(bound.get('widths',WIDTHS).values())*np.dtype(s['dtype']).itemsize+32)
    summary=dict(name=s['recipe']['name'],views=s['views'],format=s['format'],dtype=s['dtype'],
        source_proofs=bound['source_proofs'],origin='historical_import',acceptance_eligible=False,
        row_unit='game',source_bank_staged=False,primary_index_written=False,
        planned_payload_bytes=payload,planned_peak_bytes=payload+2*(root/'index.sqlite').stat().st_size+256*2**20,
        games_per_shard=games_per_shard)
    return dict(summary=summary,_bound=bound)


def _finish(handle,record,digest,finish):
    if handle.read(1) or digest.hexdigest()!=record['sha256']:raise ValueError('Original archive SHA or EOF differs')
    if finish:finish()


def packets(bound,opener,size):
    spec=bound['spec'];rows=bound['rows'];dtype=np.dtype(spec['dtype']);widths=bound.get('widths',WIDTHS)
    if spec['format']=='npz_parts':
        offset=0
        for record in spec['sources']:
            digest=hashlib.sha256()
            with opener(record) as (handle,finish):
                raw=read_exact(handle,record['bytes'],digest);_finish(handle,record,digest,finish)
            with np.load(io.BytesIO(raw),allow_pickle=False) as z:
                has_count=record.get('position_count',False)
                if set(z.files)!=set(WIDTHS)|{'key'}|({'count'} if has_count else set()):raise ValueError('Unexpected original NPZ fields')
                keys=z['key'];n=record['rows'];group=rows.iloc[offset:offset+n]
                if keys.shape!=(n,) or not np.array_equal(keys.astype(str),group.row_id.to_numpy().astype(str)):
                    raise ValueError('Original NPZ keys differ from ordered source roster')
                values={k:z[k] for k in WIDTHS}
                counts=z['count'] if has_count else None
                if counts is not None and (counts.shape!=(n,) or counts.dtype!=np.dtype('int16') or np.any(counts<=0)
                        or np.any(counts>group.n_moves.to_numpy())):raise ValueError('Original per-game position counts differ')
                if any(x.shape!=(n,WIDTHS[k]) or x.dtype!=dtype or not np.isfinite(x).all() for k,x in values.items()):
                    raise ValueError('Original aggregate block dimensions or precision differ')
                for lo in range(0,n,size):yield offset+lo,{k:x[lo:lo+size] for k,x in values.items()},None if counts is None else counts[lo:lo+size]
            offset+=n
    else:
        with ExitStack() as stack:
            sources={}
            for record in spec['sources']:
                handle,finish=stack.enter_context(opener(record));digest=hashlib.sha256()
                header=bytes.fromhex(record['header_hex']);actual=read_exact(handle,len(header),digest)
                stream=io.BytesIO(header);version=np.lib.format.read_magic(stream)
                if version==(1,0):shape,fortran,dt=np.lib.format.read_array_header_1_0(stream)
                elif version==(2,0):shape,fortran,dt=np.lib.format.read_array_header_2_0(stream)
                else:raise ValueError('Unsupported original NPY header')
                key=record['block']
                if (bytes(actual)!=header or stream.tell()!=len(header) or fortran or dt!=dtype
                        or key not in widths or shape!=(len(rows),widths[key]) or record['bytes']!=len(header)+len(rows)*widths[key]*dtype.itemsize):
                    raise ValueError('Original NPY header, dtype or extent differs')
                sources[key]=(handle,finish,digest,record)
            for lo in range(0,len(rows),size):
                n=min(size,len(rows)-lo);values={}
                for key,(handle,_,digest,_) in sources.items():
                    values[key]=np.frombuffer(read_exact(handle,n*widths[key]*dtype.itemsize,digest),dtype=dtype).reshape(n,widths[key])
                    if not np.isfinite(values[key]).all():raise ValueError('Nonfinite original aggregate values')
                yield lo,values,None
            for handle,finish,digest,record in sources.values():_finish(handle,record,digest,finish)


def convert(p,opener,*,sample_dir=None,limit_views=None):
    b=p['_bound'];s=b['spec'];root=b['root'];summary=p['summary'];rows=b['rows']
    if limit_views is not None and (sample_dir is None or not 1<=limit_views<=len(rows)):
        raise ValueError('Partial conversion requires a bounded isolated audit sample')
    output=Path(sample_dir).resolve() if sample_dir else root
    if sample_dir:output.relative_to(root/'audits')
    side=output/'index.sqlite' if sample_dir else root/'recovery/historical_game_aggregate_import'/s['recipe']['name']/'source.sqlite'
    lock=root/'recovery/main_index_registration.lock';lock.parent.mkdir(parents=True,exist_ok=True)
    with FileLock(str(lock),timeout=0):
        require_capacity(root,summary['planned_peak_bytes'],reserve_gib=12,margin_gib=.25)
        for path,pin in b['source_proofs'].items():
            if file_sha256(b['project']/path)!=pin:raise ValueError('Source identity changed after planning')
        with FeatureIndex(side) as index:
            old=index.db.execute("SELECT value FROM meta WHERE key='import_signature'").fetchone()
            if old and old[0]!=b['signature']:raise ValueError('Historical aggregate resume signature differs')
            recipe=s['recipe'];eid=index.extractor_id(recipe['name'],recipe['profile'],recipe['weights_sha256'],b['signature'])
            if not old:
                indexed_rows=rows.iloc[:limit_views] if limit_views is not None else rows
                selected_ids=set(indexed_rows.primary_game_id)
                meta=dict(origin='historical_import',acceptance_eligible=False,import_complete=False,
                    destination_dataset='training',destination_pool='train',shard_path_base='source_directory' if sample_dir else 'features_root',
                    source_plan=summary,recipe=recipe,**b.get('metadata',metadata(s['dtype'])),
                    conversion_source_sha256={name:file_sha256(Path(__file__).with_name(name)) for name in
                        b.get('conversion_code',('import_game_aggregate_archive.py','aggregate_archive_inputs.py'))})
                with index.db:
                    index.db.executemany('INSERT INTO games VALUES (?,?,?,?,?,?,?)',[tuple(g.values()) for gid,g in b['games'].items() if gid in selected_ids])
                    index.db.executemany('INSERT INTO memberships VALUES (?,?,?,?,?,?,?,?,?)',[m for m in b['members'].values() if m[5] in selected_ids])
                    index.db.executemany('INSERT INTO meta VALUES (?,?)',[(k,json.dumps(v)) for k,v in meta.items()])
                    index.db.execute('INSERT INTO meta VALUES (?,?)',('import_signature',b['signature']))
                    index.db.execute('CREATE TABLE archive_rows(archive_row INTEGER PRIMARY KEY,raw_row_id INTEGER,game_id INTEGER,color TEXT,player_id TEXT,extractor_id INTEGER,original_position_count INTEGER)')
                    index.db.executemany('INSERT INTO archive_rows VALUES (?,?,?,?,?,?,?)',[(int(r.archive_row),int(r.row_id),int(r.primary_game_id),r.color,r.player_id,eid,None) for r in indexed_rows.itertuples()])
            count=0;shards=0
            for first,values,counts in packets(b,opener,summary['games_per_shard']):
                n=len(next(iter(values.values())))
                if limit_views is not None:n=min(n,max(0,limit_views-first))
                if not n:continue
                group=rows.iloc[first:first+n];arrays=dict(game_id=group.primary_game_id.to_numpy(np.int64),
                    color=group.color.to_numpy(str),offsets=np.arange(n+1,dtype=np.int64),**{k:v[:n] for k,v in values.items()})
                category='katago_humansl_3k' if s['family']=='human' else 'katago_teacher'
                folder=output/category/'training';folder.mkdir(parents=True,exist_ok=True)
                target=folder/f"{recipe['name']}.{b['signature'][:12]}.part-{first:06}.npz"
                if not target.exists():
                    pending=target.with_suffix('.pending-'+uuid.uuid4().hex)
                    with pending.open('xb') as out:np.savez(out,**arrays);out.flush();os.fsync(out.fileno())
                    pending.replace(target)
                assert_equal(target,arrays)
                hit=index.db.execute('SELECT sha256 FROM shards WHERE path=?',(target.relative_to(output).as_posix(),)).fetchone()
                if hit and hit[0]!=file_sha256(target):raise ValueError('Previously indexed aggregate shard changed')
                if not hit:index.commit_shard(eid,output,target,[FeatureRows(int(g),str(c),i,1) for i,(g,c) in enumerate(zip(arrays['game_id'],arrays['color'],strict=True))],dict(storage=json.dumps({k:s['dtype'] for k in values})))
                if counts is not None:
                    for i,value in enumerate(counts[:n]):
                        old_count=index.db.execute('SELECT original_position_count FROM archive_rows WHERE archive_row=?',(first+i,)).fetchone()[0]
                        if old_count is not None and old_count!=int(value):raise ValueError('Original count changed on resume')
                    with index.db:index.db.executemany('UPDATE archive_rows SET original_position_count=? WHERE archive_row=?',[(int(v),first+i) for i,v in enumerate(counts[:n])])
                count+=n;shards+=1
            expected=limit_views if limit_views is not None else len(rows)
            if tuple(index.db.execute('SELECT count(*),sum(n_rows) FROM features').fetchone())!=(expected,expected) or count!=expected:
                raise ValueError('Aggregate view coverage differs')
            for path,pin in b['source_proofs'].items():
                if file_sha256(b['project']/path)!=pin:raise ValueError('Source identity changed during conversion')
            complete=sample_dir is None and limit_views is None
            with index.db:index.db.execute("UPDATE meta SET value=? WHERE key='import_complete'",(json.dumps(complete),))
    return dict(source_index=side.relative_to(root).as_posix(),views=count,shards=shards,import_complete=complete,
        original_source_sha_checks=len(s['sources']),primary_index_written=False,source_bank_staged=False,origin='historical_import',acceptance_eligible=False)


@contextmanager
def source_handle(record,mapping):
    source=mapping[record['id']]
    if set(source)=={'path'}:
        with Path(source['path']).open('rb') as handle:yield handle,None
    elif set(source)=={'argv'} and isinstance(source['argv'],list) and source['argv'] and all(isinstance(x,str) for x in source['argv']):
        process=subprocess.Popen(source['argv'],stdout=subprocess.PIPE)
        def finish():
            if process.wait()!=0:raise RuntimeError('Original archive transport failed')
        try:yield process.stdout,finish
        finally:
            process.stdout.close()
            if process.poll() is None:process.terminate()
            process.wait()
    else:raise ValueError('Explicit source path or transport argv required')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--execute',action='store_true');parser.add_argument('--source-map',type=Path)
    parser.add_argument('--sample-dir',type=Path);parser.add_argument('--limit-views',type=int);parser.add_argument('--report',type=Path)
    args=parser.parse_args();p=plan(args.config);result=dict(plan=p['summary'])
    if args.execute:
        if args.source_map is None:raise ValueError('Explicit original source transport map required')
        mapping=json.loads(args.source_map.read_bytes())
        result['conversion']=convert(p,lambda record:source_handle(record,mapping),sample_dir=args.sample_dir,limit_views=args.limit_views)
    if args.report:
        args.report.parent.mkdir(parents=True,exist_ok=True)
        with args.report.open('x',encoding='utf8') as out:out.write(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
