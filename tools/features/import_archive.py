"""Plan or import raw-only historical feature archives into isolated NPZ/SQLite."""
from __future__ import annotations
import argparse,csv,hashlib,json,os,re,shutil,sqlite3,uuid
from pathlib import Path
import numpy as np
import pandas as pd
from .. import PROJECT_ROOT
from .index import FeatureIndex,FeatureRows
from .extract import FeatureReader

GIB=2**30
BLOCKS=('board_mean384','played384')

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8<<20),b''):h.update(block)
    return h.hexdigest()

def inside(path,root):
    path=Path(path).resolve();path.relative_to(Path(root).resolve());return path

def without_root_hd(text):
    """Remove only the HD property of the first SGF node, retaining other bytes."""
    start=text.index(';')+1;i=start
    while i<len(text):
        if text[i] in ';()':break
        if not text[i].isupper():i+=1;continue
        begin=i
        while i<len(text) and text[i].isupper():i+=1
        name=text[begin:i]
        while i<len(text) and text[i].isspace():i+=1
        while i<len(text) and text[i]=='[':
            i+=1
            while i<len(text):
                if text[i]=='\\':i+=2;continue
                if text[i]==']':i+=1;break
                i+=1
        if name=='HD':return text[:begin]+text[i:]
    return text

def load_archive(archive,project_root=PROJECT_ROOT):
    archive=inside(archive,project_root)
    manifest=json.loads((archive/'manifest.json').read_text(encoding='utf8'))
    if manifest.get('purpose')!='archive_comparison_only':raise ValueError('Historical archive manifest required')
    record=manifest['metadata']['game_index.parquet'];path=inside(archive/record['path'],archive)
    if sha(path)!=record['sha256']:raise ValueError('Archive roster SHA mismatch')
    frame=pd.read_parquet(path)
    if not np.array_equal(frame.row,np.arange(len(frame))):raise ValueError('Noncanonical archive row order')
    segments={s['name']:s for s in manifest['segments']}
    for name,spec in segments.items():
        rows=frame[frame.segment==name].sort_values('segment_game')
        if not np.array_equal(rows.segment_game,np.arange(len(rows))):raise ValueError('Segment game order differs')
        starts=rows.segment_start.to_numpy();stops=rows.segment_stop.to_numpy()
        if not len(rows) or starts[0]!=0 or not np.array_equal(starts[1:],stops[:-1]) or stops[-1]!=spec['shape'][0]:
            raise ValueError('Segment offsets are incomplete or overlapping')
        for row in rows.itertuples():
            turns=np.asarray(row.turns)
            if turns.dtype.kind not in 'iu' or len(turns)!=row.segment_stop-row.segment_start or not len(turns) or np.any(np.diff(turns)<=0) or turns.min()<0 or turns.max()>np.iinfo(np.int32).max:
                raise ValueError('Invalid pinned turns/offsets')
    if set(frame.segment)!=set(segments):raise ValueError('Unknown segment')
    return archive,manifest,frame,segments

def resolve_sgfs(frame,sgf_dir,scopes,project_root=PROJECT_ROOT):
    """Bind source identities to real raw SGFs; retain archive hash scope separately."""
    sgf_dir=inside(sgf_dir,project_root);wanted={}
    for row in frame.itertuples():wanted.setdefault((row.rank,row.game_id,row.color),[]).append(row)
    resolved={};sources=[];csv.field_size_limit(1<<30)
    for path in sorted(sgf_dir.glob('train_*.csv')):
        path=inside(path,project_root)
        with path.open(encoding='utf-8-sig',newline='') as f:
            reader=csv.DictReader(f)
            for number,raw in enumerate(reader):
                key=(raw['rank'],raw['game_id'],raw['color'])
                if key not in wanted:continue
                text=raw['sgf_content'];actual=hashlib.sha256(text.encode()).hexdigest()
                moves=re.findall(r';([BW])\[([a-s]{2})?\]',text)
                own={i for i,(color,_) in enumerate(moves) if color==raw['color']}
                for row in wanted[key]:
                    scope=scopes.get(row.segment,'raw')
                    if scope not in ('raw','without_root_hd'):raise ValueError('Unknown SGF hash scope')
                    compared=text if scope=='raw' else without_root_hd(text)
                    if raw['player_id']!=row.player_id or hashlib.sha256(compared.encode()).hexdigest()!=row.sgf_sha256:
                        raise ValueError(f'SGF identity/hash mismatch: archive row {row.row}; declared scope={scope}')
                    if not set(map(int,row.turns))<=own:raise ValueError('Archive turns are not own SGF plies')
                    hd=re.search(r'HD\[(\d+)\]',text)
                    value=dict(raw_sha=actual,n_moves=len(moves),handicap=int(hd[1]) if hd else 0,
                        source_file=path.relative_to(Path(project_root).resolve()).as_posix(),source_row=number,
                        source_col='sgf_content',hash_scope=scope)
                    if row.row in resolved and resolved[row.row]['raw_sha']!=actual:raise ValueError('Ambiguous raw SGF identity')
                    resolved[row.row]=value
        sources.append(dict(path=path.relative_to(Path(project_root).resolve()).as_posix(),sha256=sha(path)))
    if len(resolved)!=len(frame):raise ValueError(f'Missing raw SGF identities: {len(frame)-len(resolved)}')
    return resolved,sources

def plan(archive,sgf_dir,scopes,*,sample_games=None,segment_names=None,project_root=PROJECT_ROOT):
    archive,manifest,frame,segments=load_archive(archive,project_root)
    if segment_names is not None:
        if not segment_names or set(segment_names)-set(segments):raise ValueError('Unknown or empty segment selection')
        frame=frame[frame.segment.isin(segment_names)]
    selected=frame if sample_games is None else frame.groupby('segment',sort=False).head(sample_games)
    resolved,sources=resolve_sgfs(selected,sgf_dir,scopes,project_root)
    positions=int((selected.segment_stop-selected.segment_start).sum())
    source_status={}
    for name,spec in segments.items():
        if name not in set(selected.segment):continue
        path=inside(archive/spec['canonical_path'],archive)
        source_status[name]=dict(present=path.is_file(),bytes=path.stat().st_size if path.is_file() else None,expected_bytes=spec['bytes'])
    identity=[(resolved[r.row]['raw_sha'],r.color,r.segment) for r in selected.itertuples()]
    duplicate_rows=len(identity)-len(set(identity))
    cross_recipe=len(set(identity))-len({(a,b) for a,b,_ in identity})
    upper=positions*(768*2+4)+len(selected)*2048+2**20
    return dict(origin='historical_import',acceptance_eligible=False,games=len(selected),positions=positions,
        source_status=source_status,duplicate_game_color_within_recipe=duplicate_rows,
        duplicate_game_color_across_recipes=cross_recipe,
        uncompressed_upper_bytes=upper,free_bytes=shutil.disk_usage(archive).free,
        full_original_feature_bytes=manifest['total_feature_bytes'],available_blocks=list(BLOCKS),
        absent_blocks=['policy_centered384','scalars5','policy_logp362'],source_sgf_files=sources,
        hash_scope_counts={s:sum(v['hash_scope']==s for v in resolved.values()) for s in ['raw','without_root_hd']}),selected,resolved

def convert(archive,out,sgf_dir,scopes,*,sample_games=None,compression='deflate',shard_positions=32768,
            reserve_bytes=12*GIB,max_output_bytes=None,segment_names=None,project_root=PROJECT_ROOT):
    archive,out=inside(archive,project_root),inside(out,project_root)
    if out==archive or archive.is_relative_to(out):raise ValueError('Output would contain or replace archive root')
    if out.exists():raise FileExistsError('Preserve existing output; select a new path')
    if compression not in ('stored','deflate') or shard_positions<=0:raise ValueError('Invalid shard settings')
    if sample_games is None and max_output_bytes is None:raise ValueError('Full import requires an explicit output byte cap')
    report,selected,resolved=plan(archive,sgf_dir,scopes,sample_games=sample_games,segment_names=segment_names,project_root=project_root)
    _,manifest,_,segments=load_archive(archive,project_root)
    maps={};source_pins={};source_paths={}
    for name,spec in segments.items():
        if name not in set(selected.segment):continue
        path=inside(archive/spec['canonical_path'],archive)
        if not path.is_file() or path.stat().st_size!=spec['bytes'] or sha(path)!=spec['source_sha256']:
            raise ValueError('Source bank missing, incomplete or SHA mismatch: '+name)
        value=np.load(path,mmap_mode='r',allow_pickle=False)
        try:
            if list(value.shape)!=spec['shape'] or value.dtype!=np.float16 or value.shape[1]!=768:raise ValueError('Expected FP16 raw768 bank')
        finally:value._mmap.close()
        source_paths[name]=path;source_pins[name]=spec['source_sha256']
    cap=max_output_bytes if max_output_bytes is not None else max(64*2**20,report['uncompressed_upper_bytes']*2)
    def guard(next_bytes=0):
        used=sum(p.stat().st_size for p in work.rglob('*') if p.is_file()) if work.exists() else 0
        if used+next_bytes>cap:raise OSError('Archive import output byte cap reached; partial output retained')
        if shutil.disk_usage(out.parent).free<reserve_bytes+next_bytes:raise OSError('Archive import reserve reached; partial output retained')
    out.parent.mkdir(parents=True,exist_ok=True)
    work=out.with_name(out.name+'.pending-'+uuid.uuid4().hex)
    guard(min(report['uncompressed_upper_bytes'],shard_positions*1540+2**20)+16*2**20)
    work.mkdir();index=FeatureIndex(work/'index.sqlite');read_checks=0
    try:
        maps={name:np.load(path,mmap_mode='r',allow_pickle=False) for name,path in source_paths.items()}
        index.db.execute('CREATE TABLE archive_rows (archive_row INTEGER PRIMARY KEY,segment TEXT,segment_game INTEGER,source_game_id TEXT,rank TEXT,player_id TEXT,archive_sgf_sha256 TEXT,archive_hash_scope TEXT,raw_sgf_sha256 TEXT,game_id INTEGER,color TEXT,role TEXT,training_order INTEGER,source_start INTEGER,source_stop INTEGER,source_global_start INTEGER,source_global_stop INTEGER,extractor_id INTEGER)')
        config=dict(origin='historical_import',acceptance_eligible=False,source_banks=source_pins,storage={k:'float16' for k in BLOCKS},hash_scopes=scopes)
        config_sha=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
        for key,value in config.items():index.db.execute('INSERT OR REPLACE INTO meta VALUES (?,?)',(key,json.dumps(value)))
        index.db.execute('INSERT OR REPLACE INTO meta VALUES (?,?)',('available_blocks',json.dumps(list(BLOCKS))))
        game_ids={};aliases=[];shards=[]
        for segment,rows in selected.groupby('segment',sort=False):
            recipe='historical_human_raw_'+segment
            # No unverified checkpoint hash is substituted for the schema's non-null field.
            extractor=index.extractor_id(recipe,'unknown','unknown',config_sha)
            seen={};pending=[];position_count=0;part=0
            def flush():
                nonlocal pending,position_count,part
                if not pending:return
                guard(position_count*1540+2**20+16*2**20)
                folder=work/recipe;folder.mkdir(exist_ok=True);path=folder/f'{part:05d}.npz';temporary=path.with_suffix('.pending')
                offsets=np.r_[0,np.cumsum([len(x['turns']) for x in pending])].astype(np.int64)
                values=dict(offsets=offsets,game_id=np.array([x['id'] for x in pending],np.int64),color=np.array([x['color'] for x in pending],dtype='<U1'),
                    turns=np.concatenate([x['turns'] for x in pending]),board_mean384=np.concatenate([x['raw'][:,:384] for x in pending]),played384=np.concatenate([x['raw'][:,384:] for x in pending]))
                writer=np.savez_compressed if compression=='deflate' else np.savez
                with temporary.open('xb') as handle:writer(handle,**values)
                os.replace(temporary,path)
                index.commit_shard(extractor,work,path,[FeatureRows(x['id'],x['color'],int(offsets[i]),len(x['turns'])) for i,x in enumerate(pending)],
                    {'storage':json.dumps({k:'float16' for k in BLOCKS})})
                shards.append(dict(path=path.relative_to(work).as_posix(),bytes=path.stat().st_size,sha256=sha(path)))
                pending=[];position_count=0;part+=1
            for row in rows.itertuples():
                identity=resolved[row.row];raw_sha=identity['raw_sha']
                if raw_sha not in game_ids:
                    cur=index.db.execute('INSERT INTO games (sgf_sha256,n_moves,handicap,source_file,source_row,source_col) VALUES (?,?,?,?,?,?)',
                        (raw_sha,identity['n_moves'],identity['handicap'],identity['source_file'],identity['source_row'],identity['source_col']))
                    game_ids[raw_sha]=cur.lastrowid
                gid=game_ids[raw_sha];key=(gid,row.color);raw=maps[segment][row.segment_start:row.segment_stop]
                turns=np.asarray(row.turns,dtype=np.int32)
                if not np.isfinite(raw).all():raise ValueError('Nonfinite archived features; original retained')
                if key in seen:
                    previous=seen[key]
                    if not np.array_equal(turns,previous['turns']) or not np.array_equal(raw.view(np.uint16),previous['raw'].view(np.uint16)):
                        raise ValueError('Conflicting duplicate game/color within archive recipe')
                else:
                    if pending and position_count+len(turns)>shard_positions:flush()
                    item=dict(id=gid,color=row.color,raw=raw,turns=turns);seen[key]=item;pending.append(item);position_count+=len(turns)
                index.db.execute('INSERT INTO memberships VALUES (?,?,?,?,?,?,?,?,?)',('historical_import','deep50',row.role,f'archive_row:{row.row}',0,gid,row.color,row.player_id,row.rank))
                index.db.execute('INSERT INTO archive_rows VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
                    (row.row,segment,row.segment_game,row.game_id,row.rank,row.player_id,row.sgf_sha256,identity['hash_scope'],raw_sha,gid,row.color,row.role,row.training_order,row.segment_start,row.segment_stop,row.global_start,row.global_stop,extractor))
                aliases.append((recipe,gid,row.color,segment,int(row.segment_start),int(row.segment_stop),turns))
            flush()
        index.db.commit();index.db.execute('PRAGMA wal_checkpoint(TRUNCATE)');index.close();index=None
        for recipe in dict.fromkeys(x[0] for x in aliases):
            reader=FeatureReader(recipe,features_dir=work,cache_shards=1)
            try:
                for name,gid,color,segment,lo,hi,turns in aliases:
                    if name!=recipe:continue
                    value=reader.get([(gid,color)])[0]
                    if set(value)!=set(BLOCKS)|{'turns'}:raise ValueError('Unexpected fabricated or missing blocks')
                    np.testing.assert_array_equal(value['turns'],turns)
                    actual=np.concatenate([value[k] for k in BLOCKS],axis=1)
                    np.testing.assert_array_equal(actual.view(np.uint16),maps[segment][lo:hi].view(np.uint16));read_checks+=1
            finally:reader.close()
        db=sqlite3.connect(work/'index.sqlite');assert not db.execute('PRAGMA foreign_key_check').fetchall()
        db.execute('PRAGMA wal_checkpoint(TRUNCATE)');db.execute('PRAGMA journal_mode=DELETE');db.close()
        report.update(complete=True,compression=compression,shards=shards,reader_checks=read_checks,source_sha256=source_pins,config_sha256=config_sha,
            missing_provenance='Original GPU/runtime/checkpoint for complete source segments unverified; SQL provenance fields NULL; extractor weights/profile use explicit unknown.',
            raw_sgf_identity_does_not_certify_feature_origin=True)
        (work/'import_receipt.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8',newline='\n')
        guard();os.replace(work,out);return report
    finally:
        if index is not None:index.close()
        for value in maps.values():value._mmap.close()

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--archive-root',type=Path,required=True);p.add_argument('--sgf-dir',type=Path,required=True)
    p.add_argument('--hash-scope',action='append',default=[],help='segment=raw or segment=without_root_hd')
    selection=p.add_mutually_exclusive_group()
    selection.add_argument('--sample-games',type=int,help='At most this many source rows per segment');selection.add_argument('--all',action='store_true')
    p.add_argument('--segment',action='append',help='Restrict to named source segment; repeat to select several')
    p.add_argument('--execute',action='store_true');p.add_argument('--out',type=Path);p.add_argument('--compression',choices=['stored','deflate'],default='deflate')
    p.add_argument('--shard-positions',type=int,default=32768);p.add_argument('--reserve-gib',type=float,default=12);p.add_argument('--max-output-gib',type=float)
    a=p.parse_args();scopes=dict(x.split('=',1) for x in a.hash_scope)
    if a.sample_games is not None and a.sample_games<=0:p.error('--sample-games must be positive')
    if a.reserve_gib<=0 or (a.max_output_gib is not None and a.max_output_gib<=0):p.error('Reserve and explicit output cap must be positive')
    if a.execute:
        if a.out is None or (a.sample_games is None and not a.all):p.error('Execution needs --out and either --sample-games or explicit --all')
        result=convert(a.archive_root,a.out,a.sgf_dir,scopes,sample_games=a.sample_games,compression=a.compression,shard_positions=a.shard_positions,
            reserve_bytes=int(a.reserve_gib*GIB),max_output_bytes=None if a.max_output_gib is None else int(a.max_output_gib*GIB),segment_names=a.segment)
    else:result=plan(a.archive_root,a.sgf_dir,scopes,sample_games=a.sample_games,segment_names=a.segment)[0]
    print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__':main()
