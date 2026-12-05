"""Register verified historical shards in the primary index without moving their bytes."""
from __future__ import annotations
import argparse,json,sqlite3
from collections import defaultdict
from pathlib import Path
import numpy as np
from filelock import FileLock
from .. import FEATURES_DIR
from ..storage import require_capacity
from .index import file_sha256
from .extract import FeatureReader


def aggregate_api(format):
    if format == 'board_embedding256.v1':
        from . import board_aggregates
        return board_aggregates
    if format=='sampled_mean768.v1':
        from . import sampled_mean
        return sampled_mean
    from . import game_aggregates
    return game_aggregates


def ro(path):
    c=sqlite3.connect(Path(path).resolve().as_uri()+'?mode=ro',uri=True);c.row_factory=sqlite3.Row
    return c


def inspect(source,root):
    source=Path(source).resolve();root=Path(root).resolve();source.relative_to(root)
    old=ro(source);main=ro(root/'index.sqlite')
    try:
        meta=dict(old.execute('SELECT key,value FROM meta'))
        if json.loads(meta.get('origin','null'))!='historical_import':raise ValueError('Historical origin required')
        if json.loads(meta.get('acceptance_eligible','true')):raise ValueError('Archive must remain comparison-only')
        if 'import_complete' in meta and not json.loads(meta['import_complete']):raise ValueError('Historical import is not complete')
        dataset=json.loads(meta.get('destination_dataset','"training"'))
        pool=json.loads(meta.get('destination_pool','null'))
        path_kind=json.loads(meta.get('shard_path_base','"source_directory"'))
        if path_kind not in ('source_directory','features_root'):raise ValueError('Unknown shard path base')
        path_base=root if path_kind=='features_root' else source.parent
        blocks=json.loads(meta.get('available_blocks','["turns","board_mean384","played384"]'))
        if not isinstance(blocks,list):raise ValueError('Historical blocks must be a list')
        representation=json.loads(meta.get('representation','"per_move"'))
        if representation not in ('per_move','game_aggregate'):raise ValueError('Unknown historical feature representation')
        supplemental_to=json.loads(meta.get('supplemental_to','null'))
        aggregate_dtype=None
        aggregate_format=None
        if representation=='game_aggregate':
            aggregate_format=json.loads(meta.get('aggregate_format','null'))
            aggregate_dtype=aggregate_api(aggregate_format).declaration(meta,blocks,dataset=dataset,pool=pool,supplemental_to=supplemental_to)
        else:
            blocks=list(dict.fromkeys(['turns',*blocks]))
            allowed={'turns','board_mean384','played384','policy_centered384','logp','scalars5'}
            required={'turns','policy_centered384','scalars5'} if supplemental_to else {'turns','board_mean384','played384'}
            if not required<=set(blocks) or not set(blocks)<=allowed:
                raise ValueError('Unsupported historical block declaration')
        parent=None
        if supplemental_to:
            if set(blocks)!=required:raise ValueError('Supplemental archive must not duplicate raw blocks')
            parent=main.execute('SELECT * FROM extractors WHERE name=?',(supplemental_to,)).fetchone()
            if parent is None:raise ValueError('Supplemental archive parent is not registered')
        game_map={}
        for g in old.execute('SELECT * FROM games'):
            hit=main.execute('SELECT game_id,n_moves,handicap FROM games WHERE sgf_sha256=?',(g['sgf_sha256'],)).fetchone()
            if hit is None or tuple(hit)[1:]!=(g['n_moves'],g['handicap']):raise ValueError('Raw SGF identity not bound to main index')
            game_map[g['game_id']]=hit['game_id']
        extractors=[dict(x) for x in old.execute('SELECT * FROM extractors')]
        for e in extractors:
            if aggregate_dtype and not e['name'].endswith('_game_aggregates'):
                raise ValueError('Game aggregates require a separate explicitly named extractor')
            if parent and (e['profile'],e['weights_sha256'])!=(parent['profile'],parent['weights_sha256']):
                raise ValueError('Supplemental parent profile or weights differ')
            existing=main.execute('SELECT profile,weights_sha256,config_sha256 FROM extractors WHERE name=?',(e['name'],)).fetchone()
            if existing and tuple(existing)!=(e['profile'],e['weights_sha256'],e['config_sha256']):raise ValueError('Extractor contract conflict')
        rows=defaultdict(list)
        for f in old.execute('SELECT * FROM features ORDER BY shard_id,row_start'):
            if parent:
                bound=main.execute('SELECT n_rows FROM features WHERE game_id=? AND color=? AND extractor_id=?',
                    (game_map[f['game_id']],f['color'],parent['extractor_id'])).fetchone()
                if bound is None or bound['n_rows']!=f['n_rows']:raise ValueError('Supplemental parent view or position count differs')
            member=main.execute("SELECT 1 FROM memberships WHERE game_id=? AND color=? AND dataset=? AND (? IS NULL OR pool=?) LIMIT 1",(game_map[f['game_id']],f['color'],dataset,pool,pool)).fetchone()
            if not member:raise ValueError('Target dataset/pool perspective not registered')
            rows[f['shard_id']].append(dict(f))
        shards=[]
        for s in old.execute('SELECT * FROM shards ORDER BY shard_id'):
            path=(path_base/s['path']).resolve();path.relative_to(root)
            if not path.is_file():raise FileNotFoundError(path)
            shards.append(dict(record=dict(s),path=path.relative_to(root).as_posix(),rows=rows[s['shard_id']]))
        return dict(source=source.relative_to(root).as_posix(),source_sha256=file_sha256(source),
                    metadata=meta,blocks=blocks,game_map=game_map,extractors=extractors,shards=shards,
                    games=len(game_map),views=sum(map(len,rows.values())),supplemental_to=supplemental_to,
                    aggregate_dtype=aggregate_dtype,aggregate_format=aggregate_format)
    finally:old.close();main.close()


SCHEMA='''
CREATE TABLE IF NOT EXISTS historical_sources (
 source_key TEXT PRIMARY KEY, source_path TEXT NOT NULL, source_sha256 TEXT NOT NULL,
 metadata_json TEXT NOT NULL, origin TEXT NOT NULL, acceptance_eligible INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS historical_view_axes (
 source_key TEXT NOT NULL REFERENCES historical_sources(source_key),
 physical_game_id INTEGER NOT NULL, game_id INTEGER NOT NULL REFERENCES games(game_id),
 color TEXT NOT NULL, extractor_id INTEGER NOT NULL REFERENCES extractors(extractor_id),
 shard_id INTEGER NOT NULL REFERENCES shards(shard_id), row_start INTEGER NOT NULL, n_rows INTEGER NOT NULL,
 PRIMARY KEY(source_key,physical_game_id,color,extractor_id));
CREATE TABLE IF NOT EXISTS historical_roster_rows (
 source_key TEXT NOT NULL REFERENCES historical_sources(source_key), archive_row INTEGER NOT NULL,
 payload_json TEXT NOT NULL, PRIMARY KEY(source_key,archive_row));
'''


def register(sources,*,features_dir=FEATURES_DIR,backup=None,execute=False):
    root=Path(features_dir).resolve();plans=[inspect(p,root) for p in sources]
    summary=dict(sources=[dict(path=p['source'],games=p['games'],views=p['views'],shards=len(p['shards'])) for p in plans],
                 shard_files_moved=False,shard_bytes_changed=False,acceptance_eligible=False)
    if not execute:return summary
    if backup is None:raise ValueError('Explicit new SQLite backup path required')
    backup=Path(backup).resolve();backup.relative_to(root)
    (root/'recovery').mkdir(parents=True,exist_ok=True)
    with FileLock(str(root/'recovery/main_index_registration.lock'),timeout=0):
        require_capacity(root,(root/'index.sqlite').stat().st_size*2+128*2**20,reserve_gib=12,margin_gib=.25)
        if backup.exists():raise FileExistsError(backup)
        backup.parent.mkdir(parents=True,exist_ok=True)
        db=sqlite3.connect(root/'index.sqlite',isolation_level=None);db.row_factory=sqlite3.Row
        saved=sqlite3.connect(backup);db.backup(saved);saved.close()
        parent_readers={}
        try:
            db.execute('PRAGMA foreign_keys=ON')
            # CREATE statements participate in the same transaction as registrations.
            db.execute('BEGIN IMMEDIATE')
            for statement in SCHEMA.split(';'):
                if statement.strip():db.execute(statement)
            for p in plans:
                if file_sha256(root/p['source'])!=p['source_sha256']:raise ValueError('Side index changed')
                source_key=p['source_sha256']
                if db.execute('SELECT 1 FROM historical_sources WHERE source_key=?',(source_key,)).fetchone():continue
                db.execute('INSERT INTO historical_sources VALUES (?,?,?,?,?,?)',(source_key,p['source'],p['source_sha256'],json.dumps(p['metadata']),'historical_import',0))
                ids={}
                for e in p['extractors']:
                    hit=db.execute('SELECT extractor_id FROM extractors WHERE name=?',(e['name'],)).fetchone()
                    if hit:ids[e['extractor_id']]=hit[0]
                    else:ids[e['extractor_id']]=db.execute('INSERT INTO extractors(name,profile,weights_sha256,config_sha256) VALUES (?,?,?,?)',
                        (e['name'],e['profile'],e['weights_sha256'],e['config_sha256'])).lastrowid
                for i,s in enumerate(p['shards']):
                    src=root/s['path'];original=s['record']
                    if file_sha256(src)!=original['sha256']:raise ValueError('Historical shard checksum differs')
                    with np.load(src,allow_pickle=False) as z:
                        if p['aggregate_dtype']:
                            aggregate_api(p['aggregate_format']).validate(z,s['rows'],p['aggregate_dtype'],shard_rows=original['n_rows'])
                        if set(z.files)!=set(p['blocks'])|{'game_id','color','offsets'}:raise ValueError('Unexpected archive blocks')
                        offsets = z['offsets']
                        axis = {(int(game), str(color)): (int(offsets[j]), int(offsets[j + 1] - offsets[j]))
                                for j, (game, color) in enumerate(zip(z['game_id'], z['color']))}
                        if not p['aggregate_dtype']:
                            turns = z['turns']
                            if offsets[0] != 0 or offsets[-1] != len(turns):
                                raise ValueError('Invalid physical offsets')
                        for f in s['rows']:
                            if axis.get((f['game_id'],f['color']))!=(f['row_start'],f['n_rows']):raise ValueError('Side-index/physical axis differs')
                        if p['supplemental_to']:
                            parent_name=p['supplemental_to']
                            if parent_name not in parent_readers:parent_readers[parent_name]=FeatureReader(parent_name,root,cache_shards=1,read_only=True)
                            parent_values=parent_readers[parent_name].get([(p['game_map'][f['game_id']],f['color']) for f in s['rows']],['turns'])
                            for f,parent_value in zip(s['rows'],parent_values,strict=True):
                                np.testing.assert_array_equal(parent_value['turns'],turns[f['row_start']:f['row_start']+f['n_rows']])
                    values={k:v for k,v in original.items() if k!='shard_id'}
                    values.update(path=s['path'],extractor_id=ids[original['extractor_id']])
                    sid=db.execute(f"INSERT INTO shards ({','.join(values)}) VALUES ({','.join('?' for _ in values)})",tuple(values.values())).lastrowid
                    for f in s['rows']:
                        gid=p['game_map'][f['game_id']];eid=ids[f['extractor_id']]
                        db.execute('INSERT INTO features VALUES (?,?,?,?,?,?)',(gid,f['color'],eid,sid,f['row_start'],f['n_rows']))
                        db.execute('INSERT INTO historical_view_axes VALUES (?,?,?,?,?,?,?,?)',(source_key,f['game_id'],gid,f['color'],eid,sid,f['row_start'],f['n_rows']))
                    if (i+1)%25==0:print(p['source'],i+1,'shards checked/registered',flush=True)
                old=ro(root/p['source'])
                try:
                    if old.execute("SELECT 1 FROM sqlite_master WHERE name='archive_rows'").fetchone():
                        for row in old.execute('SELECT * FROM archive_rows ORDER BY archive_row'):
                            payload=dict(row);payload['physical_game_id']=payload['game_id']
                            payload['game_id']=p['game_map'][payload['game_id']];payload['extractor_id']=ids[payload['extractor_id']]
                            db.execute('INSERT INTO historical_roster_rows VALUES (?,?,?)',(source_key,payload['archive_row'],json.dumps(payload)))
                finally:old.close()
            if db.execute('PRAGMA foreign_key_check').fetchall():raise ValueError('Foreign key check failed')
            db.commit()
        except BaseException:db.rollback();raise
        finally:
            for reader in parent_readers.values():reader.close()
            db.close()
    checked=verify(plans,root)
    summary.update(registered=True,reader_checks=checked,backup=backup.relative_to(root).as_posix())
    return summary


def verify(plans,root):
    main=ro(root/'index.sqlite');checks=0
    try:
        for p in plans:
            byname={e['extractor_id']:e['name'] for e in p['extractors']};readers={}
            try:
                for s in p['shards']:
                    name=byname[s['record']['extractor_id']]
                    if name not in readers:readers[name]=FeatureReader(name,root,cache_shards=1,read_only=True)
                    views=[(p['game_map'][f['game_id']],f['color']) for f in s['rows']]
                    values=readers[name].get(views)
                    with np.load(root/s['path'],allow_pickle=False) as z:
                        reference={k:z[k] for k in p['blocks']}
                        for f,actual in zip(s['rows'],values):
                            for key,expected in reference.items():
                                part=expected[f['row_start']:f['row_start']+f['n_rows']]
                                if actual[key].dtype!=part.dtype or actual[key].tobytes()!=part.tobytes():raise ValueError('Main Reader bitwise readback differs')
                            checks+=1
                print(p['source'],'Reader checks',sum(len(s['rows']) for s in p['shards']),flush=True)
            finally:
                for reader in readers.values():reader.close()
        return checks
    finally:main.close()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,action='append',required=True)
    p.add_argument('--features-dir',type=Path,default=FEATURES_DIR);p.add_argument('--backup',type=Path)
    p.add_argument('--execute',action='store_true');p.add_argument('--report',type=Path);a=p.parse_args()
    result=register(a.source,features_dir=a.features_dir,backup=a.backup,execute=a.execute)
    if a.report:
        a.report.parent.mkdir(parents=True,exist_ok=True);a.report.write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
