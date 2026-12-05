"""Losslessly import historical raw HumanSL training cutouts with source roles."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import uuid

from filelock import FileLock
import numpy as np
import pandas as pd

from .. import PROJECT_ROOT, FEATURES_DIR
from ..storage import require_capacity
from ..preprocessing.rosters.raw_catalog import source_plan
from ..preprocessing.rosters.selection import RANKS
from ..preprocessing.rosters.source_sgfs import bind_raw
from .import_humansl_archive import assert_equal
from .index import FeatureIndex, FeatureRows, file_sha256
from .katago import own_turns
from .register_archive import ro

NAME = 'historical_human_raw_training_cutouts'
BLOCKS = ['turns', 'board_mean384', 'played384']
STORAGE = dict(turns='int32', board_mean384='float16', played384='float16')


def read_packet(path, pin, group, expected_turns):
    if file_sha256(Path(path)) != pin['sha256'] or Path(path).stat().st_size != pin['bytes']:
        raise ValueError('Cutout file SHA or size differs')
    with np.load(path, allow_pickle=False) as archive:
        if set(archive.files) != {'key','feats','turns','offsets','hs_role'}:
            raise ValueError('Unexpected cutout blocks')
        values = {k:archive[k] for k in archive.files}
    if set(pin['tensor_and_metadata_sha256']) != set(values):
        raise ValueError('Incomplete cutout array provenance')
    for key, digest in pin['tensor_and_metadata_sha256'].items():
        if hashlib.sha256(values[key].tobytes()).hexdigest() != digest:
            raise ValueError('Cutout array SHA differs')
    keys, raw, turns, offsets, roles = (values[k] for k in ('key','feats','turns','offsets','hs_role'))
    if (keys.ndim != 1 or turns.ndim != 1 or offsets.ndim != 1 or roles.ndim != 1
            or len(keys) != len(group) or len(offsets) != len(keys)+1
            or offsets.dtype.kind not in 'iu' or turns.dtype.kind not in 'iu'
            or offsets[0] != 0 or offsets[-1] != len(turns) or np.any(np.diff(offsets) <= 0)
            or raw.dtype != np.float16 or raw.shape != (len(turns),768) or not np.isfinite(raw).all()
            or len(keys) != pin['games'] or len(turns) != pin['moves']
            or keys.tolist() != group.key.tolist() or roles.tolist() != group.hs_role.tolist()):
        raise ValueError('Invalid cutout storage, identity, role or offsets')
    for i,row in enumerate(group.itertuples()):
        lo, hi = map(int, offsets[i:i+2])
        actual = turns[lo:hi]
        if (hi-lo != row.n_moves or row.stop-row.start != row.n_moves
                or hashlib.sha256(np.asarray(actual,dtype='<i4').tobytes()).hexdigest() != row.cached_ply_sha256
                or not np.array_equal(actual,expected_turns[row.key])):
            raise ValueError('Cutout turns differ from original packet or raw SGF/color')
    return dict(game_id=group.primary_game_id.to_numpy(np.int64),color=group.color.to_numpy(str),
        offsets=offsets.astype(np.int64),turns=turns.astype(np.int32),
        board_mean384=raw[:,:384],played384=raw[:,384:])


def plan(source, common, catalog, selection, *, project_root=PROJECT_ROOT,
         features_dir=FEATURES_DIR, config=None, limit_shards=None):
    root, features = Path(project_root).resolve(), Path(features_dir).resolve()
    source, common, catalog, selection = map(lambda p:Path(p).resolve(), (source,common,catalog,selection))
    config = Path(config or root/'models/training/roster_generation.json').resolve()
    for path in (catalog,selection,config):path.relative_to(root)
    proof_paths = [source/'manifest.json',common/'manifest.json',common/'common_keys.parquet',catalog,selection,config]
    proofs = {str(path):file_sha256(path) for path in proof_paths}
    manifest = json.loads((source/'manifest.json').read_text(encoding='utf8'))
    cm = json.loads((common/'manifest.json').read_text(encoding='utf8'))
    if (proofs[str(common/'manifest.json')] != manifest['common_manifest_sha256']
            or proofs[str(common/'common_keys.parquet')] != cm['shas']['common_keys.parquet']
            or cm['profile'] != 'inverse_rank_12'
            or cm['teacher_checkpoint_sha256'] != manifest['teacher_checkpoint_sha256']):
        raise ValueError('Historical common contract or profile/checkpoint differs')
    rows = pd.read_parquet(common/'common_keys.parquet')
    rows = rows[rows.source.eq('trainm_only')].copy()
    rows['common_order'] = rows.index
    rows = rows.reset_index(drop=True)
    if (not rows.key.is_unique or not rows.row_id.is_unique or not rows.hs_role.isin(['gradient','early_stop_only']).all()
            or len(rows) != manifest['games'] or rows.player_id.nunique() != manifest['players']
            or rows.hs_role.value_counts().to_dict() != manifest['games_by_role']
            or int(rows.n_moves.sum()) != manifest['moves']):
        raise ValueError('Training common roster/role coverage differs')
    selected, raw = pd.read_parquet(selection), pd.read_parquet(catalog)
    if not selected.key.is_unique or not raw.row_id.is_unique:
        raise ValueError('Ambiguous generated selection or raw catalog')
    selected, raw = selected.set_index('key').reindex(rows.key), raw.set_index('row_id').reindex(rows.row_id)
    for col in ('row_id','player_id','color','hd'):
        if not np.array_equal(rows[col].to_numpy(),selected[col].to_numpy()):
            raise ValueError('Common row differs from regenerated selection')
    for col in ('player_id','color','hd'):
        if not np.array_equal(rows[col].to_numpy(),raw[col].to_numpy()):
            raise ValueError('Common row differs from raw catalog')
    if not np.array_equal(selected.sgf_sha256.to_numpy(),raw.sgf_sha256.to_numpy()):
        raise ValueError('Regenerated selection SGF differs')
    for col in ('rank','game_id','sgf_sha256','sgf_sha256_v11','n_moves','source_file','source_row'):
        if col=='n_moves':rows['raw_n_moves']=raw[col].to_numpy()
        else:rows[col]=raw[col].to_numpy()
    if rows.duplicated(['sgf_sha256_v11','color']).any():raise ValueError('Repeated SGF/color in cutouts')
    settings = json.loads(config.read_text(encoding='utf8'))
    paths = source_plan(settings['raw_sources'],root,RANKS)
    proofs.update({str(p):file_sha256(p) for p in paths})
    rows = bind_raw(rows,paths,root)
    expected = {r.key:np.asarray(own_turns(r.sgf_content,r.color),np.int32) for r in rows.itertuples()}
    main = ro(features/'index.sqlite')
    games, members = {}, {}
    try:
        gids=[]
        for row in rows.itertuples():
            hit=main.execute('SELECT * FROM games WHERE sgf_sha256=?',(row.sgf_sha256_v11,)).fetchone()
            if hit is None or hit['n_moves']!=row.raw_n_moves or hit['handicap']!=row.hd:
                raise ValueError('Training raw SGF absent from primary index')
            gid=hit['game_id'];gids.append(gid);games[gid]=dict(hit)
            member=main.execute("SELECT * FROM memberships WHERE game_id=? AND color=? AND dataset='training' AND pool='train' AND role='train'",(gid,row.color)).fetchall()
            if len(member)!=1 or member[0]['player_id']!=row.player_id or member[0]['rank']!=row.rank:
                raise ValueError('Training membership/owner differs')
            members[(gid,row.color)] = dict(member[0])
        rows['primary_game_id']=gids
    finally:main.close()
    groups={name:g.sort_values('archive_row') for name,g in rows.groupby('archive_id',sort=False)}
    if set(groups)!={s['source'] for s in manifest['files'].values()}:raise ValueError('Training packet coverage differs')
    items=list(manifest['files'].items())
    if limit_shards is not None:
        if not 1<=limit_shards<=len(items):raise ValueError('Invalid shard limit')
        items=items[:limit_shards]
    jobs=[]
    for name,pin in items:
        path=(source/'verified_cutouts'/name).resolve();path.relative_to(source)
        group=groups[pin['source']]
        if group.archive_sha256.unique().tolist()!=[pin['source_sha256']]:raise ValueError('Original packet SHA differs')
        values=read_packet(path,pin,group,expected)
        payload=sum(v.nbytes for v in values.values())+4096
        jobs.append(dict(name=name,path=str(path),pin=pin,views=len(group),positions=len(values['turns']),payload_bytes=payload))
        print(name,len(group),'SGF/color/role/turns verified',flush=True)
    recipe=dict(profile=cm['profile'],checkpoint_sha256=manifest['teacher_checkpoint_sha256'],
        common_manifest_sha256=manifest['common_manifest_sha256'],available_blocks=BLOCKS,
        forward_precision_declaration=cm.get('feature_layout'),storage=STORAGE,
        unknown=['gpu','torch','cuda','cudnn','cudnn_benchmark','batch_positions','tail_padding','worker_sha256','replay_rule'])
    signature=hashlib.sha256(json.dumps(recipe,sort_keys=True).encode()).hexdigest()
    return dict(source=str(source),source_proofs=proofs,recipe=recipe,config_sha256=signature,
        jobs=jobs,views=sum(j['views'] for j in jobs),positions=sum(j['positions'] for j in jobs),
        payload_bytes=sum(j['payload_bytes'] for j in jobs),
        planned_disk_peak_bytes=sum(j['payload_bytes'] for j in jobs)+2*(features/'index.sqlite').stat().st_size+256*2**20,
        origin='historical_import',acceptance_eligible=False,_root=features,_rows=rows,_groups=groups,
        _turns=expected,_games=games,_members=members)


def public_plan(p):return {k:v for k,v in p.items() if not k.startswith('_')}


def convert(p, *, sample_dir=None):
    root=p['_root'];output=Path(sample_dir).resolve() if sample_dir else root
    output.relative_to(root)
    side=output/'source.sqlite' if sample_dir else root/'recovery/historical_training_cutouts/source.sqlite'
    folder=output/'katago_humansl_3k/training'/NAME/'fp16'
    require_capacity(root,p['planned_disk_peak_bytes'],reserve_gib=12,margin_gib=.25)
    signature=hashlib.sha256(json.dumps({k:v for k,v in public_plan(p).items()
        if k!='planned_disk_peak_bytes'},sort_keys=True).encode()).hexdigest()
    lock=root/'recovery/main_index_registration.lock';lock.parent.mkdir(parents=True,exist_ok=True)
    with FileLock(str(lock),timeout=0):
        for path,digest in p['source_proofs'].items():
            if file_sha256(Path(path))!=digest:raise ValueError('Training source proof changed after plan')
        with FeatureIndex(side) as index:
            old=index.db.execute("SELECT value FROM meta WHERE key='import_signature'").fetchone()
            if old and old[0]!=signature:raise ValueError('Training import signature differs')
            eid=index.extractor_id(NAME,p['recipe']['profile'],p['recipe']['checkpoint_sha256'],p['config_sha256'])
            if not old:
                meta=dict(origin='historical_import',acceptance_eligible=False,import_complete=False,
                    destination_dataset='training',destination_pool='train',available_blocks=BLOCKS,
                    shard_path_base='source_directory' if sample_dir else 'features_root',source_plan=public_plan(p))
                with index.db:
                    index.db.executemany('INSERT INTO games VALUES (?,?,?,?,?,?,?)',[tuple(g.values()) for g in p['_games'].values()])
                    index.db.executemany('INSERT INTO memberships VALUES (?,?,?,?,?,?,?,?,?)',[tuple(m.values()) for m in p['_members'].values()])
                    index.db.executemany('INSERT INTO meta VALUES (?,?)',[(k,json.dumps(v)) for k,v in meta.items()])
                    index.db.execute('INSERT INTO meta VALUES (?,?)',('import_signature',signature))
                    index.db.execute('''CREATE TABLE archive_rows(archive_row INTEGER PRIMARY KEY,game_id INTEGER,
                        color TEXT,extractor_id INTEGER,source_key TEXT,hs_role TEXT,game_slot INTEGER,
                        source_archive TEXT,source_archive_row INTEGER,source_start INTEGER,source_stop INTEGER,
                        source_archive_sha256 TEXT,original_ply_sha256 TEXT)''')
                    for j in p['jobs']:
                        for r in p['_groups'][j['pin']['source']].itertuples():
                            index.db.execute('INSERT INTO archive_rows VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)',
                                (int(r.common_order),int(r.primary_game_id),r.color,eid,r.key,r.hs_role,int(r.game_slot),
                                 r.archive_id,int(r.archive_row),int(r.start),int(r.stop),r.archive_sha256,r.cached_ply_sha256))
            folder.mkdir(parents=True,exist_ok=True)
            for i,j in enumerate(p['jobs']):
                values=read_packet(j['path'],j['pin'],p['_groups'][j['pin']['source']],p['_turns'])
                target=folder/f'part-{i:05}.npz'
                if not target.exists():
                    pending=target.with_suffix('.pending-'+uuid.uuid4().hex)
                    with pending.open('xb') as handle:
                        np.savez(handle,**values);handle.flush();os.fsync(handle.fileno())
                    pending.replace(target)
                assert_equal(target,values)
                hit=index.db.execute('SELECT sha256 FROM shards WHERE path=?',(target.relative_to(output).as_posix(),)).fetchone()
                if hit and hit[0]!=file_sha256(target):raise ValueError('Training indexed shard changed')
                if not hit:
                    offsets=values['offsets']
                    refs=[FeatureRows(int(g),str(c),int(offsets[n]),int(offsets[n+1]-offsets[n]))
                        for n,(g,c) in enumerate(zip(values['game_id'],values['color'],strict=True))]
                    index.commit_shard(eid,output,target,refs,dict(storage=json.dumps(STORAGE)))
                print(i+1,'/',len(p['jobs']),'training cutouts standardized',flush=True)
            count=index.db.execute('SELECT count(*),sum(n_rows) FROM features').fetchone()
            if tuple(count)!=(p['views'],p['positions']):raise ValueError('Training side-index coverage differs')
            with index.db:index.db.execute("UPDATE meta SET value='true' WHERE key='import_complete'")
    return dict(source_index=side.relative_to(root).as_posix(),shards=len(p['jobs']),views=p['views'],
        positions=p['positions'],origin='historical_import',acceptance_eligible=False,source_files_changed=False)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('source','common','catalog','selection'):parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--features-dir',type=Path,default=FEATURES_DIR)
    parser.add_argument('--limit-shards',type=int);parser.add_argument('--sample-dir',type=Path)
    parser.add_argument('--execute',action='store_true');parser.add_argument('--report',type=Path)
    a=parser.parse_args();p=plan(a.source,a.common,a.catalog,a.selection,features_dir=a.features_dir,limit_shards=a.limit_shards)
    result=dict(plan=public_plan(p))
    if a.execute:result['conversion']=convert(p,sample_dir=a.sample_dir)
    if a.report:
        a.report.parent.mkdir(parents=True,exist_ok=True);a.report.write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    print(json.dumps({k:v for k,v in result.items() if k!='plan'},indent=2))


if __name__=='__main__':main()
