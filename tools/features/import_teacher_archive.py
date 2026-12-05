"""Losslessly import verified original teacher rows, preserving FP32 and source roles."""
from __future__ import annotations

import argparse
from collections import OrderedDict,defaultdict
import hashlib
import json
import os
from pathlib import Path
import re
import uuid

from filelock import FileLock
import numpy as np
import pandas as pd

from .. import PROJECT_ROOT,FEATURES_DIR
from ..storage import require_capacity
from .index import FeatureIndex,FeatureRows,file_sha256
from .import_humansl_archive import assert_equal
from .teacher_archive_axes import bind
from .teacher_archive_contract import checkpoint_bindings
from .ssh_array_rows import RemoteRows

BLOCKS=['turns','board_mean384','played384']
STORAGE=dict(turns='int32',board_mean384='float32',played384='float32')
BOUND='historical_standard_raw_checkpoint_bound'
UNKNOWN='historical_standard_raw_checkpoint_unknown'


def plan(contract,*,project_root=PROJECT_ROOT,features_dir=FEATURES_DIR,games_per_shard=200,limit_shards=None):
    root,features=Path(project_root).resolve(),Path(features_dir).resolve()
    if games_per_shard<1:raise ValueError('Positive games per shard required')
    p=bind(contract,project_root=root,features_dir=features)
    cfg=json.loads(Path(contract).read_text(encoding='utf8'))
    proof=cfg['checkpoint_chain'];path=(root/proof['path']).resolve();path.relative_to(root)
    checkpoints,proofs=checkpoint_bindings(path,proof['sha256'],cfg['source_root'])
    p['source_proofs'].update(proofs)
    if cfg.get('checkpoint_supplement'):
        proof=cfg['checkpoint_supplement'];path=(root/proof['path']).resolve();path.relative_to(root)
        supplement=json.loads(path.read_text(encoding='utf8'))
        if supplement['base_checkpoint_chain_sha256']!=cfg['checkpoint_chain']['sha256']:
            raise ValueError('Teacher supplement refers to a different base checkpoint audit')
        extra,proofs=checkpoint_bindings(path,proof['sha256'],cfg['source_root'])
        for head_id,sha in extra.items():
            if head_id not in checkpoints or (checkpoints[head_id]!='unknown' and checkpoints[head_id]!=sha):
                raise ValueError('Teacher supplement conflicts with checkpoint inventory')
            checkpoints[head_id]=sha
        p['source_proofs'].update(proofs)
    role_pin=cfg['training_roles'];role_path=(root/role_pin['path']).resolve();role_path.relative_to(root)
    if file_sha256(role_path)!=role_pin['sha256']:raise ValueError('Teacher training role SHA differs')
    p['source_proofs'][str(role_path)]=role_pin['sha256']
    roles=pd.read_parquet(role_path)
    identity=['rank','player_id','game_id','color']
    if roles.duplicated(identity).any():raise ValueError('Teacher source roles repeat')
    aligned=roles.set_index(identity).reindex(pd.MultiIndex.from_frame(p['rows'][identity]))
    if aligned['role'].isna().any() or not aligned.role.isin(['train','holdout']).all():
        raise ValueError('Teacher source train/holdout role is missing')
    p['rows']['training_role']=aligned.role.to_numpy()
    p['rows']['class_index']=aligned.class_index.to_numpy(np.int64)
    groups=defaultdict(list);recipes={};runtime_by_view={};checkpoint_by_view={}
    for i,row in enumerate(p['rows'].itertuples()):
        source_files=[p['files'][int(fid)] for fid in np.unique(row.refs[:,0])]
        head_ids={Path(f['head']).parent.name for f in source_files}
        if head_ids-set(checkpoints):raise ValueError('Teacher checkpoint inventory does not cover source HEAD')
        shas={checkpoints[h] for h in head_ids}
        weights=next(iter(shas)) if len(shas)==1 and 'unknown' not in shas else 'unknown'
        name=UNKNOWN if weights=='unknown' else BOUND
        runtimes={json.dumps(f['runtime'],sort_keys=True) for f in source_files}
        runtime=json.loads(next(iter(runtimes))) if len(runtimes)==1 else {}
        if any(f['runtime'].get('precision')!='fp32' for f in source_files):raise ValueError('Teacher source is not the declared FP32 recipe')
        key=(name,json.dumps(runtime,sort_keys=True));groups[key].append(i)
        checkpoint_by_view[i]={h:checkpoints[h] for h in sorted(head_ids)}
        runtime_by_view[i]=runtime
        recipe=dict(name=name,weights_sha256=weights,profile='standard_native768',blocks=BLOCKS,storage=STORAGE,
            source_schema='normal_v2_feature_head_v1',source_exec_revision='unknown',tail_padding='unknown',
            replay_contract='official_hd_japanese_v2; color_semantics=actual')
        recipe['config_sha256']=hashlib.sha256(json.dumps(recipe,sort_keys=True).encode()).hexdigest()
        if name in recipes and recipes[name]!=recipe:raise ValueError('Teacher bound recipe includes different checkpoints')
        recipes[name]=recipe
    jobs=[]
    for (name,runtime),indices in sorted(groups.items()):
        for lo in range(0,len(indices),games_per_shard):
            group=indices[lo:lo+games_per_shard];positions=sum(len(p['rows'].iloc[i].turns) for i in group)
            jobs.append(dict(recipe=name,runtime=json.loads(runtime),row_indices=group,views=len(group),positions=positions,
                payload_bytes=positions*3076+len(group)*32+8192))
    if limit_shards is not None:
        if not 1<=limit_shards<=len(jobs):raise ValueError('Invalid teacher shard limit')
        jobs=jobs[:limit_shards]
    summary=dict(p['summary'],jobs=jobs,recipes=recipes,source_proofs=p['source_proofs'],
        source_files=p['files'],views=sum(j['views'] for j in jobs),positions=sum(j['positions'] for j in jobs),
        role_counts=p['rows'].training_role.value_counts().to_dict(),
        checkpoint_views={name:sum(j['views'] for j in jobs if j['recipe']==name) for name in recipes},
        planned_disk_peak_bytes=sum(j['payload_bytes'] for j in jobs)+2*(features/'index.sqlite').stat().st_size+2*max(j['payload_bytes'] for j in jobs)+256*2**20)
    if cfg.get('intake_name'):
        if not re.fullmatch('[a-z][a-z0-9_]{1,63}',cfg['intake_name']):raise ValueError('Invalid teacher intake name')
        summary['intake_name']=cfg['intake_name']
    if any(f.get('transport')=='ssh' for f in p['files'].values()):
        summary['remote_transport']=cfg['remote_transport']
    return dict(summary=summary,_bound=p,_root=features,_runtime=runtime_by_view,_checkpoints=checkpoint_by_view)


def read_values(p,job,handles,verified,remote=None):
    bound=p['_bound'];rows=bound['rows'].iloc[job['row_indices']];parts=[]
    for row in rows.itertuples():
        result=np.empty((len(row.refs),768),np.float32)
        for fid in np.unique(row.refs[:,0]):
            fid=int(fid);spec=bound['files'][fid];path=Path(spec['path'])
            mask=row.refs[:,0]==fid
            if spec.get('transport')=='ssh':
                if remote is None:raise ValueError('Teacher remote row transport is unavailable')
                result[mask]=remote.get(fid,row.refs[mask,1]);verified[fid]=remote.receipts[fid]
                continue
            if fid not in verified:
                if file_sha256(path)!=spec['sha256']:raise ValueError('Teacher raw vector SHA differs')
                stat=path.stat();verified[fid]=(stat.st_size,stat.st_mtime_ns)
            stat=path.stat()
            if (stat.st_size,stat.st_mtime_ns)!=verified[fid]:raise ValueError('Teacher raw vector changed during conversion')
            if fid not in handles:
                if len(handles)>=8:handles.popitem(last=False)[1]._mmap.close()
                handles[fid]=np.load(path,mmap_mode='r',allow_pickle=False)
            handles.move_to_end(fid);source=handles[fid]
            if source.dtype!=np.float32 or source.ndim!=2 or source.shape[1]!=768:raise ValueError('Teacher raw storage differs')
            result[mask]=source[row.refs[mask,1]]
        if not np.isfinite(result).all():raise ValueError('Teacher raw values are nonfinite')
        parts.append(result)
    raw=np.concatenate(parts);lengths=[len(r) for r in parts]
    return dict(game_id=rows.primary_game_id.to_numpy(np.int64),color=rows.color.to_numpy(str),
        offsets=np.r_[0,np.cumsum(lengths)].astype(np.int64),turns=np.concatenate(rows.turns.to_numpy()).astype(np.int32),
        board_mean384=raw[:,:384],played384=raw[:,384:])


def convert(p,*,sample_dir=None,compression='stored'):
    if compression not in ('stored','deflate'):raise ValueError('Unsupported archive compression')
    root=p['_root'];s=p['summary'];bound=p['_bound'];output=Path(sample_dir).resolve() if sample_dir else root
    output.relative_to(root)
    intake=s.get('intake_name');prefix=intake+'-' if intake else ''
    side=(output/'source.sqlite' if sample_dir else
        root/'recovery/historical_teacher_import'/intake/'source.sqlite' if intake else root/'recovery/historical_teacher_import/source.sqlite')
    signature=hashlib.sha256(json.dumps(dict(plan={k:v for k,v in s.items() if k!='planned_disk_peak_bytes'},compression=compression),sort_keys=True).encode()).hexdigest()
    lock=root/'recovery/main_index_registration.lock';lock.parent.mkdir(parents=True,exist_ok=True)
    handles=OrderedDict();verified={};remote=None;remote_bytes=0
    try:
        with FileLock(str(lock),timeout=0):
            require_capacity(root,s['planned_disk_peak_bytes'],reserve_gib=12,margin_gib=.25)
            for path,digest in s['source_proofs'].items():
                if file_sha256(Path(path))!=digest:raise ValueError('Teacher source proof changed after plan')
            if s.get('remote_transport'):remote=RemoteRows(p)
            with FeatureIndex(side) as index:
                old=index.db.execute("SELECT value FROM meta WHERE key='import_signature'").fetchone()
                if old and old[0]!=signature:raise ValueError('Teacher import signature differs')
                eids={name:index.extractor_id(name,r['profile'],r['weights_sha256'],r['config_sha256']) for name,r in s['recipes'].items()}
                if not old:
                    meta=dict(origin='historical_import',acceptance_eligible=False,import_complete=False,
                        destination_dataset='training',destination_pool='train',available_blocks=BLOCKS,
                        shard_path_base='source_directory' if sample_dir else 'features_root',source_plan=s)
                    with index.db:
                        index.db.executemany('INSERT INTO games VALUES (?,?,?,?,?,?,?)',[tuple(g.values()) for g in bound['games'].values()])
                        index.db.executemany('INSERT INTO memberships VALUES (?,?,?,?,?,?,?,?,?)',[tuple(m.values()) for m in bound['members'].values()])
                        index.db.executemany('INSERT INTO meta VALUES (?,?)',[(k,json.dumps(v)) for k,v in meta.items()])
                        index.db.execute('INSERT INTO meta VALUES (?,?)',('import_signature',signature))
                        index.db.execute('''CREATE TABLE archive_rows(archive_row INTEGER PRIMARY KEY,game_id INTEGER,color TEXT,
                            extractor_id INTEGER,source_key TEXT,training_role TEXT,class_index INTEGER,source_refs_json TEXT,
                            source_head_checkpoints_json TEXT,original_ply_sha256 TEXT)''')
                        for j in s['jobs']:
                            for n in j['row_indices']:
                                r=bound['rows'].iloc[n]
                                index.db.execute('INSERT INTO archive_rows VALUES (?,?,?,?,?,?,?,?,?,?)',
                                    (int(r.source_order),int(r.primary_game_id),r.color,eids[j['recipe']],
                                     json.dumps([r[k] for k in ('rank','player_id','game_id','color')]),r.training_role,int(r.class_index),
                                     json.dumps(r.refs.tolist()),json.dumps(p['_checkpoints'][n],sort_keys=True),
                                     hashlib.sha256(np.asarray(r.turns,dtype='<i4').tobytes()).hexdigest()))
                for i,job in enumerate(s['jobs']):
                    values=read_values(p,job,handles,verified,remote)
                    next_bytes=sum(value.nbytes for value in values.values())+8192
                    require_capacity(root,next_bytes+2*(root/'index.sqlite').stat().st_size,
                                     reserve_gib=12,margin_gib=.25)
                    folder=output/'katago_teacher/training'/job['recipe']/'fp32';folder.mkdir(parents=True,exist_ok=True)
                    target=folder/f'{prefix}part-{i:05}.npz'
                    if not target.exists():
                        pending=target.with_suffix('.pending-'+uuid.uuid4().hex)
                        with pending.open('xb') as handle:
                            save=np.savez_compressed if compression=='deflate' else np.savez
                            save(handle,**values);handle.flush();os.fsync(handle.fileno())
                        pending.replace(target)
                    assert_equal(target,values)
                    hit=index.db.execute('SELECT sha256 FROM shards WHERE path=?',(target.relative_to(output).as_posix(),)).fetchone()
                    if hit and hit[0]!=file_sha256(target):raise ValueError('Teacher indexed shard differs')
                    if not hit:
                        offsets=values['offsets'];refs=[FeatureRows(int(g),str(c),int(offsets[n]),int(offsets[n+1]-offsets[n]))
                            for n,(g,c) in enumerate(zip(values['game_id'],values['color'],strict=True))]
                        rt=job['runtime'];index.commit_shard(eids[job['recipe']],output,target,refs,
                            dict(storage=json.dumps(STORAGE),gpu=rt.get('device'),torch=rt.get('torch'),cuda=rt.get('cuda'),
                                cudnn=str(rt['cudnn']) if 'cudnn' in rt else None,batch_positions=rt.get('batch'),
                                cudnn_benchmark=int(rt['cudnn_benchmark']) if type(rt.get('cudnn_benchmark')) is bool else None,
                                forward_precision=rt.get('precision'),replay_rule='official_hd_japanese_v2; color_semantics=actual'))
                    print(i+1,'/',len(s['jobs']),'original teacher shards verified',flush=True)
                count=index.db.execute('SELECT count(*),sum(n_rows) FROM features').fetchone()
                if tuple(count)!=(s['views'],s['positions']):raise ValueError('Teacher side-index coverage differs')
                with index.db:index.db.execute("UPDATE meta SET value=? WHERE key='import_complete'",(json.dumps(sample_dir is None),))
    finally:
        for handle in handles.values():handle._mmap.close()
        if remote is not None:
            remote_bytes=remote.received_bytes;remote.close()
    result=dict(source_index=side.relative_to(root).as_posix(),shards=len(s['jobs']),views=s['views'],positions=s['positions'],
        raw_source_sha_checks=len(verified),storage=STORAGE,source_normalization_applied=False,
        source_files_changed=False,acceptance_eligible=False)
    if s.get('remote_transport'):
        result.update(remote_selected_bytes_received=remote_bytes,remote_raw_files_staged=False,
            remote_source_verification={str(fid):receipt for fid,receipt in verified.items()
                if bound['files'][fid].get('transport')=='ssh'})
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--contract',type=Path,required=True)
    parser.add_argument('--features-dir',type=Path,default=FEATURES_DIR);parser.add_argument('--games-per-shard',type=int,default=200)
    parser.add_argument('--limit-shards',type=int);parser.add_argument('--sample-dir',type=Path)
    parser.add_argument('--compression',choices=('stored','deflate'),default='stored');parser.add_argument('--execute',action='store_true')
    parser.add_argument('--report',type=Path);a=parser.parse_args()
    p=plan(a.contract,features_dir=a.features_dir,games_per_shard=a.games_per_shard,limit_shards=a.limit_shards)
    result=dict(plan=p['summary'])
    if a.execute:result['conversion']=convert(p,sample_dir=a.sample_dir,compression=a.compression)
    if a.report:
        a.report.parent.mkdir(parents=True,exist_ok=True);a.report.write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    print(json.dumps({k:v for k,v in result.get('conversion',{}).items() if k!='remote_source_verification'},indent=2))


if __name__=='__main__':main()
