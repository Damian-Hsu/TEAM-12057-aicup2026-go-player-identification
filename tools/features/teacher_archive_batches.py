"""Plan bounded teacher recovery batches from original rosters and verified archive indexes."""
from __future__ import annotations

import argparse
from contextlib import closing
import json
from pathlib import Path,PurePosixPath
import shutil
import sqlite3

import numpy as np
import pandas as pd

from .. import PROJECT_ROOT,FEATURES_DIR
from .index import file_sha256


def create_resolver(base_contract,metadata,aliases,output,*,root=PROJECT_ROOT):
    root=Path(root).resolve();metadata=Path(metadata).resolve();metadata.relative_to(root)
    cfg=json.loads(Path(base_contract).read_text(encoding='utf8'))
    locator_path=Path(cfg['locator'])/'locator.npy'
    if file_sha256(locator_path)!=cfg['pins']['locator']:raise ValueError('Teacher original locator SHA differs')
    locator=np.load(locator_path,allow_pickle=True).item();found={};proofs={};roots=set()
    for recipe_name,index_name in [('RECIPE_RANK_BULK_V1.json','index_rank_bulk_v1.sqlite'),('v3_recipe.json','v3_index.sqlite')]:
        recipe_path,index_path=metadata/recipe_name,metadata/index_name
        recipe=json.loads(recipe_path.read_text(encoding='utf8'))
        if file_sha256(index_path)!=recipe['index_sha256']:raise ValueError('Teacher archived source index SHA differs')
        proofs[recipe_path.relative_to(root).as_posix()]=file_sha256(recipe_path)
        proofs[index_path.relative_to(root).as_posix()]=file_sha256(index_path)
        archive_root=PurePosixPath(recipe['browse_path']);roots.add(str(archive_root))
        with closing(sqlite3.connect(index_path.as_uri()+'?mode=ro',uri=True)) as db:
            db.row_factory=sqlite3.Row
            for r in db.execute('SELECT v.*,s.head_sha256,s.prepared_sha256 FROM vectors v JOIN shards s USING(shard_id)'):
                PurePosixPath(r['file_path']).relative_to(archive_root)
                key=(r['shard_id'],r['file_name'],r['sha256'])
                value=dict(transport='ssh',remote_path=r['file_path'],sha256=r['sha256'],rows=r['rows'],dim=r['dim'],
                    dtype=r['dtype'],bytes=r['bytes'],head_sha256=r['head_sha256'],prepared_sha256=r['prepared_sha256'],
                    worker_namespace=recipe['identity']['worker_namespace'])
                if key in found and found[key]!=value:raise ValueError('Ambiguous teacher archive candidates')
                found[key]=value
    aliases=Path(aliases).resolve();aliases.relative_to(root)
    alias_data=json.loads(aliases.read_text(encoding='utf8'));proofs[aliases.relative_to(root).as_posix()]=file_sha256(aliases)
    alias_by_sha={r['sha256']:r for r in alias_data['matches']}
    files={};source_root=Path(cfg['source_root']).resolve()
    for fid,record in enumerate(locator['files']):
        logical=Path(record['path']);local=source_root/logical
        if local.is_file():continue
        key=(logical.parent.name,logical.name,record['sha256'])
        if key in found:spec=dict(found[key])
        elif record['sha256'] in alias_by_sha:
            candidates=alias_by_sha[record['sha256']]['archive_matches']
            if len(candidates)!=1:raise ValueError('Ambiguous teacher archive alias')
            hit=candidates[0];remote=PurePosixPath(alias_data['verified_archive_root'])/hit['path']
            roots.add(str(remote.parent))
            if (hit['bytes']-128)%3072:raise ValueError('Teacher alias size does not fit FP32 layout')
            spec=dict(transport='ssh',remote_path=str(remote),sha256=record['sha256'],rows=(hit['bytes']-128)//3072,
                dim=768,dtype='float32',bytes=hit['bytes'],worker_namespace='archive_alias_unrecorded')
        else:continue
        if spec['dim']!=768 or spec['dtype']!='float32' or spec['bytes']!=128+spec['rows']*3072:
            raise ValueError('Teacher archive layout is not raw FP32 768')
        files[str(fid)]=dict(spec,locator_path=record['path'])
    result=dict(files=files,proofs=proofs,allowed_roots=sorted(roots),feature_bytes_downloaded=0,primary_index_written=False)
    target=Path(output).resolve();target.relative_to(root);target.parent.mkdir(parents=True,exist_ok=True)
    with target.open('x',encoding='utf8') as handle:json.dump(result,handle,indent=2);handle.write('\n')
    return dict(resolver=target.relative_to(root).as_posix(),remote_candidates=len(files),sha256=file_sha256(target))


def make_batch(base_contract,resolver,checkpoint_chain,output,*,intake_name,transport,max_views=10000,
               features_dir=FEATURES_DIR,root=PROJECT_ROOT):
    root,features=Path(root).resolve(),Path(features_dir).resolve()
    if max_views<1:raise ValueError('Positive teacher batch size required')
    base_contract=Path(base_contract).resolve();cfg=json.loads(base_contract.read_text(encoding='utf8'))
    source_root=Path(cfg['source_root']).resolve();cache=Path(cfg['cache']);loc=Path(cfg['locator'])
    paths=[(cache/'manifest.json',cfg['pins']['cache_manifest']),(loc/'locator.npy',cfg['pins']['locator']),
        (loc/'games.json',cfg['pins']['locator_games'])]
    for path,sha in paths:
        if file_sha256(path)!=sha:raise ValueError('Teacher roster/locator input SHA differs')
    manifest=json.loads(paths[0][0].read_text(encoding='utf8'));locator=np.load(paths[1][0],allow_pickle=True).item()
    keys=json.loads(paths[2][0].read_text(encoding='utf8'))['keys'];lookup={tuple(k):i for i,k in enumerate(keys)}
    resolver=Path(resolver).resolve();resolver.relative_to(root);resolved=json.loads(resolver.read_text(encoding='utf8'))
    restored=set()
    with closing(sqlite3.connect((features/'index.sqlite').as_uri()+'?mode=ro',uri=True)) as db:
        exists=db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='historical_sources'").fetchone()
        sources=db.execute('SELECT source_key,metadata_json FROM historical_sources') if exists else []
        for source_key,text in sources:
            meta=json.loads(text);plan=json.loads(meta.get('source_plan','{}'))
            if cfg['pins']['cache_manifest'] not in plan.get('source_proofs',{}).values():continue
            for order,payload in db.execute('SELECT archive_row,payload_json FROM historical_roster_rows WHERE source_key=?',(source_key,)):
                value=json.loads(payload)
                if json.loads(value['source_key'])!=manifest['keys'][order]:raise ValueError('Registered teacher original order differs')
                restored.add(order)
    role_pin=cfg['training_roles'];role_path=(root/role_pin['path']).resolve();role_path.relative_to(root)
    if file_sha256(role_path)!=role_pin['sha256']:raise ValueError('Teacher original training roles SHA differs')
    roles=pd.read_parquet(role_path).set_index(['rank','player_id','game_id','color'])
    if roles.index.has_duplicates:raise ValueError('Teacher batch role identities repeat')
    role_map=roles.role.to_dict()
    available_local={fid:(source_root/record['path']).is_file() for fid,record in enumerate(locator['files'])}
    priorities=[];unresolved=0;position_counts={}
    for order,key in enumerate(manifest['keys']):
        if order in restored:continue
        i=lookup[tuple(key)];lo,hi=map(int,locator['offsets'][i:i+2]);refs=locator['sources'][lo:hi]
        files=[(available_local[int(fid)],resolved['files'].get(str(fid))) for fid in np.unique(refs[:,0])]
        if any(not local and remote is None for local,remote in files):unresolved+=1;continue
        held=role_map[tuple(key)]=='holdout'
        legacy=all(local or remote['worker_namespace']=='legacy/default-unrecorded' for local,remote in files)
        priorities.append((0 if held else 1 if legacy else 2,order));position_counts[order]=hi-lo
    selected=sorted(order for _,order in sorted(priorities)[:max_views])
    if not selected:raise ValueError('No unregistered, source-resolved teacher views remain')
    out=Path(output).resolve();out.relative_to(root);out.mkdir(parents=True,exist_ok=False)
    selection=out/'selection.json'
    record=dict(source_roster_manifest_sha256=cfg['pins']['cache_manifest'],source_orders=selected,
        policy='Remaining holdout first, then fully legacy-index-covered views; preserve original roster order in output',
        previously_registered=len(restored),unresolved_views=unresolved,views=len(selected),positions=sum(position_counts[i] for i in selected),
        role_counts={role:sum(role_map[tuple(manifest['keys'][i])]==role for i in selected) for role in ('train','holdout')})
    selection.write_text(json.dumps(record,indent=2)+'\n',encoding='utf8')
    chain=Path(checkpoint_chain).resolve();chain.relative_to(root)
    cfg.pop('checkpoint_supplement',None)
    cfg.update(checkpoint_chain=dict(path=chain.relative_to(root).as_posix(),sha256=file_sha256(chain)),
        source_resolver=dict(path=resolver.relative_to(root).as_posix(),sha256=file_sha256(resolver)),
        selection=dict(path=selection.relative_to(root).as_posix(),sha256=file_sha256(selection)),intake_name=intake_name,
        remote_transport=dict(transport,allowed_roots=resolved['allowed_roots']))
    target=out/'contract.json';target.write_text(json.dumps(cfg,indent=2)+'\n',encoding='utf8')
    return dict(contract=target.relative_to(root).as_posix(),selection_sha256=file_sha256(selection),
        views=len(selected),positions=record['positions'],roles=record['role_counts'],free_bytes=shutil.disk_usage(features).free)


def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='action',required=True)
    resolver=sub.add_parser('resolver');resolver.add_argument('--base-contract',type=Path,required=True)
    resolver.add_argument('--metadata',type=Path,required=True);resolver.add_argument('--aliases',type=Path,required=True)
    resolver.add_argument('--output',type=Path,required=True)
    batch=sub.add_parser('batch');batch.add_argument('--base-contract',type=Path,required=True)
    batch.add_argument('--resolver',type=Path,required=True);batch.add_argument('--checkpoint-chain',type=Path,required=True)
    batch.add_argument('--transport',type=Path,required=True);batch.add_argument('--output',type=Path,required=True)
    batch.add_argument('--intake-name',required=True);batch.add_argument('--max-views',type=int,default=10000)
    a=parser.parse_args()
    if a.action=='resolver':result=create_resolver(a.base_contract,a.metadata,a.aliases,a.output)
    else:
        path=a.transport.resolve();path.relative_to(PROJECT_ROOT)
        result=make_batch(a.base_contract,a.resolver,a.checkpoint_chain,a.output,intake_name=a.intake_name,
            transport=json.loads(path.read_text(encoding='utf8')),max_views=a.max_views)
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
