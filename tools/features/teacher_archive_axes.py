"""Bind historical raw teacher rows to checksum-verified original SGFs and plies."""
from __future__ import annotations

from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from .. import PROJECT_ROOT, FEATURES_DIR
from ..preprocessing.rosters.raw_catalog import source_plan
from ..preprocessing.rosters.selection import RANKS
from ..preprocessing.rosters.sgf_contract import SourceGame
from .index import file_sha256
from .register_archive import ro

IDENTITY=['rank','player_id','game_id','color']


def packet_mapping(prepared,packet_number):
    start=0
    for i,packet in enumerate(prepared['packets']):
        count=len(packet['query_digests']);group=prepared['mapping'][start:start+count]
        offsets=np.r_[0,np.cumsum([len(item['turns']) for item in group])]
        if (offsets.tolist()!=packet['offsets'] or offsets[-1]!=packet['positions']
                or [bytes(q).hex() for q in packet['query_digests']]!=[item['query_digest'] for item in group]):
            raise ValueError('Teacher packet offsets/query mapping differs')
        if i==packet_number:
            return group,offsets,np.concatenate([np.asarray(item['turns'],np.int32) for item in group])
        start+=count
    raise ValueError('Teacher source packet number is absent')


def raw_games(frame,paths,root):
    wanted=defaultdict(dict)
    for r in frame.itertuples():wanted[(root/r.source_file).resolve()][int(r.source_row)]=r
    if set(wanted)-set(paths):raise ValueError('Teacher raw CSV is not pinned')
    result={};csv.field_size_limit(1<<30)
    for path,requests in wanted.items():
        with path.open(encoding='utf-8-sig',newline='') as handle:
            for i,value in enumerate(csv.DictReader(handle)):
                if i not in requests:continue
                row=requests[i]
                if any(str(value[k])!=str(getattr(row,k)) for k in IDENTITY):
                    raise ValueError('Teacher original SGF owner/color differs')
                text=value['sgf_content']
                if hashlib.sha256(text.encode()).hexdigest()!=row.sgf_sha256_v11:
                    raise ValueError('Teacher raw SGF SHA differs')
                result[tuple(getattr(row,k) for k in IDENTITY)]=SourceGame.build(text,row.color,color_semantics='actual')
    if len(result)!=len(frame):raise ValueError('Teacher original SGFs are missing')
    return result


def bind(contract,*,project_root=PROJECT_ROOT,features_dir=FEATURES_DIR):
    root,features=Path(project_root).resolve(),Path(features_dir).resolve()
    contract_path=Path(contract).resolve();contract_path.relative_to(root)
    settings=json.loads(contract_path.read_text(encoding='utf8'))
    source_root=Path(settings['source_root']).resolve();cache=Path(settings['cache']).resolve()
    locator_dir=Path(settings['locator']).resolve()
    proofs={str(contract_path):file_sha256(contract_path)}
    paths={name:folder/file for name,folder,file in [('cache_manifest',cache,'manifest.json'),
        ('cache_bounds',cache,'bounds.npy'),('locator',locator_dir,'locator.npy'),('locator_games',locator_dir,'games.json')]}
    for name,path in paths.items():
        digest=file_sha256(path)
        if digest!=settings['pins'][name]:raise ValueError('Teacher metadata SHA differs: '+name)
        proofs[str(path)]=digest
    manifest=json.loads(paths['cache_manifest'].read_text(encoding='utf8'))
    keys=json.loads(paths['locator_games'].read_text(encoding='utf8'))['keys']
    lookup={tuple(key):i for i,key in enumerate(keys)}
    if len(lookup)!=len(keys) or len(set(map(tuple,manifest['keys'])))!=len(manifest['keys']):
        raise ValueError('Duplicate historical teacher key')
    locator=np.load(paths['locator'],allow_pickle=True).item()
    bounds=np.load(paths['cache_bounds'],allow_pickle=False)
    if len(bounds)!=len(manifest['keys'])+1 or bounds[0]!=0 or np.any(np.diff(bounds)<=0):
        raise ValueError('Invalid teacher cache bounds')
    remote={}
    if settings.get('source_resolver'):
        spec=settings['source_resolver'];resolver_path=(root/spec['path']).resolve();resolver_path.relative_to(root)
        if file_sha256(resolver_path)!=spec['sha256']:raise ValueError('Teacher source resolver SHA differs')
        resolver=json.loads(resolver_path.read_text(encoding='utf8'));proofs[str(resolver_path)]=spec['sha256']
        for name,sha in resolver['proofs'].items():
            evidence=(root/name).resolve();evidence.relative_to(root)
            if file_sha256(evidence)!=sha:raise ValueError('Teacher remote metadata proof SHA differs')
            proofs[str(evidence)]=sha
        for key,record in resolver['files'].items():
            fid=int(key)
            if (not 0<=fid<len(locator['files']) or record['sha256']!=locator['files'][fid]['sha256']
                    or record['locator_path']!=locator['files'][fid]['path'] or record['transport']!='ssh'
                    or record['dim']!=768 or record['dtype']!='float32' or record['bytes']!=128+record['rows']*3072):
                raise ValueError('Teacher remote source differs from original locator')
            remote[fid]=record
    selected_orders=None
    if settings.get('selection'):
        spec=settings['selection'];path=(root/spec['path']).resolve();path.relative_to(root)
        if file_sha256(path)!=spec['sha256']:raise ValueError('Teacher batch selection SHA differs')
        selection=json.loads(path.read_text(encoding='utf8'));values=selection['source_orders']
        if (selection['source_roster_manifest_sha256']!=settings['pins']['cache_manifest']
                or any(type(v)!=int or not 0<=v<len(manifest['keys']) for v in values)
                or values!=sorted(set(values))):raise ValueError('Teacher batch selection is not an ordered roster subset')
        selected_orders=set(values);proofs[str(path)]=spec['sha256']
    available={i:(source_root/record['path']).is_file() or i in remote for i,record in enumerate(locator['files'])}
    selected=[];requests=defaultdict(list)
    for order,key in enumerate(manifest['keys']):
        if selected_orders is not None and order not in selected_orders:continue
        i=lookup[tuple(key)];lo,hi=map(int,locator['offsets'][i:i+2]);refs=locator['sources'][lo:hi]
        if hi-lo!=int(bounds[order+1]-bounds[order]):raise ValueError('Teacher locator/cache position count differs')
        if not all(available[int(fid)] for fid in np.unique(refs[:,0])):continue
        n=len(selected);selected.append(dict(zip(IDENTITY,key))|dict(source_order=order,refs=refs.copy()))
        for fid in np.unique(refs[:,0]):
            mask=np.flatnonzero(refs[:,0]==fid)
            requests[int(fid)].append((n,mask,refs[mask,1].astype(np.int64)))
    frame=pd.DataFrame(selected)
    if frame.empty:raise ValueError('No complete teacher view is available')
    if selected_orders is not None and len(frame)!=len(selected_orders):raise ValueError('Selected teacher views have unresolved sources')
    catalog=(root/settings['catalog']).resolve();catalog.relative_to(root)
    raw=pd.read_parquet(catalog)
    if raw.duplicated(IDENTITY).any():raise ValueError('Ambiguous raw catalog teacher identity')
    frame=frame.merge(raw,on=IDENTITY,how='left',validate='one_to_one')
    if frame.sgf_sha256_v11.isna().any() or frame.duplicated(['sgf_sha256_v11','color']).any():
        raise ValueError('Teacher source raw SGF binding missing or repeated')
    raw_settings=(root/settings['raw_settings']).resolve();raw_settings.relative_to(root)
    raw_cfg=json.loads(raw_settings.read_text(encoding='utf8'))
    raw_paths=source_plan(raw_cfg['raw_sources'],root,RANKS)
    proofs.update({str(p):file_sha256(p) for p in [catalog,raw_settings,*raw_paths]})
    games=raw_games(frame,raw_paths,root)
    turns=[]
    for r in frame.itertuples():
        game=games[tuple(getattr(r,k) for k in IDENTITY)]
        own=np.asarray([i for i,(c,_) in enumerate(game.moves) if c==game.target_color],np.int32)
        if len(own)!=len(r.refs):raise ValueError('Teacher full own-turn count differs from original locator')
        turns.append(own)
    heads={};files={};query_checks=set();runtime_counts=defaultdict(int)
    checked=0
    for fid,uses in requests.items():
        record=locator['files'][fid];path=(source_root/record['path']).resolve();path.relative_to(source_root)
        parent=path.parent
        if parent not in heads:
            hp=parent/'HEAD.json';head=json.loads(hp.read_text(encoding='utf8'))
            pp=(source_root/head['prepared']['path']).resolve();pp.relative_to(source_root)
            if file_sha256(pp)!=head['prepared']['sha256']:raise ValueError('Teacher prepared SHA differs')
            prepared=json.loads(pp.read_text(encoding='utf8'))
            if (head['schema']!='normal_v2_feature_head_v1' or prepared['schema']!='normal_v2_prepared_v1'
                    or head['shard_id']!=prepared['shard_id'] or head['games']!=len(prepared['mapping'])):
                raise ValueError('Teacher HEAD/prepared identity differs')
            heads[parent]=(head,prepared);proofs.update({str(hp):file_sha256(hp),str(pp):head['prepared']['sha256']})
            runtime_counts[json.dumps(head['runtime'],sort_keys=True)]+=1
        head,prepared=heads[parent]
        if head['files'].get(path.name)!=record['sha256']:raise ValueError('Teacher locator/HEAD raw SHA differs')
        match=re.fullmatch(r'vectors_(\d+)\.npy',path.name)
        if not match:raise ValueError('Unsupported teacher raw filename')
        group,offsets,packet_turns=packet_mapping(prepared,int(match[1]))
        is_remote=not path.is_file() and fid in remote
        if is_remote:
            spec=remote[fid]
            if (spec.get('head_sha256') and spec['head_sha256']!=proofs[str(parent/'HEAD.json')]
                    or spec.get('prepared_sha256') and spec['prepared_sha256']!=head['prepared']['sha256']):
                raise ValueError('Teacher archived HEAD/prepared differs from local original metadata')
            shape,fortran,dtype=(spec['rows'],spec['dim']),False,np.dtype(spec['dtype'])
        else:
            with path.open('rb') as handle:
                version=np.lib.format.read_magic(handle)
                shape,fortran,dtype=np.lib.format.read_array_header_1_0(handle)
        if shape!=(int(offsets[-1]),768) or fortran or dtype!=np.float32:
            raise ValueError('Teacher raw shape or dtype differs')
        for n,mask,positions in uses:
            if np.any(positions<0) or np.any(positions>=offsets[-1]):raise ValueError('Teacher source row outside packet')
            row=frame.iloc[n];key=tuple(row[k] for k in IDENTITY)
            owners=np.searchsorted(offsets,positions,side='right')-1
            for owner in np.unique(owners):
                item=group[int(owner)]
                if tuple(item['key'][:4])!=key:raise ValueError('Teacher source row belongs to another SGF/color')
                check=(key,item['query_digest'])
                if check not in query_checks:
                    actual=games[key].query('n2_'+item['content_id'],tuple(item['turns'])).digest()
                    if actual!=item['query_digest']:raise ValueError('Teacher source query digest differs from raw SGF')
                    query_checks.add(check)
            if not np.array_equal(packet_turns[positions],turns[n][mask]):
                raise ValueError('Teacher source ref order/ply differs from raw SGF own turns')
            checked+=len(positions)
        files[fid]=dict(remote[fid] if is_remote else {},path=str(path),sha256=record['sha256'],
            runtime=head['runtime'],head=str(parent/'HEAD.json'))
    frame['turns']=turns
    primary=ro(features/'index.sqlite');bound_games={};members={};gids=[]
    try:
        for row in frame.itertuples():
            hit=primary.execute('SELECT * FROM games WHERE sgf_sha256=?',(row.sgf_sha256_v11,)).fetchone()
            if hit is None or (hit['n_moves'],hit['handicap'])!=(row.n_moves,row.hd):raise ValueError('Teacher raw SGF absent from primary')
            gid=hit['game_id'];gids.append(gid);bound_games[gid]=dict(hit)
            member=primary.execute("SELECT * FROM memberships WHERE game_id=? AND color=? AND dataset='training' AND pool='train' AND role='train'",(gid,row.color)).fetchall()
            if len(member)!=1 or member[0]['player_id']!=row.player_id:raise ValueError('Teacher training owner differs')
            members[(gid,row.color)]=dict(member[0])
    finally:primary.close()
    frame['primary_game_id']=gids
    if checked!=sum(map(len,turns)):raise ValueError('Teacher per-ref coverage differs')
    return dict(rows=frame,files=files,games=bound_games,members=members,source_proofs=proofs,
        summary=dict(views=len(frame),positions=checked,source_files=len(files),source_heads=len(heads),
            source_query_checks=len(query_checks),raw_sgf_ply_checks=checked,runtime_heads=dict(runtime_counts),
            raw_vector_contents_hashed=False,feature_bytes_written=0,primary_index_written=False,
            origin='historical_import',acceptance_eligible=False))
