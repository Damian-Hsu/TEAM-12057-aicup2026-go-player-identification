"""Bind historical raw HumanSL bank axes to regenerated source contracts and primary identities."""
import hashlib
import io
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from .. import PROJECT_ROOT,FEATURES_DIR
from ..training.portability import checked_record
from ..training.relation_inputs import source_contract
from .index import file_sha256
from .register_archive import ro

FAMILIES={'wide_reference','deep_source','reference_extra','role_extension'}
BLOCKS=['turns','board_mean384','played384']


def align_rows(required,index,turns,prefix):
    if (index.columns.tolist()!=['key','start','stop'] or not index.key.is_unique
            or not index.key.str.fullmatch(re.escape(prefix)+r':[0-9]+').all()):
        raise ValueError('Historical bank keys differ from declared namespace')
    ids=index.key.str.rsplit(':',n=1).str[-1].astype(np.int64)
    if not ids.is_unique or not required.raw_row_id.is_unique:raise ValueError('Repeated source identity')
    if (not len(index) or index.start.dtype.kind not in 'iu' or index.stop.dtype.kind not in 'iu'
            or index.start.iloc[0]!=0 or not np.array_equal(index.start.iloc[1:],index.stop.iloc[:-1])
            or not index.stop.gt(index.start).all() or turns.dtype!=np.dtype('<i4')
            or turns.shape!=(int(index.stop.iloc[-1]),)):
        raise ValueError('Historical bank offsets or turns are not a contiguous partition')
    selected=np.flatnonzero(ids.isin(required.raw_row_id))
    rows=required.set_index('raw_row_id').loc[ids.iloc[selected]].reset_index()
    rows['archive_row']=selected
    rows['original_source_key']=index.key.iloc[selected].to_numpy()
    rows['source_start']=index.start.iloc[selected].to_numpy(np.int64)
    rows['source_stop']=index.stop.iloc[selected].to_numpy(np.int64)
    actual=[]
    for row in rows.itertuples():
        value=np.asarray(turns[row.source_start:row.source_stop],dtype='<i4')
        if (len(value)!=row.n_moves or not len(value) or value[0]<0 or np.any(np.diff(value)<=0)
                or hashlib.sha256(value.tobytes()).hexdigest()!=row.ply_sha256):
            raise ValueError('Historical turn extent or order differs from regenerated SGF contract')
        actual.append(value.copy())
    rows['turns']=actual
    return rows


def bind(config,*,features_dir=FEATURES_DIR,project_root=PROJECT_ROOT):
    root=Path(project_root).resolve();features=Path(features_dir).resolve();features.relative_to(root)
    config=Path(config).resolve();config.relative_to(root);spec=json.loads(config.read_bytes())
    if (spec.get('schema')!='historical-human-raw-intake.v1' or spec.get('family') not in FAMILIES
            or spec.get('origin')!='historical_import' or spec.get('acceptance_eligible') is not False
            or not re.fullmatch('[a-z][a-z0-9_]{1,63}',spec['name'])):
        raise ValueError('Isolated historical HumanSL raw intake config required')
    paths={k:checked_record(spec[k],root=root) for k in ('source_index','source_turns','declared_contract','canonical_config')}
    cfg=json.loads(paths['canonical_config'].read_bytes())
    if cfg.get('schema')!='relation-source-training.v1' or cfg['name']!='relation_main':
        raise ValueError('Full regenerated relation source contract required')
    frame,_,source_paths=source_contract(cfg,root)
    wanted=frame.loc[frame.source.eq(spec['family'])].copy()
    wanted['contract_row']=wanted.index
    index=pd.read_parquet(paths['source_index']);turns=np.load(paths['source_turns'],mmap_mode='r',allow_pickle=False)
    try:rows=align_rows(wanted,index,turns,spec['source_key_prefix'])
    finally:turns._mmap.close()
    if not len(rows) or len(rows)!=spec['expected_views']:raise ValueError('Historical segment coverage differs')
    payload=bytes.fromhex(spec['bank_header_hex']);stream=io.BytesIO(payload)
    version=np.lib.format.read_magic(stream)
    if version==(1,0):shape,fortran,dtype=np.lib.format.read_array_header_1_0(stream)
    elif version==(2,0):shape,fortran,dtype=np.lib.format.read_array_header_2_0(stream)
    else:raise ValueError('Unsupported original bank header')
    if (stream.tell()!=len(payload) or fortran or dtype!=np.dtype('<f2')
            or shape!=(int(index.stop.iloc[-1]),768) or len(payload)+int(shape[0])*1536!=spec['bank_bytes']
            or not re.fullmatch('[a-f0-9]{64}',spec['bank_sha256'])):
        raise ValueError('Historical FP16 raw bank header or extent differs')
    declared=json.loads(paths['declared_contract'].read_bytes())
    if (declared['profile']!='inverse_rank_12' or 'original 768' not in declared['feature_layout']
            or not re.fullmatch('[a-f0-9]{64}',declared['teacher_checkpoint_sha256'])):
        raise ValueError('Original contract does not declare the raw 3K layout')
    recipe=dict(name='historical_human_raw_'+spec['family'],profile=declared['profile'],
        weights_sha256=declared['teacher_checkpoint_sha256'],declared_contract_sha256=spec['declared_contract']['sha256'],
        provenance_level='declared_training_contract; per-chunk extraction receipts unavailable',
        feature_layout=declared['feature_layout'],pass_played_vector_rule='unknown',
        declared_forward_precision='bf16' if 'BF16 forward' in declared['feature_layout'] else 'unknown',
        observed_storage='float16',available_blocks=BLOCKS)
    catalog_path=checked_record(cfg['raw_catalog'],root=root)
    catalog=pd.read_parquet(catalog_path).set_index('row_id').reindex(rows.raw_row_id)
    for name in ('player_id','color','hd'):
        if not np.array_equal(catalog[name],rows[name]):raise ValueError('Original raw SGF metadata differs')
    games={};members={};primary=[]
    db=ro(features/'index.sqlite')
    try:
        for r,q in zip(rows.itertuples(),catalog.itertuples(),strict=True):
            game=db.execute('SELECT * FROM games WHERE sgf_sha256=?',(q.sgf_sha256_v11,)).fetchone()
            if game is None or (game['n_moves'],game['handicap'])!=(q.n_moves,q.hd):raise ValueError('Raw SGF absent from primary index')
            gid=game['game_id'];member=db.execute("SELECT * FROM memberships WHERE dataset='training' AND pool='train' AND role='train' AND game_id=? AND color=?",(gid,r.color)).fetchall()
            if len(member)!=1 or member[0]['player_id']!=r.player_id:raise ValueError('Training owner/color is not uniquely bound')
            if (gid,r.color) in members:raise ValueError('Repeated SGF/color within one recipe')
            games[gid]=dict(game);members[(gid,r.color)]=dict(member[0]);primary.append(gid)
    finally:db.close()
    rows['primary_game_id']=primary
    paths.update(source_paths);paths['catalog']=catalog_path;paths['intake_config']=config
    proofs={p.relative_to(root).as_posix():file_sha256(p) for p in paths.values()}
    return dict(rows=rows,games=games,members=members,spec=spec,header=payload,recipe=recipe,
        recipe_sha256=hashlib.sha256(json.dumps(recipe,sort_keys=True).encode()).hexdigest(),source_proofs=proofs)
