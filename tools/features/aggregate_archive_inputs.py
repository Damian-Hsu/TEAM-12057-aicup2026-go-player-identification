"""Bind immutable per-game archive inputs to raw source identities and primary memberships."""
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from .. import PROJECT_ROOT,FEATURES_DIR
from ..training.portability import checked_record
from .game_aggregates import WIDTHS
from .index import file_sha256
from .register_archive import ro


def bind(config,*,project_root=PROJECT_ROOT,features_dir=FEATURES_DIR):
    project=Path(project_root).resolve();root=Path(features_dir).resolve();root.relative_to(project)
    path=Path(config).resolve();path.relative_to(project);spec=json.loads(path.read_bytes())
    if (spec.get('schema')!='historical-game-aggregate-intake.v1'
            or spec.get('origin')!='historical_import' or spec.get('acceptance_eligible') is not False
            or spec.get('dtype') not in ('float16','float32')
            or spec.get('format') not in ('npz_parts','npy_columns')
            or spec.get('family') not in ('human','standard')
            or not re.fullmatch('[a-z][a-z0-9_]{1,63}_game_aggregates',spec['recipe']['name'])
            or set(spec['recipe'])!={'name','profile','weights_sha256'}):
        raise ValueError('Explicit historical deterministic game aggregate contract required')
    paths={k:checked_record(spec[k],root=project) for k in ('roster','catalog')}
    for value in paths.values():
        if any(value.is_relative_to(project/a) for a in ('_features/audits','_scripts','_logs')):
            raise ValueError('Archive source identity must use canonical metadata')
    roster=pd.read_parquet(paths['roster']);catalog=pd.read_parquet(paths['catalog'])
    if (not roster.row_id.is_unique or not catalog.row_id.is_unique
            or roster.row_id.dtype.kind not in 'iu' or len(roster)!=spec['views'] or not len(roster)):
        raise ValueError('Unique ordered source row identities required')
    raw=catalog.set_index('row_id').reindex(roster.row_id).reset_index()
    if raw.isna().any(axis=None):raise ValueError('Source roster includes missing raw identities')
    for key in ('player_id','color','sgf_sha256','hd'):
        if key in roster and not np.array_equal(roster[key].to_numpy(),raw[key].to_numpy()):
            raise ValueError('Source roster differs from regenerated raw catalog: '+key)
    rows=raw.copy();rows['archive_row']=np.arange(len(rows),dtype=np.int64)
    games={};members={};ids=[]
    db=ro(root/'index.sqlite')
    try:
        for row in rows.itertuples():
            game=db.execute('SELECT * FROM games WHERE sgf_sha256=?',(row.sgf_sha256_v11,)).fetchone()
            if game is None or game['n_moves']!=row.n_moves or game['handicap']!=row.hd:
                raise ValueError('Raw SGF identity/extent missing from primary library')
            group=db.execute("SELECT * FROM memberships WHERE game_id=? AND color=? AND dataset='training' AND pool='train'",
                (game['game_id'],row.color)).fetchall()
            if not group or {m['player_id'] for m in group}!={row.player_id}:
                raise ValueError('Primary source owner, color or training pool differs')
            ids.append(game['game_id']);games[game['game_id']]=dict(game)
            for m in group:members[tuple(m)]=tuple(m)
    finally:db.close()
    rows['primary_game_id']=ids
    if rows.duplicated(['primary_game_id','color']).any():raise ValueError('Repeated SGF/color feature identities')
    records=spec['sources'];required=set(WIDTHS) if spec['format']=='npy_columns' else None
    if not isinstance(records,list) or not records or len({r['id'] for r in records})!=len(records):
        raise ValueError('Unique original source descriptors required')
    for record in records:
        if (not re.fullmatch('[a-zA-Z0-9_]+',record['id']) or type(record['bytes']) is not int or record['bytes']<=0
                or not re.fullmatch('[a-f0-9]{64}',record['sha256'])):
            raise ValueError('Original source size and full SHA must be pinned')
    if required is not None and (len(records)!=3 or {r['block'] for r in records}!=required):
        raise ValueError('All three native NPY columns required')
    if spec['format']=='npz_parts' and (any(type(r['rows']) is not int or r['rows']<=0 or r['bytes']>64*2**20 for r in records)
            or sum(r['rows'] for r in records)!=len(rows)):
        raise ValueError('NPZ parts must cover the full roster with bounded packets')
    proofs={p.relative_to(project).as_posix():file_sha256(p) for p in [path,*paths.values()]}
    signature=hashlib.sha256(json.dumps(spec,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    return dict(spec=spec,rows=rows,games=games,members=members,source_proofs=proofs,
        signature=signature,root=root,project=project)
