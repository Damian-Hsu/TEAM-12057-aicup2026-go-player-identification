"""Bind native sampled-mean archive rows to canonical raw SGF identities."""
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from .. import PROJECT_ROOT,FEATURES_DIR
from ..training.portability import checked_record
from .index import file_sha256
from .register_archive import ro
from . import sampled_mean


def bind(config,*,project_root=PROJECT_ROOT,features_dir=FEATURES_DIR):
    project=Path(project_root).resolve();root=Path(features_dir).resolve();root.relative_to(project)
    path=Path(config).resolve();path.relative_to(project);spec=json.loads(path.read_bytes())
    if (spec.get('schema')!='historical-sampled-mean-intake.v1' or spec.get('origin')!='historical_import'
            or spec.get('acceptance_eligible') is not False or spec.get('dtype')!='float32'
            or spec.get('format')!='npy_columns' or spec.get('family')!='standard'
            or not re.fullmatch('[a-z][a-z0-9_]{1,63}_game_aggregates',spec['recipe']['name'])
            or set(spec['recipe'])!={'name','profile','weights_sha256'}):
        raise ValueError('Native historical sampled-mean input contract required')
    paths={k:checked_record(spec[k],root=project) for k in ('roster','catalog')}
    for value in paths.values():
        if any(value.is_relative_to(project/a) for a in ('_features/audits','_scripts','_logs')):raise ValueError('Canonical source metadata required')
    roster=pd.read_parquet(paths['roster']);catalog=pd.read_parquet(paths['catalog'])
    if (not roster.row_id.is_unique or roster.row_id.dtype.kind not in 'iu' or not catalog.row_id.is_unique
            or len(roster)!=spec['views'] or not len(roster)):raise ValueError('Unique ordered native sampled-mean rows required')
    rows=catalog.set_index('row_id').reindex(roster.row_id).reset_index()
    if rows.isna().any(axis=None):raise ValueError('Missing raw sampled-mean identities')
    for key in ('player_id','color','sgf_sha256','hd'):
        if key not in roster or not np.array_equal(roster[key].to_numpy(),rows[key].to_numpy()):raise ValueError('Native sampled-mean roster differs from raw catalog')
    games={};members={};ids=[];db=ro(root/'index.sqlite')
    try:
        for row in rows.itertuples():
            game=db.execute('SELECT * FROM games WHERE sgf_sha256=?',(row.sgf_sha256_v11,)).fetchone()
            if game is None or (game['n_moves'],game['handicap'])!=(row.n_moves,row.hd):raise ValueError('Native sampled-mean SGF is not in primary index')
            group=db.execute("SELECT * FROM memberships WHERE game_id=? AND color=? AND dataset='training' AND pool='train'",(game['game_id'],row.color)).fetchall()
            if not group or {m['player_id'] for m in group}!={row.player_id}:raise ValueError('Native sampled-mean owner/color differs')
            ids.append(game['game_id']);games[game['game_id']]=dict(game)
            for member in group:members[tuple(member)]=tuple(member)
    finally:db.close()
    rows['archive_row']=np.arange(len(rows),dtype=np.int64);rows['primary_game_id']=ids
    if rows.duplicated(['primary_game_id','color']).any():raise ValueError('Repeated sampled-mean SGF/color')
    sources=spec['sources']
    if (len(sources)!=1 or sources[0]['block']!='sampled_mean768' or not re.fullmatch('[a-zA-Z0-9_]+',sources[0]['id'])
            or type(sources[0]['bytes']) is not int or sources[0]['bytes']<=0 or not re.fullmatch('[a-f0-9]{64}',sources[0]['sha256'])):
        raise ValueError('One complete SHA-bound FP32 sampled-mean source required')
    proofs={p.relative_to(project).as_posix():file_sha256(p) for p in [path,*paths.values()]}
    signature=hashlib.sha256(json.dumps(spec,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    return dict(spec=spec,rows=rows,games=games,members=members,source_proofs=proofs,signature=signature,
        root=root,project=project,widths=sampled_mean.WIDTHS,metadata=sampled_mean.metadata('float32'),
        conversion_code=['import_game_aggregate_archive.py','sampled_mean_inputs.py','sampled_mean.py'])
