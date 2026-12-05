"""Build ordered first-50 source games for the two conditional GRU folds."""
from collections import defaultdict
from contextlib import closing
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .. import PROJECT_ROOT
from ..features.extract import FeatureReader
from ..features.index import View, file_sha256, sgf_sha256
from ..features.katago import parse_moves
from ..features.register_archive import ro
from ..preprocessing.official import load_sgfs
from .portability import checked_record, project_path

EXTRACTOR = 'historical_human_raw_base'
SOURCE = 'models/training/deep50_frozen_library.json'


def roster(*, root=PROJECT_ROOT):
    spec = json.loads(project_path(SOURCE,root=root).read_bytes())
    path = checked_record(spec['roster'],root=root)
    receipt = json.loads(checked_record(spec['roster_receipt'],root=root).read_bytes())
    if (receipt['complete'] is not True or receipt['historical_roster_used_as_generation_input'] is not False
            or receipt['outputs']['roster.parquet']['sha256'] != file_sha256(path)):
        raise ValueError('GRU requires the independently regenerated source identities')
    base = pd.read_parquet(path).iloc[:54000]
    train = base.loc[base.role.eq('train')]
    players = train[['rank','player_id','class_index']].drop_duplicates()
    if len(players)!=2000 or not players.player_id.is_unique or not players.groupby('rank').size().eq(200).all():
        raise ValueError('Expected the original 2,000 ordered base players')
    ordinal = players.groupby('rank',sort=False).cumcount()
    gradient = players.loc[(ordinal<40)&(ordinal%10!=0),'class_index']
    rows = train.loc[train.class_index.isin(gradient)].reset_index(drop=True)
    if len(rows)!=9000 or len(gradient)!=360:
        raise ValueError('Expected the original 360-player, 9,000-game GRU source roster')
    return rows


def folds(rows):
    colors = rows.color.eq('W').to_numpy(dtype=np.int64)
    blocks = np.stack(list(rows.groupby('player_id',sort=False).indices.values()))
    ranks = rows['rank'].to_numpy()[blocks]
    if blocks.shape!=(360,25) or not (ranks==ranks[:, :1]).all():
        raise ValueError('GRU source players, ranks or game counts differ')
    sides = [[block[colors[block]==color] for color in (0,1)] for block in blocks]
    refs = np.stack([np.sort(np.r_[b[:5],w[:5]]) for b,w in sides])
    queries = np.stack([np.sort(np.r_[b[5:10],w[5:10]]) for b,w in sides])
    fold = pd.Series(ranks[:,0]).groupby(ranks[:,0],sort=False).cumcount().to_numpy()%2
    if refs.shape!=queries.shape or refs.shape!=(360,10) or np.intersect1d(refs,queries).size or np.count_nonzero(fold)!=180:
        raise ValueError('GRU reference, query or fold separation differs')
    return colors, blocks, refs, queries, fold


def source(*, root=PROJECT_ROOT, read_values=False):
    root = Path(root).resolve()
    root_features = project_path('_features',root=root)
    rows = roster(root=root)
    roles = folds(rows)
    with closing(ro(root_features/'index.sqlite')) as db:
        records = db.execute('''SELECT g.sgf_sha256, f.color, f.game_id, f.n_rows, s.path, s.sha256,
            g.source_file, g.source_row, g.source_col, m.player_id, h.source_key
            FROM games g JOIN features f USING(game_id) JOIN shards s USING(shard_id)
            JOIN extractors e ON e.extractor_id=f.extractor_id
            JOIN memberships m ON m.game_id=f.game_id AND m.color=f.color
            JOIN historical_view_axes a ON a.game_id=f.game_id AND a.color=f.color
              AND a.shard_id=f.shard_id AND a.row_start=f.row_start AND a.n_rows=f.n_rows
              AND a.extractor_id=f.extractor_id
            JOIN historical_sources h ON h.source_key=a.source_key
            WHERE e.name=? AND h.origin='historical_import' AND h.acceptance_eligible=0
              AND m.dataset='training' AND m.pool='train' AND m.role='train'
              AND NOT EXISTS (SELECT 1 FROM memberships x WHERE x.game_id=g.game_id AND x.dataset='official')''', (EXTRACTOR,)).fetchall()
    wanted = set(zip(rows.sgf_sha256,rows.color))
    lookup = {}
    for record in records:
        key = (record['sgf_sha256'], record['color'])
        if key not in wanted:
            continue
        if key in lookup:
            raise ValueError('GRU source feature identity is ambiguous')
        lookup[key] = record
    locations, views, groups, shards = [], [], defaultdict(list), {}
    for i,row in enumerate(rows.itertuples(index=False)):
        record = lookup[(row.sgf_sha256,row.color)]
        if (record['player_id']!=row.player_id or record['n_rows']!=len(row.turns)
                or len(row.turns)<50 or record['source_col']!='sgf_content'):
            raise ValueError('GRU source owner, SGF coordinate or original turn extent differs')
        views.append(View(record['game_id'],row.color,row.sgf_sha256,record['source_file'],record['source_row'],record['source_col']))
        locations.append(tuple(record));groups[record['path']].append(i);shards[record['path']]=record['sha256']
    pins = dict(source_roster_sha256=hashlib.sha256(json.dumps(locations,separators=(',',':')).encode()).hexdigest(),
        shard_sha256=shards, model_input_views=len(rows), first_own_positions=450000)
    for name,digest in shards.items():
        if file_sha256(project_path(name,root=root,base=root_features))!=digest:
            raise ValueError('GRU source feature shard checksum differs')
    if not read_values:
        return pins
    sgfs = load_sgfs(root,views)
    ply = np.stack([r[:50] for r in rows.turns]).astype(np.int64)
    moves = np.empty_like(ply)
    for i,view in enumerate(views):
        sgf = sgfs[(view.source_file,view.source_row,view.source_col)]
        if sgf_sha256(sgf)!=view.sgf_sha256:
            raise ValueError('GRU raw source SGF identity changed')
        board = parse_moves(sgf)
        own = [(p,point) for p,(c,point) in enumerate(board) if c==view.color][:50]
        indices,points = zip(*own,strict=True)
        if not np.array_equal(indices,ply[i]):
            raise ValueError('GRU original own-turn order differs from the raw SGF')
        moves[i] = points
    raw = np.empty((9000,50,768),dtype=np.float16)
    reader = FeatureReader(EXTRACTOR,root_features,read_only=True,cache_shards=1,policy_centered_fp32=False)
    try:
        for group in groups.values():
            blocks = reader.get([(views[i].game_id,views[i].color) for i in group],['board_mean384','played384'])
            for i,block in zip(group,blocks,strict=True):
                if not np.array_equal(block['turns'][:50],ply[i]):
                    raise ValueError('GRU stored turns differ from raw SGF')
                raw[i,:,:384] = block['board_mean384'][:50]
                raw[i,:,384:] = block['played384'][:50]
    finally:
        reader.close()
    return raw, moves, ply, roles, pins
