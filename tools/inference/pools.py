"""Read canonical role axes from the project feature index."""
from dataclasses import dataclass
from contextlib import closing
from pathlib import Path
import sqlite3

import numpy as np

from .. import FEATURES_DIR
from ..features.index import sgf_sha256
from .workspace import current_data_root


@dataclass
class Pool:
    """Hold one pool's canonical physical views and explicit scoring axes.

    views lists unique indexed (game_id, color) pairs, references before queries.
    axes contains candidate/question IDs, game colors/keys, reference row indices,
    query depths, and question_game_rows padded with -1, never inferred by position
    from a different pool. name is the indexed pool identifier.
    """

    name: str
    views: list[tuple[int, str]]
    axes: dict


def load_pool(name: str, features_dir: Path = FEATURES_DIR, dataset: str = 'official') -> Pool:
    """Build canonical reference/query axes from a read-only membership query.

    ``name`` selects a pool within ``dataset``. References sort by player/item ID,
    queries by question/slot, with candidates and question IDs sorted explicitly.
    Return Pool with reference_rows (C, R), question_game_rows (Q, max_depth) padded
    with -1, num_games (Q,), and per-view keys/colors. Missing pools raise LookupError;
    repeated physical views or unequal reference counts raise ValueError. Reads
    SQLite metadata only and does not consume or produce score arrays.
    """
    with closing(sqlite3.connect(f'file:{(Path(features_dir)/"index.sqlite").as_posix()}?mode=ro', uri=True)) as db:
        rows = db.execute('''SELECT role,item_id,slot,game_id,color,player_id FROM memberships
                             WHERE dataset=? AND pool=?''', (dataset, name)).fetchall()
    if not rows:
        raise LookupError(f'Pool {dataset}/{name} missing; run preprocessing.prepare() first')
    references = sorted((r for r in rows if r[0] == 'reference'), key=lambda r: (r[5], r[1]))
    queries = sorted((r for r in rows if r[0] == 'query'), key=lambda r: (r[1], r[2]))
    candidates = sorted({r[5] for r in references})
    questions = sorted({r[1] for r in queries})
    ordered = references + queries
    views = [(r[3], r[4]) for r in ordered]
    if len(views) != len(set(views)):
        raise ValueError('Repeated physical game/perspective in pool roles')
    by_candidate = {c: [] for c in candidates}
    by_question = {q: [] for q in questions}
    for i, r in enumerate(ordered):
        (by_candidate[r[5]] if r[0] == 'reference' else by_question[r[1]]).append(i)
    counts = {len(v) for v in by_candidate.values()}
    if len(counts) != 1:
        raise ValueError('Unequal reference game counts')
    depth = np.array([len(by_question[q]) for q in questions], dtype=np.int64)
    query_rows = np.full((len(questions), int(depth.max())), -1, dtype=np.int64)
    for i, q in enumerate(questions):
        query_rows[i, :depth[i]] = by_question[q]
    axes = dict(candidates=np.array(candidates), question_ids=np.array(questions), num_games=depth,
                reference_rows=np.array([by_candidate[c] for c in candidates], dtype=np.int64),
                question_game_rows=query_rows, game_color=np.array([c for _, c in views]),
                game_keys=np.array([f'{g}:{c}' for g, c in views]))
    return Pool(name, views, axes)


def game_sgfs(pool, features_dir=FEATURES_DIR, dataset='official', *, data_root=None):
    """Return source SGF strings in the pool's canonical physical-view order.

    Read backing CSVs through their indexed relative file/row/column coordinates,
    using the scoped data root unless data_root is supplied. Source paths must stay
    inside that root; official SGF text must match each indexed SHA256. Missing
    inputs or changed official text fail instead of silently substituting another
    version. The index and CSVs are read only.
    """
    from types import SimpleNamespace
    from ..preprocessing.official import load_sgfs
    data_root = current_data_root() if data_root is None else Path(data_root).resolve()
    roles = load_pool(pool,features_dir,dataset)
    with closing(sqlite3.connect(f'file:{(Path(features_dir)/"index.sqlite").as_posix()}?mode=ro',uri=True)) as db:
        rows = db.execute('''SELECT DISTINCT g.game_id,g.source_file,g.source_row,g.source_col,g.sgf_sha256
            FROM games g JOIN memberships m USING(game_id) WHERE m.dataset=? AND m.pool=?''',
            (dataset,pool)).fetchall()
    sources = {}
    checked_files = set()
    for game,filename,row,column,digest in rows:
        if filename not in checked_files:
            (data_root/filename).resolve().relative_to(data_root)
            checked_files.add(filename)
        sources[game] = SimpleNamespace(source_file=filename,source_row=row,source_col=column,sha256=digest)
    sgfs = load_sgfs(data_root,list(sources.values()))
    if dataset == 'official':
        for game, source in sources.items():
            text = sgfs[source.source_file,source.source_row,source.source_col]
            if sgf_sha256(text) != source.sha256:
                raise ValueError(f'Official SGF differs from the indexed digest: {pool}/{game}')
    return [sgfs[(sources[g].source_file,sources[g].source_row,sources[g].source_col)] for g,_ in roles.views]
