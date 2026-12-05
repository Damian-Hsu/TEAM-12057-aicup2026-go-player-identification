"""Read small examples from the same pool axes and scores used for submission."""

from pathlib import Path

import numpy as np

from .. import FEATURES_DIR, PROJECT_ROOT
from ..features.index import FeatureIndex
from .pools import load_pool
from .submission import ranking_indices


def pool_inputs(pool, features_dir=FEATURES_DIR):
    """Show pool geometry and up to three reference/query SGF locations each.

    Use the first candidate and first question on the canonical scoring axes.
    Source row numbers are zero-based CSV data rows (the header is excluded).
    A game key identifies an indexed SGF and perspective, while the reference
    item ID or question slot locates its use in the official task.
    """
    axes = load_pool(pool, features_dir).axes
    candidates, references = axes['reference_rows'].shape
    depths, frequencies = np.unique(axes['num_games'], return_counts=True)
    report = {
        'summary': dict(pool=pool, candidates=candidates, references_per_candidate=references,
                        reference_games=candidates * references, questions=len(axes['question_ids']),
                        query_games=int(axes['num_games'].sum())),
        'query_depths': [dict(query_games=int(d), questions=int(n))
                         for d, n in zip(depths, frequencies, strict=True)],
    }
    with FeatureIndex(Path(features_dir) / 'index.sqlite', read_only=True) as index:
        for role, owner, indices in (
            ('reference', str(axes['candidates'][0]), axes['reference_rows'][0]),
            ('query', str(axes['question_ids'][0]), axes['question_game_rows'][0]),
        ):
            records = []
            for i in indices[indices >= 0][:3]:
                key = str(axes['game_keys'][i])
                game_id, color = key.split(':')
                item, slot, file, row, column = index.db.execute(
                    """SELECT m.item_id,m.slot,g.source_file,g.source_row,g.source_col
                       FROM memberships m JOIN games g USING(game_id)
                       WHERE m.dataset='official' AND m.pool=? AND m.role=?
                         AND m.game_id=? AND m.color=?""",
                    (pool, role, game_id, color)).fetchone()
                record = (dict(candidate_id=owner, reference_game_id=item) if role == 'reference'
                          else dict(question_id=owner, slot=slot))
                records.append(dict(**record, game_key=key, color=color,
                                    source_file=file, source_row=row, source_column=column))
            report[role + '_example'] = records
    return report


def original_feature_example(pool, features_dir=FEATURES_DIR, data_root=PROJECT_ROOT):
    """Preview the three native game vectors and the canonical opening of one query.

    Read the first official query perspective of a 100-reference pool through the
    archived aggregate reader. The vector preview is its first four components;
    the opening preview is the first four own moves, in canonical SGF coordinates.
    This reads one indexed view and its source SGF; it fits no model.
    """
    from contextlib import closing
    from types import SimpleNamespace

    from ..features.extract import FeatureReader
    from ..features.index import sgf_sha256
    from ..modeling.bayesian_matching import canonical_opening
    from ..preprocessing.official import load_sgfs
    from .legacy import FrozenOriginalPool

    if pool not in ('pub','priv'):
        raise ValueError('Original-format game aggregates require pub or priv')
    row = pool_inputs(pool, features_dir)['query_example'][0]
    gid, color = row['game_key'].split(':')
    blocks = ['EL_all', 'M_all', 'MS']
    with closing(FeatureReader(FrozenOriginalPool.extractor, features_dir, read_only=True)) as reader:
        data, = reader.get([(int(gid), color)], blocks)
        digest, = reader.index.db.execute(
            'SELECT sgf_sha256 FROM games WHERE game_id=?', (gid,)).fetchone()
    raw, = load_sgfs(Path(data_root), [SimpleNamespace(source_file=row['source_file'],
                      source_row=row['source_row'], source_col=row['source_column'])]).values()
    if sgf_sha256(raw) != digest:
        raise ValueError(f"Official SGF differs for {pool}/{gid}")
    opening = canonical_opening(raw)
    result = [
        dict(branch=block, length=data[block].shape[1], dtype=str(data[block].dtype),
             preview=[round(float(value), 5) for value in data[block][0,:4]])
        for block in blocks
    ]
    result.append(dict(branch='opening', length=len(opening), dtype='SGF',
                       preview=['pass' if p == 361 else chr(97 + p % 19) + chr(97 + p // 19)
                                for p in opening[:4]]))
    return [dict(question_id=row['question_id'], game_key=row['game_key'], **r) for r in result]


def query_moves_example(query_view, data_root=PROJECT_ROOT):
    """Link one official query slot to its SGF and the target player's first moves.

    Accept a query record produced by pool_inputs. Read the indexed CSV slot,
    then use the extractor's SGF parser and zero-based move indices. Return the
    SGF prefix, game counts and up to eight moves for a human-readable example.
    SGF coordinates follow the file's original orientation, before any opening
    symmetry. This example reads no inferred identity or candidate score.
    """
    from types import SimpleNamespace
    from ..features.katago import parse_moves, own_turns, PASS
    from ..preprocessing.official import load_sgfs

    view = SimpleNamespace(source_file=query_view['source_file'], source_row=query_view['source_row'],
                           source_col=query_view['source_column'])
    sgf, = load_sgfs(Path(data_root), [view]).values()
    moves = parse_moves(sgf)
    own = own_turns(sgf, query_view['color'])
    feature_row = {ply: i for i, ply in enumerate(own)}
    example = []
    for ply, (color, point) in enumerate(moves[:8]):
        coordinate = 'pass' if point == PASS else chr(97 + point % 19) + chr(97 + point // 19)
        example.append({'棋譜手數': ply + 1, '棋色': color, 'SGF 座標': coordinate,
                        '己方序列列號（從 0 起）': str(feature_row[ply]) if ply in feature_row else '—'})
    return dict(first_moves=example, total_moves=len(moves), own_moves=len(own),
                sgf_excerpt=sgf[:100], color=query_view['color'], question=query_view['question_id'])


def final_example(run_dir, pool, question_id=None):
    """Return five final choices, their scores and their unconstrained score ranks.

    Read only this pool's final_scores.npz. Default to its first question ID;
    passing an explicit ID selects it on the stored question axis. Rank follows
    the same submitted-column indices as the CSV writer, including any capacity
    adjustment. Score rank shows where the candidate stood before that constraint.
    No raw CSV rankings or reference predictions are used.
    """
    with np.load(Path(run_dir) / pool / 'final_scores.npz', allow_pickle=False) as data:
        questions = data['question_ids'].tolist()
        i = 0 if question_id is None else questions.index(question_id)
        scores, candidates = data['scores'], data['candidates']
        top = ranking_indices(scores, data['top5'] if 'top5' in data else None)[i]
        order = np.argsort(-scores[i], kind='stable')
        score_ranks = np.empty_like(order)
        score_ranks[order] = np.arange(1, len(order) + 1)
        return [dict(pool=pool, question_id=questions[i], query_games=int(data['num_games'][i]),
                     rank=rank, candidate_id=str(candidates[column]), score=float(scores[i, column]),
                     score_rank=int(score_ranks[column])) for rank, column in enumerate(top, start=1)]
