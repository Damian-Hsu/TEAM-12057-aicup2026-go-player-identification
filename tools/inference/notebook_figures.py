"""Read-only SVG figures from the same per-pool artifacts used in the notebook."""

from html import escape
from math import ceil, floor
from pathlib import Path

import numpy as np

from ..notebook_display import NotebookSVG


INK, MUTED, TEAL, GRID = '#172c37', '#435966', '#08695e', '#ced9dd'
POOL_NAMES = {'pub': 'Public1', 'priv': 'Private1', 'pub2': 'Public2', 'priv2': 'Private2'}


def _text(x, y, value, *, size=14, color=INK, anchor='start', weight=400):
    return (f'<text x="{x}" y="{y}" text-anchor="{anchor}" fill="{color}" '
            f'font-size="{size}" font-weight="{weight}">{escape(str(value))}</text>')


def _line(x1, y1, x2, y2, color=GRID, width=1):
    return (f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" '
            f'stroke="{color}" stroke-width="{width}"/>')


def _figure(title, subtitle, marks, caption, height):
    return NotebookSVG(f'<svg xmlns="http://www.w3.org/2000/svg" width="780" height="{height}" '
               f'viewBox="0 0 780 {height}" style="max-width:100%;height:auto" role="img">'
               f'<title>{escape(title)}</title><desc>{escape(subtitle + "。" + caption)}</desc>'
               '<rect width="100%" height="100%" fill="#fff"/>'
               '<g font-family="system-ui, Microsoft JhengHei, sans-serif">'
               + _text(20, 29, title, size=20, weight=700)
               + _text(20, 54, subtitle, color=MUTED)
               + ''.join(marks) + _text(20, height - 15, caption, weight=600) + '</g></svg>')


def original_scores_figure(pool_dir, question_id=None):
    """Plot the top six post-Sinkhorn row z-scores of one original-format question."""
    root = Path(pool_dir)
    with np.load(root / 'final_scores.npz', allow_pickle=False) as data:
        ids = data['question_ids'].tolist()
        row = 0 if question_id is None else ids.index(question_id)
        scores, candidates = data['scores'][row], data['candidates']
        depth = int(data['num_games'][row])
    cols = np.argsort(-scores, kind='stable')[:6]
    low = min(0, floor(scores[cols[-1]]))
    high = max(1, ceil(scores[cols[0]]))

    def x(score):
        return 200 + (score - low) / (high - low) * 475

    marks = [_text(20, 88, '名次與候選棋手', color=MUTED),
             _text(200, 88, '最終分數（本題候選間的標準差單位）', color=MUTED)]
    for tick in range(low, high + 1, max(1, ceil((high - low) / 6))):
        marks.extend([_line(x(tick), 98, x(tick), 299),
                      _text(x(tick), 319, tick, anchor='middle', color=MUTED)])
    for rank, col in enumerate(cols, 1):
        y = 118 + 34 * (rank - 1)
        color = TEAL if rank <= 5 else MUTED
        marks.extend([_text(20, y + 5, f'{rank}　{candidates[col]}', color=color),
                      _line(x(0), y, x(scores[col]), y, color, 5),
                      _text(x(scores[col]) + 9, y + 5, f'{scores[col]:.3f}', color=color)])
    marks.append(_line(20, 270, 752, 270))
    subtitle = f'{POOL_NAMES[root.name]}　{ids[row]}　查詢 {depth} 盤　全池 {len(candidates)} 位候選，顯示前 6 名'
    gap = scores[cols[4]] - scores[cols[5]]
    caption = f'第五名 {candidates[cols[4]]} 領先第六名 {candidates[cols[5]]} {gap:.3f} 個標準差。'
    return _figure('第五名入選、第六名落選，兩人的分數相距多少？', subtitle, marks, caption, 358)


def shortlist_figure(pool_dir, question_id=None):
    """Count exclusive ID intersections of the three actual Top-100 matching lists."""
    root = Path(pool_dir)
    with np.load(root / 'banks/inference_inputs.npz', allow_pickle=False) as bank:
        ids = bank['question_ids'].tolist()
        row = 0 if question_id is None else ids.index(question_id)
        qid, candidates, depth = ids[row], bank['candidates'], int(bank['num_games'][row])
        retrieval = set(candidates[bank['shortlist'][row]])
    with np.load(root / 'reference_moves.npz', allow_pickle=False) as moves:
        row = moves['question_ids'].tolist().index(qid)
        cnn = set(moves['candidates'][moves['reference_move_shortlist'][row]])
    with np.load(root / 'evidence/components.npz', allow_pickle=False) as components:
        row = components['question_ids'].tolist().index(qid)
        # nn_scores assigns every unscored candidate min(scored z-scores) - 1.
        values = components['moveset'][row]
        stats = set(components['candidates'][values > values.min()])

    union = cnn | stats | retrieval
    groups = {}
    for player in sorted(union):
        key = (player in cnn, player in stats, player in retrieval)
        groups.setdefault(key, []).append(player)
    marks = [_text(x, 93, name, anchor='middle', color=MUTED) for x, name in
             zip((65, 146, 227), ('標準 CNN', '統計近鄰', '獨立檢索'), strict=True)]
    marks.extend([_text(302, 93, '候選人數（人）', color=MUTED),
                  _text(598, 93, '棋手範例（依 ID 取首位）', color=MUTED)])
    keys = [(1, 1, 1), (1, 1, 0), (1, 0, 1), (0, 1, 1), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
    for tick in range(0, 101, 25):
        x = 302 + 2.4 * tick
        marks.extend([_line(x, 105, x, 330), _text(x, 350, tick, anchor='middle', color=MUTED)])
    for i, key in enumerate(keys):
        players = groups.get(key, [])
        y = 121 + 33 * i
        for x, present in zip((65, 146, 227), key, strict=True):
            fill = TEAL if present else '#fff'
            marks.append(f'<circle cx="{x}" cy="{y}" r="5" fill="{fill}" stroke="{MUTED}"/>')
        width = 2.4 * len(players)
        marks.extend([f'<rect x="302" y="{y-5}" width="{width}" height="10" fill="{TEAL}"/>',
                      _text(310 + width, y + 5, len(players)),
                      _text(598, y + 5, players[0] if players else '—')])
    subtitle = f'{POOL_NAMES[root.name]}　{qid}　查詢 {depth} 盤　全池 {len(candidates)} 人，每份名單 100 人'
    caption = f'實心點代表入選。三份名單共涵蓋 {len(union)} 人，其中 {len(cnn & stats & retrieval)} 人三路皆入選。'
    return _figure('三路著手比對各自分派了哪些棋手？', subtitle, marks, caption, 390)


def capacity_figure(pool_dir, question_id=None):
    """Trace the submitted five IDs back to their unconstrained score ranks."""
    root = Path(pool_dir)
    with np.load(root / 'final_scores.npz', allow_pickle=False) as data:
        ids, candidates = data['question_ids'].tolist(), data['candidates']
        scores, submitted = data['scores'], data['top5']
        changed = np.flatnonzero(scores.argmax(axis=1) != submitted[:, 0])
        if question_id is None:
            row = int(changed[0]) if len(changed) else 0
        else:
            row = ids.index(question_id)
        depth = int(data['num_games'][row])
    order = np.argsort(-scores[row], kind='stable')
    final = submitted[row]
    prior_ranks = np.argsort(order)[final] + 1
    # The left side includes the former fifth if the assigned first was outside the top five.
    left_ranks = sorted(set(range(1, 6)) | set(prior_ranks.tolist()))
    left_y = {rank: 122 + i * 33 for i, rank in enumerate(left_ranks)}
    marks = [_text(24, 89, '集成分數名次 · 棋手 ID', color=MUTED),
             _text(502, 89, '提交名次 · 棋手 ID', color=MUTED)]
    for rank, y in left_y.items():
        marks.append(_text(24, y + 5, f'{rank}　{candidates[order[rank-1]]}'))
    for after, (before, col) in enumerate(zip(prior_ranks, final, strict=True), 1):
        y = 122 + (after - 1) * 33
        color = TEAL if after == 1 else '#657987'
        marks.extend([_line(177, left_y[before], 479, y, color, 4 if after == 1 else 1.5),
                      _text(502, y + 5, f'{after}　{candidates[col]}', color=color,
                            weight=700 if after == 1 else 400)])
    subtitle = f'{POOL_NAMES[root.name]}　{ids[row]}　查詢 {depth} 盤　{len(candidates)} 人競逐 5 席，每人全池最多兩次第一名'
    winner = candidates[final[0]]
    movement = f'{winner} 由第 {prior_ranks[0]} 名升至第一名' if prior_ranks[0] != 1 else f'{winner} 維持第一名'
    caption = f'本題 {movement}。全池 {len(ids)} 題中，共 {len(changed)} 題更換第一名。'
    return _figure('容量分派如何決定第一名？', subtitle, marks, caption, max(left_y.values()) + 55)
