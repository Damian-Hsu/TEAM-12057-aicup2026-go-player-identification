"""Frozen source-statistical matching mathematics."""
from __future__ import annotations
from collections.abc import Sequence
import numpy as np
from . import lda
SYSTEMS = {'EL': (1.0, 0.12), 'MS': (1.0, 0.12), 'M': (0.5, 0.25)}
SYSTEMS_ALLMOVES = {'EL_all': (1.0, 4.0), 'M_all': (0.5, 4.0), 'MS': (1.0, 0.12)}
TRAIN_FEATURE = {'EL': 'EL', 'MS': 'MS', 'M': 'M', 'EL_all': 'EL_all', 'M_all': 'M_all'}
K = 128
BLOCK = 8192

def game_features(v: np.ndarray) -> dict[str, np.ndarray]:
    v = np.asarray(v, np.float64)
    m = v.mean(1)
    return {'EL': np.concatenate([v[:, :8].mean(1), v[:, 8:].mean(1)], 1).astype(np.float32), 'MS': np.concatenate([m, v.std(1)], 1).astype(np.float32), 'M': m.astype(np.float32)}

def zscore(s: np.ndarray) -> np.ndarray:
    return (s - s.mean(1, keepdims=True)) / s.std(1, keepdims=True)

def rank_pool(train_parts: dict[str, Sequence[tuple]], train_stats: dict[str, tuple[np.ndarray, np.ndarray]], cand_feats: dict[str, np.ndarray], cand_labels: np.ndarray, cand_ids: np.ndarray, query_feats: Sequence[dict[str, np.ndarray]], n_q: np.ndarray, systems: dict[str, tuple[float, float]] | None=None) -> np.ndarray:
    counts = np.array([(cand_labels == c).sum() for c in cand_ids])
    if not len(counts) or counts.min() < 1 or (not np.all(counts == counts[0])):
        raise ValueError('rank_pool requires equal nonzero candidate game counts')
    total = 0.0
    for s, (weight, bscale) in (systems or SYSTEMS).items():
        t = TRAIN_FEATURE[s]
        mu, sd = train_stats[t]
        sw, sb = lda.scatter_parts([*train_parts[t], (cand_feats[s], cand_labels)], mu, sd)
        w, lam = lda.fit(sw, sb, K)
        del sw, sb
        proj = (np.asarray(cand_feats[s], np.float64) - mu) / sd @ w
        cand = np.stack([proj[cand_labels == c].mean(0) for c in cand_ids])
        queries = np.stack([((np.asarray(qf[s], np.float64) - mu) / sd @ w).mean(0) for qf in query_feats])
        total = total + weight * zscore(lda.plda_scores(cand, int(counts[0]), queries, n_q, lam * bscale))
    return total
OPENING_LENGTHS = (2, 3, 4, 5, 6, 8, 10, 15)
OPENING_CANON = 20
OPENING_MOVES = 30
OPENING_WEIGHT = 0.3
OPENING_WEIGHT_ALLMOVES = 0.2
_SYM = [lambda x, y: (x, y), lambda x, y: (18 - y, x), lambda x, y: (18 - x, 18 - y), lambda x, y: (y, 18 - x), lambda x, y: (18 - x, y), lambda x, y: (x, 18 - y), lambda x, y: (y, x), lambda x, y: (18 - y, 18 - x)]

def canonical_opening(sgf: str, color: str='B') -> tuple[int, ...]:
    from .teacher import parse_moves
    if color not in ('B', 'W'):
        raise ValueError(f'invalid player color: {color}')
    parsed = parse_moves(sgf)[:OPENING_MOVES]
    moves = [m for _, m in parsed]
    best = None
    for f in _SYM:
        t = tuple((361 if m == 361 else (lambda p: p[1] * 19 + p[0])(f(m % 19, m // 19)) for m in moves))
        if best is None or t[:OPENING_CANON] < best[:OPENING_CANON]:
            best = t
    return tuple((m for m, (c, _) in zip(best or (), parsed) if c == color))

def _prefixes(seq: tuple[int, ...]):
    return [(n, seq[:n]) for n in OPENING_LENGTHS if len(seq) >= n]

def opening_scores(cand_openings: Sequence[Sequence[tuple[int, ...]]], query_openings: Sequence[Sequence[tuple[int, ...]]]) -> np.ndarray:
    from collections import defaultdict
    have = defaultdict(set)
    for ci, games in enumerate(cand_openings):
        for seq in games:
            for key in _prefixes(seq):
                have[key].add(ci)
    n_c = len(cand_openings)
    idf = {k: np.log(n_c / (1 + len(v))) for k, v in have.items()}
    out = np.zeros((len(query_openings), n_c))
    for qi, games in enumerate(query_openings):
        for seq in games:
            for key in _prefixes(seq):
                if key in have:
                    out[qi, list(have[key])] += idf[key]
        out[qi] /= len(games)
    return out

def add_opening(fused: np.ndarray, opening: np.ndarray, weight: float=OPENING_WEIGHT) -> np.ndarray:
    centered = opening - opening.mean(1, keepdims=True)
    scale = centered.std()
    return fused + weight * centered / scale if scale > 0 else fused.copy()
BALANCE_TEMP = 0.5
BALANCE_STRENGTH = 0.5

def sinkhorn_log(s: np.ndarray, temp: float=BALANCE_TEMP, iters: int=200) -> np.ndarray:
    logk = (s - s.max()) / temp
    log_u, log_v = (np.zeros(len(s)), np.zeros(s.shape[1]))
    for _ in range(iters):
        log_u = -np.logaddexp.reduce(logk + log_v[None, :], axis=1)
        log_v = -np.logaddexp.reduce(logk + log_u[:, None], axis=0)
    return logk + log_u[:, None] + log_v[None, :]

def balance(s: np.ndarray) -> np.ndarray:
    return (1 - BALANCE_STRENGTH) * zscore(s) + BALANCE_STRENGTH * zscore(sinkhorn_log(s))

def openings_for_rows(parquet, rows, batch_rows: int=50000) -> dict[int, tuple[int, ...]]:
    import pyarrow.parquet as pq
    wanted = np.sort(np.unique(np.asarray(rows, np.int64)))
    out, start = ({}, 0)
    for batch in pq.ParquetFile(parquet).iter_batches(batch_size=batch_rows, columns=['sgf_content']):
        stop = start + batch.num_rows
        lo, hi = np.searchsorted(wanted, [start, stop])
        if hi > lo:
            col = batch.column(0)
            for r in wanted[lo:hi]:
                out[int(r)] = canonical_opening(col[int(r) - start].as_py())
        start = stop
    return out

def allmoves_features(bin_sum, bin_count: np.ndarray, block: int=4096) -> dict[str, np.ndarray]:
    own = bin_count.sum(1)
    cum = np.cumsum(bin_count, 1)
    median_bin = (cum >= (own / 2)[:, None]).argmax(1)
    early = np.arange(bin_count.shape[1])[None, :] <= median_bin[:, None]
    e_cnt = (bin_count * early).sum(1)
    l_cnt = np.maximum((bin_count * ~early).sum(1), 1)
    m = np.empty((len(own), 768), np.float32)
    el = np.empty((len(own), 1536), np.float32)
    for a in range(0, len(own), block):
        b = np.asarray(bin_sum[a:a + block], np.float64)
        e = early[a:a + block, :, None]
        m[a:a + block] = b.sum(1) / own[a:a + block, None]
        el[a:a + block, :768] = (b * e).sum(1) / e_cnt[a:a + block, None]
        el[a:a + block, 768:] = (b * ~e).sum(1) / l_cnt[a:a + block, None]
    return {'EL_all': el, 'M_all': m}
