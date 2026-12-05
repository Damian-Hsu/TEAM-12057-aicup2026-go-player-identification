"""The current default ranking method, shared by evaluation and official prediction.

Game features from the 16 sampled positions (sorted by move number):
- EL: [mean of positions 1-8, mean of positions 9-16]          (1536-d)
- MS: [mean of all 16, per-dimension std over the 16]           (1536-d)
- M:  mean of all 16                                            (768-d)
Each system: standardize with training statistics -> LDA-128 fitted on
training black games plus the pool's candidate games -> set means -> PLDA log
density with b = bscale * lambda. Fusion: sum of per-query z-scored densities
with weights EL 1, MS 1, M 0.5 (research/2026-10-25_20-20-40_score_fusion.md).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from . import lda_plda as lda

SYSTEMS = {"EL": (1.0, 0.12), "MS": (1.0, 0.12), "M": (0.5, 0.25)}  # name -> (fusion weight, bscale)
# All-moves variant V1 (research/2026-10-26_00-16-01_allmoves_pilot_and_method.md): early-late and mean
# over every own move, plus the 16-sample mean+std system. Training features stay on 16 samples.
# EL_all / M_all are now fitted on all-moves training features (data/cache/encoded_allmoves/train) with
# bscale 4: internal full +0.0056, dev full +0.0017 (research/2026-10-26_09-20-00_alltrain_lda.md).
SYSTEMS_ALLMOVES = {"EL_all": (1.0, 4.0), "M_all": (0.5, 4.0), "MS": (1.0, 0.12)}
TRAIN_FEATURE = {"EL": "EL", "MS": "MS", "M": "M", "EL_all": "EL_all", "M_all": "M_all"}  # system -> training set
K = 128
BLOCK = 8192


def game_features(v: np.ndarray) -> dict[str, np.ndarray]:
    """v: (n, 16, 768) positions in move order -> {system: (n, d) float32}."""
    v = np.asarray(v, np.float64)
    m = v.mean(1)
    return {"EL": np.concatenate([v[:, :8].mean(1), v[:, 8:].mean(1)], 1).astype(np.float32),
            "MS": np.concatenate([m, v.std(1)], 1).astype(np.float32),
            "M": m.astype(np.float32)}


def zscore(s: np.ndarray) -> np.ndarray:
    return (s - s.mean(1, keepdims=True)) / s.std(1, keepdims=True)


def rank_pool(train_parts: dict[str, Sequence[tuple]], train_stats: dict[str, tuple[np.ndarray, np.ndarray]],
              cand_feats: dict[str, np.ndarray], cand_labels: np.ndarray, cand_ids: np.ndarray,
              query_feats: Sequence[dict[str, np.ndarray]], n_q: np.ndarray,
              systems: dict[str, tuple[float, float]] | None = None) -> np.ndarray:
    """Fused scores `(Q, C)` for one pool.

    train_parts[t]: list of (rows, labels) training sources for training feature set t = TRAIN_FEATURE[s]
    (arrays or memmaps of raw features); train_stats[t]: (mu, sd) for standardization.
    systems: name -> (fusion weight, bscale); SYSTEMS by default, SYSTEMS_ALLMOVES for all-moves inputs.
    cand_feats[s]: (n_cand_games, d) raw features with labels `cand_labels`; candidates are ordered as `cand_ids`.
    query_feats: per question {s: (n_games, d)}.
    """
    total = 0.0
    for s, (weight, bscale) in (systems or SYSTEMS).items():
        t = TRAIN_FEATURE[s]
        mu, sd = train_stats[t]
        sw, sb = lda.scatter_parts([*train_parts[t], (cand_feats[s], cand_labels)], mu, sd)
        w, lam = lda.fit(sw, sb, K)
        del sw, sb
        proj = ((np.asarray(cand_feats[s], np.float64) - mu) / sd) @ w
        cand = np.stack([proj[cand_labels == c].mean(0) for c in cand_ids])
        queries = np.stack([(((np.asarray(qf[s], np.float64) - mu) / sd) @ w).mean(0) for qf in query_feats])
        total = total + weight * zscore(lda.plda_scores(cand, 100, queries, n_q, lam * bscale))
    return total


# Opening repertoire (research/2026-10-25_20-39-09_opening_repertoire_fusion.md, own-move
# version in research/2026-10-25_21-01-25_opening_own_moves.md): prefixes of the player's own
# (black) moves in a canonical board orientation, idf-weighted over the pool's candidates,
# added to the fused scores with weight OPENING_WEIGHT after centering per query and
# scaling by one pool-wide std. The canonical orientation uses the full sequence's first
# OPENING_CANON moves; prefix lengths count own moves.
OPENING_LENGTHS = (2, 3, 4, 5, 6, 8, 10, 15)
OPENING_CANON = 20
OPENING_MOVES = 30
OPENING_WEIGHT = 0.3
# With the stronger all-moves systems (V1) a lighter opening weight is better: chosen on internal full,
# confirmed on dev full +0.0049 [0.0023, 0.0079] (research/2026-10-26_01-41-00_v1_opening_retune.md).
OPENING_WEIGHT_ALLMOVES = 0.2
_SYM = [lambda x, y: (x, y), lambda x, y: (18 - y, x), lambda x, y: (18 - x, 18 - y), lambda x, y: (y, 18 - x),
        lambda x, y: (18 - x, y), lambda x, y: (x, 18 - y), lambda x, y: (y, x), lambda x, y: (18 - y, 18 - x)]


def canonical_opening(sgf: str) -> tuple[int, ...]:
    """The player's own moves among the first OPENING_MOVES, in the orientation minimizing the first
    OPENING_CANON moves of the full sequence (black moves first in every competition game)."""
    from ..features.katago import parse_moves
    moves = [m for _, m in parse_moves(sgf)[:OPENING_MOVES]]
    best = None
    for f in _SYM:
        t = tuple(361 if m == 361 else (lambda p: p[1] * 19 + p[0])(f(m % 19, m // 19)) for m in moves)
        if best is None or t[:OPENING_CANON] < best[:OPENING_CANON]:
            best = t
    return best[0::2]


def _prefixes(seq: tuple[int, ...]):
    return [(n, seq[:n]) for n in OPENING_LENGTHS if len(seq) >= n]


def opening_scores(cand_openings: Sequence[Sequence[tuple[int, ...]]],
                   query_openings: Sequence[Sequence[tuple[int, ...]]]) -> np.ndarray:
    """Raw opening scores `(Q, C)`; cand_openings[c] lists candidate c's canonical openings."""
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


def add_opening(fused: np.ndarray, opening: np.ndarray, weight: float = OPENING_WEIGHT) -> np.ndarray:
    centered = opening - opening.mean(1, keepdims=True)
    return fused + weight * centered / centered.std()


# Soft pool balancing (research/2026-10-25_21-31-00_sinkhorn_balance.md): blend the scores with
# Sinkhorn-normalized log assignment probabilities (unit row and column sums). Strength 0.5 keeps
# random (non one-to-one) question sets within noise of the unbalanced scores.
BALANCE_TEMP = 0.5
BALANCE_STRENGTH = 0.5


def sinkhorn_log(s: np.ndarray, temp: float = BALANCE_TEMP, iters: int = 200) -> np.ndarray:
    logk = (s - s.max()) / temp
    log_u, log_v = np.zeros(len(s)), np.zeros(s.shape[1])
    for _ in range(iters):
        log_u = -np.logaddexp.reduce(logk + log_v[None, :], axis=1)
        log_v = -np.logaddexp.reduce(logk + log_u[:, None], axis=0)
    return logk + log_u[:, None] + log_v[None, :]


def balance(s: np.ndarray) -> np.ndarray:
    return (1 - BALANCE_STRENGTH) * zscore(s) + BALANCE_STRENGTH * zscore(sinkhorn_log(s))


def openings_for_rows(parquet, rows, batch_rows: int = 50_000) -> dict[int, tuple[int, ...]]:
    """Canonical openings of training-parquet rows, reading the SGF column in batches.

    Reading the whole `sgf_content` column of the 1M-game parquet costs ~3 GB of
    anonymous memory (it OOM-killed the test-pool evaluation under a 5 GB cap).
    """
    import pyarrow.parquet as pq
    wanted = np.sort(np.unique(np.asarray(rows, np.int64)))
    out, start = {}, 0
    for batch in pq.ParquetFile(parquet).iter_batches(batch_size=batch_rows, columns=["sgf_content"]):
        stop = start + batch.num_rows
        lo, hi = np.searchsorted(wanted, [start, stop])
        if hi > lo:
            col = batch.column(0)
            for r in wanted[lo:hi]:
                out[int(r)] = canonical_opening(col[int(r) - start].as_py())
        start = stop
    return out


def allmoves_features(bin_sum, bin_count: np.ndarray, block: int = 4096) -> dict[str, np.ndarray]:
    """EL_all and M_all from 40-move bin sums, block-wise (same definition as scripts/eval_allmoves.py).

    M_all: mean over every own move. EL_all: [early mean, late mean] split at the bin holding the
    game's median own move (that bin joins the early half).
    """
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
    return {"EL_all": el, "M_all": m}
