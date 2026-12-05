"""Frozen source-parameter statistical matching mathematics."""
import numpy as np
from .quality_profile import profile, pair_features

def game_bank(logp_sequences, ply_sequences):
    if len(logp_sequences) != len(ply_sequences) or not len(logp_sequences):
        raise ValueError('Misaligned nonempty game sequences')
    values = []
    counts = []
    for lp, ply in zip(logp_sequences, ply_sequences):
        lp = np.asarray(lp)
        ply = np.asarray(ply)
        if lp.ndim != 1 or ply.ndim != 1 or len(lp) != len(ply) or (not len(lp)):
            raise ValueError('Invalid policy/ply game channels')
        if not np.isfinite(lp).all() or not np.isfinite(ply).all() or lp.max() > 0.001 or (np.diff(ply) <= 0).any():
            raise ValueError('Invalid logp or original SGF ply order')
        v, n = profile(lp, ply)
        values.append(v)
        counts.append(n)
    return (np.asarray(values, dtype=np.float64), np.asarray(counts, dtype=np.int64))

def quality_pairs(values, counts, colours, reference_rows, query_rows, game_normalizer, pair_normalizer):
    values = np.asarray(values)
    counts = np.asarray(counts)
    colours = np.asarray(colours)
    refs = np.asarray(reference_rows)
    if values.ndim != 2 or values.shape[1] != 48 or counts.shape != (len(values), 5) or (colours.shape != (len(values),)):
        raise ValueError('Misaligned game bank')
    if not np.isfinite(values).all() or (counts < 0).any() or (not np.isin(colours, [0, 1]).all()):
        raise ValueError('Invalid bank values or B/W coding')
    if refs.ndim != 2 or refs.shape[1] != 10 or refs.dtype.kind not in 'iu' or (refs < 0).any() or (refs >= len(values)).any():
        raise ValueError('Need pool-local R10 indices')
    qs = [np.asarray(q, dtype=np.int64) for q in query_rows]
    for q in qs:
        if q.ndim != 1 or len(q) not in (1, 2, 3, 5) or (q < 0).any() or (q >= len(values)).any() or (len(np.unique(q)) != len(q)):
            raise ValueError('Invalid Q game rows')
        if np.intersect1d(q, refs).size:
            raise ValueError('Reference/query row overlap')
    gm = np.asarray(game_normalizer['mean'])
    gs = np.asarray(game_normalizer['sd'])
    pm = np.asarray(pair_normalizer['mean'])
    ps = np.asarray(pair_normalizer['sd'])
    if gm.shape != (2, 48) or gs.shape != (2, 48) or pm.shape != (58,) or (ps.shape != (58,)) or (gs <= 0).any() or (ps <= 0).any():
        raise ValueError('Missing frozen source normalizers')
    raw, observed = pair_features(values, counts, colours, refs, qs, gm, gs, True)
    result = np.where(observed, np.clip((raw - pm) / ps, -8, 8), 0).astype(np.float32)
    if not np.isfinite(result).all() or result[~observed].any():
        raise ValueError('Invalid normalized features or missingness leak')
    return (result, observed)
