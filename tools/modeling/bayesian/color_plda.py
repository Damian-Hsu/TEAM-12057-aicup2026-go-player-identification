"""Frozen source-statistical matching mathematics."""
from __future__ import annotations
import numpy as np
from . import lda

def white_shift(candidates: np.ndarray, white: np.ndarray) -> np.ndarray:
    shifts = [x[w].mean(0) - x[~w].mean(0) for x, w in zip(candidates, white) if w.any() and (~w).any()]
    return np.mean(shifts, axis=0) if shifts else np.zeros(candidates.shape[-1])

def scores(candidates: np.ndarray, cand_white: np.ndarray, queries: list[np.ndarray], query_white: list[np.ndarray], b: np.ndarray, rho: float) -> np.ndarray:
    if not 0 <= rho <= 1 or np.any(b <= 0):
        raise ValueError('rho must be in [0,1] and prior variances positive')
    if candidates.shape[:2] != cand_white.shape or len(queries) != len(query_white):
        raise ValueError('color perspective arrays do not match games')
    if rho == 1:
        return lda.plda_scores(candidates.mean(1), candidates.shape[1], np.stack([q.mean(0) for q in queries]), np.array([len(q) for q in queries]), b)
    nw = cand_white.sum(1)[:, None]
    nb = candidates.shape[1] - nw
    sum_w = (candidates * cand_white[..., None]).sum(1)
    sum_b = (candidates * (~cand_white)[..., None]).sum(1)
    precision = 1 / (b * (1 - rho * rho))
    aa = precision[None, :] + nb
    dd = precision[None, :] + nw
    cc = -rho * precision[None, :]
    determinant = precision[None, :] / b[None, :] + precision[None, :] * (nb + nw) + nb * nw
    vbb = dd / determinant
    vww = aa / determinant
    vbw = -cc / determinant
    mb = vbb * sum_b + vbw * sum_w
    mw = vbw * sum_b + vww * sum_w
    out = np.empty((len(queries), len(candidates)), np.float64)
    for i, (q, w) in enumerate(zip(queries, query_white)):
        if len(q) != len(w) or not len(q):
            raise ValueError('invalid query color array')
        nwhite = int(w.sum())
        nblack = len(q) - nwhite
        if not nwhite:
            variance = vbb + 1 / nblack
            delta = q.mean(0) - mb
            out[i] = -0.5 * (delta * delta / variance + np.log(variance)).sum(1)
        elif not nblack:
            variance = vww + 1 / nwhite
            delta = q.mean(0) - mw
            out[i] = -0.5 * (delta * delta / variance + np.log(variance)).sum(1)
        else:
            aa = vbb + 1 / nblack
            dd = vww + 1 / nwhite
            det = aa * dd - vbw * vbw
            db = q[~w].mean(0) - mb
            dw = q[w].mean(0) - mw
            quadratic = (dd * db * db + aa * dw * dw - 2 * vbw * db * dw) / det
            out[i] = -0.5 * (quadratic + np.log(det)).sum(1)
    if not np.isfinite(out).all():
        raise ValueError('invalid colored posterior density')
    return out
