"""Frozen source-statistical matching mathematics."""
from __future__ import annotations
import numpy as np
SHRINK = 0.001
BLOCK = 8192

def scatter(z: np.ndarray, labels: np.ndarray, *, block: int=BLOCK) -> tuple[np.ndarray, np.ndarray]:
    _, inv = np.unique(labels, return_inverse=True)
    counts = np.bincount(inv).astype(np.float64)
    d = z.shape[1]
    sums = np.zeros((len(counts), d))
    for a in range(0, len(z), block):
        np.add.at(sums, inv[a:a + block], z[a:a + block].astype(np.float64))
    means = sums / counts[:, None]
    sw = np.zeros((d, d))
    for a in range(0, len(z), block):
        r = z[a:a + block].astype(np.float64) - means[inv[a:a + block]]
        sw += r.T @ r
    sw /= len(z) - len(counts)
    centered = (means - sums.sum(0) / counts.sum()) * np.sqrt(counts)[:, None]
    sb = centered.T @ centered / counts.sum()
    return (sw, sb)

def fit(sw: np.ndarray, sb: np.ndarray, k: int, shrink: float=SHRINK) -> tuple[np.ndarray, np.ndarray]:
    ridge = shrink * np.trace(sw) / len(sw)
    sw = sw + ridge * np.eye(len(sw))
    evals, evecs = np.linalg.eigh(sw)
    floor = ridge * (1 - 1e-09)
    if evals.min() < floor:
        import warnings
        warnings.warn(f'Sw not positive definite enough: {int((evals < floor).sum())} eigenvalues floored (min {evals.min():.3g})', RuntimeWarning, stacklevel=2)
        evals = np.maximum(evals, floor)
    whiten = evecs * evals ** (-0.5) @ evecs.T
    lam, u = np.linalg.eigh(whiten @ sb @ whiten)
    order = np.argsort(lam)[::-1][:k]
    return (whiten @ u[:, order], lam[order])

def plda_scores(cand: np.ndarray, n_c: float, queries: np.ndarray, n_q: np.ndarray, b: np.ndarray) -> np.ndarray:
    s = 1.0 / (1.0 / b + n_c)
    post = cand * (s * n_c)
    var = s[None, :] + 1.0 / n_q[:, None]
    w = 1.0 / var
    return -0.5 * ((queries ** 2 * w).sum(1)[:, None] - 2 * (queries * w) @ post.T + w @ (post ** 2).T) - 0.5 * np.log(var).sum(1)[:, None]

def scatter_parts(parts, mu: np.ndarray, sd: np.ndarray, *, block: int=BLOCK) -> tuple[np.ndarray, np.ndarray]:
    labels = np.concatenate([np.asarray(y) for _, y in parts])
    classes, inv = np.unique(labels, return_inverse=True)
    counts = np.bincount(inv).astype(np.float64)
    d = len(mu)
    sums = np.zeros((len(classes), d))
    offsets = np.cumsum([0] + [len(y) for _, y in parts])
    for (x, _), off in zip(parts, offsets):
        for a in range(0, len(x), block):
            z = (np.asarray(x[a:a + block], np.float64) - mu) / sd
            np.add.at(sums, inv[off + a:off + a + len(z)], z)
    means = sums / counts[:, None]
    sw = np.zeros((d, d))
    for (x, _), off in zip(parts, offsets):
        for a in range(0, len(x), block):
            z = (np.asarray(x[a:a + block], np.float64) - mu) / sd
            r = z - means[inv[off + a:off + a + len(z)]]
            sw += r.T @ r
    n = counts.sum()
    sw /= n - len(classes)
    centered = (means - sums.sum(0) / n) * np.sqrt(counts)[:, None]
    sb = centered.T @ centered / n
    return (sw, sb)

def column_stats(x, *, block: int=BLOCK) -> tuple[np.ndarray, np.ndarray]:
    s = np.zeros(x.shape[1])
    s2 = np.zeros(x.shape[1])
    for a in range(0, len(x), block):
        b = np.asarray(x[a:a + block], np.float64)
        s += b.sum(0)
        s2 += (b * b).sum(0)
    mu = s / len(x)
    return (mu, np.sqrt(np.maximum(s2 / len(x) - mu * mu, 0.0)) + 1e-06)
