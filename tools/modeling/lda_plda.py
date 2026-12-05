"""LDA projection and two-covariance PLDA scoring for set-to-set player matching.

Consolidates the estimators first written in `scripts/eval_linear_baselines.py`,
`eval_scoring.py` and `eval_pool_adapted.py`; scatter sums are accumulated in
row blocks so features of several thousand dimensions fit in memory.
"""

from __future__ import annotations

import numpy as np

SHRINK = 1e-3
BLOCK = 8192


def scatter(z: np.ndarray, labels: np.ndarray, *, block: int = BLOCK) -> tuple[np.ndarray, np.ndarray]:
    """Within-class (Sw) and between-class (Sb) scatter of float rows `z` (n, d), unit weights.

    Sw is normalized by n - classes, Sb by n, as in the earlier scripts.
    """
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
    return sw, sb


def fit(sw: np.ndarray, sb: np.ndarray, k: int, shrink: float = SHRINK) -> tuple[np.ndarray, np.ndarray]:
    """Top-k directions of Sb v = lam Sw v with v.T Sw v = I; returns (W (d,k), lam (k,))."""
    ridge = shrink * np.trace(sw) / len(sw)
    sw = sw + ridge * np.eye(len(sw))
    evals, evecs = np.linalg.eigh(sw)
    # An analytically corrected Sw can be indefinite (2026-10-25: Sw - S_pos/16 + S_pos/K gave
    # negative eigenvalues and NaN scores everywhere). For a PSD Sw every eigenvalue is already
    # >= ridge after the ridge, so flooring at the ridge changes nothing in the normal case.
    # Flooring at shrink * max eigenvalue altered every fit and changed the control results.
    floor = ridge * (1 - 1e-9)
    if evals.min() < floor:
        import warnings
        warnings.warn(f"Sw not positive definite enough: {int((evals < floor).sum())} eigenvalues floored "
                      f"(min {evals.min():.3g})", RuntimeWarning, stacklevel=2)
        evals = np.maximum(evals, floor)
    whiten = (evecs * evals ** -0.5) @ evecs.T
    lam, u = np.linalg.eigh(whiten @ sb @ whiten)
    order = np.argsort(lam)[::-1][:k]
    return whiten @ u[:, order], lam[order]


def plda_scores(cand: np.ndarray, n_c: float, queries: np.ndarray, n_q: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Predictive log density of each query mean given each candidate mean, `(Q, C)`.

    Set means of n games: m ~ N(y, I/n), identity y ~ N(0, diag(b)).
    """
    s = 1.0 / (1.0 / b + n_c)
    post = cand * (s * n_c)
    var = s[None, :] + 1.0 / n_q[:, None]
    w = 1.0 / var
    return -0.5 * ((queries ** 2 * w).sum(1)[:, None] - 2 * (queries * w) @ post.T + w @ (post ** 2).T) \
        - 0.5 * np.log(var).sum(1)[:, None]


def scatter_parts(parts, mu: np.ndarray, sd: np.ndarray, *, block: int = BLOCK) -> tuple[np.ndarray, np.ndarray]:
    """`scatter` over several (rows, labels) sources without concatenating or copying them.

    Rows (arrays or memmaps of raw features) are standardized block by block
    with `mu`, `sd`, so peak extra memory is one block plus the d x d sums.
    Labels must be disjoint across parts or refer to the same classes.
    """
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
    return sw, sb


def column_stats(x, *, block: int = BLOCK) -> tuple[np.ndarray, np.ndarray]:
    """Mean and std per column of a large array or memmap, in float64, block by block."""
    s = np.zeros(x.shape[1]); s2 = np.zeros(x.shape[1])
    for a in range(0, len(x), block):
        b = np.asarray(x[a:a + block], np.float64)
        s += b.sum(0); s2 += (b * b).sum(0)
    mu = s / len(x)
    return mu, np.sqrt(np.maximum(s2 / len(x) - mu * mu, 0.0)) + 1e-6
