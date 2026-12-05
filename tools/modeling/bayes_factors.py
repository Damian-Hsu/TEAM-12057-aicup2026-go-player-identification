"""Frozen source-parameter statistical matching mathematics."""
import argparse, json
from pathlib import Path
import numpy as np

def reference_fit_scores(sums, weights, gram, colours, refs, queries):
    sums = sums.copy()
    gram = gram.copy()
    refrows = refs.ravel()
    C = len(refs)
    for c in ('B', 'W'):
        ix = refrows[colours[refrows] == c]
        n = weights[ix].sum()
        if n <= 0:
            raise ValueError('BF colour centering needs both colours in the reference pool')
        mu = sums[ix].sum(0) / n
        gram -= n * np.outer(mu, mu)
        where = colours == c
        sums[where] -= weights[where, None] * mu
    sr = sums[refs].sum(1)
    nr = weights[refs].sum(1)
    if np.any(nr <= 1e-06):
        raise ValueError('Zero candidate reference mass')
    within = (gram - sr.T / nr @ sr) / max(1.0, nr.sum() - C)
    between = np.cov((sr / nr[:, None]).T) - within * np.mean(1 / nr)
    values, vectors = np.linalg.eigh(within)
    values = values.clip(values.max() * 1e-06, None)
    white = vectors @ np.diag(values ** (-0.5)) @ vectors.T
    eigen, basis = np.linalg.eigh(white @ between @ white)
    scale = eigen.clip(1e-06, None)
    transform = basis.T @ white
    r = sr @ transform.T
    q = np.stack([sums[v].sum(0) for v in queries]) @ transform.T
    nq = np.array([weights[v].sum() for v in queries])

    def evidence(x, n):
        return (0.5 * x * x / (1 / scale + n[..., None]) - 0.5 * np.log1p(scale * n[..., None])).sum(-1)
    er = evidence(r, nr)
    return np.stack([evidence(r + v, nr + n) - er for v, n in zip(q, nq)])
