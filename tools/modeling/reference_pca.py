"""Exact reference-only top-k PCA using the smaller symmetric Gram matrix.

Uses all reference rows and all input dimensions. The Gram form changes only the
numerical factorization; the PCA stays exact. The final per-row L2 normalization
follows the original readout.
"""
import numpy as np
from scipy.linalg import eigh
from scipy.linalg.blas import dsyrk


def fit_pca_r10(X, max_dim=512, n_ref=6000, *, return_model=False,
                project_batch=1024, zero_small=True):
    if X.ndim != 2 or not 0 < n_ref <= len(X):
        raise ValueError((X.shape, n_ref))
    if X.shape[1] <= max_dim:
        return (X, {'route': 'legacy_identity'}) if return_model else X
    n, d = n_ref, X.shape[1]
    if max_dim >= min(n, d):
        raise ValueError('Top-k must be below the reference Gram dimension')
    mu = np.mean(X[:n], axis=0, dtype=np.float64)
    R = np.array(X[:n], dtype=np.float64, order='F', copy=True)
    R -= mu
    # dsyrk only computes one triangle; eigh reads that same triangle.
    dual = n < d
    G = dsyrk(1.0, R, trans=0 if dual else 1, lower=1)
    eig, U = eigh(G, lower=True, overwrite_a=True, check_finite=False,
                  subset_by_index=(G.shape[0]-max_dim, G.shape[0]-1),
                  driver='evr')
    eig = eig[::-1].copy()
    U = U[:, ::-1]
    del G
    if not np.all(eig > 0):
        raise ValueError('Selected PCA eigenvalue is nonpositive; no silent rank truncation')
    P = (R.T @ U) / np.sqrt(eig)[None, :] if dual else U.copy()
    del R, U
    Z = np.empty((len(X), max_dim), dtype=np.float64)
    center = mu @ P
    for start in range(0, len(X), project_batch):
        stop = min(start+project_batch, len(X))
        block = np.asarray(X[start:stop], dtype=np.float64) @ P
        block -= center
        norms = np.linalg.norm(block, axis=1, keepdims=True)
        normalized = block / np.maximum(norms, 1e-8)
        Z[start:stop] = np.where(norms > 1e-8, normalized, 0.0) if zero_small else normalized
    if return_model:
        return Z, dict(route='dual_gram' if dual else 'primal_gram', mean=mu,
                       components=P, squared_singular_values=eig,
                       n_ref=n_ref, dimension=max_dim)
    return Z
