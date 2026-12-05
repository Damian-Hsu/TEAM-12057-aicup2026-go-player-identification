import json, time, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import logsumexp

def rowz(x):
    x = np.asarray(x, dtype=np.float64)
    return (x - x.mean(axis=1, keepdims=True)) / np.maximum(x.std(axis=1, keepdims=True), 1e-12)
w_exp = np.exp(-np.arange(5, dtype=np.float64))

def top1_flips(s0, s1, y):
    h0 = np.argmax(s0, axis=1) == y
    h1 = np.argmax(s1, axis=1) == y
    return (int((~h0 & h1).sum()), int((h0 & ~h1).sum()))

def ols_slope_sl(M, x_z, sl):
    num, den = (0.0, 0.0)
    for qi in range(len(M)):
        idx = sl[qi]
        xv = x_z[idx] - x_z[idx].mean()
        yv = M[qi, idx] - M[qi, idx].mean()
        num += float(xv @ yv)
        den += float(xv @ xv)
    return float(num / max(den, 1e-12))

def hellinger_softmax(L, T):
    x = L.astype(np.float64) / T
    x -= x.max(axis=1, keepdims=True)
    p = np.exp(x)
    p /= p.sum(axis=1, keepdims=True)
    return np.sqrt(np.maximum(p, 0.0))

def fit_score_gplda(X_all, queries, d_pca=384, shrink_w=0.05, color_arr=None):
    X = X_all.astype(np.float64)
    if color_arr is not None:
        X = X.copy()
        for col in ('B', 'W'):
            m_ref = color_arr[:6000] == col
            mu_c = X[:6000][m_ref].mean(0, keepdims=True)
            X[color_arr == col] -= mu_c
    else:
        mu = X[:6000].mean(0, keepdims=True)
        X = X - mu
    Xr = X[:6000]
    if Xr.shape[1] > d_pca:
        _, _, Vt = np.linalg.svd(Xr, full_matrices=False)
        P = Vt[:d_pca].T
        Z = X @ P
    else:
        Z = X.copy()
    Z /= np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-12)
    Z -= Z[:6000].mean(0, keepdims=True)
    Zr = Z[:6000].reshape(600, 10, -1)
    means = Zr.mean(1)
    diff = Zr - means[:, None, :]
    d = Z.shape[1]
    W = np.einsum('gkd,gke->de', diff, diff) / (600.0 * 9.0)
    W = 0.5 * (W + W.T)
    tr_w = np.trace(W) / d
    W = (1.0 - shrink_w) * W + shrink_w * tr_w * np.eye(d)
    B = np.cov(means.T, bias=False) - W / 10.0
    B = 0.5 * (B + B.T)
    ew, vw = np.linalg.eigh(W)
    ew = np.maximum(ew, ew.max() * 1e-05)
    Wh = vw @ np.diag(ew ** (-0.5)) @ vw.T
    eb, vb = np.linalg.eigh(Wh @ B @ Wh)
    phi = np.maximum(eb, 1e-06)
    Tmat = vb.T @ Wh
    U = Z @ Tmat.T
    Ur = U[:6000].reshape(600, 10, d)
    sum_r = Ur.sum(1)
    n_r = 10.0
    scores_bf = np.empty((400, 600), dtype=np.float64)
    scores_cos = np.empty((400, 600), dtype=np.float64)
    post_r = sum_r * (phi / (1.0 + n_r * phi))[None, :]
    post_r_unit = post_r / np.maximum(np.linalg.norm(post_r, axis=1, keepdims=True), 1e-12)
    c_pen = 0.5 * (sum_r ** 2 * (phi / (1.0 + n_r * phi))[None, :]).sum(1)
    for qi, gs in enumerate(queries):
        Q = float(len(gs))
        sum_q = U[gs].sum(0)
        w_joint = phi / (1.0 + (n_r + Q) * phi)
        q_term = sum_r @ (w_joint * sum_q)
        r_term = 0.5 * (sum_r ** 2 * w_joint[None, :]).sum(1) - c_pen
        scores_bf[qi] = q_term + r_term
        post_q = sum_q * (phi / (1.0 + Q * phi))
        post_q_unit = post_q / max(float(np.linalg.norm(post_q)), 1e-12)
        scores_cos[qi] = post_r_unit @ post_q_unit
    return (scores_bf, scores_cos)

def fit_score_color_hier_gplda(X_all, queries, color_arr, d_pca=384, shrink_w=0.05):
    bf_glob, cos_glob = fit_score_gplda(X_all, queries, d_pca=d_pca, shrink_w=shrink_w, color_arr=color_arr)
    X = X_all.astype(np.float64).copy()
    for col in ('B', 'W'):
        m_ref = color_arr[:6000] == col
        X[color_arr == col] -= X[:6000][m_ref].mean(0, keepdims=True)
    _, _, Vt = np.linalg.svd(X[:6000], full_matrices=False)
    Z = X @ Vt[:d_pca].T
    Z /= np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-12)
    Z -= Z[:6000].mean(0, keepdims=True)
    Zr = Z[:6000].reshape(600, 10, -1)
    means = Zr.mean(1)
    diff = Zr - means[:, None, :]
    d = Z.shape[1]
    W = np.einsum('gkd,gke->de', diff, diff) / (600.0 * 9.0)
    W = 0.5 * (W + W.T)
    W = (1.0 - shrink_w) * W + shrink_w * (np.trace(W) / d) * np.eye(d)
    B = np.cov(means.T, bias=False) - W / 10.0
    B = 0.5 * (B + B.T)
    ew, vw = np.linalg.eigh(W)
    ew = np.maximum(ew, ew.max() * 1e-05)
    Wh = vw @ np.diag(ew ** (-0.5)) @ vw.T
    eb, vb = np.linalg.eigh(Wh @ B @ Wh)
    phi = np.maximum(eb, 1e-06)
    Tmat = (np.sqrt(phi) / np.sqrt(1.0 + phi))[:, None] * (vb.T @ Wh)
    U = Z @ Tmat.T
    U /= np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-12)
    k0 = 2.0
    mu_all = U[:6000].reshape(600, 10, d).mean(1)
    mu_col = {}
    for col in ('B', 'W'):
        mc = np.empty((600, d), dtype=np.float64)
        for c in range(600):
            idx = np.arange(c * 10, c * 10 + 10)
            m = color_arr[idx] == col
            nc = float(m.sum())
            if nc > 0:
                mc[c] = (U[idx[m]].sum(0) + k0 * mu_all[c]) / (nc + k0)
            else:
                mc[c] = mu_all[c]
        mc /= np.maximum(np.linalg.norm(mc, axis=1, keepdims=True), 1e-12)
        mu_col[col] = mc
    sc_col = np.empty((400, 600), dtype=np.float64)
    for qi, gs in enumerate(queries):
        acc = np.zeros(600, dtype=np.float64)
        for g in gs:
            acc += mu_col[str(color_arr[g])] @ U[g]
        sc_col[qi] = acc / len(gs)
    return (0.5 * rowz(bf_glob) + 0.5 * rowz(sc_col), sc_col)
pool_data = {}
solo_rep = {}
WEIGHTS = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4]
int_rep = {}
