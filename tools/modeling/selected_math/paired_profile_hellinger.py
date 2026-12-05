import json, time, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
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

def ref_pca_lnorm(X_all, d_pca, color_arr=None):
    X = X_all.astype(np.float64).copy()
    if color_arr is not None:
        for col in ('B', 'W'):
            m = color_arr[:6000] == col
            X[color_arr == col] -= X[:6000][m].mean(0, keepdims=True)
    else:
        X -= X[:6000].mean(0, keepdims=True)
    _, S, Vt = np.linalg.svd(X[:6000], full_matrices=False)
    Z = X @ Vt[:d_pca].T
    Z /= np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-12)
    Z -= Z[:6000].mean(0, keepdims=True)
    return (Z, S)

def fit_score_gplda_z(Z, queries, shrink_w=0.05):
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
    U = Z @ (vb.T @ Wh).T
    sum_r = U[:6000].reshape(600, 10, d).sum(1)
    c_pen = 0.5 * (sum_r ** 2 * (phi / (1.0 + 10.0 * phi))[None, :]).sum(1)
    scores = np.empty((400, 600), dtype=np.float64)
    for qi, gs in enumerate(queries):
        Q = float(len(gs))
        sum_q = U[gs].sum(0)
        wj = phi / (1.0 + (10.0 + Q) * phi)
        scores[qi] = sum_r @ (wj * sum_q) + 0.5 * (sum_r ** 2 * wj[None, :]).sum(1) - c_pen
    return scores

def fit_score_ref_ce_head(X_all, queries, l2_reg=0.001, use_lnorm=True, steps=60):
    X = X_all.astype(np.float64).copy()
    X -= X[:6000].mean(0, keepdims=True)
    if use_lnorm:
        X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    else:
        sd = np.maximum(X[:6000].std(0, keepdims=True), 1e-06)
        X /= sd
    D = X.shape[1]
    X_ref = torch.from_numpy(X[:6000].astype(np.float32))
    y_ref = torch.repeat_interleave(torch.arange(600, dtype=torch.long), 10)
    X_q = torch.from_numpy(X[6000:].astype(np.float32))
    W = torch.zeros((600, D), dtype=torch.float32, requires_grad=True)
    b = torch.zeros(600, dtype=torch.float32, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], lr=1.0, max_iter=steps, history_size=20, line_search_fn='strong_wolfe')

    def closure():
        opt.zero_grad()
        logits = X_ref @ W.T + b
        loss = F.cross_entropy(logits, y_ref) + 0.5 * l2_reg * (W * W).sum() / 6000.0
        loss.backward()
        return loss
    opt.step(closure)
    with torch.no_grad():
        q_logits = (X_q @ W.T + b).numpy().astype(np.float64)
        q_lsm = q_logits - logsumexp(q_logits, axis=1, keepdims=True)
    sc_logit = np.empty((400, 600), dtype=np.float64)
    sc_lsm = np.empty((400, 600), dtype=np.float64)
    for qi, gs in enumerate(queries):
        idx_q = gs - 6000
        sc_logit[qi] = q_logits[idx_q].mean(0)
        sc_lsm[qi] = q_lsm[idx_q].mean(0)
    return (sc_logit, sc_lsm)
pool_data = {}
solo_rep = {}
WEIGHTS = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3]
int_rep = {}
