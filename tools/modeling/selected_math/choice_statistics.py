import json, time, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.special import logsumexp

def rowz(x):
    x = np.asarray(x, dtype=np.float64)
    return (x - x.mean(axis=1, keepdims=True)) / np.maximum(x.std(axis=1, keepdims=True), 1e-12)
w_exp = np.exp(-np.arange(5, dtype=np.float64))

def prep_block(X_all, n_ref=6000, valid_mask=None):
    X = X_all.astype(np.float64, copy=True)
    if valid_mask is not None:
        ref_ok = valid_mask[:n_ref]
        mu = X[:n_ref][ref_ok].mean(0) if ref_ok.any() else np.zeros(X.shape[1])
        sd = X[:n_ref][ref_ok].std(0) if ref_ok.any() else np.ones(X.shape[1])
        sd = np.where(sd > 1e-06, sd, 1.0)
        X = (X - mu) / sd
        X[~valid_mask] = 0.0
    else:
        mu = X[:n_ref].mean(0)
        sd = X[:n_ref].std(0)
        sd = np.where(sd > 1e-06, sd, 1.0)
        X = (X - mu) / sd
    X = np.clip(X, -8.0, 8.0)
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    X = np.where(norms > 1e-08, X / np.maximum(norms, 1e-08), 0.0)
    return X

def fit_pca_r10(X, max_dim=512, n_ref=6000):
    if X.shape[1] <= max_dim:
        return X
    Xr = X[:n_ref]
    mu = Xr.mean(0, keepdims=True)
    Xc = Xr - mu
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    V = Vt[:max_dim].T
    Z = (X - mu) @ V
    norms = np.linalg.norm(Z, axis=1, keepdims=True)
    return np.where(norms > 1e-08, Z / np.maximum(norms, 1e-08), 0.0)

def score_gplda(X_all, queries, n_ref=6000, reg=0.001):
    Z = fit_pca_r10(X_all, max_dim=512, n_ref=n_ref)
    D = Z.shape[1]
    Xr = Z[:n_ref].reshape(600, 10, D)
    gmu = Xr.mean(axis=(0, 1))
    Xc = Xr - gmu
    cmeans = Xc.mean(axis=1)
    W = np.einsum('cgd,cge->de', Xc - cmeans[:, None, :], Xc - cmeans[:, None, :]) / (600.0 * 9.0)
    W = 0.5 * (W + W.T)
    B_tot = cmeans.T @ cmeans / 599.0
    B = B_tot - W / 10.0
    B = 0.5 * (B + B.T)
    ew, vw = np.linalg.eigh(W)
    floor_w = max(float(ew.max()) * reg, 1e-06)
    wh = vw @ np.diag(np.maximum(ew, floor_w) ** (-0.5)) @ vw.T
    Bw = wh @ B @ wh
    Bw = 0.5 * (Bw + Bw.T)
    eb, vb = np.linalg.eigh(Bw)
    eb = np.maximum(eb, 1e-05)
    P = vb.T @ wh
    Uc = cmeans @ P.T
    Uq = (Z - gmu) @ P.T
    shrink = 10.0 * eb / (1.0 + 10.0 * eb)
    m_c = Uc * shrink[None, :]
    inv_var = 1.0 / (1.0 + eb / (1.0 + 10.0 * eb))
    bias_c = -0.5 * (m_c ** 2 * inv_var[None, :]).sum(axis=1)
    W_eff = m_c * inv_var[None, :]
    game_scores = Uq[n_ref:] @ W_eff.T + bias_c[None, :]
    out_sum = np.empty((len(queries), 600), dtype=np.float64)
    out_lsm = np.empty((len(queries), 600), dtype=np.float64)
    for qi, gs in enumerate(queries):
        gs_loc = gs - n_ref
        G = game_scores[gs_loc]
        out_sum[qi] = G.mean(axis=0)
        out_lsm[qi] = (G - logsumexp(G, axis=1, keepdims=True)).mean(axis=0)
    return (out_sum, out_lsm)

def score_lbfgs_ce(X_all, queries, lams=(0.02, 0.1, 0.5), n_ref=6000):
    D = X_all.shape[1]
    X_tr = torch.from_numpy(X_all[:n_ref].astype(np.float32))
    y_tr = torch.repeat_interleave(torch.arange(600, dtype=torch.long), 10)
    X_te = torch.from_numpy(X_all[n_ref:].astype(np.float32))
    out = {}
    for lam in lams:
        W = torch.zeros((600, D), dtype=torch.float32, requires_grad=True)
        b = torch.zeros(600, dtype=torch.float32, requires_grad=True)
        opt = torch.optim.LBFGS([W, b], lr=1.0, max_iter=120, history_size=25, line_search_fn='strong_wolfe', tolerance_grad=1e-06, tolerance_change=1e-09)

        def closure():
            opt.zero_grad()
            logits = X_tr @ W.T + b
            loss = torch.nn.functional.cross_entropy(logits, y_tr) + 0.5 * lam * (W * W).sum() / 600.0
            loss.backward()
            return loss
        opt.step(closure)
        with torch.no_grad():
            g_logits = (X_te @ W.T + b).numpy().astype(np.float64)
        s_mean = np.empty((len(queries), 600), dtype=np.float64)
        s_lsm = np.empty((len(queries), 600), dtype=np.float64)
        for qi, gs in enumerate(queries):
            G = g_logits[gs - n_ref]
            s_mean[qi] = G.mean(axis=0)
            s_lsm[qi] = (G - logsumexp(G, axis=1, keepdims=True)).mean(axis=0)
        out[lam] = (s_mean, s_lsm)
    return out
PHASE_EDGES = [(0, 50), (50, 110), (110, 180), (180, 10000)]
pool_data = {}
solo_rep = {}
int_rep = {}
