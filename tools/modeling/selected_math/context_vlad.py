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

def fit_move_plda_r10(raw_f32, starts, counts):
    end = int(starts[6000])
    cm = raw_f32[:end].mean(0, dtype=np.float64).astype(np.float32)
    x = raw_f32 - cm
    ss = np.zeros((600, 384), dtype=np.float64)
    nn = np.empty(600, dtype=np.float64)
    xtx = np.zeros((384, 384), dtype=np.float64)
    for c in range(600):
        lo = int(starts[c * 10])
        hi = int(starts[c * 10 + 9] + counts[c * 10 + 9])
        v = x[lo:hi].astype(np.float64)
        ss[c] = v.sum(0)
        nn[c] = len(v)
        xtx += v.T @ v
    W = (xtx - ss.T / nn @ ss) / (nn.sum() - 600.0)
    W = 0.5 * (W + W.T)
    B = np.cov((ss / nn[:, None]).T) - W * float(np.mean(1.0 / nn))
    B = 0.5 * (B + B.T)
    ew, vw = np.linalg.eigh(W)
    wh = vw @ np.diag(np.maximum(ew, ew.max() * 1e-05) ** (-0.5)) @ vw.T
    eb, vb = np.linalg.eigh(wh @ B @ wh)
    order = np.argsort(-eb)
    eb = np.maximum(eb[order], 1e-06)
    vb = vb[:, order]
    T = ((np.sqrt(eb) / np.sqrt(1.0 + eb))[:, None] * (vb.T @ wh)).astype(np.float32)
    proj = np.empty_like(x)
    for i in range(0, len(x), 50000):
        proj[i:i + 50000] = x[i:i + 50000] @ T.T
    return proj

def fit_spherical_kmeans_r10(X_ref_unit, K, n_sample=60000, n_iter=20, seed=20261122):
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X_ref_unit), size=min(n_sample, len(X_ref_unit)), replace=False)
    Xs = torch.from_numpy(X_ref_unit[idx])
    C = torch.empty((K, Xs.shape[1]), dtype=torch.float32)
    C[0] = Xs[rng.integers(0, len(Xs))]
    min_d = 1.0 - Xs @ C[0]
    for k in range(1, K):
        probs = torch.clamp(min_d, min=1e-06).numpy().astype(np.float64)
        probs /= probs.sum()
        C[k] = Xs[rng.choice(len(Xs), p=probs)]
        d_new = 1.0 - Xs @ C[k]
        min_d = torch.minimum(min_d, d_new)
    for _ in range(n_iter):
        lbl = (Xs @ C.T).argmax(dim=1)
        for k in range(K):
            m = lbl == k
            if m.any():
                v = Xs[m].sum(dim=0)
                C[k] = v / torch.clamp(v.norm(), min=1e-08)
    return C.numpy()

def compute_vlad_supervector(key_unit, val_f32, w_move, C_cent, starts, counts, end_ref, tau=10.0, signed_sqrt=True, shuf_ply=None, shuf_seed=20261122):
    K = C_cent.shape[0]
    d = val_f32.shape[1]
    G = len(counts)
    tC = torch.from_numpy(C_cent)
    w_norm = np.empty_like(w_move)
    for g in range(G):
        lo, hi = (int(starts[g]), int(starts[g] + counts[g]))
        if hi > lo:
            wg = w_move[lo:hi]
            w_norm[lo:hi] = wg / max(float(wg.sum()), 1e-12)
    sum_gw = np.zeros(K, dtype=np.float64)
    sum_gwu = np.zeros((K, d), dtype=np.float64)
    for i in range(0, end_ref, 40000):
        j = min(i + 40000, end_ref)
        logits = tau * (torch.from_numpy(key_unit[i:j]) @ tC.T)
        gam = torch.softmax(logits, dim=1).numpy().astype(np.float64)
        gw = gam * w_norm[i:j, None]
        sum_gw += gw.sum(axis=0)
        sum_gwu += gw.T @ val_f32[i:j].astype(np.float64)
    m_k = sum_gwu / np.maximum(sum_gw[:, None], 1e-08)
    V_raw = np.zeros((G, K, d), dtype=np.float64)
    W_occ = np.zeros((G, K), dtype=np.float64)
    rng_sh = np.random.default_rng(shuf_seed) if shuf_ply is not None else None
    for g0 in range(0, G, 500):
        g1 = min(g0 + 500, G)
        lo = int(starts[g0])
        hi = int(starts[g1 - 1] + counts[g1 - 1])
        logits = tau * (torch.from_numpy(key_unit[lo:hi]) @ tC.T)
        gam = torch.softmax(logits, dim=1).numpy().astype(np.float64)
        gw = gam * w_norm[lo:hi, None]
        u_blk = val_f32[lo:hi].astype(np.float64)
        for g in range(g0, g1):
            a = int(starts[g]) - lo
            b = a + int(counts[g])
            if b <= a:
                continue
            gw_g = gw[a:b]
            u_g = u_blk[a:b]
            if rng_sh is not None:
                p_g = shuf_ply[int(starts[g]):int(starts[g] + counts[g])]
                perm = np.arange(b - a)
                for p_lo, p_hi in [(0, 50), (50, 110), (110, 180), (180, 10000)]:
                    ix_ph = np.flatnonzero((p_g >= p_lo) & (p_g < p_hi))
                    if len(ix_ph) > 1:
                        perm[ix_ph] = rng_sh.permutation(ix_ph)
                gw_g = gw_g[perm]
            w_sum = gw_g.sum(axis=0)
            W_occ[g] = w_sum
            res = gw_g.T @ u_g - w_sum[:, None] * m_k
            V_raw[g] = np.where(w_sum[:, None] > 0.0001, res / (np.sqrt(w_sum[:, None]) + 0.0001), 0.0)
    if signed_sqrt:
        V_raw = np.sign(V_raw) * np.sqrt(np.abs(V_raw))
    knorm = np.linalg.norm(V_raw, axis=2, keepdims=True)
    V_intra = np.where(knorm > 1e-08, V_raw / np.maximum(knorm, 1e-08), 0.0)
    V_flat = V_intra.reshape(G, K * d)
    mu = V_flat[:6000].mean(0)
    sd = V_flat[:6000].std(0)
    sd = np.where(sd > 1e-06, sd, 1.0)
    V_std = np.clip((V_flat - mu) / sd, -8.0, 8.0)
    gn = np.linalg.norm(V_std, axis=1, keepdims=True)
    V_out = np.where(gn > 1e-08, V_std / np.maximum(gn, 1e-08), 0.0)
    mu_o = W_occ[:6000].mean(0)
    sd_o = np.where(W_occ[:6000].std(0) > 1e-06, W_occ[:6000].std(0), 1.0)
    W_std = np.clip((W_occ - mu_o) / sd_o, -8.0, 8.0)
    W_std /= np.maximum(np.linalg.norm(W_std, axis=1, keepdims=True), 1e-08)
    return (V_out, W_std)

def prep_dense_r10(X_all, n_ref=6000):
    X = X_all.astype(np.float64, copy=True)
    mu = X[:n_ref].mean(0)
    sd = np.where(X[:n_ref].std(0) > 1e-06, X[:n_ref].std(0), 1.0)
    X = np.clip((X - mu) / sd, -8.0, 8.0)
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-08)

def fit_pca_r10(X, max_dim=512, n_ref=6000):
    if X.shape[1] <= max_dim:
        return X
    Xr = X[:n_ref]
    mu = Xr.mean(0, keepdims=True)
    _, _, Vt = np.linalg.svd(Xr - mu, full_matrices=False)
    Z = (X - mu) @ Vt[:max_dim].T
    return Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-08)

def score_gplda_on_Z(Z, queries, n_ref=6000, reg=0.001):
    D = Z.shape[1]
    Xr = Z[:n_ref].reshape(600, 10, D)
    gmu = Xr.mean(axis=(0, 1))
    Xc = Xr - gmu
    cmeans = Xc.mean(axis=1)
    W = np.einsum('cgd,cge->de', Xc - cmeans[:, None, :], Xc - cmeans[:, None, :]) / (600.0 * 9.0)
    W = 0.5 * (W + W.T)
    B = cmeans.T @ cmeans / 599.0 - W / 10.0
    B = 0.5 * (B + B.T)
    ew, vw = np.linalg.eigh(W)
    wh = vw @ np.diag(np.maximum(ew, max(float(ew.max()) * reg, 1e-06)) ** (-0.5)) @ vw.T
    Bw = 0.5 * (wh @ B @ wh + (wh @ B @ wh).T)
    eb, vb = np.linalg.eigh(Bw)
    eb = np.maximum(eb, 1e-05)
    P = vb.T @ wh
    Uc = cmeans @ P.T
    Uq = (Z - gmu) @ P.T
    shrink = 10.0 * eb / (1.0 + 10.0 * eb)
    m_c = Uc * shrink[None, :]
    inv_var = 1.0 / (1.0 + eb / (1.0 + 10.0 * eb))
    bias_c = -0.5 * (m_c ** 2 * inv_var[None, :]).sum(axis=1)
    game_scores = Uq[n_ref:] @ (m_c * inv_var[None, :]).T + bias_c[None, :]
    out = np.empty((len(queries), 600), dtype=np.float64)
    for qi, gs in enumerate(queries):
        out[qi] = game_scores[gs - n_ref].mean(axis=0)
    return out

def score_lbfgs_ce_on_X(X_all, queries, lams=(0.02, 0.1), n_ref=6000):
    D = X_all.shape[1]
    X_tr = torch.from_numpy(X_all[:n_ref].astype(np.float32))
    y_tr = torch.repeat_interleave(torch.arange(600, dtype=torch.long), 10)
    X_te = torch.from_numpy(X_all[n_ref:].astype(np.float32))
    out, stats = ({}, {})
    for lam in lams:
        W = torch.zeros((600, D), dtype=torch.float32, requires_grad=True)
        b = torch.zeros(600, dtype=torch.float32, requires_grad=True)
        opt = torch.optim.LBFGS([W, b], lr=1.0, max_iter=120, history_size=25, line_search_fn='strong_wolfe', tolerance_grad=1e-06, tolerance_change=1e-09)
        last_loss = [0.0]
        n_evals = [0]

        def closure():
            opt.zero_grad()
            logits = X_tr @ W.T + b
            loss = torch.nn.functional.cross_entropy(logits, y_tr) + 0.5 * lam * (W * W).sum() / 600.0
            loss.backward()
            last_loss[0] = float(loss.item())
            n_evals[0] += 1
            return loss
        opt.step(closure)
        gnorm = float(torch.sqrt((W.grad ** 2).sum() + (b.grad ** 2).sum()).item())
        with torch.no_grad():
            g_logits = (X_te @ W.T + b).numpy().astype(np.float64)
        sc = np.empty((len(queries), 600), dtype=np.float64)
        for qi, gs in enumerate(queries):
            sc[qi] = g_logits[gs - n_ref].mean(axis=0)
        out[lam] = sc
        stats[str(lam)] = {'loss': last_loss[0], 'grad_norm': gnorm, 'n_evals': n_evals[0]}
    return (out, stats)
pool_data = {}
opt_receipts = {}
solo_rep = {}
int_rep = {}
WS = [-0.05, -0.02, 0.0, 0.02, 0.04, 0.06, 0.08, 0.1, 0.15, 0.2, 0.25]
