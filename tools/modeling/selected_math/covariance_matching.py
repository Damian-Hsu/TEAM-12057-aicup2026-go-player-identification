import gc, json, time, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.special import logsumexp

def rowz(x):
    x = np.asarray(x, dtype=np.float64)
    return (x - x.mean(axis=1, keepdims=True)) / np.maximum(x.std(axis=1, keepdims=True), 1e-12)
w_exp = np.exp(-np.arange(5, dtype=np.float64))
TS_GRID = np.geomspace(0.05, 20.0, 121)

def best_ce_interior(s, y):
    cs = [ce_at_T(s, y, t) for t in TS_GRID]
    i = int(np.argmin(cs))
    return (float(cs[i]), float(TS_GRID[i]))

def fit_move_plda_r10_std(raw_f32, starts, counts, dim_out=64):
    end = int(starts[6000])
    cm = raw_f32[:end].mean(0, dtype=np.float64)
    D = raw_f32.shape[1]
    ss = np.zeros((600, D), dtype=np.float64)
    nn = np.empty(600, dtype=np.float64)
    xtx = np.zeros((D, D), dtype=np.float64)
    for c in range(600):
        lo = int(starts[c * 10])
        hi = int(starts[c * 10 + 9] + counts[c * 10 + 9])
        v = raw_f32[lo:hi].astype(np.float64) - cm
        ss[c] = v.sum(0)
        nn[c] = len(v)
        xtx += v.T @ v
    W = (xtx - ss.T / nn @ ss) / (nn.sum() - 600.0)
    W = 0.5 * (W + W.T)
    mu_c = ss / nn[:, None]
    B = mu_c.T @ mu_c / 600.0
    B = 0.5 * (B + B.T)
    ew, vw = np.linalg.eigh(W)
    wh = vw @ np.diag(np.maximum(ew, float(ew.max()) * 0.0001) ** (-0.5)) @ vw.T
    eb, vb = np.linalg.eigh(0.5 * (wh @ B @ wh + (wh @ B @ wh).T))
    idx = np.argsort(-eb)[:dim_out]
    eb_top = np.maximum(eb[idx], 1e-06)
    P = np.sqrt(eb_top / (1.0 + eb_top))[:, None] * (vb[:, idx].T @ wh)
    out = np.empty((len(raw_f32), dim_out), dtype=np.float32)
    P32 = P.T.astype(np.float32)
    cm32 = cm.astype(np.float32)
    for i in range(0, len(raw_f32), 50000):
        out[i:i + 50000] = (raw_f32[i:i + 50000] - cm32) @ P32
    mu_u = out[:end].mean(0, dtype=np.float64)
    sd_u = out[:end].std(0, dtype=np.float64)
    sd_u = np.where(sd_u > 1e-06, sd_u, 1.0)
    out = ((out - mu_u.astype(np.float32)) / sd_u.astype(np.float32)).astype(np.float32)
    return (out, {'cm': cm, 'P': P, 'mu_u': mu_u, 'sd_u': sd_u})

def prep_r10_f64(X, n_ref=6000, signed_sqrt=False):
    Xf = np.asarray(X, dtype=np.float64)
    if signed_sqrt:
        Xf = np.sign(Xf) * np.sqrt(np.abs(Xf))
    mu = Xf[:n_ref].mean(0, keepdims=True)
    sd = Xf[:n_ref].std(0, keepdims=True)
    sd = np.where(sd > 1e-06, sd, 1.0)
    Xz = np.clip((Xf - mu) / sd, -8.0, 8.0)
    Xz /= np.maximum(np.linalg.norm(Xz, axis=1, keepdims=True), 1e-08)
    return (Xz, mu, sd)

def compute_spd_covariances(u_f32, w_norm, starts, counts, eps=0.05):
    G = len(counts)
    d = u_f32.shape[1]
    tri_i, tri_j = np.triu_indices(d)
    tri_w = np.where(tri_i == tri_j, 1.0, np.sqrt(2.0))
    n_tri = len(tri_i)
    eye_eps = eps * np.eye(d, dtype=np.float64)
    mean_v = np.zeros((G, d), dtype=np.float64)
    diag_l = np.zeros((G, d), dtype=np.float64)
    log_e = np.zeros((G, n_tri), dtype=np.float64)
    mat_s = np.zeros((G, n_tri), dtype=np.float64)
    for g in range(G):
        lo = int(starts[g])
        hi = lo + int(counts[g])
        if hi - lo < 2:
            if hi > lo:
                mean_v[g] = u_f32[lo].astype(np.float64)
            continue
        u = u_f32[lo:hi].astype(np.float64)
        w = w_norm[lo:hi]
        mu = w @ u
        mean_v[g] = mu
        uc = u - mu[None, :]
        S = (uc * w[:, None]).T @ uc + eye_eps
        S = 0.5 * (S + S.T)
        diag_l[g] = np.log(np.maximum(np.diag(S), 1e-06))
        ev, V = np.linalg.eigh(S)
        ev = np.maximum(ev, 1e-06)
        L_mat = V * np.log(ev)[None, :] @ V.T
        R_mat = V * np.sqrt(ev)[None, :] @ V.T
        log_e[g] = L_mat[tri_i, tri_j] * tri_w
        mat_s[g] = R_mat[tri_i, tri_j] * tri_w
    return (mean_v, diag_l, log_e, mat_s)

def compute_cross_bilinear(uA_f32, uB_f32, w_norm, starts, counts):
    G = len(counts)
    dA = uA_f32.shape[1]
    dB = uB_f32.shape[1]
    out = np.zeros((G, dA * dB), dtype=np.float64)
    for g in range(G):
        lo = int(starts[g])
        hi = lo + int(counts[g])
        if hi - lo < 2:
            continue
        a = uA_f32[lo:hi].astype(np.float64)
        b = uB_f32[lo:hi].astype(np.float64)
        w = w_norm[lo:hi]
        ac = a - (w @ a)[None, :]
        bc = b - (w @ b)[None, :]
        M = (ac * w[:, None]).T @ bc
        out[g] = M.ravel()
    return out

def compute_lag1_bilinear(u_f32, starts, counts):
    G = len(counts)
    d = u_f32.shape[1]
    out = np.zeros((G, d * d), dtype=np.float64)
    for g in range(G):
        lo = int(starts[g])
        hi = lo + int(counts[g])
        L = hi - lo
        if L < 3:
            continue
        u = u_f32[lo:hi].astype(np.float64)
        uc = u - u.mean(0, keepdims=True)
        M = uc[:-1].T @ uc[1:] / (L - 1.0)
        out[g] = M.ravel()
    return out

def run_readouts_r10(X_f64, queries, bname, dim=512, n_ref=6000, do_ce=True):
    Xr = X_f64[:n_ref]
    mu_p = Xr.mean(0, keepdims=True)
    Xc = X_f64 - mu_p
    if Xc.shape[1] > dim:
        _, _, Vt = np.linalg.svd(Xc[:n_ref], full_matrices=False)
        V = Vt[:dim].T
        Z = Xc @ V
    else:
        V = np.eye(Xc.shape[1], dtype=np.float64)
        Z = Xc
    Z /= np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-08)
    D = Z.shape[1]
    gmu = Z[:n_ref].mean(0, keepdims=True)
    Z0 = Z - gmu
    Zr = Z0[:n_ref].reshape(600, 10, D)
    cmeans = Zr.mean(axis=1)
    resid = (Zr - cmeans[:, None, :]).reshape(n_ref, D)
    Wm = resid.T @ resid / (n_ref - 600.0)
    Wm = 0.5 * (Wm + Wm.T)
    SB = cmeans.T @ cmeans / 600.0
    SB = 0.5 * (SB + SB.T)
    ew, vw = np.linalg.eigh(Wm)
    wh = vw @ np.diag(np.maximum(ew, max(float(ew.max()) * 0.001, 1e-06)) ** (-0.5)) @ vw.T
    eb_raw, vb = np.linalg.eigh(0.5 * (wh @ SB @ wh + (wh @ SB @ wh).T))
    ord_i = np.argsort(-eb_raw)
    eb_raw = np.maximum(eb_raw[ord_i], 1e-05)
    e_reg = np.maximum(eb_raw - 0.1, 1e-05)
    M = vb[:, ord_i].T @ wh
    X_w = Z0 @ M.T
    bar_r = X_w[:n_ref].reshape(600, 10, D).mean(axis=1)
    N_r = 10.0
    sc_2c = np.empty((len(queries), 600), dtype=np.float64)
    coeff = {}
    for qv in (1, 2, 3, 5):
        Q = float(qv)
        AQ = N_r * Q * e_reg / (1.0 + (N_r + Q) * e_reg)
        BQ = N_r * N_r * Q * e_reg * e_reg / ((1.0 + N_r * e_reg) * (1.0 + (N_r + Q) * e_reg))
        bQ = -0.5 * (bar_r * bar_r @ BQ)
        coeff[qv] = (AQ, bQ)
    for qi, gs in enumerate(queries):
        AQ, bQ = coeff[len(gs)]
        sc_2c[qi] = bar_r @ (X_w[gs].mean(axis=0) * AQ) + bQ
    w1 = np.sqrt(eb_raw / (1.0 + eb_raw))
    U1 = X_w * w1[None, :]
    U1 /= np.maximum(np.linalg.norm(U1, axis=1, keepdims=True), 1e-08)
    Ur1 = U1[:n_ref].reshape(600, 10, D).mean(axis=1)
    Ur1 /= np.maximum(np.linalg.norm(Ur1, axis=1, keepdims=True), 1e-08)
    G1 = U1[n_ref:] @ Ur1.T
    sc_m1 = np.empty((len(queries), 600), dtype=np.float64)
    for qi, gs in enumerate(queries):
        sc_m1[qi] = G1[gs - n_ref].mean(axis=0)
    out_s = {f'TwoCovQ__{bname}': sc_2c, f'LDACos_M1__{bname}': sc_m1}
    out_p = {f'{bname}__Z512': Z, f'{bname}__mu_p': mu_p, f'{bname}__V': V, f'{bname}__gmu': gmu, f'{bname}__M': M, f'{bname}__eb_raw': eb_raw, f'{bname}__e_reg': e_reg, f'{bname}__bar_r': bar_r, f'{bname}__Ur1': Ur1}
    rec = {}
    if do_ce:
        mu_c = Xr.mean(0, keepdims=True)
        sd_c = np.where(Xr.std(0, keepdims=True) > 1e-06, Xr.std(0, keepdims=True), 1.0)
        Xs = np.clip((X_f64 - mu_c) / sd_c, -8.0, 8.0)
        Xs /= np.maximum(np.linalg.norm(Xs, axis=1, keepdims=True), 1e-08)
        X_tr = torch.from_numpy(Xs[:n_ref].astype(np.float32))
        X_te = torch.from_numpy(Xs[n_ref:].astype(np.float32))
        y_tr = torch.arange(600, dtype=torch.long).repeat_interleave(10)
        W = torch.zeros((600, Xs.shape[1]), dtype=torch.float32, requires_grad=True)
        b = torch.zeros(600, dtype=torch.float32, requires_grad=True)
        opt = torch.optim.LBFGS([W, b], lr=1.0, max_iter=80, history_size=20, line_search_fn='strong_wolfe')
        ll = [0.0]
        ne = [0]

        def closure():
            opt.zero_grad()
            loss = torch.nn.functional.cross_entropy(X_tr @ W.T + b, y_tr) + 0.5 * 0.02 * (W * W).sum() / 600.0
            loss.backward()
            ll[0] = float(loss.item())
            ne[0] += 1
            return loss
        opt.step(closure)
        gn = float(torch.sqrt((W.grad ** 2).sum() + (b.grad ** 2).sum()).item())
        with torch.no_grad():
            gl = (X_te @ W.T + b).numpy().astype(np.float64)
        sc_ce = np.empty((len(queries), 600), dtype=np.float64)
        for qi, gs in enumerate(queries):
            sc_ce[qi] = gl[gs - n_ref].mean(axis=0)
        out_s[f'FullCE_l0p02__{bname}'] = sc_ce
        rec[f'FullCE_l0p02__{bname}'] = {'loss': ll[0], 'grad_norm': gn, 'n_evals': ne[0]}
        out_p[f'{bname}__CE_mu'] = mu_c
        out_p[f'{bname}__CE_sd'] = sd_c
        out_p[f'{bname}__CE_W'] = W.detach().numpy().astype(np.float64)
        out_p[f'{bname}__CE_b'] = b.detach().numpy().astype(np.float64)
    return (out_s, out_p, rec)
pool_sigs = {}
pool_meta = {}
all_receipts = {}

def load_parent_pair(pA, pB, key='scores'):
    return (np.load(pA)[key].astype(np.float64), np.load(pB)[key].astype(np.float64))
standalone = {}
ws_glob = [0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.1, 0.12, 0.15, 0.2]
ws_perq = [0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.1, 0.12, 0.15, 0.2]
integration = {}
