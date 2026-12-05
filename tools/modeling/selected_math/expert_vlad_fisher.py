import gc, json, time, hashlib, os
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

def fit_move_plda_r10(raw_f32, starts, counts, dim_out=128):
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
    return (out, cm, P)

def fit_kmeans_cosine_r10(key_unit_r10, K, seed=20261122, n_sub=120000, n_iter=25):
    rng = np.random.default_rng(seed + K)
    idx = rng.choice(len(key_unit_r10), size=min(n_sub, len(key_unit_r10)), replace=False)
    X = torch.from_numpy(key_unit_r10[idx].astype(np.float32))
    C = torch.empty((K, X.shape[1]), dtype=torch.float32)
    C[0] = X[rng.integers(0, len(X))]
    best_sim = X @ C[0]
    for k in range(1, K):
        d2 = torch.clamp(1.0 - best_sim, min=1e-06).numpy().astype(np.float64)
        p = d2 / d2.sum()
        C[k] = X[rng.choice(len(X), p=p)]
        best_sim = torch.maximum(best_sim, X @ C[k])
    for _ in range(n_iter):
        asgn = torch.argmax(X @ C.T, dim=1)
        for k in range(K):
            m = asgn == k
            if m.any():
                c = X[m].mean(dim=0)
                C[k] = c / torch.clamp(c.norm(), min=1e-08)
    return C.numpy().astype(np.float64)

def compute_fisher_vlad(key_unit_f32, val_f32, w_norm, C_cent_f64, starts, counts, end_ref, tau=10.0, want_2nd=False):
    K = C_cent_f64.shape[0]
    d = val_f32.shape[1]
    G = len(counts)
    tC = torch.from_numpy(C_cent_f64.astype(np.float32))
    sum_gw = np.zeros(K, dtype=np.float64)
    sum_gwu = np.zeros((K, d), dtype=np.float64)
    sum_gwu2 = np.zeros((K, d), dtype=np.float64)
    for i in range(0, end_ref, 40000):
        j = min(i + 40000, end_ref)
        gam = torch.softmax(tau * (torch.from_numpy(key_unit_f32[i:j]) @ tC.T), dim=1).numpy().astype(np.float64)
        gw = gam * w_norm[i:j, None]
        u = val_f32[i:j].astype(np.float64)
        sum_gw += gw.sum(axis=0)
        sum_gwu += gw.T @ u
        if want_2nd:
            sum_gwu2 += gw.T @ (u * u)
    m_k = sum_gwu / np.maximum(sum_gw[:, None], 1e-08)
    if want_2nd:
        var_k = np.maximum(sum_gwu2 / np.maximum(sum_gw[:, None], 1e-08) - m_k * m_k, 0.0001)
        sig_k = np.sqrt(var_k)
    else:
        sig_k = np.ones((K, d), dtype=np.float64)
    V1 = np.zeros((G, K, d), dtype=np.float64)
    V2 = np.zeros((G, K, d), dtype=np.float64) if want_2nd else None
    occ = np.zeros((G, K), dtype=np.float64)
    OK_mask = np.zeros((G, K), dtype=bool)
    for g0 in range(0, G, 500):
        g1 = min(g0 + 500, G)
        lo = int(starts[g0])
        hi = int(starts[g1 - 1] + counts[g1 - 1])
        gam = torch.softmax(tau * (torch.from_numpy(key_unit_f32[lo:hi]) @ tC.T), dim=1).numpy().astype(np.float64)
        gw = gam * w_norm[lo:hi, None]
        u_blk = val_f32[lo:hi].astype(np.float64)
        u2_blk = u_blk * u_blk if want_2nd else None
        for g in range(g0, g1):
            a = int(starts[g]) - lo
            b = a + int(counts[g])
            if b <= a:
                continue
            gw_g = gw[a:b]
            w_sum = gw_g.sum(axis=0)
            occ[g] = w_sum
            gu = gw_g.T @ u_blk[a:b]
            res1 = (gu - w_sum[:, None] * m_k) / sig_k
            ok = w_sum > 0.0001
            OK_mask[g] = ok
            V1[g] = np.where(ok[:, None], res1 / (np.sqrt(w_sum[:, None]) + 0.0001), 0.0)
            if want_2nd:
                gu2 = gw_g.T @ u2_blk[a:b]
                res2 = (gu2 - 2.0 * m_k * gu + w_sum[:, None] * (m_k * m_k)) / (sig_k * sig_k) - w_sum[:, None]
                V2[g] = np.where(ok[:, None], res2 / (np.sqrt(2.0 * w_sum[:, None]) + 0.0001), 0.0)
    empty_rate = float((~OK_mask).mean())

    def finalize(V):
        V = np.sign(V) * np.sqrt(np.abs(V))
        kn = np.linalg.norm(V, axis=2, keepdims=True)
        Vi = np.where(kn > 1e-08, V / np.maximum(kn, 1e-08), 0.0)
        Vs = np.zeros_like(Vi)
        mu_k = np.zeros((K, d), dtype=np.float64)
        sd_k = np.ones((K, d), dtype=np.float64)
        for k in range(K):
            ok_r = OK_mask[:6000, k]
            if ok_r.any():
                mu = Vi[:6000, k][ok_r].mean(0)
                sd = Vi[:6000, k][ok_r].std(0)
                sd = np.where(sd > 1e-06, sd, 1.0)
                mu_k[k] = mu
                sd_k[k] = sd
                Vs[:, k] = np.where(OK_mask[:, k:k + 1], np.clip((Vi[:, k] - mu) / sd, -8.0, 8.0), 0.0)
        Vf = Vs.reshape(G, K * d)
        Vf /= np.maximum(np.linalg.norm(Vf, axis=1, keepdims=True), 1e-08)
        return (Vf, mu_k, sd_k)
    out1, mu1, sd1 = finalize(V1)
    occ_mu = occ[:6000].mean(0, keepdims=True)
    occ_sd = np.where(occ[:6000].std(0, keepdims=True) > 1e-06, occ[:6000].std(0, keepdims=True), 1.0)
    occ_z = np.clip((occ - occ_mu) / occ_sd, -8.0, 8.0)
    occ_z /= np.maximum(np.linalg.norm(occ_z, axis=1, keepdims=True), 1e-08)
    meta = {'empty_rate': empty_rate, 'm_k': m_k, 'sig_k': sig_k, 'mu1': mu1, 'sd1': sd1, 'occ_mu': occ_mu, 'occ_sd': occ_sd}
    if want_2nd:
        out2, mu2, sd2 = finalize(V2)
        both = np.concatenate([out1, out2], axis=1)
        both /= np.maximum(np.linalg.norm(both, axis=1, keepdims=True), 1e-08)
        meta['mu2'] = mu2
        meta['sd2'] = sd2
        return (out1, out2, both, occ_z, meta)
    return (out1, occ_z, meta)

def compute_gamestate_stratified_fisher(val_f32, w_norm, win9d, maxp9d, ply, starts, counts, end_ref):
    d = val_f32.shape[1]
    G = len(counts)
    masks = np.column_stack([win9d < 0.3, (win9d >= 0.3) & (win9d <= 0.7), win9d > 0.7, maxp9d >= 0.55, maxp9d < 0.55, ply < 50, (ply >= 50) & (ply < 150), ply >= 150]).astype(np.float64)
    K = 8
    sum_gw = np.zeros(K, dtype=np.float64)
    sum_gwu = np.zeros((K, d), dtype=np.float64)
    sum_gwu2 = np.zeros((K, d), dtype=np.float64)
    for i in range(0, end_ref, 50000):
        j = min(i + 50000, end_ref)
        gw = masks[i:j] * w_norm[i:j, None]
        u = val_f32[i:j].astype(np.float64)
        sum_gw += gw.sum(axis=0)
        sum_gwu += gw.T @ u
        sum_gwu2 += gw.T @ (u * u)
    m_k = sum_gwu / np.maximum(sum_gw[:, None], 1e-08)
    sig_k = np.sqrt(np.maximum(sum_gwu2 / np.maximum(sum_gw[:, None], 1e-08) - m_k * m_k, 0.0001))
    V1 = np.zeros((G, K, d), dtype=np.float64)
    V2 = np.zeros((G, K, d), dtype=np.float64)
    OK = np.zeros((G, K), dtype=bool)
    for g in range(G):
        lo = int(starts[g])
        hi = lo + int(counts[g])
        if hi <= lo:
            continue
        gw_g = masks[lo:hi] * w_norm[lo:hi, None]
        w_sum = gw_g.sum(axis=0)
        u_g = val_f32[lo:hi].astype(np.float64)
        gu = gw_g.T @ u_g
        gu2 = gw_g.T @ (u_g * u_g)
        ok = w_sum > 0.0001
        OK[g] = ok
        res1 = (gu - w_sum[:, None] * m_k) / sig_k
        res2 = (gu2 - 2.0 * m_k * gu + w_sum[:, None] * (m_k * m_k)) / (sig_k * sig_k) - w_sum[:, None]
        V1[g] = np.where(ok[:, None], res1 / (np.sqrt(w_sum[:, None]) + 0.0001), 0.0)
        V2[g] = np.where(ok[:, None], res2 / (np.sqrt(2.0 * w_sum[:, None]) + 0.0001), 0.0)

    def fin(V):
        V = np.sign(V) * np.sqrt(np.abs(V))
        kn = np.linalg.norm(V, axis=2, keepdims=True)
        Vi = np.where(kn > 1e-08, V / np.maximum(kn, 1e-08), 0.0)
        Vs = np.zeros_like(Vi)
        mu_k = np.zeros((K, d), dtype=np.float64)
        sd_k = np.ones((K, d), dtype=np.float64)
        for k in range(K):
            ok_r = OK[:6000, k]
            if ok_r.any():
                mu = Vi[:6000, k][ok_r].mean(0)
                sd = Vi[:6000, k][ok_r].std(0)
                sd = np.where(sd > 1e-06, sd, 1.0)
                mu_k[k] = mu
                sd_k[k] = sd
                Vs[:, k] = np.where(OK[:, k:k + 1], np.clip((Vi[:, k] - mu) / sd, -8.0, 8.0), 0.0)
        Vf = Vs.reshape(G, K * d)
        Vf /= np.maximum(np.linalg.norm(Vf, axis=1, keepdims=True), 1e-08)
        return (Vf, mu_k, sd_k)
    o1, mu1, sd1 = fin(V1)
    o2, mu2, sd2 = fin(V2)
    both = np.concatenate([o1, o2], axis=1)
    both /= np.maximum(np.linalg.norm(both, axis=1, keepdims=True), 1e-08)
    return (both, float((~OK).mean()), {'m_k': m_k, 'sig_k': sig_k, 'mu1': mu1, 'sd1': sd1, 'mu2': mu2, 'sd2': sd2})

def compute_behav9d_dynamics(lp9d, lp3k, ent9d, maxp9d, win9d, scr9d, ply, starts, counts):
    G = len(counts)
    log_maxp = np.log(np.maximum(maxp9d.astype(np.float64), 1e-07))
    gap9d = np.minimum(lp9d.astype(np.float64) - log_maxp, 0.0)
    dlp = lp9d.astype(np.float64) - lp3k.astype(np.float64)
    lp9 = lp9d.astype(np.float64)
    lp3 = lp3k.astype(np.float64)
    ent = ent9d.astype(np.float64)
    mp = maxp9d.astype(np.float64)
    win = win9d.astype(np.float64)
    scr = np.clip(scr9d.astype(np.float64), -80.0, 80.0)
    feats = []
    for g in range(G):
        lo = int(starts[g])
        hi = lo + int(counts[g])
        L = hi - lo
        g_lp9 = lp9[lo:hi]
        g_lp3 = lp3[lo:hi]
        g_gap = gap9d[lo:hi]
        g_dlp = dlp[lo:hi]
        g_ent = ent[lo:hi]
        g_mp = mp[lo:hi]
        g_win = win[lo:hi]
        g_scr = scr[lo:hi]
        g_ply = ply[lo:hi]
        row = []
        for arr in [g_lp9, g_gap, g_dlp, g_ent, g_mp, g_win, g_scr]:
            row.extend([arr.mean(), arr.std(), np.percentile(arr, 10), np.percentile(arr, 50), np.percentile(arr, 90)])
        row.extend([float((g_gap > -0.001).mean()), float((g_gap < -2.0).mean()), float((g_lp9 > -1.0).mean()), float((g_lp9 < -4.0).mean()), float(((g_lp9 > -1.0) & (g_lp3 < -2.5)).mean()), float(((g_lp3 > -1.0) & (g_lp9 < -2.5)).mean()), float(((g_lp9 < -3.0) & (g_lp3 < -3.0)).mean()), float(((g_lp9 > -0.5) & (g_lp3 > -0.5)).mean()), float(np.corrcoef(g_ent, -g_gap)[0, 1]) if L > 5 and g_ent.std() > 1e-05 and (g_gap.std() > 1e-05) else 0.0, float(np.corrcoef(g_lp9, g_lp3)[0, 1]) if L > 5 and g_lp9.std() > 1e-05 and (g_lp3.std() > 1e-05) else 0.0, float(np.log1p(L))])
        if L >= 3:
            dw = np.diff(g_win)
            ds = np.diff(g_scr)
            row.extend([dw.mean(), dw.std(), np.percentile(dw, 5), np.percentile(dw, 15), np.percentile(dw, 85), np.percentile(dw, 95), float((dw < -0.05).mean()), float((dw < -0.15).mean()), float((dw < -0.3).mean()), float((dw > 0.1).mean()), float(dw.min()), float(dw.max()), ds.mean(), ds.std(), np.percentile(ds, 5), np.percentile(ds, 15), np.percentile(ds, 85), np.percentile(ds, 95), float((ds < -3.0).mean()), float((ds < -8.0).mean()), float((ds < -15.0).mean()), float((ds > 5.0).mean()), float(ds.min()), float(ds.max()), float(np.abs(dw).mean()), float(np.abs(ds).mean())])
        else:
            row.extend([0.0] * 26)
        k_end = min(5, L)
        row.extend([float(g_win[-1]), float(g_scr[-1]), float(g_win[-k_end:].mean()), float(g_scr[-k_end:].mean()), float(g_gap[-k_end:].mean()), float(g_dlp[-k_end:].mean()), float(g_win[:k_end].mean()), float(g_scr[:k_end].mean())])
        conds = [g_ply < 50, (g_ply >= 50) & (g_ply < 150), g_ply >= 150, g_win < 0.3, (g_win >= 0.3) & (g_win <= 0.7), g_win > 0.7, g_mp >= 0.55, g_mp < 0.55]
        for m in conds:
            if m.sum() >= 2:
                row.extend([float(g_gap[m].mean()), float(g_dlp[m].mean()), float((g_gap[m] > -0.001).mean()), float(g_ent[m].mean()), float(m.mean())])
            else:
                row.extend([0.0, 0.0, 0.0, 0.0, float(m.mean())])
        feats.append(row)
    X = np.nan_to_num(np.asarray(feats, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    mu = X[:6000].mean(0, keepdims=True)
    sd = np.where(X[:6000].std(0, keepdims=True) > 1e-06, X[:6000].std(0, keepdims=True), 1.0)
    Xz = np.clip((X - mu) / sd, -6.0, 6.0)
    Xz /= np.maximum(np.linalg.norm(Xz, axis=1, keepdims=True), 1e-08)
    return (Xz, mu, sd)

def run_pca_gplda_r10(X_f64, queries, dim=512, n_ref=6000):
    Xr = X_f64[:n_ref]
    mu = Xr.mean(0, keepdims=True)
    Xc = X_f64 - mu
    if Xc.shape[1] > dim:
        _, _, Vt = np.linalg.svd(Xc[:n_ref], full_matrices=False)
        V = Vt[:dim].T
        Z = Xc @ V
    else:
        V = np.eye(Xc.shape[1], dtype=np.float64)
        Z = Xc
    Z /= np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-08)
    Zr = Z[:n_ref].reshape(600, 10, -1)
    gmu = Z[:n_ref].mean(0, keepdims=True)
    Zr0 = Zr - gmu[None, :, :]
    cmeans = Zr0.mean(axis=1)
    resid = (Zr0 - cmeans[:, None, :]).reshape(n_ref, -1)
    Wm = resid.T @ resid / (n_ref - 600.0)
    Wm = 0.5 * (Wm + Wm.T)
    Bm = cmeans.T @ cmeans / 600.0
    Bm = 0.5 * (Bm + Bm.T)
    ew, vw = np.linalg.eigh(Wm)
    wh = vw @ np.diag(np.maximum(ew, max(float(ew.max()) * 0.001, 1e-06)) ** (-0.5)) @ vw.T
    eb, vb = np.linalg.eigh(0.5 * (wh @ Bm @ wh + (wh @ Bm @ wh).T))
    eb = np.maximum(eb, 1e-05)
    P = np.sqrt(eb / (1.0 + eb))[:, None] * (vb.T @ wh)
    U = (Z - gmu) @ P.T
    U /= np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-08)
    Ur = U[:n_ref].reshape(600, 10, -1).mean(axis=1)
    Ur /= np.maximum(np.linalg.norm(Ur, axis=1, keepdims=True), 1e-08)
    Uq = U[n_ref:]
    G_te = Uq @ Ur.T
    sc = np.empty((len(queries), 600), dtype=np.float64)
    for qi, gs in enumerate(queries):
        sc[qi] = G_te[gs - n_ref].mean(axis=0)
    return (sc, {'mu': mu, 'V': V, 'gmu': gmu, 'P': P, 'Ur': Ur, 'Z_ref_te': Z})

def run_lbfgs_ce_r10(X_f64, queries, lam=0.02, n_ref=6000):
    Xr = X_f64[:n_ref]
    mu = Xr.mean(0, keepdims=True)
    sd = np.where(Xr.std(0, keepdims=True) > 1e-06, Xr.std(0, keepdims=True), 1.0)
    Xs = np.clip((X_f64 - mu) / sd, -8.0, 8.0)
    Xs /= np.maximum(np.linalg.norm(Xs, axis=1, keepdims=True), 1e-08)
    X_tr = torch.from_numpy(Xs[:n_ref].astype(np.float32))
    X_te = torch.from_numpy(Xs[n_ref:].astype(np.float32))
    y_tr = torch.arange(600, dtype=torch.long).repeat_interleave(10)
    W = torch.zeros((600, Xs.shape[1]), dtype=torch.float32, requires_grad=True)
    b = torch.zeros(600, dtype=torch.float32, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], lr=1.0, max_iter=80, history_size=20, line_search_fn='strong_wolfe')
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
    receipt = {'loss': last_loss[0], 'grad_norm': gnorm, 'n_evals': n_evals[0]}
    params = {'mu': mu, 'sd': sd, 'W': W.detach().numpy().astype(np.float64), 'b': b.detach().numpy().astype(np.float64)}
    return (sc, receipt, params)
pool_sigs = {}
pool_meta = {}
all_receipts = {}
all_empty_rates = {}

def load_parent_pair(pA, pB, key='scores'):
    return (np.load(pA)[key].astype(np.float64), np.load(pB)[key].astype(np.float64))
standalone = {}
ws_glob = [0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.1, 0.12, 0.15, 0.2, 0.25, 0.3]
ws_perq = [0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.1, 0.12, 0.15, 0.2]
integration = {}
