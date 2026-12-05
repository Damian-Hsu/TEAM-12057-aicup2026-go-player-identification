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

def hellinger_T(L, T=6.0):
    Lp = L / T
    Lp = Lp - logsumexp(Lp, axis=1, keepdims=True)
    return np.sqrt(np.exp(Lp))

def prep_r10_unit_f64(X, n_ref=6000):
    Xf = np.asarray(X, dtype=np.float64)
    mu = Xf[:n_ref].mean(0, keepdims=True)
    sd = Xf[:n_ref].std(0, keepdims=True)
    sd = np.where(sd > 1e-06, sd, 1.0)
    Xz = np.clip((Xf - mu) / sd, -8.0, 8.0)
    Xz /= np.maximum(np.linalg.norm(Xz, axis=1, keepdims=True), 1e-08)
    return (Xz, mu, sd)

def pca_r10_unit_f64(X, dim=512, n_ref=6000):
    Xz, mu, sd = prep_r10_unit_f64(X, n_ref=n_ref)
    mu_p = Xz[:n_ref].mean(0, keepdims=True)
    Xc = Xz - mu_p
    _, _, Vt = np.linalg.svd(Xc[:n_ref], full_matrices=False)
    k = min(dim, Vt.shape[0])
    V = Vt[:k].T
    Z = Xc @ V
    Z /= np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-08)
    return (Z, {'mu': mu, 'sd': sd, 'mu_p': mu_p, 'V': V})

def r10_loo_cosine_top1(Z_unit, n_ref=6000):
    Zr = Z_unit[:n_ref].reshape(600, 10, -1)
    sums = Zr.sum(axis=1)
    means = sums / 10.0
    means_u = means / np.maximum(np.linalg.norm(means, axis=1, keepdims=True), 1e-08)
    S = Z_unit[:n_ref] @ means_u.T
    y_ref = np.repeat(np.arange(600), 10)
    loo_means = (sums[y_ref] - Z_unit[:n_ref]) / 9.0
    loo_means /= np.maximum(np.linalg.norm(loo_means, axis=1, keepdims=True), 1e-08)
    S[np.arange(n_ref), y_ref] = np.sum(Z_unit[:n_ref] * loo_means, axis=1)
    return float((np.argmax(S, axis=1) == y_ref).mean())

def make_color_balanced_weights(is_black_ref):
    isB = np.asarray(is_black_ref, dtype=bool).reshape(600, 10)
    w = np.empty((600, 10), dtype=np.float64)
    for c in range(600):
        nB = int(isB[c].sum())
        nW = 10 - nB
        if nB > 0 and nW > 0:
            w[c, isB[c]] = 0.5 / nB
            w[c, ~isB[c]] = 0.5 / nW
        else:
            w[c, :] = 0.1
    w = w.reshape(-1)
    return w / w.sum()

def fit_weighted_ce_f64(X_train, y_train, sample_weights=None, lam_per_class=0.01, max_iter=120):
    X_t = torch.from_numpy(np.ascontiguousarray(X_train, dtype=np.float64))
    y_t = torch.from_numpy(np.ascontiguousarray(y_train, dtype=np.int64))
    N, D = X_t.shape
    if sample_weights is None:
        wt_t = torch.full((N,), 1.0 / N, dtype=torch.float64)
    else:
        wt_t = torch.from_numpy(np.ascontiguousarray(sample_weights, dtype=np.float64))
    W = torch.zeros((600, D), dtype=torch.float64, requires_grad=True)
    b = torch.zeros((600,), dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], lr=1.0, max_iter=max_iter, tolerance_grad=1e-06, tolerance_change=1e-11, history_size=25, line_search_fn='strong_wolfe')
    ce_none = torch.nn.CrossEntropyLoss(reduction='none')
    n_evals = [0]

    def closure():
        opt.zero_grad()
        loss = (wt_t * ce_none(X_t @ W.t() + b, y_t)).sum() + 0.5 * lam_per_class * (W * W).sum() / 600.0
        loss.backward()
        n_evals[0] += 1
        return loss
    opt.step(closure)
    opt.zero_grad()
    f_ce = (wt_t * ce_none(X_t @ W.t() + b, y_t)).sum()
    f_pen = 0.5 * lam_per_class * (W * W).sum() / 600.0
    f_tot = f_ce + f_pen
    f_tot.backward()
    f_gn = float(torch.sqrt((W.grad * W.grad).sum() + (b.grad * b.grad).sum()).item())
    return (W.detach().numpy().copy(), b.detach().numpy().copy(), {'final_ce': float(f_ce.item()), 'final_pen': float(f_pen.item()), 'final_tot': float(f_tot.item()), 'final_grad': f_gn, 'n_evals': n_evals[0], 'lam_per_class': lam_per_class})

def fit_hier_bw_ce_f64(X_train, y_train, is_black_train, sample_weights=None, lam_sh=0.01, lam_sp=0.03, max_iter=120):
    X_t = torch.from_numpy(np.ascontiguousarray(X_train, dtype=np.float64))
    y_t = torch.from_numpy(np.ascontiguousarray(y_train, dtype=np.int64))
    mB = torch.from_numpy(np.ascontiguousarray(is_black_train, dtype=bool))
    mW = ~mB
    N, D = X_t.shape
    if sample_weights is None:
        wt_t = torch.full((N,), 1.0 / N, dtype=torch.float64)
    else:
        wt_t = torch.from_numpy(np.ascontiguousarray(sample_weights, dtype=np.float64))
    W_sh = torch.zeros((600, D), dtype=torch.float64, requires_grad=True)
    D_B = torch.zeros((600, D), dtype=torch.float64, requires_grad=True)
    D_W = torch.zeros((600, D), dtype=torch.float64, requires_grad=True)
    b = torch.zeros((600,), dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([W_sh, D_B, D_W, b], lr=1.0, max_iter=max_iter, tolerance_grad=1e-06, tolerance_change=1e-11, history_size=25, line_search_fn='strong_wolfe')
    ce_none = torch.nn.CrossEntropyLoss(reduction='none')
    n_evals = [0]

    def forward_logits():
        L = torch.empty((N, 600), dtype=torch.float64)
        L[mB] = X_t[mB] @ (W_sh + D_B).t() + b
        L[mW] = X_t[mW] @ (W_sh + D_W).t() + b
        return L

    def closure():
        opt.zero_grad()
        L = forward_logits()
        ce_loss = (wt_t * ce_none(L, y_t)).sum()
        pen = 0.5 * (lam_sh / 600.0) * (W_sh * W_sh).sum() + 0.5 * (lam_sp / 600.0) * ((D_B * D_B).sum() + (D_W * D_W).sum())
        loss = ce_loss + pen
        loss.backward()
        n_evals[0] += 1
        return loss
    opt.step(closure)
    opt.zero_grad()
    L = forward_logits()
    f_ce = (wt_t * ce_none(L, y_t)).sum()
    f_pen = 0.5 * (lam_sh / 600.0) * (W_sh * W_sh).sum() + 0.5 * (lam_sp / 600.0) * ((D_B * D_B).sum() + (D_W * D_W).sum())
    f_tot = f_ce + f_pen
    f_tot.backward()
    f_gn = float(torch.sqrt((W_sh.grad ** 2).sum() + (D_B.grad ** 2).sum() + (D_W.grad ** 2).sum() + (b.grad ** 2).sum()).item())
    e_sh = float((W_sh.detach() ** 2).sum().item())
    e_sp = float(((D_B.detach() ** 2).sum() + (D_W.detach() ** 2).sum()).item())
    return (W_sh.detach().numpy().copy(), D_B.detach().numpy().copy(), D_W.detach().numpy().copy(), b.detach().numpy().copy(), {'final_ce': float(f_ce.item()), 'final_pen': float(f_pen.item()), 'final_tot': float(f_tot.item()), 'final_grad': f_gn, 'n_evals': n_evals[0], 'lam_sh': lam_sh, 'lam_sp': lam_sp, 'spec_weight_energy_frac': e_sp / max(e_sh + e_sp, 1e-12)})

def score_hier_bw(X_all, is_black_all, W_sh, D_B, D_W, b, queries):
    L_all = np.empty((len(X_all), 600), dtype=np.float64)
    mB = np.asarray(is_black_all, dtype=bool)
    mW = ~mB
    L_all[mB] = X_all[mB] @ (W_sh + D_B).T + b[None, :]
    L_all[mW] = X_all[mW] @ (W_sh + D_W).T + b[None, :]
    sc_full = np.array([L_all[gs].mean(axis=0) for gs in queries], dtype=np.float64)
    L_sh = X_all @ W_sh.T + b[None, :]
    sc_sh = np.array([L_sh[gs].mean(axis=0) for gs in queries], dtype=np.float64)
    return (sc_full, sc_sh, L_all)

def run_set2set_color_suite(Z_f64, is_black, queries, sp_name, n_ref=6000, reg_w_frac=0.001):
    Z = np.asarray(Z_f64, dtype=np.float64)
    D = Z.shape[1]
    isB = np.asarray(is_black, dtype=bool)
    mu_B = Z[:n_ref][isB[:n_ref]].mean(0, keepdims=True)
    mu_W = Z[:n_ref][~isB[:n_ref]].mean(0, keepdims=True)
    Zc = np.where(isB[:, None], Z - mu_B, Z - mu_W)
    Xr = Zc[:n_ref].reshape(600, 10, D)
    cm = Xr.mean(axis=1)
    resid = (Xr - cm[:, None, :]).reshape(n_ref, D)
    Wm = resid.T @ resid / (n_ref - 600.0)
    Wm = 0.5 * (Wm + Wm.T)
    Bm = cm.T @ cm / 599.0 - Wm / 10.0
    Bm = 0.5 * (Bm + Bm.T)
    ew, vw = np.linalg.eigh(Wm)
    wh = vw @ np.diag(np.maximum(ew, max(float(ew.max()) * reg_w_frac, 1e-06)) ** (-0.5)) @ vw.T
    eb, vb = np.linalg.eigh(0.5 * (wh @ Bm @ wh + (wh @ Bm @ wh).T))
    eb = np.maximum(eb, 1e-05)
    P_plda = np.sqrt(eb / (1.0 + eb))[:, None] * (vb.T @ wh)
    U = Zc @ P_plda.T
    U /= np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-08)
    Ur = U[:n_ref]
    Uq = U[n_ref:]
    col_r = isB[:n_ref].reshape(600, 10)
    col_q = isB[n_ref:]
    col_r_flat = isB[:n_ref]
    A_te = (Uq @ Ur.T).reshape(len(Uq), 600, 10)
    A_tr = (Ur @ Ur.T).reshape(n_ref, 600, 10)
    owners = np.repeat(np.arange(600), 10)
    same_mask_tr = col_r_flat[:, None, None] == col_r[None, :, :]
    nonself_tr = (owners[:, None] != np.arange(600)[None, :])[:, :, None]
    m_sc = same_mask_tr & nonself_tr
    m_cc = ~same_mask_tr & nonself_tr
    mu_sc = float(A_tr[m_sc].mean())
    sd_sc = max(float(A_tr[m_sc].std()), 1e-08)
    mu_cc = float(A_tr[m_cc].mean())
    sd_cc = max(float(A_tr[m_cc].std()), 1e-08)

    def agg_color_split(A_mat, q_cols, m0=2.5):
        same_m = q_cols[:, None, None] == col_r[None, :, :]
        cross_m = ~same_m
        A_sc = (A_mat - mu_sc) / sd_sc
        A_cc = (A_mat - mu_cc) / sd_cc
        n_sc = same_m.sum(axis=2).astype(np.float64)
        n_cc = cross_m.sum(axis=2).astype(np.float64)
        sum_sc = (A_sc * same_m).sum(axis=2)
        sum_cc = (A_cc * cross_m).sum(axis=2)
        mean_sc = np.where(n_sc > 0, sum_sc / np.maximum(n_sc, 1.0), 0.0)
        mean_cc = np.where(n_cc > 0, sum_cc / np.maximum(n_cc, 1.0), 0.0)
        w_sc = 1.5 * n_sc / (1.5 * n_sc + 1.0 * n_cc + m0)
        w_cc = 1.0 * n_cc / (1.5 * n_sc + 1.0 * n_cc + m0)
        return w_sc * mean_sc + w_cc * mean_cc

    def agg_color_lse(A_mat, q_cols, temp=8.0, m0=2.5):
        same_m = q_cols[:, None, None] == col_r[None, :, :]
        cross_m = ~same_m
        n_sc = same_m.sum(axis=2).astype(np.float64)
        n_cc = cross_m.sum(axis=2).astype(np.float64)
        A_sc_m = np.where(same_m, A_mat * temp, -1000000000.0)
        A_cc_m = np.where(cross_m, A_mat * temp, -1000000000.0)
        lse_sc = np.where(n_sc > 0, (logsumexp(A_sc_m, axis=2) - np.log(np.maximum(n_sc, 1.0))) / temp, 0.0)
        lse_cc = np.where(n_cc > 0, (logsumexp(A_cc_m, axis=2) - np.log(np.maximum(n_cc, 1.0))) / temp, 0.0)
        lse_sc = (lse_sc - mu_sc) / sd_sc
        lse_cc = (lse_cc - mu_cc) / sd_cc
        w_sc = 1.5 * n_sc / (1.5 * n_sc + 1.0 * n_cc + m0)
        w_cc = 1.0 * n_cc / (1.5 * n_sc + 1.0 * n_cc + m0)
        return w_sc * lse_sc + w_cc * lse_cc

    def apply_negcohort_asnorm(G_te, G_tr, k_top=150):
        mu_z = np.empty(600, dtype=np.float64)
        sd_z = np.empty(600, dtype=np.float64)
        for c in range(600):
            vals = G_tr[owners != c, c]
            tv = np.partition(vals, len(vals) - k_top)[-k_top:]
            mu_z[c] = tv.mean()
            sd_z[c] = max(float(tv.std()), 1e-08)
        Z_te = (G_te - mu_z[None, :]) / sd_z[None, :]
        tt = np.partition(G_te, 600 - k_top, axis=1)[:, -k_top:]
        T_te = (G_te - tt.mean(1, keepdims=True)) / np.maximum(tt.std(1, keepdims=True), 1e-08)
        AS_te = 0.5 * Z_te + 0.5 * T_te
        qr = np.array([G_te[gs - n_ref].mean(axis=0) for gs in queries], dtype=np.float64)
        qa = np.array([AS_te[gs - n_ref].mean(axis=0) for gs in queries], dtype=np.float64)
        return (qr, qa, mu_z, sd_z)
    sigs = {}
    p_out = {f'S2S__{sp_name}__mu_B': mu_B, f'S2S__{sp_name}__mu_W': mu_W, f'S2S__{sp_name}__P_plda': P_plda, f'S2S__{sp_name}__ch_stats': np.array([mu_sc, sd_sc, mu_cc, sd_cc], dtype=np.float64)}
    methods = [('Mean10', A_te.mean(axis=2), A_tr.mean(axis=2)), ('LSE8', logsumexp(A_te * 8.0, axis=2) / 8.0, logsumexp(A_tr * 8.0, axis=2) / 8.0), ('Top2', np.partition(A_te, 8, axis=2)[:, :, 8:].mean(axis=2), np.partition(A_tr, 8, axis=2)[:, :, 8:].mean(axis=2)), ('ColorSplit_Mean', agg_color_split(A_te, col_q), agg_color_split(A_tr, col_r_flat)), ('ColorSplit_LSE8', agg_color_lse(A_te, col_q, temp=8.0), agg_color_lse(A_tr, col_r_flat, temp=8.0))]
    for mnm, G_te, G_tr in methods:
        qr, qa, mz, sz = apply_negcohort_asnorm(G_te, G_tr, k_top=150)
        sigs[f'S2S_{mnm}__{sp_name}__Raw'] = qr
        sigs[f'S2S_{mnm}__{sp_name}__ASNorm'] = qa
        p_out[f'S2S_{mnm}__{sp_name}__muZ'] = mz
        p_out[f'S2S_{mnm}__{sp_name}__sdZ'] = sz
    del A_te, A_tr, same_mask_tr, nonself_tr, m_sc, m_cc
    return (sigs, p_out)
pool_sigs = {}
pool_meta = {}
opt_receipts = {}
bases = {'A': {}, 'B': {}}
base_info = {}

def q1_same_color_stats(sc, meta):
    y = meta['y']
    q = meta['q']
    queries = meta['queries']
    isB = meta['is_black']
    cand_nB = meta['cand_nB']
    u = uvec(sc, y)
    lo, hi = ([], [])
    for qi in range(len(y)):
        if q[qi] != 1:
            continue
        qb = bool(isB[queries[qi][0]])
        ns = int(cand_nB[y[qi]]) if qb else int(10 - cand_nB[y[qi]])
        if ns <= 3:
            lo.append(u[qi])
        elif ns >= 7:
            hi.append(u[qi])
    return (float(np.mean(lo)), float(np.mean(hi)), float(np.mean(hi) - np.mean(lo)))

def corr_top20(sc, ref_sc):
    rs = []
    for i in range(len(sc)):
        idx = np.argpartition(-ref_sc[i], 20)[:20]
        a, b = (sc[i, idx], ref_sc[i, idx])
        sa, sb = (a.std(), b.std())
        if sa > 1e-12 and sb > 1e-12:
            rs.append(float(np.corrcoef(a, b)[0, 1]))
    return float(np.mean(rs))
standalone = {}
W_GRID = [0.0, 0.01, 0.02, 0.03, 0.05, 0.08, 0.12, 0.16, 0.22]
integration = {}
files_sha = {}
