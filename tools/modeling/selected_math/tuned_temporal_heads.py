import gc, json, time, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.special import logsumexp

def verify_exact_krr_full_loo():
    rng = np.random.default_rng(20261122)
    N, C, lam = (40, 6, 0.25)
    X = rng.normal(size=(N, 12))
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    K = np.exp(-2.0 * (1.0 - X @ X.T))
    Y = np.zeros((N, C), dtype=np.float64)
    Y[np.arange(N), rng.integers(0, C, size=N)] = 1.0
    cf = cho_factor(K + lam * np.eye(N), check_finite=False)
    alpha = cho_solve(cf, Y, check_finite=False)
    Linv = solve_triangular(cf[0], np.eye(N, dtype=np.float64), lower=cf[1], check_finite=False)
    inv_diag = (Linv ** 2).sum(axis=0) if cf[1] else (Linv ** 2).sum(axis=1)
    G_loo_cf = Y - alpha / inv_diag[:, None]
    G_loo_bf = np.empty_like(Y)
    for i in range(N):
        idx = np.arange(N) != i
        a_i = np.linalg.solve(K[np.ix_(idx, idx)] + lam * np.eye(N - 1), Y[idx])
        G_loo_bf[i] = K[i, idx] @ a_i
    err = float(np.max(np.abs(G_loo_cf - G_loo_bf)))
    assert err < 1e-12, f'KRR LOO failed: {err}'
    print(f'[SELF-TEST PASS] Full-matrix KRR LOO vs brute-force delete-one refit: max_err={err:.3e}', flush=True)
    return err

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
    Lp = np.asarray(L, dtype=np.float64) / T
    Lp = Lp - logsumexp(Lp, axis=1, keepdims=True)
    return np.sqrt(np.exp(Lp))

def logsoft_centered_T(L, T=4.0):
    Lp = np.asarray(L, dtype=np.float64) / T
    Lp = Lp - logsumexp(Lp, axis=1, keepdims=True)
    return Lp - Lp.mean(axis=1, keepdims=True)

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

def r10_loo_cosine_top1(Z_unit, n_ref=6000):
    Zr = Z_unit[:n_ref].reshape(600, 10, -1)
    sums = Zr.sum(axis=1)
    means = sums / 10.0
    means_u = means / np.maximum(np.linalg.norm(means, axis=1, keepdims=True), 1e-08)
    S = Z_unit[:n_ref] @ means_u.T
    y_ref = np.repeat(np.arange(600), 10)
    lm = (sums[y_ref] - Z_unit[:n_ref]) / 9.0
    lm /= np.maximum(np.linalg.norm(lm, axis=1, keepdims=True), 1e-08)
    S[np.arange(n_ref), y_ref] = np.sum(Z_unit[:n_ref] * lm, axis=1)
    return float((np.argmax(S, axis=1) == y_ref).mean())

def fit_weighted_ce_f64(X_train, y_train, sample_weights, lam_per_class=0.01, max_iter=120):
    X_t = torch.from_numpy(np.ascontiguousarray(X_train, dtype=np.float64))
    y_t = torch.from_numpy(np.ascontiguousarray(y_train, dtype=np.int64))
    wt_t = torch.from_numpy(np.ascontiguousarray(sample_weights, dtype=np.float64))
    D = X_t.shape[1]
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
    (f_ce + f_pen).backward()
    f_gn = float(torch.sqrt((W.grad ** 2).sum() + (b.grad ** 2).sum()).item())
    return (W.detach().numpy().copy(), b.detach().numpy().copy(), {'final_ce': float(f_ce.item()), 'final_pen': float(f_pen.item()), 'final_tot': float((f_ce + f_pen).item()), 'final_grad': f_gn, 'n_evals': n_evals[0], 'lam_per_class': lam_per_class})

def fit_hier_bw_ce_f64(X_train, y_train, is_black_train, sample_weights, lam_sh=0.005, lam_sp=0.02, max_iter=120):
    X_t = torch.from_numpy(np.ascontiguousarray(X_train, dtype=np.float64))
    y_t = torch.from_numpy(np.ascontiguousarray(y_train, dtype=np.int64))
    mB = torch.from_numpy(np.ascontiguousarray(is_black_train, dtype=bool))
    mW = ~mB
    wt_t = torch.from_numpy(np.ascontiguousarray(sample_weights, dtype=np.float64))
    N, D = X_t.shape
    W_sh = torch.zeros((600, D), dtype=torch.float64, requires_grad=True)
    D_B = torch.zeros((600, D), dtype=torch.float64, requires_grad=True)
    D_W = torch.zeros((600, D), dtype=torch.float64, requires_grad=True)
    b = torch.zeros((600,), dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([W_sh, D_B, D_W, b], lr=1.0, max_iter=max_iter, tolerance_grad=1e-06, tolerance_change=1e-11, history_size=25, line_search_fn='strong_wolfe')
    ce_none = torch.nn.CrossEntropyLoss(reduction='none')
    n_evals = [0]

    def fwd():
        L = torch.empty((N, 600), dtype=torch.float64)
        L[mB] = X_t[mB] @ (W_sh + D_B).t() + b
        L[mW] = X_t[mW] @ (W_sh + D_W).t() + b
        return L

    def closure():
        opt.zero_grad()
        pen = 0.5 * (lam_sh / 600.0) * (W_sh * W_sh).sum() + 0.5 * (lam_sp / 600.0) * ((D_B * D_B).sum() + (D_W * D_W).sum())
        loss = (wt_t * ce_none(fwd(), y_t)).sum() + pen
        loss.backward()
        n_evals[0] += 1
        return loss
    opt.step(closure)
    opt.zero_grad()
    f_ce = (wt_t * ce_none(fwd(), y_t)).sum()
    f_pen = 0.5 * (lam_sh / 600.0) * (W_sh * W_sh).sum() + 0.5 * (lam_sp / 600.0) * ((D_B * D_B).sum() + (D_W * D_W).sum())
    (f_ce + f_pen).backward()
    f_gn = float(torch.sqrt((W_sh.grad ** 2).sum() + (D_B.grad ** 2).sum() + (D_W.grad ** 2).sum() + (b.grad ** 2).sum()).item())
    return (W_sh.detach().numpy().copy(), D_B.detach().numpy().copy(), D_W.detach().numpy().copy(), b.detach().numpy().copy(), {'final_ce': float(f_ce.item()), 'final_pen': float(f_pen.item()), 'final_tot': float((f_ce + f_pen).item()), 'final_grad': f_gn, 'n_evals': n_evals[0], 'lam_sh': lam_sh, 'lam_sp': lam_sp})

def fit_cosface_ce_f64(X_train_unit, y_train, sample_weights, tau=36.0, margin=0.1, max_iter=120):
    X_t = torch.from_numpy(np.ascontiguousarray(X_train_unit, dtype=np.float64))
    y_t = torch.from_numpy(np.ascontiguousarray(y_train, dtype=np.int64))
    wt_t = torch.from_numpy(np.ascontiguousarray(sample_weights, dtype=np.float64))
    N, D = X_t.shape
    W_init = np.zeros((600, D), dtype=np.float64)
    for c in range(600):
        m = X_train_unit[y_train == c].mean(axis=0)
        W_init[c] = m / max(float(np.linalg.norm(m)), 1e-08)
    W = torch.from_numpy(W_init).clone().detach().requires_grad_(True)
    opt = torch.optim.LBFGS([W], lr=1.0, max_iter=max_iter, tolerance_grad=1e-06, tolerance_change=1e-11, history_size=25, line_search_fn='strong_wolfe')
    ce_none = torch.nn.CrossEntropyLoss(reduction='none')
    row_idx = torch.arange(N, dtype=torch.long)
    n_evals = [0]

    def closure():
        opt.zero_grad()
        Wn = W / torch.clamp(torch.linalg.norm(W, dim=1, keepdim=True), min=1e-08)
        cos_sim = X_t @ Wn.t()
        cos_m = cos_sim.clone()
        if margin > 0.0:
            cos_m[row_idx, y_t] = cos_m[row_idx, y_t] - margin
        loss = (wt_t * ce_none(tau * cos_m, y_t)).sum() + 0.0001 * (((W * W).sum(dim=1) - 1.0) ** 2).mean()
        loss.backward()
        n_evals[0] += 1
        return loss
    opt.step(closure)
    opt.zero_grad()
    Wn = W / torch.clamp(torch.linalg.norm(W, dim=1, keepdim=True), min=1e-08)
    cos_m = (X_t @ Wn.t()).clone()
    if margin > 0.0:
        cos_m[row_idx, y_t] = cos_m[row_idx, y_t] - margin
    f_ce = (wt_t * ce_none(tau * cos_m, y_t)).sum()
    f_pen = 0.0001 * (((W * W).sum(dim=1) - 1.0) ** 2).mean()
    (f_ce + f_pen).backward()
    g = W.grad.detach()
    Wn_d = Wn.detach()
    g_tan = g - (g * Wn_d).sum(dim=1, keepdim=True) * Wn_d
    return (Wn_d.numpy().copy(), {'final_ce': float(f_ce.item()), 'final_pen': float(f_pen.item()), 'final_tot': float((f_ce + f_pen).item()), 'final_grad': float(torch.linalg.norm(g).item()), 'final_tangent_grad': float(torch.linalg.norm(g_tan).item()), 'n_evals': n_evals[0], 'tau': tau, 'margin': margin})

def score_twocov_and_c2(Z_f64, is_black, queries, n_ref=6000, reg_w_frac=0.001):
    Z = np.asarray(Z_f64, dtype=np.float64)
    D = Z.shape[1]
    isB = np.asarray(is_black, dtype=bool)
    mu_B = Z[:n_ref][isB[:n_ref]].mean(0, keepdims=True)
    mu_W = Z[:n_ref][~isB[:n_ref]].mean(0, keepdims=True)
    Zc = np.where(isB[:, None], Z - mu_B, Z - mu_W)
    Zr = Zc[:n_ref].reshape(600, 10, D)
    cm = Zr.mean(axis=1)
    resid = (Zr - cm[:, None, :]).reshape(n_ref, D)
    Wm = resid.T @ resid / (n_ref - 600.0)
    Wm = 0.5 * (Wm + Wm.T)
    SB = cm.T @ cm / 600.0
    SB = 0.5 * (SB + SB.T)
    ew, vw = np.linalg.eigh(Wm)
    wh = vw @ np.diag(np.maximum(ew, max(float(ew.max()) * reg_w_frac, 1e-06)) ** (-0.5)) @ vw.T
    eb_raw, vb = np.linalg.eigh(0.5 * (wh @ SB @ wh + (wh @ SB @ wh).T))
    ord_i = np.argsort(-eb_raw)
    e = np.maximum(eb_raw[ord_i] - 0.1, 1e-05)
    M = vb[:, ord_i].T @ wh
    X = Zc @ M.T
    bar_r = X[:n_ref].reshape(600, 10, D).mean(axis=1)
    N_r = 10.0
    sc_tc = np.empty((len(queries), 600), dtype=np.float64)
    coeff = {}
    for qv in (1, 2, 3, 5):
        Q = float(qv)
        AQ = N_r * Q * e / (1.0 + (N_r + Q) * e)
        BQ = N_r * N_r * Q * e * e / ((1.0 + N_r * e) * (1.0 + (N_r + Q) * e))
        coeff[qv] = (AQ, -0.5 * (bar_r * bar_r @ BQ))
    for qi, gs in enumerate(queries):
        AQ, bQ = coeff[len(gs)]
        sc_tc[qi] = bar_r @ (X[gs].mean(axis=0) * AQ) + bQ
    col_r = isB[:n_ref].reshape(600, 10)
    SS_W = np.zeros((D, D), dtype=np.float64)
    df_W = 0.0
    for c in range(600):
        for cv in (True, False):
            m = col_r[c] == cv
            n = int(m.sum())
            if n >= 2:
                v = Zr[c, m]
                v0 = v - v.mean(0, keepdims=True)
                SS_W += v0.T @ v0
                df_W += n - 1
    W_wc = SS_W / max(df_W, 1.0)
    W_wc = 0.5 * (W_wc + W_wc.T)
    ew2, vw2 = np.linalg.eigh(W_wc)
    wh2 = vw2 @ np.diag(np.maximum(ew2, max(float(ew2.max()) * reg_w_frac, 1e-06)) ** (-0.5)) @ vw2.T
    Vr = (Zc @ wh2.T)[:n_ref].reshape(600, 10, D)
    B_cross = np.zeros((D, D), dtype=np.float64)
    n_both = 0
    for c in range(600):
        mB = col_r[c]
        mW = ~mB
        if mB.any() and mW.any():
            mb = Vr[c, mB].mean(0)
            mw = Vr[c, mW].mean(0)
            B_cross += 0.5 * (np.outer(mb, mw) + np.outer(mw, mb))
            n_both += 1
    B_cross = B_cross / max(n_both, 1)
    B_cross = 0.5 * (B_cross + B_cross.T)
    ec_eig, vc_eig = np.linalg.eigh(B_cross)
    ord_c = np.argsort(-ec_eig)
    ec_pos = np.maximum(ec_eig[ord_c], 1e-05)
    M_cc = vc_eig[:, ord_c].T @ wh2
    X_cc = Zc @ M_cc.T
    bar_cc = X_cc[:n_ref].reshape(600, 10, D).mean(axis=1)
    sc_c2 = np.empty((len(queries), 600), dtype=np.float64)
    coeff2 = {}
    for qv in (1, 2, 3, 5):
        Q = float(qv)
        AQ = N_r * Q * ec_pos / (1.0 + (N_r + Q) * ec_pos)
        BQ = N_r * N_r * Q * ec_pos * ec_pos / ((1.0 + N_r * ec_pos) * (1.0 + (N_r + Q) * ec_pos))
        coeff2[qv] = (AQ, -0.5 * (bar_cc * bar_cc @ BQ))
    for qi, gs in enumerate(queries):
        AQ, bQ = coeff2[len(gs)]
        sc_c2[qi] = bar_cc @ (X_cc[gs].mean(axis=0) * AQ) + bQ
    P_plda = np.sqrt(e / (1.0 + e))[:, None] * M
    U = Zc @ P_plda.T
    U /= np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-08)
    Ur = U[:n_ref]
    Uq = U[n_ref:]
    A_te = (Uq @ Ur.T).reshape(len(Uq), 600, 10)
    A_tr = (Ur @ Ur.T).reshape(n_ref, 600, 10)
    owners = np.repeat(np.arange(600), 10)

    def neg_asnorm(G_te, G_tr, k_top=150):
        mz = np.empty(600)
        sz = np.empty(600)
        for c in range(600):
            vals = G_tr[owners != c, c]
            tv = np.partition(vals, len(vals) - k_top)[-k_top:]
            mz[c] = tv.mean()
            sz[c] = max(float(tv.std()), 1e-08)
        Z_te = (G_te - mz[None, :]) / sz[None, :]
        tt = np.partition(G_te, 600 - k_top, axis=1)[:, -k_top:]
        T_te = (G_te - tt.mean(1, keepdims=True)) / np.maximum(tt.std(1, keepdims=True), 1e-08)
        AS_te = 0.5 * Z_te + 0.5 * T_te
        return (np.array([AS_te[gs - n_ref].mean(axis=0) for gs in queries], dtype=np.float64), mz, sz)
    sc_m10_asn, mz1, sz1 = neg_asnorm(A_te.mean(2), A_tr.mean(2))
    sc_lse_asn, mz2, sz2 = neg_asnorm(logsumexp(A_te * 8.0, axis=2) / 8.0, logsumexp(A_tr * 8.0, axis=2) / 8.0)
    del A_te, A_tr
    return (sc_tc, sc_c2, sc_m10_asn, sc_lse_asn, {'mu_B': mu_B, 'mu_W': mu_W, 'M_tc': M, 'e_tc': e, 'bar_tc': bar_r, 'M_cc': M_cc, 'e_cc': ec_pos, 'bar_cc': bar_cc, 'P_plda': P_plda, 'm10_muZ': mz1, 'm10_sdZ': sz1, 'lse_muZ': mz2, 'lse_sdZ': sz2})

def solve_rbf_krr_exact_full_loo_f64(X_unit, queries, gamma=2.0, lam=0.25, k_top=150, n_ref=6000):
    Xr = X_unit[:n_ref]
    Xq = X_unit[n_ref:]
    K_rr = np.exp(-gamma * (1.0 - Xr @ Xr.T))
    K_qr = np.exp(-gamma * (1.0 - Xq @ Xr.T))
    Y = np.zeros((n_ref, 600), dtype=np.float64)
    Y[np.arange(n_ref), np.repeat(np.arange(600), 10)] = 1.0
    A = K_rr.copy()
    A[np.diag_indices(n_ref)] += lam
    cf = cho_factor(A, overwrite_a=True, check_finite=False)
    alpha = cho_solve(cf, Y, check_finite=False)
    G_te = K_qr @ alpha
    Linv = solve_triangular(cf[0], np.eye(n_ref, dtype=np.float64), lower=cf[1], check_finite=False)
    inv_diag = (Linv ** 2).sum(axis=0) if cf[1] else (Linv ** 2).sum(axis=1)
    G_loo = Y - alpha / inv_diag[:, None]
    owners = np.repeat(np.arange(600), 10)
    mz = np.empty(600, dtype=np.float64)
    sz = np.empty(600, dtype=np.float64)
    for c in range(600):
        vals = G_loo[owners != c, c]
        tv = np.partition(vals, len(vals) - k_top)[-k_top:]
        mz[c] = tv.mean()
        sz[c] = max(float(tv.std()), 1e-08)
    Z_te = (G_te - mz[None, :]) / sz[None, :]
    tt = np.partition(G_te, 600 - k_top, axis=1)[:, -k_top:]
    T_te = (G_te - tt.mean(1, keepdims=True)) / np.maximum(tt.std(1, keepdims=True), 1e-08)
    AS_te = 0.5 * Z_te + 0.5 * T_te
    qr = np.array([G_te[gs - n_ref].mean(axis=0) for gs in queries], dtype=np.float64)
    qz = np.array([Z_te[gs - n_ref].mean(axis=0) for gs in queries], dtype=np.float64)
    qa = np.array([AS_te[gs - n_ref].mean(axis=0) for gs in queries], dtype=np.float64)
    del K_rr, K_qr, A, cf, Linv, inv_diag, G_loo, G_te
    return (qr, qz, qa, alpha, mz, sz)
DIVERSE_CKPTS = ['temporal_tuned_a', 'trial017_e05', 'trial028_e05', 'trial004_e05', 'trial011_e05', 'temporal_tuned_b']
pool_sigs = {}
pool_meta = {}
opt_receipts = {}
input_shas = {}
bases = {'A': {}, 'B': {}}
base_info = {}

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
W_GRID = [0.0, 0.01, 0.02, 0.03, 0.05, 0.08, 0.12, 0.16, 0.22, 0.3]
integration = {}
files_sha = {}
