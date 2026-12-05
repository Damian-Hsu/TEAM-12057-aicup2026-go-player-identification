import gc, json, time, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.linalg import cho_factor, cho_solve, solve_triangular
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

def fit_full_ce_proper_f64(X_train, y_train, lam_per_class=0.01, max_iter=120):
    X_t = torch.from_numpy(np.ascontiguousarray(X_train, dtype=np.float64))
    y_t = torch.from_numpy(np.ascontiguousarray(y_train, dtype=np.int64))
    D = X_t.shape[1]
    W = torch.zeros((600, D), dtype=torch.float64, requires_grad=True)
    b = torch.zeros((600,), dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], lr=1.0, max_iter=max_iter, tolerance_grad=1e-06, tolerance_change=1e-11, history_size=25, line_search_fn='strong_wolfe')
    ce = torch.nn.CrossEntropyLoss()
    n_evals = [0]

    def closure():
        opt.zero_grad()
        logits = X_t @ W.t() + b
        loss = ce(logits, y_t) + 0.5 * lam_per_class * (W * W).sum() / 600.0
        loss.backward()
        n_evals[0] += 1
        return loss
    loss_f = opt.step(closure)
    gn = float(torch.sqrt((W.grad * W.grad).sum() + (b.grad * b.grad).sum()).item())
    return (W.detach().numpy().copy(), b.detach().numpy().copy(), {'loss': float(loss_f.item()), 'grad_norm': gn, 'n_evals': n_evals[0], 'lam_per_class': lam_per_class})

def fit_cosface_ce_f64(X_train_unit, y_train, tau=40.0, margin=0.0, max_iter=120):
    X_t = torch.from_numpy(np.ascontiguousarray(X_train_unit, dtype=np.float64))
    y_t = torch.from_numpy(np.ascontiguousarray(y_train, dtype=np.int64))
    N, D = X_t.shape
    W_init = np.zeros((600, D), dtype=np.float64)
    for c in range(600):
        m = X_train_unit[y_train == c].mean(axis=0)
        W_init[c] = m / max(float(np.linalg.norm(m)), 1e-08)
    W = torch.from_numpy(W_init).clone().detach().requires_grad_(True)
    opt = torch.optim.LBFGS([W], lr=1.0, max_iter=max_iter, tolerance_grad=1e-06, tolerance_change=1e-11, history_size=25, line_search_fn='strong_wolfe')
    ce = torch.nn.CrossEntropyLoss()
    row_idx = torch.arange(N, dtype=torch.long)
    n_evals = [0]

    def closure():
        opt.zero_grad()
        Wn = W / torch.clamp(torch.linalg.norm(W, dim=1, keepdim=True), min=1e-08)
        cos_sim = X_t @ Wn.t()
        if margin > 0.0:
            cos_m = cos_sim.clone()
            cos_m[row_idx, y_t] = cos_m[row_idx, y_t] - margin
            logits = tau * cos_m
        else:
            logits = tau * cos_sim
        norm_sq = (W * W).sum(dim=1)
        loss = ce(logits, y_t) + 0.0001 * ((norm_sq - 1.0) ** 2).mean()
        loss.backward()
        n_evals[0] += 1
        return loss
    loss_f = opt.step(closure)
    Wn = W.detach().numpy()
    Wn = Wn / np.maximum(np.linalg.norm(Wn, axis=1, keepdims=True), 1e-08)
    gn = float(torch.linalg.norm(W.grad).item())
    return (Wn, {'loss': float(loss_f.item()), 'grad_norm': gn, 'n_evals': n_evals[0], 'tau': tau, 'margin': margin})

def apply_asnorm_f64(G_te, G_cohort_r10, queries, k_top=150, n_ref=6000):
    owners = np.repeat(np.arange(600), 10)
    mu_z = np.empty(600, dtype=np.float64)
    sd_z = np.empty(600, dtype=np.float64)
    for c in range(600):
        vals = G_cohort_r10[owners != c, c]
        top_v = np.partition(vals, len(vals) - k_top)[-k_top:]
        mu_z[c] = top_v.mean()
        sd_z[c] = max(float(top_v.std()), 1e-08)
    Z_te = (G_te - mu_z[None, :]) / sd_z[None, :]
    top_t = np.partition(G_te, 600 - k_top, axis=1)[:, -k_top:]
    mu_t = top_t.mean(axis=1, keepdims=True)
    sd_t = np.maximum(top_t.std(axis=1, keepdims=True), 1e-08)
    T_te = (G_te - mu_t) / sd_t
    AS_te = 0.5 * Z_te + 0.5 * T_te
    Nq = len(queries)
    Q_raw = np.empty((Nq, 600), dtype=np.float64)
    Q_zn = np.empty((Nq, 600), dtype=np.float64)
    Q_asn = np.empty((Nq, 600), dtype=np.float64)
    for qi, gs in enumerate(queries):
        ix = gs - n_ref
        Q_raw[qi] = G_te[ix].mean(axis=0)
        Q_zn[qi] = Z_te[ix].mean(axis=0)
        Q_asn[qi] = AS_te[ix].mean(axis=0)
    return (Q_raw, Q_zn, Q_asn, mu_z, sd_z)

def solve_krr_exact_loo_f64(K_rr, K_qr, queries, lam=0.25, n_ref=6000):
    Y = np.zeros((n_ref, 600), dtype=np.float64)
    Y[np.arange(n_ref), np.repeat(np.arange(600), 10)] = 1.0
    A = K_rr.copy()
    A[np.diag_indices(n_ref)] += lam
    cf = cho_factor(A, overwrite_a=True, check_finite=False)
    alpha = cho_solve(cf, Y, check_finite=False)
    G_te = K_qr @ alpha
    Linv = solve_triangular(cf[0], np.eye(n_ref, dtype=np.float64), lower=cf[1], check_finite=False)
    inv_diag = (Linv ** 2).sum(axis=0) if cf[1] else (Linv ** 2).sum(axis=1)
    one_minus_H = np.maximum(lam * inv_diag, 0.0001)
    Y_hat_r = Y - lam * alpha
    G_loo = Y_hat_r / one_minus_H[:, None]
    q_raw, q_zn, q_asn, mz, sz = apply_asnorm_f64(G_te, G_loo, queries, k_top=150, n_ref=n_ref)
    del A, cf, Linv, inv_diag, Y_hat_r, G_loo, G_te
    return (q_raw, q_zn, q_asn, alpha, mz, sz)

def pool_robust_poe(L_all, queries, T_scale, eps=0.015):
    L_cal = L_all / T_scale
    log_p = L_cal - logsumexp(L_cal, axis=1, keepdims=True)
    P_all = np.exp(log_p)
    lp = np.log((1.0 - eps) * P_all + eps / 600.0)
    return np.array([lp[gs].sum(axis=0) for gs in queries], dtype=np.float64)
pool_sigs = {}
pool_meta = {}
opt_receipts = {}
r10_loo_receipts = {}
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
W_GRID = [0.0, 0.01, 0.02, 0.03, 0.05, 0.08, 0.12, 0.16, 0.22, 0.3, 0.4]
integration = {}
files_sha = {}
