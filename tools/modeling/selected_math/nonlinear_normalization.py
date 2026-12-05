import gc, json, time, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.linalg import cho_factor, cho_solve
from scipy.special import logsumexp

def rowz(x):
    x = np.asarray(x, dtype=np.float64)
    return (x - x.mean(axis=1, keepdims=True)) / np.maximum(x.std(axis=1, keepdims=True), 1e-12)
w_exp = np.exp(-np.arange(5, dtype=np.float64))

def hellinger_T(L, T=6.0):
    lg = L.astype(np.float64) / T
    lg -= logsumexp(lg, axis=1, keepdims=True)
    return np.sqrt(np.exp(lg))

def pca_r10_unit(X, dim, n_ref=6000):
    Xr = X[:n_ref].astype(np.float64)
    mu = Xr.mean(0, keepdims=True)
    sd = np.where(Xr.std(0, keepdims=True) > 1e-06, Xr.std(0, keepdims=True), 1.0)
    Xs = (X.astype(np.float64) - mu) / sd
    if Xs.shape[1] > dim:
        _, _, Vt = np.linalg.svd(Xs[:n_ref], full_matrices=False)
        V = Vt[:dim].T
        Z = Xs @ V
    else:
        V = np.eye(Xs.shape[1])
        Z = Xs
    Z /= np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-08)
    return (Z, mu.ravel().astype(np.float32), sd.ravel().astype(np.float32), V.astype(np.float32))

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
    return (proj, cm, T)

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
        min_d = torch.minimum(min_d, 1.0 - Xs @ C[k])
    for _ in range(n_iter):
        lbl = (Xs @ C.T).argmax(dim=1)
        for k in range(K):
            m = lbl == k
            if m.any():
                v = Xs[m].sum(dim=0)
                C[k] = v / torch.clamp(v.norm(), min=1e-08)
    return C.numpy()

def build_vlad_block(key_unit, val_f32, w_norm, C_cent, starts, counts, end_ref, tau=10.0):
    K = C_cent.shape[0]
    d = val_f32.shape[1]
    G = len(counts)
    tC = torch.from_numpy(C_cent)
    sum_gw = np.zeros(K, dtype=np.float64)
    sum_gwu = np.zeros((K, d), dtype=np.float64)
    for i in range(0, end_ref, 40000):
        j = min(i + 40000, end_ref)
        gam = torch.softmax(tau * (torch.from_numpy(key_unit[i:j]) @ tC.T), dim=1).numpy().astype(np.float64)
        gw = gam * w_norm[i:j, None]
        sum_gw += gw.sum(axis=0)
        sum_gwu += gw.T @ val_f32[i:j].astype(np.float64)
    m_k = sum_gwu / np.maximum(sum_gw[:, None], 1e-08)
    V = np.zeros((G, K, d), dtype=np.float64)
    OK = np.zeros((G, K), dtype=bool)
    W_occ = np.zeros((G, K), dtype=np.float64)
    for g0 in range(0, G, 500):
        g1 = min(g0 + 500, G)
        lo = int(starts[g0])
        hi = int(starts[g1 - 1] + counts[g1 - 1])
        gam = torch.softmax(tau * (torch.from_numpy(key_unit[lo:hi]) @ tC.T), dim=1).numpy().astype(np.float64)
        gw = gam * w_norm[lo:hi, None]
        u_blk = val_f32[lo:hi].astype(np.float64)
        for g in range(g0, g1):
            a = int(starts[g]) - lo
            b = a + int(counts[g])
            if b <= a:
                continue
            gw_g = gw[a:b]
            w_sum = gw_g.sum(axis=0)
            W_occ[g] = w_sum
            ok = w_sum > 0.0001
            OK[g] = ok
            res = gw_g.T @ u_blk[a:b] - w_sum[:, None] * m_k
            V[g] = np.where(ok[:, None], res / (np.sqrt(w_sum[:, None]) + 0.0001), 0.0)
    V = np.sign(V) * np.sqrt(np.abs(V))
    kn = np.linalg.norm(V, axis=2, keepdims=True)
    Vi = np.where(kn > 1e-08, V / np.maximum(kn, 1e-08), 0.0)
    Vs = np.zeros_like(Vi)
    for k in range(K):
        ok_r = OK[:6000, k]
        if ok_r.any():
            mu = Vi[:6000, k][ok_r].mean(0)
            sd = np.where(Vi[:6000, k][ok_r].std(0) > 1e-06, Vi[:6000, k][ok_r].std(0), 1.0)
            Vs[:, k] = np.where(OK[:, k:k + 1], np.clip((Vi[:, k] - mu) / sd, -8.0, 8.0), 0.0)
    Vf = Vs.reshape(G, K * d)
    Vf /= np.maximum(np.linalg.norm(Vf, axis=1, keepdims=True), 1e-08)
    mu_o = W_occ[:6000].mean(0)
    sd_o = np.where(W_occ[:6000].std(0) > 1e-06, W_occ[:6000].std(0), 1.0)
    Wo = np.clip((W_occ - mu_o) / sd_o, -8.0, 8.0)
    Wo /= np.maximum(np.linalg.norm(Wo, axis=1, keepdims=True), 1e-08)
    return (Vf, Wo, m_k.astype(np.float32), float((~OK).mean()))

def apply_asnorm(G_te, G_cohort_r10, queries, k_top=150, n_ref=6000):
    owners = np.repeat(np.arange(600), 10)
    mu_z = np.empty(600, dtype=np.float64)
    sd_z = np.empty(600, dtype=np.float64)
    for c in range(600):
        vals = G_cohort_r10[owners != c, c]
        top_v = np.partition(vals, len(vals) - k_top)[-k_top:]
        mu_z[c] = top_v.mean()
        sd_z[c] = max(top_v.std(), 1e-08)
    Q_raw = np.empty((len(queries), 600), dtype=np.float64)
    Q_zn = np.empty((len(queries), 600), dtype=np.float64)
    Q_asn = np.empty((len(queries), 600), dtype=np.float64)
    Z_te = (G_te - mu_z[None, :]) / sd_z[None, :]
    top_t = np.partition(G_te, 600 - k_top, axis=1)[:, -k_top:]
    mu_t = top_t.mean(axis=1, keepdims=True)
    sd_t = np.maximum(top_t.std(axis=1, keepdims=True), 1e-08)
    T_te = (G_te - mu_t) / sd_t
    AS_te = 0.5 * Z_te + 0.5 * T_te
    for qi, gs in enumerate(queries):
        ix = gs - n_ref
        Q_raw[qi] = G_te[ix].mean(axis=0)
        Q_zn[qi] = Z_te[ix].mean(axis=0)
        Q_asn[qi] = AS_te[ix].mean(axis=0)
    return (Q_raw, Q_zn, Q_asn, mu_z.astype(np.float32), sd_z.astype(np.float32))

def run_kernel_suite(Z, queries, sp_name, n_ref=6000):
    Zr = Z[:n_ref].astype(np.float64)
    Zq = Z[n_ref:].astype(np.float64)
    Gr = Zr @ Zr.T
    Gq = Zq @ Zr.T
    Y = np.zeros((n_ref, 600), dtype=np.float64)
    Y[np.arange(n_ref), np.repeat(np.arange(600), 10)] = 1.0
    sigs = {}
    params = {}
    receipts = {}

    def solve_krr(K_rr, K_qr, lam, tag):
        A = K_rr.copy()
        A[np.diag_indices(n_ref)] += lam
        cf = cho_factor(A, overwrite_a=True, check_finite=False)
        alpha = cho_solve(cf, Y, check_finite=False)
        G_te = K_qr @ alpha
        L = cf[0] if cf[1] else cf[0].T
        from scipy.linalg import solve_triangular
        Linv = solve_triangular(cf[0], np.eye(n_ref, dtype=np.float64), lower=cf[1], check_finite=False)
        inv_diag = (Linv ** 2).sum(axis=0) if cf[1] else (Linv ** 2).sum(axis=1)
        one_minus_H = np.maximum(lam * inv_diag, 0.0001)
        Y_hat_r = Y - lam * alpha
        G_loo = Y_hat_r / one_minus_H[:, None]
        q_raw, q_zn, q_asn, mz, sz = apply_asnorm(G_te, G_loo, queries, k_top=150)
        sigs[f'{sp_name}__{tag}__Raw'] = q_raw
        sigs[f'{sp_name}__{tag}__ZNorm'] = q_zn
        sigs[f'{sp_name}__{tag}__ASNorm'] = q_asn
        params[f'{sp_name}__{tag}__muZ'] = mz
        params[f'{sp_name}__{tag}__sdZ'] = sz
        del A, cf, alpha, Linv, inv_diag, Y_hat_r, G_loo, G_te
        gc.collect()
    solve_krr(Gr, Gq, lam=0.25, tag='LinKRR_l0p25')
    for gam, lam in [(1.0, 0.25), (2.0, 0.25), (4.0, 0.25)]:
        gtag = f'RBF_g{int(gam)}'
        solve_krr(np.exp(-gam * (1.0 - Gr)), np.exp(-gam * (1.0 - Gq)), lam=lam, tag=gtag)
    solve_krr((0.5 + 0.5 * Gr) ** 3, (0.5 + 0.5 * Gq) ** 3, lam=0.25, tag='Poly3_KRR')
    lam_ce = 0.002 if sp_name.startswith('CNN') else 0.02
    D = Z.shape[1]
    X_tr = torch.from_numpy(Zr.astype(np.float32))
    y_tr = torch.repeat_interleave(torch.arange(600, dtype=torch.long), 10)
    X_te = torch.from_numpy(Zq.astype(np.float32))
    W = torch.zeros((600, D), dtype=torch.float32, requires_grad=True)
    b = torch.zeros(600, dtype=torch.float32, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], lr=1.0, max_iter=120, history_size=25, line_search_fn='strong_wolfe', tolerance_grad=1e-06, tolerance_change=1e-09)
    last_l = [0.0]
    ne = [0]

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(X_tr @ W.T + b, y_tr) + 0.5 * lam_ce * (W * W).sum() / 600.0
        loss.backward()
        last_l[0] = float(loss.item())
        ne[0] += 1
        return loss
    opt.step(closure)
    gn = float(torch.sqrt((W.grad ** 2).sum() + (b.grad ** 2).sum()).item())
    with torch.no_grad():
        g_te_ce = (X_te @ W.T + b).numpy().astype(np.float64)
        g_tr_ce = (X_tr @ W.T + b).numpy().astype(np.float64)
    q_ce_raw, q_ce_zn, q_ce_asn, mz_ce, sz_ce = apply_asnorm(g_te_ce, g_tr_ce, queries, k_top=150)
    sigs[f'{sp_name}__LinCE__Raw'] = q_ce_raw
    sigs[f'{sp_name}__LinCE__ASNorm'] = q_ce_asn
    params[f'{sp_name}__LinCE_W'] = W.detach().numpy()
    params[f'{sp_name}__LinCE_b'] = b.detach().numpy()
    receipts[f'{sp_name}__LinCE'] = {'loss': last_l[0], 'grad_norm': gn, 'n_evals': ne[0]}
    Xr = Zr.reshape(600, 10, D)
    gmu = Xr.mean(axis=(0, 1))
    Xc = Xr - gmu
    cm = Xc.mean(axis=1)
    Wm = np.einsum('cgd,cge->de', Xc - cm[:, None, :], Xc - cm[:, None, :]) / (600.0 * 9.0)
    Wm = 0.5 * (Wm + Wm.T)
    Bm = cm.T @ cm / 599.0 - Wm / 10.0
    Bm = 0.5 * (Bm + Bm.T)
    ew, vw = np.linalg.eigh(Wm)
    wh = vw @ np.diag(np.maximum(ew, max(float(ew.max()) * 0.001, 1e-06)) ** (-0.5)) @ vw.T
    eb, vb = np.linalg.eigh(0.5 * (wh @ Bm @ wh + (wh @ Bm @ wh).T))
    eb = np.maximum(eb, 1e-05)
    P_plda = np.sqrt(eb / (1.0 + eb))[:, None] * (vb.T @ wh)
    U_all = (Z - gmu) @ P_plda.T
    U_all /= np.maximum(np.linalg.norm(U_all, axis=1, keepdims=True), 1e-08)
    Ur = U_all[:n_ref]
    Uq = U_all[n_ref:]
    A_te = (Uq @ Ur.T).reshape(len(Uq), 600, 10)
    A_tr = (Ur @ Ur.T).reshape(n_ref, 600, 10)
    for mnm, fn in [('Parzen10_Mean', lambda A: A.mean(axis=2)), ('Parzen10_Top3', lambda A: np.sort(A, axis=2)[:, :, -3:].mean(axis=2)), ('Parzen10_LSE8', lambda A: logsumexp(8.0 * A, axis=2) / 8.0)]:
        G_t = fn(A_te)
        G_r = fn(A_tr)
        qr, qz, qa, mz, sz = apply_asnorm(G_t, G_r, queries, k_top=150)
        sigs[f'{sp_name}__{mnm}__Raw'] = qr
        sigs[f'{sp_name}__{mnm}__ASNorm'] = qa
    params[f'{sp_name}__P_plda'] = P_plda.astype(np.float32)
    params[f'{sp_name}__gmu'] = gmu.astype(np.float32)
    return (sigs, params, receipts)
pool_data = {}
all_receipts = {}
solo_rep = {}
int_rep = {}
WS = [-0.05, -0.02, 0.0, 0.02, 0.04, 0.06, 0.08, 0.1, 0.15, 0.2]
