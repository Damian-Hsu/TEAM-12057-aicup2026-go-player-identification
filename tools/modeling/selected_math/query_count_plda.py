import gc, json, time, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from scipy.stats import multivariate_normal

def verify_exact_plda_against_direct_logpdf():
    rng = np.random.default_rng(20261122)
    D, N_r, C_test = (6, 10, 5)
    e = rng.uniform(0.05, 2.5, size=D)
    Xr = rng.normal(size=(C_test, N_r, D))
    ar = rng.uniform(0.5, 1.5, size=(C_test, N_r))
    max_err_m5 = 0.0
    max_err_m6 = 0.0
    for Q in (1, 2, 3, 5):
        Xq = rng.normal(size=(Q, D))
        aq = rng.uniform(0.5, 1.5, size=Q)
        direct_m5 = np.zeros(C_test)
        direct_m6 = np.zeros(C_test)
        for c in range(C_test):
            for i in range(D):
                x_all = np.concatenate([Xr[c, :, i], Xq[:, i]])
                cov_all = e[i] * np.ones((N_r + Q, N_r + Q)) + np.eye(N_r + Q)
                cov_r = e[i] * np.ones((N_r, N_r)) + np.eye(N_r)
                cov_q = e[i] * np.ones((Q, Q)) + np.eye(Q)
                direct_m5[c] += multivariate_normal.logpdf(x_all, mean=np.zeros(N_r + Q), cov=cov_all) - multivariate_normal.logpdf(Xr[c, :, i], mean=np.zeros(N_r), cov=cov_r) - multivariate_normal.logpdf(Xq[:, i], mean=np.zeros(Q), cov=cov_q)
                a_all = np.concatenate([ar[c], aq])
                h_all = e[i] * np.ones((N_r + Q, N_r + Q)) + np.diag(1.0 / a_all)
                h_r = e[i] * np.ones((N_r, N_r)) + np.diag(1.0 / ar[c])
                h_q = e[i] * np.ones((Q, Q)) + np.diag(1.0 / aq)
                direct_m6[c] += multivariate_normal.logpdf(x_all, mean=np.zeros(N_r + Q), cov=h_all) - multivariate_normal.logpdf(Xr[c, :, i], mean=np.zeros(N_r), cov=h_r) - multivariate_normal.logpdf(Xq[:, i], mean=np.zeros(Q), cov=h_q)
        bar_r = Xr.mean(axis=1)
        bar_q = Xq.mean(axis=0)
        AQ = N_r * Q * e / (1.0 + (N_r + Q) * e)
        BQ = N_r * N_r * Q * e * e / ((1.0 + N_r * e) * (1.0 + (N_r + Q) * e))
        cf_m5 = bar_r @ (bar_q * AQ) - 0.5 * (bar_r * bar_r @ BQ)
        err5 = float(np.max(np.abs(direct_m5 - direct_m5[0] - (cf_m5 - cf_m5[0]))))
        max_err_m5 = max(max_err_m5, err5)
        Nr_eff = ar.sum(axis=1)
        Sr_wt = (ar[:, :, None] * Xr).sum(axis=1)
        Q_eff = float(aq.sum())
        Sq = (aq[:, None] * Xq).sum(axis=0)
        denom_r = 1.0 + Nr_eff[:, None] * e[None, :]
        sum_r_only = (0.5 * (e[None, :] / denom_r) * (Sr_wt * Sr_wt)).sum(axis=1)
        log_denom_r = np.log(denom_r).sum(axis=1)
        denom_tot = 1.0 + (Nr_eff[:, None] + Q_eff) * e[None, :]
        S_tot = Sr_wt + Sq[None, :]
        cf_m6 = 0.5 * (e[None, :] / denom_tot * (S_tot * S_tot)).sum(axis=1) - sum_r_only - 0.5 * (np.log(denom_tot).sum(axis=1) - log_denom_r)
        err6 = float(np.max(np.abs(direct_m6 - direct_m6[0] - (cf_m6 - cf_m6[0]))))
        max_err_m6 = max(max_err_m6, err6)
    assert max_err_m5 < 1e-12 and max_err_m6 < 1e-12, f'Direct logpdf mismatch! M5={max_err_m5}, M6={max_err_m6}'
    print(f'[SELF-TEST PASS] Direct multivariate_normal.logpdf vs closed-form LLR (Q=1,2,3,5): max_err M5={max_err_m5:.3e}, M6={max_err_m6:.3e}', flush=True)
    return {'max_err_m5_vs_logpdf': max_err_m5, 'max_err_m6_vs_logpdf': max_err_m6}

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
    lg = L.astype(np.float64) / T
    lg -= logsumexp(lg, axis=1, keepdims=True)
    return np.sqrt(np.exp(lg))

def pca_r10_unit_f64(X, dim, n_ref=6000):
    Xr = X[:n_ref].astype(np.float64)
    mu = Xr.mean(0, keepdims=True)
    sd = np.where(Xr.std(0, keepdims=True) > 1e-06, Xr.std(0, keepdims=True), 1.0)
    Xs = (X.astype(np.float64) - mu) / sd
    if Xs.shape[1] > dim:
        _, _, Vt = np.linalg.svd(Xs[:n_ref], full_matrices=False)
        V = Vt[:dim].T
        Z = Xs @ V
    else:
        V = np.eye(Xs.shape[1], dtype=np.float64)
        Z = Xs
    Z /= np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-08)
    return (Z, mu, sd, V)

def fit_two_cov_basis_r10(Z_f64, n_ref=6000, reg_w_frac=0.001):
    Z = np.asarray(Z_f64, dtype=np.float64)
    gmu = Z[:n_ref].mean(0, keepdims=True)
    Z0 = Z - gmu
    Zr = Z0[:n_ref].reshape(600, 10, -1)
    cmeans = Zr.mean(axis=1)
    resid = (Zr - cmeans[:, None, :]).reshape(n_ref, -1)
    Wm = resid.T @ resid / (n_ref - 600.0)
    Wm = 0.5 * (Wm + Wm.T)
    SB = cmeans.T @ cmeans / 600.0
    SB = 0.5 * (SB + SB.T)
    ew, vw = np.linalg.eigh(Wm)
    ew_reg = np.maximum(ew, max(float(ew.max()) * reg_w_frac, 1e-06))
    wh = vw @ np.diag(ew_reg ** (-0.5)) @ vw.T
    B_wh = 0.5 * (wh @ SB @ wh + (wh @ SB @ wh).T)
    eb_raw, vb = np.linalg.eigh(B_wh)
    ord_i = np.argsort(-eb_raw)
    eb_raw = np.maximum(eb_raw[ord_i], 1e-05)
    e_anova = np.maximum(eb_raw - 0.1, 1e-05)
    vb = vb[:, ord_i]
    M = vb.T @ wh
    X = Z0 @ M.T
    return (X, gmu, M, eb_raw, e_anova)

def run_6way_q_plda_suite(Z_f64, queries, counts, sp_name, n_ref=6000):
    X, gmu, M, eb_raw, e_anova = fit_two_cov_basis_r10(Z_f64, n_ref=n_ref)
    Xr = X[:n_ref].reshape(600, 10, -1)
    Xq = X[n_ref:]
    N_r = 10.0
    alpha_raw = counts.astype(np.float64) / (counts.astype(np.float64) + 60.0)
    alpha = alpha_raw / max(alpha_raw[:n_ref].mean(), 1e-08)
    alpha_r = alpha[:n_ref].reshape(600, 10)
    alpha_q = alpha[n_ref:]
    bar_r = Xr.mean(axis=1)
    Nr_eff = alpha_r.sum(axis=1)
    Sr_wt = (alpha_r[:, :, None] * Xr).sum(axis=1)
    sigs = {}
    w1 = np.sqrt(eb_raw / (1.0 + eb_raw))
    U1 = X * w1[None, :]
    U1 /= np.maximum(np.linalg.norm(U1, axis=1, keepdims=True), 1e-08)
    Ur1 = U1[:n_ref].reshape(600, 10, -1).mean(axis=1)
    Ur1 /= np.maximum(np.linalg.norm(Ur1, axis=1, keepdims=True), 1e-08)
    G1 = U1[n_ref:] @ Ur1.T
    s1 = np.empty((len(queries), 600), dtype=np.float64)
    for qi, gs in enumerate(queries):
        s1[qi] = G1[gs - n_ref].mean(axis=0)
    sigs[f'{sp_name}__M1_LDACos_ScoreMean'] = s1
    s2 = np.empty((len(queries), 600), dtype=np.float64)
    for qi, gs in enumerate(queries):
        uq = U1[gs].mean(axis=0)
        uq /= max(float(np.linalg.norm(uq)), 1e-08)
        s2[qi] = Ur1 @ uq
    sigs[f'{sp_name}__M2_LDACos_EmbMean'] = s2
    s3 = np.empty((len(queries), 600), dtype=np.float64)
    Ur3_cache = {}
    for qv in (1, 2, 3, 5):
        wq = np.sqrt(qv * eb_raw / (1.0 + qv * eb_raw))
        Uq_r = bar_r * wq[None, :]
        Uq_r /= np.maximum(np.linalg.norm(Uq_r, axis=1, keepdims=True), 1e-08)
        Ur3_cache[qv] = (wq, Uq_r)
    for qi, gs in enumerate(queries):
        qv = len(gs)
        wq, Uq_r = Ur3_cache[qv]
        uq = X[gs].mean(axis=0) * wq
        uq /= max(float(np.linalg.norm(uq)), 1e-08)
        s3[qi] = Uq_r @ uq
    sigs[f'{sp_name}__M3_LDACos_QAdaptiveEmb'] = s3
    e = e_anova
    A1 = N_r * 1.0 * e / (1.0 + (N_r + 1.0) * e)
    B1 = N_r * N_r * 1.0 * e * e / ((1.0 + N_r * e) * (1.0 + (N_r + 1.0) * e))
    bias1 = -0.5 * (bar_r * bar_r @ B1)
    G4 = Xq * A1[None, :] @ bar_r.T + bias1[None, :]
    s4 = np.empty((len(queries), 600), dtype=np.float64)
    for qi, gs in enumerate(queries):
        s4[qi] = G4[gs - n_ref].mean(axis=0)
    sigs[f'{sp_name}__M4_ExactTwoCov_ScoreMean'] = s4
    s5 = np.empty((len(queries), 600), dtype=np.float64)
    coeff5 = {}
    for qv in (1, 2, 3, 5):
        Q = float(qv)
        AQ = N_r * Q * e / (1.0 + (N_r + Q) * e)
        BQ = N_r * N_r * Q * e * e / ((1.0 + N_r * e) * (1.0 + (N_r + Q) * e))
        bQ = -0.5 * (bar_r * bar_r @ BQ)
        coeff5[qv] = (AQ, bQ)
    for qi, gs in enumerate(queries):
        qv = len(gs)
        AQ, bQ = coeff5[qv]
        bar_q = X[gs].mean(axis=0)
        s5[qi] = bar_r @ (bar_q * AQ) + bQ
    sigs[f'{sp_name}__M5_ExactTwoCov_Q_Bayes'] = s5
    s6 = np.empty((len(queries), 600), dtype=np.float64)
    denom_r = 1.0 + Nr_eff[:, None] * e[None, :]
    term_r_only = 0.5 * (e[None, :] / denom_r) * (Sr_wt * Sr_wt)
    sum_r_only = term_r_only.sum(axis=1)
    log_denom_r = np.log(denom_r).sum(axis=1)
    for qi, gs in enumerate(queries):
        aq = alpha[gs]
        Q_eff = float(aq.sum())
        Sq = (aq[:, None] * X[gs]).sum(axis=0)
        denom_tot = 1.0 + (Nr_eff[:, None] + Q_eff) * e[None, :]
        inv_d = e[None, :] / denom_tot
        S_tot = Sr_wt + Sq[None, :]
        llr = 0.5 * (inv_d * (S_tot * S_tot)).sum(axis=1) - sum_r_only - 0.5 * (np.log(denom_tot).sum(axis=1) - log_denom_r)
        s6[qi] = llr
    sigs[f'{sp_name}__M6_LenWt_TwoCov_Q_Bayes'] = s6
    params = {f'{sp_name}__gmu': gmu, f'{sp_name}__M': M, f'{sp_name}__eb_raw': eb_raw, f'{sp_name}__e_anova': e_anova, f'{sp_name}__bar_r': bar_r, f'{sp_name}__Sr_wt': Sr_wt, f'{sp_name}__Nr_eff': Nr_eff}
    return (sigs, params)
pool_sigs = {}
pool_meta = {}

def load_parent_pair(pA, pB, key='scores'):
    return (np.load(pA)[key].astype(np.float64), np.load(pB)[key].astype(np.float64))
standalone = {}
sp_order = ['CNN_CAT_3K9D', 'CNN_3K3K', 'VLAD_DUAL_3K', 'opening_choice_split_Ctrl3K_K1', 'opening_choice_split_ActSplit3K', 'opening_choice_split_FusekiSGF', 'JOINT_Pure3K', 'JOINT_ALL_3K9D', 'expert_vlad_fisher_Choice9D32', 'expert_vlad_fisher_SUPER9D', 'LATE_Pure3K_5Sp', 'LATE_All_6Sp']
m_order = ['M1_LDACos_ScoreMean', 'M2_LDACos_EmbMean', 'M3_LDACos_QAdaptiveEmb', 'M4_ExactTwoCov_ScoreMean', 'M5_ExactTwoCov_Q_Bayes', 'M6_LenWt_TwoCov_Q_Bayes']
ws_glob = [0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.1, 0.12, 0.15, 0.2, 0.25]
ws_perq = [0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.1, 0.12, 0.15, 0.2, 0.25]
integration = {}
