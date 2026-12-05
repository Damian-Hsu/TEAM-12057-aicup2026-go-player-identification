import gc, json, time, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from scipy.stats import multivariate_normal

def log_marg_2ch_vec(SB, nB, SW, nW, e_cross, e_spec):
    nB_ = np.asarray(nB, dtype=np.float64)[..., None]
    nW_ = np.asarray(nW, dtype=np.float64)[..., None]
    ec = e_cross[None, :] if SB.ndim == 2 else e_cross
    es = e_spec[None, :] if SB.ndim == 2 else e_spec
    dB = 1.0 + nB_ * es
    dW = 1.0 + nW_ * es
    tauB = nB_ / dB
    tauW = nW_ / dW
    StB = SB / dB
    StW = SW / dW
    dC = 1.0 + (tauB + tauW) * ec
    quad = 0.5 * (es / dB * (SB * SB) + es / dW * (SW * SW) + ec / dC * (StB + StW) ** 2)
    logdet = 0.5 * (np.log(dB) + np.log(dW) + np.log(dC))
    return (quad - logdet).sum(axis=-1)

def verify_2channel_plda_vs_direct_logpdf():
    rng = np.random.default_rng(20261122)
    D = 5
    ec = rng.uniform(0.05, 1.8, size=D)
    es = rng.uniform(0.02, 1.2, size=D)
    cand_nBs = [0, 2, 5, 8, 10]
    C_test = len(cand_nBs)
    N_r = 10
    Xr = rng.normal(size=(C_test, N_r, D))
    col_r = np.zeros((C_test, N_r), dtype=int)
    for c, nb in enumerate(cand_nBs):
        col_r[c, :nb] = 1

    def direct_logp(x_seq, c_seq, e_c, e_s):
        n = len(x_seq)
        if n == 0:
            return 0.0
        same_c = (c_seq[:, None] == c_seq[None, :]).astype(np.float64)
        tot = 0.0
        for i in range(D):
            cov = e_c[i] * np.ones((n, n)) + e_s[i] * same_c + np.eye(n)
            tot += multivariate_normal.logpdf(x_seq[:, i], mean=np.zeros(n), cov=cov)
        return tot
    max_err = 0.0
    for q_cols in ([1], [0], [1, 1], [1, 0], [0, 0], [1, 1, 0], [1, 0, 0], [1, 1, 1, 0, 0]):
        c_q = np.array(q_cols, dtype=int)
        Q = len(c_q)
        Xq = rng.normal(size=(Q, D))
        direct = np.zeros(C_test)
        for c in range(C_test):
            x_all = np.vstack([Xr[c], Xq])
            c_all = np.concatenate([col_r[c], c_q])
            direct[c] = direct_logp(x_all, c_all, ec, es) - direct_logp(Xr[c], col_r[c], ec, es) - direct_logp(Xq, c_q, ec, es)
        SB_r = np.array([Xr[c][col_r[c] == 1].sum(0) if (col_r[c] == 1).any() else np.zeros(D) for c in range(C_test)])
        SW_r = np.array([Xr[c][col_r[c] == 0].sum(0) if (col_r[c] == 0).any() else np.zeros(D) for c in range(C_test)])
        nB_r = (col_r == 1).sum(axis=1).astype(np.float64)
        nW_r = (col_r == 0).sum(axis=1).astype(np.float64)
        SB_q = Xq[c_q == 1].sum(0) if (c_q == 1).any() else np.zeros(D)
        SW_q = Xq[c_q == 0].sum(0) if (c_q == 0).any() else np.zeros(D)
        nB_q = float((c_q == 1).sum())
        nW_q = float((c_q == 0).sum())
        cf = log_marg_2ch_vec(SB_r + SB_q[None, :], nB_r + nB_q, SW_r + SW_q[None, :], nW_r + nW_q, ec, es) - log_marg_2ch_vec(SB_r, nB_r, SW_r, nW_r, ec, es) - float(log_marg_2ch_vec(SB_q, nB_q, SW_q, nW_q, ec, es))
        err = float(np.max(np.abs(direct - cf)))
        max_err = max(max_err, err)
    assert max_err < 1e-12, f'2-Channel direct logpdf mismatch! max_err={max_err}'
    print(f'[SELF-TEST PASS] Direct block-covariance multivariate_normal.logpdf vs closed-form 2-Channel LLR (ALL nB=0..10 & Q=1..5): max_err={max_err:.3e}', flush=True)
    return max_err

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

def score_single_ch_two_cov_q(Z_f64, queries, n_ref=6000, reg_w_frac=0.001):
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
    wh = vw @ np.diag(np.maximum(ew, max(float(ew.max()) * reg_w_frac, 1e-06)) ** (-0.5)) @ vw.T
    eb_raw, vb = np.linalg.eigh(0.5 * (wh @ SB @ wh + (wh @ SB @ wh).T))
    ord_i = np.argsort(-eb_raw)
    e = np.maximum(eb_raw[ord_i] - 0.1, 1e-05)
    M = vb[:, ord_i].T @ wh
    X = Z0 @ M.T
    bar_r = X[:n_ref].reshape(600, 10, -1).mean(axis=1)
    N_r = 10.0
    sc = np.empty((len(queries), 600), dtype=np.float64)
    coeff = {}
    for qv in (1, 2, 3, 5):
        Q = float(qv)
        AQ = N_r * Q * e / (1.0 + (N_r + Q) * e)
        BQ = N_r * N_r * Q * e * e / ((1.0 + N_r * e) * (1.0 + (N_r + Q) * e))
        bQ = -0.5 * (bar_r * bar_r @ BQ)
        coeff[qv] = (AQ, bQ)
    for qi, gs in enumerate(queries):
        AQ, bQ = coeff[len(gs)]
        sc[qi] = bar_r @ (X[gs].mean(axis=0) * AQ) + bQ
    return (sc, {'gmu': gmu, 'M': M, 'e': e, 'bar_r': bar_r})

def run_4way_twochannel_suite(Z_f64, is_black, queries, sp_name, n_ref=6000, reg_w_frac=0.001):
    Z = np.asarray(Z_f64, dtype=np.float64)
    D = Z.shape[1]
    isB = np.asarray(is_black, dtype=bool)
    sigs = {}
    params = {}
    sc0, p0 = score_single_ch_two_cov_q(Z, queries, n_ref=n_ref, reg_w_frac=reg_w_frac)
    sigs[f'{sp_name}__C0_SingleCh_TwoCov'] = sc0
    mB_ref = isB[:n_ref]
    mW_ref = ~mB_ref
    mu_B = Z[:n_ref][mB_ref].mean(0, keepdims=True)
    mu_W = Z[:n_ref][mW_ref].mean(0, keepdims=True)
    Zc = np.where(isB[:, None], Z - mu_B, Z - mu_W)
    sc1, p1 = score_single_ch_two_cov_q(Zc, queries, n_ref=n_ref, reg_w_frac=reg_w_frac)
    sigs[f'{sp_name}__C1_WithinColCent_TwoCov'] = sc1
    Zr = Zc[:n_ref].reshape(600, 10, D)
    col_r = isB[:n_ref].reshape(600, 10)
    SS_W = np.zeros((D, D), dtype=np.float64)
    df_W = 0.0
    for c in range(600):
        for col_v in (True, False):
            m = col_r[c] == col_v
            n = int(m.sum())
            if n >= 2:
                v = Zr[c, m]
                v0 = v - v.mean(0, keepdims=True)
                SS_W += v0.T @ v0
                df_W += n - 1
    W_wc = SS_W / max(df_W, 1.0)
    W_wc = 0.5 * (W_wc + W_wc.T)
    ew, vw = np.linalg.eigh(W_wc)
    wh = vw @ np.diag(np.maximum(ew, max(float(ew.max()) * reg_w_frac, 1e-06)) ** (-0.5)) @ vw.T
    V_all = Zc @ wh.T
    Vr = V_all[:n_ref].reshape(600, 10, D)
    B_cross = np.zeros((D, D), dtype=np.float64)
    n_both = 0
    B_same = np.zeros((D, D), dtype=np.float64)
    n_ne = 0
    inv_n_sum = 0.0
    for c in range(600):
        mB = col_r[c]
        mW = ~mB
        nB = int(mB.sum())
        nW = int(mW.sum())
        if nB >= 1:
            mb = Vr[c, mB].mean(0)
            B_same += np.outer(mb, mb)
            n_ne += 1
            inv_n_sum += 1.0 / nB
        if nW >= 1:
            mw = Vr[c, mW].mean(0)
            B_same += np.outer(mw, mw)
            n_ne += 1
            inv_n_sum += 1.0 / nW
        if nB >= 1 and nW >= 1:
            B_cross += 0.5 * (np.outer(mb, mw) + np.outer(mw, mb))
            n_both += 1
    B_cross = B_cross / max(n_both, 1)
    B_cross = 0.5 * (B_cross + B_cross.T)
    B_same = (B_same - inv_n_sum * np.eye(D)) / max(n_ne, 1)
    B_same = 0.5 * (B_same + B_same.T)
    ec_eig, vc_eig = np.linalg.eigh(B_cross)
    ord_c = np.argsort(-ec_eig)
    ec_pos = np.maximum(ec_eig[ord_c], 1e-05)
    M_cc = vc_eig[:, ord_c].T @ wh
    X_cc = Zc @ M_cc.T
    bar_r_cc = X_cc[:n_ref].reshape(600, 10, D).mean(axis=1)
    N_r = 10.0
    sc2 = np.empty((len(queries), 600), dtype=np.float64)
    coeff2 = {}
    for qv in (1, 2, 3, 5):
        Q = float(qv)
        AQ = N_r * Q * ec_pos / (1.0 + (N_r + Q) * ec_pos)
        BQ = N_r * N_r * Q * ec_pos * ec_pos / ((1.0 + N_r * ec_pos) * (1.0 + (N_r + Q) * ec_pos))
        bQ = -0.5 * (bar_r_cc * bar_r_cc @ BQ)
        coeff2[qv] = (AQ, bQ)
    for qi, gs in enumerate(queries):
        AQ, bQ = coeff2[len(gs)]
        sc2[qi] = bar_r_cc @ (X_cc[gs].mean(axis=0) * AQ) + bQ
    sigs[f'{sp_name}__C2_CrossColor_Subspace'] = sc2
    es_tot, vs_eig = np.linalg.eigh(B_same)
    ord_s = np.argsort(-es_tot)
    vs_eig = vs_eig[:, ord_s]
    e_same = np.maximum(es_tot[ord_s], 1e-05)
    e_cross_diag = np.diag(vs_eig.T @ B_cross @ vs_eig)
    e_cross_d = np.clip(e_cross_diag, 1e-05, e_same)
    e_spec_d = np.maximum(e_same - e_cross_d, 0.0)
    M_2ch = vs_eig.T @ wh
    X_2ch = Zc @ M_2ch.T
    Xr_2ch = X_2ch[:n_ref].reshape(600, 10, D)
    SB_r = np.zeros((600, D), dtype=np.float64)
    SW_r = np.zeros((600, D), dtype=np.float64)
    nB_r = col_r.sum(axis=1).astype(np.float64)
    nW_r = (~col_r).sum(axis=1).astype(np.float64)
    for c in range(600):
        mB = col_r[c]
        mW = ~mB
        if mB.any():
            SB_r[c] = Xr_2ch[c, mB].sum(axis=0)
        if mW.any():
            SW_r[c] = Xr_2ch[c, mW].sum(axis=0)
    lp_r = log_marg_2ch_vec(SB_r, nB_r, SW_r, nW_r, e_cross_d, e_spec_d)
    sc3 = np.empty((len(queries), 600), dtype=np.float64)
    for qi, gs in enumerate(queries):
        gB = gs[isB[gs]]
        gW = gs[~isB[gs]]
        SB_q = X_2ch[gB].sum(axis=0) if len(gB) > 0 else np.zeros(D)
        SW_q = X_2ch[gW].sum(axis=0) if len(gW) > 0 else np.zeros(D)
        nB_q = float(len(gB))
        nW_q = float(len(gW))
        lp_all = log_marg_2ch_vec(SB_r + SB_q[None, :], nB_r + nB_q, SW_r + SW_q[None, :], nW_r + nW_q, e_cross_d, e_spec_d)
        lp_q = float(log_marg_2ch_vec(SB_q, nB_q, SW_q, nW_q, e_cross_d, e_spec_d))
        sc3[qi] = lp_all - lp_r - lp_q
    sigs[f'{sp_name}__C3_Exact_2Channel_BW_PLDA'] = sc3
    spec_frac = float(e_spec_d.sum() / max(e_same.sum(), 1e-12))
    top50_spec_frac = float(e_spec_d[:50].sum() / max(e_same[:50].sum(), 1e-12))
    diag = {'mean_e_same': float(e_same.mean()), 'mean_e_cross': float(e_cross_d.mean()), 'mean_e_spec': float(e_spec_d.mean()), 'spec_frac_all': spec_frac, 'spec_frac_top50': top50_spec_frac}
    params.update({f'{sp_name}__mu_B': mu_B, f'{sp_name}__mu_W': mu_W, f'{sp_name}__M_cc': M_cc, f'{sp_name}__ec_pos': ec_pos, f'{sp_name}__bar_r_cc': bar_r_cc, f'{sp_name}__M_2ch': M_2ch, f'{sp_name}__e_cross_d': e_cross_d, f'{sp_name}__e_spec_d': e_spec_d, f'{sp_name}__SB_r': SB_r, f'{sp_name}__SW_r': SW_r, f'{sp_name}__nB_r': nB_r, f'{sp_name}__nW_r': nW_r})
    return (sigs, params, diag)
pool_sigs = {}
pool_meta = {}
all_ch_diags = {}

def load_parent_pair(pA, pB, key='scores'):
    return (np.load(pA)[key].astype(np.float64), np.load(pB)[key].astype(np.float64))
standalone = {}
sp_order = ['CNN_CAT_3K9D', 'CNN_3K3K', 'VLAD_DUAL_3K', 'opening_choice_split_Ctrl3K_K1', 'opening_choice_split_ActSplit3K', 'opening_choice_split_FusekiSGF', 'JOINT_Pure3K', 'JOINT_ALL_3K9D', 'expert_vlad_fisher_Choice9D32', 'expert_vlad_fisher_SUPER9D', 'LATE_Pure3K_5Sp', 'LATE_All_6Sp']
ws_glob = [0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.1, 0.12, 0.15, 0.2]
ws_perq = [0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.1, 0.12, 0.15, 0.2]
integration = {}
