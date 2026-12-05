"""Surprisal, phase and rich choice statistics with fixed reference-only readouts."""
import numpy as np
import torch
from scipy.special import logsumexp
PHASE_EDGES = [(0, 50), (50, 110), (110, 180), (180, 10000)]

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

def build_blocks(sequences, game_count):
    G_tot = game_count
    b1_cmean = np.zeros((G_tot, 384), dtype=np.float32)
    b2_phase = np.zeros((G_tot, 4, 384), dtype=np.float32)
    b2_valid = np.zeros((G_tot, 4), dtype=bool)
    b3_surp = np.zeros((G_tot, 2, 384), dtype=np.float32)
    b3_valid = np.zeros((G_tot, 2), dtype=bool)
    b4_std = np.zeros((G_tot, 768), dtype=np.float32)
    b5_f768 = np.zeros((G_tot, 768), dtype=np.float32)
    b6_behav = np.zeros((G_tot, 60), dtype=np.float32)
    for g, c, f, t, lp in sequences:
        nlp = np.clip(-np.asarray(lp, dtype=np.float64), 0.0, 15.0)
        T = len(t)
        if T == 0:
            continue
        b1_cmean[g] = c.mean(0)
        b5_f768[g] = f.mean(0)
        if T >= 2:
            b4_std[g, :384] = np.log(c.std(0, ddof=1) + 0.0001)
            b4_std[g, 384:] = np.log(f[:, 384:].std(0, ddof=1) + 0.0001)
        for pi, (lo_p, hi_p) in enumerate(PHASE_EDGES):
            m = (t >= lo_p) & (t < hi_p)
            if m.any():
                b2_phase[g, pi] = c[m].mean(0)
                b2_valid[g, pi] = True
        ms = nlp > 1.5
        mr = ~ms
        if ms.any():
            b3_surp[g, 0] = c[ms].mean(0)
            b3_valid[g, 0] = True
        if mr.any():
            b3_surp[g, 1] = c[mr].mean(0)
            b3_valid[g, 1] = True
        slices = [np.ones(T, dtype=bool)] + [(t >= lo_p) & (t < hi_p) for lo_p, hi_p in PHASE_EDGES]
        col = 0
        ph_means = []
        for m in slices:
            if m.any():
                v = nlp[m]
                qs = np.percentile(v, [10, 25, 50, 75, 90])
                mu_v = float(v.mean())
                sd_v = float(v.std())
                skew_v = float(qs[4] + qs[0] - 2.0 * qs[2])
                f_top = float((v < 0.3).mean())
                f_mid = float((v > 2.0).mean())
                f_hi = float((v > 4.5).mean())
                b6_behav[g, col:col + 11] = [qs[0], qs[1], qs[2], qs[3], qs[4], mu_v, sd_v, skew_v, f_top, f_mid, f_hi]
                ph_means.append(mu_v)
            else:
                ph_means.append(np.nan)
            col += 11
        ac1 = float(np.corrcoef(nlp[:-1], nlp[1:])[0, 1]) if T >= 4 and nlp[:-1].std() > 1e-06 and (nlp[1:].std() > 1e-06) else 0.0
        ac2 = float(np.corrcoef(nlp[:-2], nlp[2:])[0, 1]) if T >= 5 and nlp[:-2].std() > 1e-06 and (nlp[2:].std() > 1e-06) else 0.0
        d_om = ph_means[2] - ph_means[1] if np.isfinite(ph_means[2]) and np.isfinite(ph_means[1]) else 0.0
        d_ml = ph_means[3] - ph_means[2] if np.isfinite(ph_means[3]) and np.isfinite(ph_means[2]) else 0.0
        cv = float(np.log((nlp.std() + 0.0001) / (nlp.mean() + 0.0001)))
        b6_behav[g, 55:60] = [ac1, ac2, d_om, d_ml, cv]
    X_B1 = prep_block(b1_cmean)
    X_B2 = np.concatenate([prep_block(b2_phase[:, pi], valid_mask=b2_valid[:, pi]) for pi in range(4)], axis=1)
    X_B3 = np.concatenate([prep_block(b3_surp[:, si], valid_mask=b3_valid[:, si]) for si in range(2)], axis=1)
    X_B4 = prep_block(b4_std)
    X_B5 = np.concatenate([prep_block(b5_f768[:, :384]), prep_block(b5_f768[:, 384:])], axis=1)
    b6_clean = b6_behav.astype(np.float64, copy=True)
    for pi in range(4):
        miss = ~b2_valid[:, pi]
        if miss.any():
            ok_r = b2_valid[:6000, pi]
            if ok_r.any():
                b6_clean[miss, (pi + 1) * 11:(pi + 2) * 11] = b6_clean[:6000][ok_r, (pi + 1) * 11:(pi + 2) * 11].mean(0)
    X_B6 = prep_block(b6_clean)
    blocks = {'B1_CenterMean': X_B1, 'B2_CenterPhase4': X_B2 / np.sqrt(4.0), 'B3_CenterSurpSplit': X_B3 / np.sqrt(2.0), 'B4_SecondOrderStd': X_B4, 'B5_Feats768Dual': X_B5 / np.sqrt(2.0), 'B6_BehavLogpPly': X_B6, 'SUPER_NonMean': np.concatenate([X_B2 / np.sqrt(4.0), X_B3 / np.sqrt(2.0), X_B4, 0.5 * X_B6], axis=1), 'SUPER_CenterRich': np.concatenate([X_B1, X_B2 / np.sqrt(4.0), X_B3 / np.sqrt(2.0), 0.7 * X_B4, 0.5 * X_B6], axis=1), 'SUPER_ALL': np.concatenate([X_B1, X_B2 / np.sqrt(4.0), X_B3 / np.sqrt(2.0), 0.7 * X_B4, X_B5 / np.sqrt(2.0), 0.5 * X_B6], axis=1)}
    return {key: blocks[key] for key in ('B3_CenterSurpSplit', 'B2_CenterPhase4', 'SUPER_CenterRich')}
