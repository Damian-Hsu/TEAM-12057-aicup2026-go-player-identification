import json, re, time, hashlib
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.sparse import csr_matrix
from scipy.special import logsumexp
MOVE_RE = re.compile(';([BW])\\[([a-s]{2})\\]')
PHASE_EDGES = [(0, 50), (50, 110), (110, 180), (180, 10000)]

def rowz(x):
    x = np.asarray(x, dtype=np.float64)
    return (x - x.mean(axis=1, keepdims=True)) / np.maximum(x.std(axis=1, keepdims=True), 1e-12)
w_exp = np.exp(-np.arange(5, dtype=np.float64))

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
    return np.where(norms > 1e-08, X / np.maximum(norms, 1e-08), 0.0)

def prep_within_color_r10(X_all, is_black, n_ref=6000):
    X = X_all.astype(np.float64, copy=True)
    for col_val in (True, False):
        m_ref = is_black[:n_ref] == col_val
        m_all = is_black == col_val
        mu = X[:n_ref][m_ref].mean(0)
        sd = X[:n_ref][m_ref].std(0)
        sd = np.where(sd > 1e-06, sd, 1.0)
        X[m_all] = (X[m_all] - mu) / sd
    X = np.clip(X, -8.0, 8.0)
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    return np.where(norms > 1e-08, X / np.maximum(norms, 1e-08), 0.0)

def build_tfidf_r10(counters_list, vocab_size, is_black=None, n_ref=6000, min_df=4):
    df_ref = Counter()
    for cnt in counters_list[:n_ref]:
        for k in cnt.keys():
            df_ref[k] += 1
    top_toks = [k for k, df in df_ref.most_common(vocab_size) if df >= min_df]
    vmap = {k: i for i, k in enumerate(top_toks)}
    V = len(top_toks)
    idf = np.array([np.log((n_ref + 1.0) / (df_ref[k] + 1.0)) + 1.0 for k in top_toks], dtype=np.float64)
    X = np.zeros((len(counters_list), V), dtype=np.float32)
    for gi, cnt in enumerate(counters_list):
        for k, v in cnt.items():
            j = vmap.get(k)
            if j is not None:
                X[gi, j] = np.log1p(v) * idf[j]
    if is_black is not None:
        return prep_within_color_r10(X, is_black, n_ref=n_ref)
    return prep_block(X, n_ref=n_ref)

def score_sparse_rare_joseki_bm25(counters_list, queries, n_ref=6000):
    cand_cnts = [Counter() for _ in range(600)]
    for c in range(600):
        for k in range(10):
            cand_cnts[c].update(counters_list[c * 10 + k])
    df_cand = Counter()
    for c in range(600):
        for tok in cand_cnts[c].keys():
            df_cand[tok] += 1
    toks = [t for t, df in df_cand.items() if 1 <= df <= 450]
    vmap = {t: i for i, t in enumerate(toks)}
    V = len(toks)
    idf = np.array([np.log((600.0 + 1.0) / (df_cand[t] + 0.5)) ** 1.5 for t in toks], dtype=np.float64)
    rows, cols, vals = ([], [], [])
    for c in range(600):
        for t, cnt in cand_cnts[c].items():
            j = vmap.get(t)
            if j is not None:
                L = len(t)
                w_len = 1.0 + 0.35 * max(L - 2, 0)
                rows.append(c)
                cols.append(j)
                vals.append(np.log1p(cnt) * idf[j] * w_len)
    C_mat = csr_matrix((vals, (rows, cols)), shape=(600, V), dtype=np.float64)
    c_norms = np.sqrt(np.asarray(C_mat.multiply(C_mat).sum(axis=1)).ravel())
    C_cos = C_mat.multiply(1.0 / np.maximum(c_norms[:, None], 1e-12)).tocsr()
    q_rows, q_cols, q_vals = ([], [], [])
    for gi in range(n_ref, len(counters_list)):
        for t, cnt in counters_list[gi].items():
            j = vmap.get(t)
            if j is not None:
                L = len(t)
                w_len = 1.0 + 0.35 * max(L - 2, 0)
                q_rows.append(gi - n_ref)
                q_cols.append(j)
                q_vals.append(np.log1p(cnt) * idf[j] * w_len)
    Q_mat = csr_matrix((q_vals, (q_rows, q_cols)), shape=(len(counters_list) - n_ref, V), dtype=np.float64)
    q_norms = np.sqrt(np.asarray(Q_mat.multiply(Q_mat).sum(axis=1)).ravel())
    Q_cos = Q_mat.multiply(1.0 / np.maximum(q_norms[:, None], 1e-12)).tocsr()
    G_cos = (Q_cos @ C_cos.T).toarray()
    G_raw = (Q_mat @ C_cos.T).toarray()
    sc_cos = np.empty((len(queries), 600), dtype=np.float64)
    sc_raw = np.empty((len(queries), 600), dtype=np.float64)
    for qi, gs in enumerate(queries):
        sc_cos[qi] = G_cos[gs - n_ref].mean(axis=0)
        sc_raw[qi] = G_raw[gs - n_ref].mean(axis=0)
    return (sc_cos, sc_raw, V)

def fit_pca_r10(X, max_dim=512, n_ref=6000):
    if X.shape[1] <= max_dim:
        return X
    Xr = X[:n_ref]
    mu = Xr.mean(0, keepdims=True)
    _, _, Vt = np.linalg.svd(Xr - mu, full_matrices=False)
    Z = (X - mu) @ Vt[:max_dim].T
    norms = np.linalg.norm(Z, axis=1, keepdims=True)
    return np.where(norms > 1e-08, Z / np.maximum(norms, 1e-08), 0.0)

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

def extract_choice_statistics_center_rich(bound_axes):
    """Build policy-centered choice statistics from a pool's feature axis table."""
    df3k = pd.read_parquet(bound_axes)
    G = len(df3k)
    b1 = np.zeros((G, 384), dtype=np.float32)
    b2 = np.zeros((G, 4, 384), dtype=np.float32)
    b2v = np.zeros((G, 4), dtype=bool)
    b3 = np.zeros((G, 2, 384), dtype=np.float32)
    b3v = np.zeros((G, 2), dtype=bool)
    b4 = np.zeros((G, 768), dtype=np.float32)
    b6 = np.zeros((G, 60), dtype=np.float32)
    for path, grp in df3k.groupby('shard', sort=False):
        with np.load(path) as z:
            cc = z['centered']
            ft = z['feats']
            pp = z['turns']
            ll = z['logp']
            for key, r in grp.iterrows():
                g = df3k.index.get_loc(key)
                s, e = (int(r.start), int(r.stop))
                c = cc[s:e].astype(np.float64)
                f = ft[s:e].astype(np.float64)
                t = pp[s:e].astype(np.int32)
                nlp = np.clip(-ll[s:e].astype(np.float64), 0.0, 15.0)
                T = len(t)
                if T == 0:
                    continue
                b1[g] = c.mean(0)
                if T >= 2:
                    b4[g, :384] = np.log(c.std(0, ddof=1) + 0.0001)
                    b4[g, 384:] = np.log(f[:, 384:].std(0, ddof=1) + 0.0001)
                for pi, (lo_p, hi_p) in enumerate(PHASE_EDGES):
                    m = (t >= lo_p) & (t < hi_p)
                    if m.any():
                        b2[g, pi] = c[m].mean(0)
                        b2v[g, pi] = True
                ms = nlp > 1.5
                mr = ~ms
                if ms.any():
                    b3[g, 0] = c[ms].mean(0)
                    b3v[g, 0] = True
                if mr.any():
                    b3[g, 1] = c[mr].mean(0)
                    b3v[g, 1] = True
                slices = [np.ones(T, dtype=bool)] + [(t >= lo_p) & (t < hi_p) for lo_p, hi_p in PHASE_EDGES]
                col = 0
                ph_means = []
                for m in slices:
                    if m.any():
                        v = nlp[m]
                        qs = np.percentile(v, [10, 25, 50, 75, 90])
                        mu_v = float(v.mean())
                        b6[g, col:col + 11] = [qs[0], qs[1], qs[2], qs[3], qs[4], mu_v, float(v.std()), float(qs[4] + qs[0] - 2 * qs[2]), float((v < 0.3).mean()), float((v > 2.0).mean()), float((v > 4.5).mean())]
                        ph_means.append(mu_v)
                    else:
                        ph_means.append(np.nan)
                    col += 11
                ac1 = float(np.corrcoef(nlp[:-1], nlp[1:])[0, 1]) if T >= 4 and nlp[:-1].std() > 1e-06 and (nlp[1:].std() > 1e-06) else 0.0
                ac2 = float(np.corrcoef(nlp[:-2], nlp[2:])[0, 1]) if T >= 5 and nlp[:-2].std() > 1e-06 and (nlp[2:].std() > 1e-06) else 0.0
                d_om = ph_means[2] - ph_means[1] if np.isfinite(ph_means[2]) and np.isfinite(ph_means[1]) else 0.0
                d_ml = ph_means[3] - ph_means[2] if np.isfinite(ph_means[3]) and np.isfinite(ph_means[2]) else 0.0
                cv = float(np.log((nlp.std() + 0.0001) / (nlp.mean() + 0.0001)))
                b6[g, 55:60] = [ac1, ac2, d_om, d_ml, cv]
    X1 = prep_block(b1)
    X2 = np.concatenate([prep_block(b2[:, pi], valid_mask=b2v[:, pi]) for pi in range(4)], axis=1)
    X3 = np.concatenate([prep_block(b3[:, si], valid_mask=b3v[:, si]) for si in range(2)], axis=1)
    X4 = prep_block(b4)
    b6c = b6.astype(np.float64, copy=True)
    for pi in range(4):
        miss = ~b2v[:, pi]
        if miss.any() and b2v[:6000, pi].any():
            b6c[miss, (pi + 1) * 11:(pi + 2) * 11] = b6c[:6000][b2v[:6000, pi], (pi + 1) * 11:(pi + 2) * 11].mean(0)
    X6 = prep_block(b6c)
    X_rich = np.concatenate([X1, X2 / np.sqrt(4.0), X3 / np.sqrt(2.0), 0.7 * X4, 0.5 * X6], axis=1)
    return X_rich
pool_data = {}
opt_receipts = {}
solo_rep = {}
int_rep = {}
WS = [-0.05, -0.02, 0.0, 0.02, 0.04, 0.06, 0.08, 0.1, 0.15, 0.2, 0.25]
