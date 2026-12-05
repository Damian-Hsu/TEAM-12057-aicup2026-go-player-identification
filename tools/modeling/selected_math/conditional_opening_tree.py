import gc, json, re, time, hashlib
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy import sparse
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
    A = K + lam * np.eye(N)
    cf = cho_factor(A, check_finite=False)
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
    assert err < 1e-12, f'Exact KRR LOO failed! max_err={err}'
    print(f'[SELF-TEST PASS] Full-matrix KRR LOO (both pos & neg entries) vs brute-force delete-one refit: max_err={err:.3e}', flush=True)
    return err

def d4_pt(x, y, s):
    if s == 0:
        return (x, y)
    if s == 1:
        return (18 - x, y)
    if s == 2:
        return (x, 18 - y)
    if s == 3:
        return (18 - x, 18 - y)
    if s == 4:
        return (y, x)
    if s == 5:
        return (18 - y, x)
    if s == 6:
        return (y, 18 - x)
    return (18 - y, 18 - x)

def verify_d4_group():
    pts = [(x, y) for x in range(19) for y in range(19)]
    for s in range(8):
        img = [d4_pt(x, y, s) for x, y in pts]
        assert len(set(img)) == 361
    seq = [(15, 3), (3, 3), (15, 15), (3, 15), (2, 5)]

    def canon(sq):
        return min((tuple((d4_pt(x, y, s) for x, y in sq)) for s in range(8)))
    c0 = canon(seq)
    for s in range(8):
        assert canon([d4_pt(x, y, s) for x, y in seq]) == c0
    print('[SELF-TEST PASS] D4 19x19 bijection & sequence canonicalization invariance verified.', flush=True)

def rowz(x):
    x = np.asarray(x, dtype=np.float64)
    return (x - x.mean(axis=1, keepdims=True)) / np.maximum(x.std(axis=1, keepdims=True), 1e-12)
w_exp = np.exp(-np.arange(5, dtype=np.float64))
TS_GRID = np.geomspace(0.05, 20.0, 121)

def best_ce_interior(s, y):
    cs = [ce_at_T(s, y, t) for t in TS_GRID]
    i = int(np.argmin(cs))
    return (float(cs[i]), float(TS_GRID[i]))

def prep_r10_unit_f64(X, n_ref=6000):
    Xf = np.asarray(X, dtype=np.float64)
    Xf = np.nan_to_num(Xf, nan=0.0, posinf=0.0, neginf=0.0)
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
MV_RE = re.compile(';(B|W)\\[([a-s]{2}|)\\]')
AB_RE = re.compile('AB((?:\\[[a-s]{2}\\])+)')
COORD_RE = re.compile('\\[([a-s]{2})\\]')
STEP_MAP = {}
idx_s = 0

def parse_sgf_moves(sgf_str):
    ab_stones = []
    m_ab = AB_RE.search(sgf_str)
    if m_ab:
        for cc in COORD_RE.findall(m_ab.group(1)):
            ab_stones.append((ord(cc[0]) - 97, ord(cc[1]) - 97))
    mvs = []
    for col, cc in MV_RE.findall(sgf_str):
        if len(cc) == 2:
            mvs.append((col, ord(cc[0]) - 97, ord(cc[1]) - 97))
        else:
            mvs.append((col, -1, -1))
    return (ab_stones, mvs)

def corner_code(x, y):
    q = (0 if x < 9 else 1) + (0 if y < 9 else 2)
    cx = min(x, 18 - x)
    cy = min(y, 18 - y)
    a, b = (cx, cy) if cx <= cy else (cy, cx)
    return (a, b, q)

def fast_go_tactical_sim(ab_stones, mvs, target_col):
    board = [0] * 361
    for x, y in ab_stones:
        if 0 <= x < 19 and 0 <= y < 19:
            board[y * 19 + x] = 1
    tgt = 1 if target_col == 'B' else -1
    nbrs = []
    for p in range(361):
        x, y = (p % 19, p // 19)
        ns = []
        if x > 0:
            ns.append(p - 1)
        if x < 18:
            ns.append(p + 1)
        if y > 0:
            ns.append(p - 19)
        if y < 18:
            ns.append(p + 19)
        nbrs.append(tuple(ns))

    def group_and_libs(start_p):
        c = board[start_p]
        stack = [start_p]
        grp = {start_p}
        libs = set()
        while stack:
            u = stack.pop()
            for nb in nbrs[u]:
                v = board[nb]
                if v == 0:
                    libs.add(nb)
                elif v == c and nb not in grp:
                    grp.add(nb)
                    stack.append(nb)
        return (grp, libs)
    ph_n = np.zeros(3, dtype=np.float64)
    ph_cap_moves = np.zeros(3, dtype=np.float64)
    ph_cap_stones = np.zeros(3, dtype=np.float64)
    ph_atari_deliv = np.zeros(3, dtype=np.float64)
    ph_self_atari = np.zeros(3, dtype=np.float64)
    ph_adj_own = np.zeros(3, dtype=np.float64)
    ph_adj_opp = np.zeros(3, dtype=np.float64)
    ph_libs_sum = np.zeros(3, dtype=np.float64)
    ph_ko_like = np.zeros(3, dtype=np.float64)
    last_cap_single = -1
    for ply, (col, x, y) in enumerate(mvs):
        if x < 0:
            last_cap_single = -1
            continue
        p = y * 19 + x
        c = 1 if col == 'B' else -1
        board[p] = c
        opp = -c
        n_own_adj = 0
        n_opp_adj = 0
        captured_total = 0
        cap_single_pos = -1
        atari_deliv = 0
        seen_opp = set()
        for nb in nbrs[p]:
            v = board[nb]
            if v == c:
                n_own_adj += 1
            elif v == opp:
                n_opp_adj += 1
                if nb not in seen_opp:
                    grp, libs = group_and_libs(nb)
                    seen_opp |= grp
                    if len(libs) == 0:
                        captured_total += len(grp)
                        if len(grp) == 1:
                            cap_single_pos = next(iter(grp))
                        for gp in grp:
                            board[gp] = 0
                    elif len(libs) == 1:
                        atari_deliv += 1
        grp_s, libs_s = group_and_libs(p)
        if len(libs_s) == 0:
            for gp in grp_s:
                board[gp] = 0
            n_libs = 0
        else:
            n_libs = len(libs_s)
        if c == tgt:
            ph = 0 if ply < 40 else 1 if ply < 120 else 2
            ph_n[ph] += 1.0
            if captured_total > 0:
                ph_cap_moves[ph] += 1.0
                ph_cap_stones[ph] += captured_total
                if captured_total == 1 and p == last_cap_single:
                    ph_ko_like[ph] += 1.0
            if atari_deliv > 0:
                ph_atari_deliv[ph] += 1.0
            if n_libs == 1:
                ph_self_atari[ph] += 1.0
            ph_adj_own[ph] += n_own_adj
            ph_adj_opp[ph] += n_opp_adj
            ph_libs_sum[ph] += min(n_libs, 12)
        last_cap_single = cap_single_pos if captured_total == 1 else -1
    denom = np.maximum(ph_n, 1.0)
    return np.concatenate([ph_cap_moves / denom, ph_cap_stones / denom, ph_atari_deliv / denom, ph_self_atari / denom, ph_adj_own / denom, ph_adj_opp / denom, ph_libs_sum / denom, ph_ko_like / denom, np.log1p(ph_cap_stones), np.log1p(ph_atari_deliv)])

def extract_pool_raw_features(pool, bound_axes, candidate_games, query_games):
    """Build opening, tempo, and log-probability features from one pool's files."""
    t_ex = time.monotonic()
    df3 = pd.read_parquet(bound_axes)
    cg = pd.read_parquet(candidate_games)
    qg = pd.read_parquet(query_games)
    sgfs = list(cg['sgf_content']) + list(qg['sgf_content'])
    cols = list(cg['color']) + list(qg['color'])
    G = len(sgfs)
    assert G == 7100
    game_turns = [None] * G
    game_logp = [None] * G
    for spath, grp in df3.groupby('shard', sort=False):
        z = np.load(spath, allow_pickle=True)
        turns_arr = z['turns']
        logp_arr = z['logp'].astype(np.float64)
        for row_idx, st, sp in zip(grp.index, grp['start'], grp['stop']):
            gi = int(row_idx.split(':g')[1])
            game_turns[gi] = turns_arr[int(st):int(sp)]
            game_logp[gi] = logp_arr[int(st):int(sp)]
    open_docs = []
    X_tempo = []
    X_logp = []
    for g in range(G):
        ab, mvs = parse_sgf_moves(sgfs[g])
        tgt = cols[g]
        n_mvs = len(mvs)
        toks = Counter()
        own_open = []
        open_all = mvs[:36]
        nonpass_op = [(x, y) for _, x, y in open_all if x >= 0]
        if len(nonpass_op) >= 2:
            best_s = min(range(8), key=lambda s: tuple((d4_pt(x, y, s) for x, y in nonpass_op[:4])))
        else:
            best_s = 0
        prev_own_cc = None
        for ply, (c, x, y) in enumerate(open_all):
            if x < 0:
                continue
            cx, cy = d4_pt(x, y, best_s)
            a, b, q = corner_code(x, y)
            if c == tgt:
                pbin = ply // 4
                toks[f'OP_CAN_{pbin}_{cx}_{cy}'] += 1.0
                toks[f'OP_CT_{ply // 6}_{a}_{b}'] += 1.0
                if ply < 16:
                    toks[f'OP_RAW_{ply // 4}_{x}_{y}'] += 1.0
                    toks[f'OP_QUAD_{ply // 4}_{q}'] += 1.0
                if prev_own_cc is not None:
                    pa, pb, pq = prev_own_cc
                    rel_q = 0 if q == pq else 1 if q ^ pq in (1, 2) else 2
                    toks[f'OP_OO_{pa}_{pb}_{a}_{b}_{rel_q}'] += 1.0
                prev_own_cc = (a, b, q)
                if ply > 0 and mvs[ply - 1][1] >= 0:
                    ox, oy = (mvs[ply - 1][1], mvs[ply - 1][2])
                    oa, ob, oq = corner_code(ox, oy)
                    same_c = 1 if oq == q else 0
                    dx = abs(x - ox)
                    dy = abs(y - oy)
                    if same_c == 1 and max(dx, dy) <= 6:
                        da, db = (dx, dy) if dx <= dy else (dy, dx)
                        toks[f'OP_JOSEKI_{oa}_{ob}_{a}_{b}_{da}_{db}'] += 1.0
                    else:
                        toks[f'OP_RESP_{oa}_{ob}_{a}_{b}_{same_c}'] += 1.0
                own_open.append((cx, cy))
                if len(own_open) in (3, 5, 8, 12):
                    form_key = '_'.join((f'{px:02d}{py:02d}' for px, py in sorted(own_open)))
                    h = hashlib.md5(form_key.encode('ascii')).hexdigest()[:10]
                    toks[f'OP_FORM_{len(own_open)}_{h}'] += 1.0
        open_docs.append(toks)
        d_opp_bins = np.zeros((4, 8), dtype=np.float64)
        d_self_bins = np.zeros((4, 7), dtype=np.float64)
        line_bins = np.zeros((4, 10), dtype=np.float64)
        sec_bins = np.zeros((4, 9), dtype=np.float64)
        opp_step_bins = np.zeros((3, N_STEPS), dtype=np.float64)
        own_step_bins = np.zeros((3, N_STEPS), dtype=np.float64)
        d_opp_all = [[] for _ in range(4)]
        d_self_all = [[] for _ in range(4)]
        mk_trans = np.zeros((3, 3), dtype=np.float64)
        prev_state = -1
        prev_own_xy = None
        n_pass_own = 0
        ply_dopp = np.full(n_mvs, -1, dtype=np.int32)
        ply_line = np.full(n_mvs, -1, dtype=np.int32)
        for ply, (c, x, y) in enumerate(mvs):
            if c != tgt:
                continue
            if x < 0:
                n_pass_own += 1
                continue
            ph4 = 0 if ply < 30 else 1 if ply < 80 else 2 if ply < 150 else 3
            ph3 = 0 if ply < 40 else 1 if ply < 120 else 2
            ln = min(x, 18 - x, y, 18 - y)
            line_bins[ph4, ln] += 1.0
            ply_line[ply] = ln
            sx = 0 if x < 6 else 1 if x < 13 else 2
            sy = 0 if y < 6 else 1 if y < 13 else 2
            sec_bins[ph4, sy * 3 + sx] += 1.0
            if ply > 0 and mvs[ply - 1][1] >= 0:
                ox, oy = (mvs[ply - 1][1], mvs[ply - 1][2])
                dx, dy = (abs(x - ox), abs(y - oy))
                dc = max(dx, dy)
                ply_dopp[ply] = dc
                d_opp_all[ph4].append(dc)
                b_i = 0 if dc == 0 else 1 if dc == 1 else 2 if dc == 2 else 3 if dc == 3 else 4 if dc == 4 else 5 if dc <= 6 else 6 if dc <= 9 else 7
                d_opp_bins[ph4, b_i] += 1.0
                if dc <= 4:
                    da, db = (dx, dy) if dx <= dy else (dy, dx)
                    opp_step_bins[ph3, STEP_MAP[da, db]] += 1.0
                st_now = 0 if dc <= 3 else 1 if dc <= 7 else 2
                if prev_state >= 0:
                    mk_trans[prev_state, st_now] += 1.0
                prev_state = st_now
            if prev_own_xy is not None:
                px, py = prev_own_xy
                dx, dy = (abs(x - px), abs(y - py))
                ds = max(dx, dy)
                d_self_all[ph4].append(ds)
                bs_i = 0 if ds <= 1 else 1 if ds == 2 else 2 if ds == 3 else 3 if ds == 4 else 4 if ds <= 6 else 5 if ds <= 9 else 6
                d_self_bins[ph4, bs_i] += 1.0
                if ds <= 4:
                    da, db = (dx, dy) if dx <= dy else (dy, dx)
                    own_step_bins[ph3, STEP_MAP[da, db]] += 1.0
            prev_own_xy = (x, y)

        def norm_rows(M):
            return M / np.maximum(M.sum(axis=1, keepdims=True), 1.0)
        sec_p = norm_rows(sec_bins)
        sec_ent = -np.sum(np.where(sec_p > 1e-12, sec_p * np.log(np.maximum(sec_p, 1e-12)), 0.0), axis=1)
        d_stats = []
        for arr_list in (d_opp_all, d_self_all):
            for ph4 in range(4):
                v = np.array(arr_list[ph4], dtype=np.float64)
                if len(v) >= 2:
                    d_stats.extend([v.mean(), v.std(), np.percentile(v, 25), np.percentile(v, 50), np.percentile(v, 75), np.percentile(v, 90)])
                elif len(v) == 1:
                    d_stats.extend([v[0], 0.0, v[0], v[0], v[0], v[0]])
                else:
                    d_stats.extend([0.0] * 6)
        sim_feats = fast_go_tactical_sim(ab, mvs, tgt)
        tempo_vec = np.concatenate([norm_rows(d_opp_bins).ravel(), norm_rows(d_self_bins).ravel(), norm_rows(line_bins).ravel(), sec_p.ravel(), sec_ent, norm_rows(opp_step_bins).ravel(), norm_rows(own_step_bins).ravel(), norm_rows(mk_trans).ravel(), np.array(d_stats, dtype=np.float64), sim_feats, np.array([np.log1p(n_mvs), float(n_pass_own > 0), float(len(ab))], dtype=np.float64)])
        X_tempo.append(tempo_vec)
        tr = game_turns[g]
        lp = np.clip(game_logp[g], -15.0, 0.0)
        lp_edges = np.array([-15.1, -6.0, -4.5, -3.2, -2.2, -1.5, -1.0, -0.6, -0.35, -0.18, -0.07, -0.02, 0.01])

        def lp_summary(vals):
            if len(vals) == 0:
                return np.zeros(12 + 11, dtype=np.float64)
            h, _ = np.histogram(vals, bins=lp_edges)
            h = h.astype(np.float64) / len(vals)
            mu = float(vals.mean())
            sd = float(vals.std())
            qs = np.percentile(vals, [5, 10, 25, 50, 75, 90, 95])
            p_top = float((vals > -0.35).mean())
            p_bld = float((vals < -3.0).mean())
            return np.concatenate([h, [mu, sd, p_top, p_bld], qs])
        parts = [lp_summary(lp)]
        for lo_p, hi_p in [(0, 30), (30, 80), (80, 150), (150, 9999)]:
            m = (tr >= lo_p) & (tr < hi_p)
            parts.append(lp_summary(lp[m]))
        valid_tr = tr < n_mvs
        d_tr = np.where(valid_tr, ply_dopp[np.minimum(tr, max(n_mvs - 1, 0))], -1)
        l_tr = np.where(valid_tr, ply_line[np.minimum(tr, max(n_mvs - 1, 0))], -1)
        for cmask in [(d_tr >= 0) & (d_tr <= 2), (d_tr >= 3) & (d_tr <= 5), d_tr >= 8, (l_tr >= 0) & (l_tr <= 2), l_tr >= 3]:
            parts.append(lp_summary(lp[cmask]))
        if len(lp) >= 4:
            l0, l1 = (lp[:-1], lp[1:])
            ac1 = float(np.corrcoef(l0, l1)[0, 1]) if l0.std() > 1e-08 and l1.std() > 1e-08 else 0.0
            ac2 = float(np.corrcoef(lp[:-2], lp[2:])[0, 1]) if lp[:-2].std() > 1e-08 and lp[2:].std() > 1e-08 else 0.0
            bld = lp < -2.5
            p_b_given_b = float(bld[1:][bld[:-1]].mean()) if bld[:-1].any() else 0.0
            p_b_given_ok = float(bld[1:][~bld[:-1]].mean()) if (~bld[:-1]).any() else 0.0
            tn = tr.astype(np.float64) / max(float(tr.max()), 1.0)
            slope = float(np.cov(tn, lp)[0, 1] / max(np.var(tn), 1e-08))
            dlp = np.diff(lp)
            dyn = np.array([ac1, ac2, p_b_given_b, p_b_given_ok, p_b_given_b - p_b_given_ok, slope, float(np.abs(dlp).mean()), float(dlp.std()), float((lp < -4.5).mean()), float((lp > -0.1).mean())], dtype=np.float64)
        else:
            dyn = np.zeros(10, dtype=np.float64)
        parts.append(dyn)
        X_logp.append(np.concatenate(parts))
    df_cnt = Counter()
    for doc in open_docs[:6000]:
        for tok in doc.keys():
            df_cnt[tok] += 1
    vocab = sorted((tok for tok, c in df_cnt.items() if c >= 3))
    v2i = {tok: i for i, tok in enumerate(vocab)}
    idf = np.array([np.log((6000.0 + 1.0) / (df_cnt[tok] + 1.0)) + 1.0 for tok in vocab], dtype=np.float64)
    rows_i, cols_i, vals_i = ([], [], [])
    for g, doc in enumerate(open_docs):
        for tok, cnt in doc.items():
            vi = v2i.get(tok)
            if vi is not None:
                rows_i.append(g)
                cols_i.append(vi)
                vals_i.append(np.log1p(cnt) * idf[vi])
    M_open = sparse.csr_matrix((vals_i, (rows_i, cols_i)), shape=(G, len(vocab)), dtype=np.float64)
    rn = np.sqrt(np.asarray(M_open.multiply(M_open).sum(axis=1)).ravel())
    M_open = sparse.diags(1.0 / np.maximum(rn, 1e-08)) @ M_open
    M_dense = M_open.toarray()
    mu_op = M_dense[:6000].mean(0, keepdims=True)
    Xc_op = M_dense - mu_op
    _, _, Vt_op = np.linalg.svd(Xc_op[:6000], full_matrices=False)
    k_op = min(512, Vt_op.shape[0])
    V_op = Vt_op[:k_op].T
    Z_open_raw = Xc_op @ V_op
    del M_open, M_dense, Xc_op
    X_tempo = np.asarray(X_tempo, dtype=np.float64)
    X_logp = np.asarray(X_logp, dtype=np.float64)
    print(f'  [{pool}] Extracted RAW SGF+LogP in {time.monotonic() - t_ex:.1f}s: Opening vocab={len(vocab)}->512D, Tempo={X_tempo.shape[1]}D, LogP={X_logp.shape[1]}D', flush=True)
    return (Z_open_raw, X_tempo, X_logp, {'vocab': np.array(vocab, dtype='<U48'), 'idf': idf, 'mu_op': mu_op, 'V_op': V_op})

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

def fit_hier_bw_ce_f64(X_train, y_train, is_black_train, sample_weights, lam_sh=0.01, lam_sp=0.03, max_iter=120):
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

def score_twocov_q(Z_f64, queries, n_ref=6000, reg_w_frac=0.001):
    Z = np.asarray(Z_f64, dtype=np.float64)
    gmu = Z[:n_ref].mean(0, keepdims=True)
    Z0 = Z - gmu
    Zr = Z0[:n_ref].reshape(600, 10, -1)
    cm = Zr.mean(axis=1)
    resid = (Zr - cm[:, None, :]).reshape(n_ref, -1)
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
    X = Z0 @ M.T
    bar_r = X[:n_ref].reshape(600, 10, -1).mean(axis=1)
    N_r = 10.0
    sc = np.empty((len(queries), 600), dtype=np.float64)
    coeff = {}
    for qv in (1, 2, 3, 5):
        Q = float(qv)
        AQ = N_r * Q * e / (1.0 + (N_r + Q) * e)
        BQ = N_r * N_r * Q * e * e / ((1.0 + N_r * e) * (1.0 + (N_r + Q) * e))
        coeff[qv] = (AQ, -0.5 * (bar_r * bar_r @ BQ))
    for qi, gs in enumerate(queries):
        AQ, bQ = coeff[len(gs)]
        sc[qi] = bar_r @ (X[gs].mean(axis=0) * AQ) + bQ
    return (sc, {'gmu': gmu, 'M': M, 'e': e, 'bar_r': bar_r})

def solve_rbf_krr_exact_full_loo_f64(X_unit, queries, gamma=4.0, lam=0.25, k_top=150, n_ref=6000):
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
    mu_z = np.empty(600, dtype=np.float64)
    sd_z = np.empty(600, dtype=np.float64)
    for c in range(600):
        vals = G_loo[owners != c, c]
        tv = np.partition(vals, len(vals) - k_top)[-k_top:]
        mu_z[c] = tv.mean()
        sd_z[c] = max(float(tv.std()), 1e-08)
    Z_te = (G_te - mu_z[None, :]) / sd_z[None, :]
    tt = np.partition(G_te, 600 - k_top, axis=1)[:, -k_top:]
    T_te = (G_te - tt.mean(1, keepdims=True)) / np.maximum(tt.std(1, keepdims=True), 1e-08)
    AS_te = 0.5 * Z_te + 0.5 * T_te
    qr = np.array([G_te[gs - n_ref].mean(axis=0) for gs in queries], dtype=np.float64)
    qa = np.array([AS_te[gs - n_ref].mean(axis=0) for gs in queries], dtype=np.float64)
    del K_rr, K_qr, A, cf, Linv, inv_diag, G_loo, G_te
    return (qr, qa, alpha, mu_z, sd_z)
pool_sigs = {}
pool_meta = {}
opt_receipts = {}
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
W_GRID = [0.0, 0.01, 0.02, 0.03, 0.05, 0.08, 0.12, 0.16]
integration = {}
files_sha = {}
