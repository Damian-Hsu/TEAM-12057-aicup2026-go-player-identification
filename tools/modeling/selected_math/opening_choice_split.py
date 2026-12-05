import gc, json, re, time, hashlib, os
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.sparse import csr_matrix
from scipy.special import logsumexp
MOVE_RE = re.compile(';([BW])\\[([a-s]{2})\\]')
NEIGH = []

def rowz(x):
    x = np.asarray(x, dtype=np.float64)
    return (x - x.mean(axis=1, keepdims=True)) / np.maximum(x.std(axis=1, keepdims=True), 1e-12)
w_exp = np.exp(-np.arange(5, dtype=np.float64))
TS_GRID = np.geomspace(0.05, 20.0, 121)

def best_ce_interior(s, y):
    cs = [ce_at_T(s, y, t) for t in TS_GRID]
    i = int(np.argmin(cs))
    return (float(cs[i]), float(TS_GRID[i]))

def d4_apply(x, y, s):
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

def d4_vec(dx, dy, s):
    if s == 0:
        return (dx, dy)
    if s == 1:
        return (-dx, dy)
    if s == 2:
        return (dx, -dy)
    if s == 3:
        return (-dx, -dy)
    if s == 4:
        return (dy, dx)
    if s == 5:
        return (-dy, dx)
    if s == 6:
        return (dy, -dx)
    return (-dy, -dx)

def choose_game_d4(moves):
    if not moves:
        return 0
    x0, y0 = (moves[0][1], moves[0][2])
    cands = []
    for s in range(8):
        tx, ty = d4_apply(x0, y0, s)
        if 0 <= tx <= ty <= 9:
            cands.append(s)
    if len(cands) == 1:
        return cands[0]
    for _, xm, ym in moves[1:12]:
        vals = [(d4_apply(xm, ym, s), s) for s in cands]
        best = min(vals)[0]
        cands = [s for v, s in vals if v == best]
        if len(cands) == 1:
            return cands[0]
    return cands[0]

def canon_rel_chain(chain_pts):
    if len(chain_pts) < 2:
        return ()
    x0, y0 = (chain_pts[0][1], chain_pts[0][2])
    rels = [(side, x - x0, y - y0) for side, x, y in chain_pts]
    best = None
    for s in range(8):
        seq = tuple(((sd, *d4_vec(dx, dy, s)) for sd, dx, dy in rels))
        if best is None or seq < best:
            best = seq
    return best

def group_libs_capped(board, start_pos, cap=4):
    color = board[start_pos]
    visited = {start_pos}
    stack = [start_pos]
    libs = set()
    while stack:
        p = stack.pop()
        for nb in NEIGH[p]:
            v = board[nb]
            if v == 0:
                libs.add(nb)
            elif v == color and nb not in visited:
                visited.add(nb)
                stack.append(nb)
    return (visited, min(len(libs), cap))

def has_liberty(board, start_pos):
    color = board[start_pos]
    visited = [start_pos]
    seen = {start_pos}
    stack = [start_pos]
    while stack:
        p = stack.pop()
        for nb in NEIGH[p]:
            v = board[nb]
            if v == 0:
                return (True, visited)
            elif v == color and nb not in seen:
                seen.add(nb)
                visited.append(nb)
                stack.append(nb)
    return (False, visited)

def simulate_game_features(sgf, target_col, exp_own_len):
    raw_moves = []
    for m in MOVE_RE.finditer(sgf):
        c = 1 if m.group(1) == 'B' else 2
        s = m.group(2)
        raw_moves.append((c, ord(s[0]) - 97, ord(s[1]) - 97))
    own_c = 1 if target_col == 'B' else 2
    opp_c = 3 - own_c
    s_game = choose_game_d4(raw_moves)
    fuseki_cnt = Counter()
    fseq = []
    own_open = []
    opp_open = []
    for ply_i, (c, x, y) in enumerate(raw_moves[:24]):
        tx, ty = d4_apply(x, y, s_game)
        sd = 1 if c == own_c else 0
        fseq.append((sd, tx, ty))
        if sd == 1:
            own_open.append((tx, ty))
            for L in range(2, min(len(fseq), 8) + 1):
                fuseki_cnt['FP', L, tuple(fseq[:L])] += 1
            for L in (2, 3, 4):
                if len(fseq) >= L:
                    fuseki_cnt['FG', L, tuple(fseq[-L:])] += 1
        else:
            opp_open.append((tx, ty))
    oo = own_open[:8]
    for i in range(len(oo)):
        for j in range(i + 1, len(oo)):
            a, b = (oo[i], oo[j]) if oo[i] <= oo[j] else (oo[j], oo[i])
            fuseki_cnt['OP2', a, b] += 1
    for i in range(min(5, len(oo))):
        for j in range(i + 1, min(6, len(oo))):
            for k in range(j + 1, min(7, len(oo))):
                fuseki_cnt['OP3', tuple(sorted((oo[i], oo[j], oo[k])))] += 1
    corner_cnt = Counter()
    c_streams = [[], [], [], []]
    c_flip = [None, None, None, None]
    for ply_i, (c, x, y) in enumerate(raw_moves[:80]):
        if x <= 8 and y <= 8:
            q, lx, ly = (0, x, y)
        elif x >= 10 and y <= 8:
            q, lx, ly = (1, 18 - x, y)
        elif x >= 10 and y >= 10:
            q, lx, ly = (2, 18 - x, 18 - y)
        elif x <= 8 and y >= 10:
            q, lx, ly = (3, x, 18 - y)
        else:
            continue
        if c_flip[q] is None:
            c_flip[q] = lx > ly
        if c_flip[q]:
            lx, ly = (ly, lx)
        sd = 1 if c == own_c else 0
        c_streams[q].append((sd, lx, ly))
        if sd == 1:
            st = c_streams[q]
            for L in range(2, min(len(st), 7) + 1):
                corner_cnt[tuple(st[:L])] += 1
    board = bytearray(361)
    local_cnt = Counter()
    resp_cnt = Counter()
    pre_masks = np.zeros((exp_own_len, 8), dtype=np.uint8)
    act_masks = np.zeros((exp_own_len, 8), dtype=np.uint8)
    active_chains = []
    last_opp = None
    last_own = None
    own_idx = 0
    n_tenuki = [0, 0, 0]
    n_local = [0, 0, 0]
    n_contact = [0, 0, 0]
    n_tot_ph = [0, 0, 0]
    n_cap_own = 0
    n_stones_cap_own = 0
    n_atari_def = 0
    n_atari_opp = 0
    n_tenuki_vs_contact = 0
    n_opp_contact = 0
    line_hist = np.zeros(10, dtype=np.float64)
    dist_opp_list = []
    dist_self_list = []
    for ply_i, (c, x, y) in enumerate(raw_moves):
        pos = x * 19 + y
        ph = 0 if ply_i < 50 else 1 if ply_i < 150 else 2
        edge_line = min(x, 18 - x, y, 18 - y) + 1
        is_corner_pt = min(x, 18 - x) <= 5 and min(y, 18 - y) <= 5
        is_side_pt = not is_corner_pt and edge_line <= 4
        if c == own_c:
            if last_opp is not None:
                ox, oy, o_cap, o_ct_own, o_libs, own_atari_near = last_opp
                o_edge = min(ox, 18 - ox, oy, 18 - oy) + 1
                o_corn = min(ox, 18 - ox) <= 5 and min(oy, 18 - oy) <= 5
                if o_corn:
                    pre_masks[own_idx, 0] = 1
                elif o_edge <= 4:
                    pre_masks[own_idx, 1] = 1
                else:
                    pre_masks[own_idx, 2] = 1
                if own_atari_near:
                    pre_masks[own_idx, 3] = 1
                if o_ct_own:
                    pre_masks[own_idx, 4] = 1
                if o_cap or o_libs <= 2:
                    pre_masks[own_idx, 5] = 1
                if not o_ct_own and (not o_cap) and (not own_atari_near):
                    pre_masks[own_idx, 6] = 1
            else:
                pre_masks[own_idx, 6] = 1
            if ply_i >= 160:
                pre_masks[own_idx, 7] = 1
        adj_enemy = False
        for nb in NEIGH[pos]:
            if board[nb] == 3 - c:
                adj_enemy = True
                break
        board[pos] = c
        enemy = 3 - c
        captured_stones = 0
        enemy_in_atari_after = False
        for nb in NEIGH[pos]:
            if board[nb] == enemy:
                has_lib, grp = has_liberty(board, nb)
                if not has_lib:
                    captured_stones += len(grp)
                    for gp in grp:
                        board[gp] = 0
                elif c == own_c and (not enemy_in_atari_after):
                    _, elib = group_libs_capped(board, nb, cap=2)
                    if elib == 1:
                        enemy_in_atari_after = True
        sd_standard_temporal = 1 if c == own_c else 0
        matched_chain = None
        for ch in reversed(active_chains):
            lx, ly = (ch[-1][1], ch[-1][2])
            if max(abs(x - lx), abs(y - ly)) <= 4:
                matched_chain = ch
                break
        if matched_chain is None:
            matched_chain = [(sd_standard_temporal, x, y)]
            active_chains.append(matched_chain)
            if len(active_chains) > 8:
                active_chains.pop(0)
        else:
            matched_chain.append((sd_standard_temporal, x, y))
            if len(matched_chain) > 7:
                del matched_chain[:-7]
        if c == opp_c:
            _, o_libs = group_libs_capped(board, pos, cap=4)
            own_atari_near = False
            for nb in NEIGH[pos]:
                if board[nb] == own_c:
                    _, my_lib = group_libs_capped(board, nb, cap=2)
                    if my_lib == 1:
                        own_atari_near = True
                        break
            last_opp = (x, y, captured_stones > 0, adj_enemy, o_libs, own_atari_near)
        else:
            if len(matched_chain) >= 2:
                for L in range(2, min(len(matched_chain), 6) + 1):
                    cseq = canon_rel_chain(matched_chain[-L:])
                    if cseq:
                        local_cnt[L, cseq] += 1
            n_tot_ph[ph] += 1
            line_hist[edge_line - 1] += 1.0
            if captured_stones > 0:
                n_cap_own += 1
                n_stones_cap_own += captured_stones
            if enemy_in_atari_after:
                n_atari_opp += 1
            standard_temporal_cat = 0
            if last_opp is not None:
                ox, oy, o_cap, o_ct_own, o_libs, own_atari_near = last_opp
                dx = x - ox
                dy = y - oy
                d_cheb = max(abs(dx), abs(dy))
                d_manh = abs(dx) + abs(dy)
                dist_opp_list.append(d_cheb)
                if o_ct_own:
                    n_opp_contact += 1
                    if d_cheb >= 6:
                        n_tenuki_vs_contact += 1
                if own_atari_near and d_cheb <= 2:
                    n_atari_def += 1
                if d_cheb >= 6:
                    n_tenuki[ph] += 1
                    standard_temporal_cat = 1
                    resp_cnt['TNK', ph, int(o_ct_own), int(own_atari_near), min(o_libs, 3)] += 1
                else:
                    n_local[ph] += 1
                    if d_manh == 1:
                        n_contact[ph] += 1
                        standard_temporal_cat = 2
                    elif d_cheb <= 2:
                        standard_temporal_cat = 3
                    else:
                        standard_temporal_cat = 4
                    cdx = dx if ox <= 9 else -dx
                    cdy = dy if oy <= 9 else -dy
                    o_ex = min(ox, 18 - ox)
                    o_ey = min(oy, 18 - oy)
                    if o_ex > o_ey:
                        cdx, cdy = (cdy, cdx)
                    elif o_ex == o_ey and cdx > cdy:
                        cdx, cdy = (cdy, cdx)
                    o_eb = min(min(o_ex, o_ey), 4)
                    resp_cnt['RV', ph, o_eb, min(o_libs, 3), cdx, cdy] += 1
                    resp_cnt['RV2', int(o_ct_own), int(captured_stones > 0), cdx, cdy] += 1
                if d_manh == 1:
                    act_masks[own_idx, 0] = 1
                elif d_cheb <= 4:
                    act_masks[own_idx, 1] = 1
                elif d_cheb >= 6:
                    act_masks[own_idx, 2] = 1
                if is_corner_pt:
                    act_masks[own_idx, 3] = 1
                elif is_side_pt:
                    act_masks[own_idx, 4] = 1
                else:
                    act_masks[own_idx, 5] = 1
                if captured_stones > 0 or enemy_in_atari_after:
                    act_masks[own_idx, 6] = 1
                if not adj_enemy and captured_stones == 0:
                    act_masks[own_idx, 7] = 1
            else:
                act_masks[own_idx, 3 if is_corner_pt else 4 if is_side_pt else 5] = 1
                act_masks[own_idx, 7] = 1
            if last_own is not None:
                px, py, prev_cat = last_own
                ds = max(abs(x - px), abs(y - py))
                dist_self_list.append(ds)
                ds_b = 0 if ds <= 2 else 1 if ds <= 5 else 2
                resp_cnt['BG', ph, prev_cat, standard_temporal_cat, ds_b] += 1
            last_own = (x, y, standard_temporal_cat)
            own_idx += 1
    assert own_idx == exp_own_len, f'Own move count mismatch: sim={own_idx} vs exp={exp_own_len}'
    L = max(own_idx, 1)
    beh = []
    for ph in range(3):
        nt = max(n_tot_ph[ph], 1)
        beh.extend([n_tenuki[ph] / nt, n_local[ph] / nt, n_contact[ph] / nt, n_tot_ph[ph] / L])
    beh.extend([sum(n_tenuki) / L, sum(n_local) / L, sum(n_contact) / L, n_cap_own / L, np.log1p(n_stones_cap_own) / np.log1p(L), n_atari_opp / L, n_atari_def / L, n_tenuki_vs_contact / max(n_opp_contact, 1), float(np.log1p(L))])
    beh.extend((line_hist / L).tolist())
    for arr in (dist_opp_list, dist_self_list):
        if len(arr) >= 3:
            a = np.asarray(arr, dtype=np.float64)
            qs = np.percentile(a, [10, 25, 50, 75, 90])
            beh.extend([a.mean(), a.std(), qs[0], qs[1], qs[2], qs[3], qs[4], float((a <= 2).mean()), float((a >= 6).mean())])
        else:
            beh.extend([0.0] * 9)
    beh.extend([float(len(fuseki_cnt)), float(len(local_cnt)), float(len(resp_cnt)), float(sum((v for k, v in local_cnt.items() if k[0] >= 4))) / L, float(sum((v for k, v in local_cnt.items() if k[0] >= 5))) / L])
    return (fuseki_cnt, local_cnt, corner_cnt, resp_cnt, np.asarray(beh, dtype=np.float64), pre_masks, act_masks)

def prep_within_color_r10(X_all, is_black, n_ref=6000):
    X = X_all.astype(np.float64, copy=True)
    mus, sds = ({}, {})
    for col_val in (True, False):
        m_ref = is_black[:n_ref] == col_val
        m_all = is_black == col_val
        mu = X[:n_ref][m_ref].mean(0)
        sd = X[:n_ref][m_ref].std(0)
        sd = np.where(sd > 1e-06, sd, 1.0)
        X[m_all] = (X[m_all] - mu) / sd
        mus[col_val] = mu
        sds[col_val] = sd
    X = np.clip(X, -8.0, 8.0)
    X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-08)
    return (X, mus, sds)

def build_tfidf_r10(counters_list, vocab_size, is_black, n_ref=6000, min_df=4):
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
    Xz, mus, sds = prep_within_color_r10(X, is_black, n_ref=n_ref)
    return (Xz, {'V': V, 'idf': idf, 'mu_B': mus[True], 'sd_B': sds[True], 'mu_W': mus[False], 'sd_W': sds[False]})

def score_sparse_rare_bm25(counters_list, queries, len_fn, n_ref=6000, max_df=450):
    cand_cnts = [Counter() for _ in range(600)]
    for c in range(600):
        for k in range(10):
            cand_cnts[c].update(counters_list[c * 10 + k])
    df_cand = Counter()
    for c in range(600):
        for tok in cand_cnts[c].keys():
            df_cand[tok] += 1
    toks = [t for t, df in df_cand.items() if 1 <= df <= max_df]
    vmap = {t: i for i, t in enumerate(toks)}
    V = len(toks)
    idf = np.array([np.log((600.0 + 1.0) / (df_cand[t] + 0.5)) ** 1.5 for t in toks], dtype=np.float64)
    rows, cols, vals = ([], [], [])
    for c in range(600):
        for t, cnt in cand_cnts[c].items():
            j = vmap.get(t)
            if j is not None:
                L = len_fn(t)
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
                L = len_fn(t)
                w_len = 1.0 + 0.35 * max(L - 2, 0)
                q_rows.append(gi - n_ref)
                q_cols.append(j)
                q_vals.append(np.log1p(cnt) * idf[j] * w_len)
    Q_mat = csr_matrix((q_vals, (q_rows, q_cols)), shape=(len(counters_list) - n_ref, V), dtype=np.float64)
    q_norms = np.sqrt(np.asarray(Q_mat.multiply(Q_mat).sum(axis=1)).ravel())
    Q_cos = Q_mat.multiply(1.0 / np.maximum(q_norms[:, None], 1e-12)).tocsr()
    G_cos = (Q_cos @ C_cos.T).toarray().astype(np.float64)
    sc = np.empty((len(queries), 600), dtype=np.float64)
    for qi, gs in enumerate(queries):
        sc[qi] = G_cos[gs - n_ref].mean(axis=0)
    return (sc, V)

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

def compute_binary_mask_fisher(val_f32, w_norm, masks_u8, starts, counts, end_ref):
    K = masks_u8.shape[1]
    d = val_f32.shape[1]
    G = len(counts)
    sum_gw = np.zeros(K, dtype=np.float64)
    sum_gwu = np.zeros((K, d), dtype=np.float64)
    sum_gwu2 = np.zeros((K, d), dtype=np.float64)
    for i in range(0, end_ref, 50000):
        j = min(i + 50000, end_ref)
        gw = masks_u8[i:j].astype(np.float64) * w_norm[i:j, None]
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
        gw_g = masks_u8[lo:hi].astype(np.float64) * w_norm[lo:hi, None]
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

def compute_temp_drift_3k(u_plda128, act_masks_u8, ply, starts, counts):
    G = len(counts)
    d = u_plda128.shape[1]
    X = np.zeros((G, 5 * d), dtype=np.float64)
    for g in range(G):
        lo = int(starts[g])
        hi = lo + int(counts[g])
        L = hi - lo
        if L < 4:
            continue
        u = u_plda128[lo:hi].astype(np.float64)
        du = np.diff(u, axis=0)
        X[g, 0:d] = du.mean(0)
        X[g, d:2 * d] = np.log(du.std(0) + 0.001)
        uc = u - u.mean(0, keepdims=True)
        X[g, 2 * d:3 * d] = (uc[:-1] * uc[1:]).mean(0)
        m_tnk = act_masks_u8[lo:hi, 2] > 0
        m_loc = (act_masks_u8[lo:hi, 0] > 0) | (act_masks_u8[lo:hi, 1] > 0)
        if m_tnk.any() and m_loc.any():
            X[g, 3 * d:4 * d] = u[m_tnk].mean(0) - u[m_loc].mean(0)
        gp = ply[lo:hi]
        m_e = gp < 80
        m_l = gp >= 120
        if m_e.any() and m_l.any():
            X[g, 4 * d:5 * d] = u[m_e].mean(0) - u[m_l].mean(0)
    mu = X[:6000].mean(0, keepdims=True)
    sd = np.where(X[:6000].std(0, keepdims=True) > 1e-06, X[:6000].std(0, keepdims=True), 1.0)
    Xz = np.clip((X - mu) / sd, -8.0, 8.0)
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
    G_te = U[n_ref:] @ Ur.T
    sc = np.empty((len(queries), 600), dtype=np.float64)
    for qi, gs in enumerate(queries):
        sc[qi] = G_te[gs - n_ref].mean(axis=0)
    return (sc, {'mu': mu, 'V': V, 'gmu': gmu, 'P': P, 'Ur': Ur, 'Z': Z})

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
    return (sc, {'loss': last_loss[0], 'grad_norm': gnorm, 'n_evals': n_evals[0]}, {'mu': mu, 'sd': sd, 'W': W.detach().numpy().astype(np.float64), 'b': b.detach().numpy().astype(np.float64)})
pool_sigs = {}
pool_meta = {}
all_receipts = {}
all_diagnostics = {}

def load_parent_pair(pA, pB, key='scores'):
    return (np.load(pA)[key].astype(np.float64), np.load(pB)[key].astype(np.float64))
standalone = {}
ws_glob = [0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.1, 0.12, 0.15, 0.2, 0.25]
ws_perq = [0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.1, 0.12, 0.15, 0.2]
integration = {}
