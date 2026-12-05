import gc, json, re, time, hashlib
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.sparse import csr_matrix
from scipy.special import logsumexp
MOVE_RE = re.compile(';([BW])\\[([a-s]{2})\\]')
NEIGH = []
D4_PERMS_3X3 = []
D4_PERMS_5X5 = []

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

def choose_game_d4(moves):
    if not moves:
        return 0
    x0, y0 = (moves[0][1], moves[0][2])
    cands = [s for s in range(8) if 0 <= d4_apply(x0, y0, s)[0] <= d4_apply(x0, y0, s)[1] <= 9]
    if len(cands) == 1:
        return cands[0]
    for _, xm, ym in moves[1:12]:
        vals = [(d4_apply(xm, ym, s), s) for s in cands]
        best = min(vals)[0]
        cands = [s for v, s in vals if v == best]
        if len(cands) == 1:
            return cands[0]
    return cands[0]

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

def board_macro_snapshot(board, own_c):
    opp_c = 3 - own_c
    seen = bytearray(361)
    own_gsizes = []
    own_glibs = []
    opp_gsizes = []
    opp_glibs = []
    own_xs = []
    own_ys = []
    opp_xs = []
    opp_ys = []
    own_adj_own = 0
    own_adj_opp = 0
    own_diag_own = 0
    for pos in range(361):
        v = board[pos]
        if v == 0:
            continue
        x, y = divmod(pos, 19)
        if v == own_c:
            own_xs.append(x)
            own_ys.append(y)
            has_o = False
            has_e = False
            for nb in NEIGH[pos]:
                nv = board[nb]
                if nv == own_c:
                    has_o = True
                elif nv == opp_c:
                    has_e = True
            if has_o:
                own_adj_own += 1
            if has_e:
                own_adj_opp += 1
            for dx, dy in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
                nx, ny = (x + dx, y + dy)
                if 0 <= nx < 19 and 0 <= ny < 19 and (board[nx * 19 + ny] == own_c):
                    own_diag_own += 1
                    break
        else:
            opp_xs.append(x)
            opp_ys.append(y)
        if not seen[pos]:
            seen[pos] = 1
            stack = [pos]
            gsz = 1
            libs = set()
            while stack:
                p = stack.pop()
                for nb in NEIGH[p]:
                    nv = board[nb]
                    if nv == 0:
                        libs.add(nb)
                    elif nv == v and (not seen[nb]):
                        seen[nb] = 1
                        gsz += 1
                        stack.append(nb)
            if v == own_c:
                own_gsizes.append(gsz)
                own_glibs.append(len(libs))
            else:
                opp_gsizes.append(gsz)
                opp_glibs.append(len(libs))
    n_own = max(len(own_xs), 1)
    n_opp = max(len(opp_xs), 1)
    ng_own = len(own_gsizes)
    ng_opp = len(opp_gsizes)
    og = np.asarray(own_gsizes, dtype=np.float64) if ng_own else np.array([0.0])
    ol = np.asarray(own_glibs, dtype=np.float64) if ng_own else np.array([0.0])
    eg = np.asarray(opp_gsizes, dtype=np.float64) if ng_opp else np.array([0.0])
    el = np.asarray(opp_glibs, dtype=np.float64) if ng_opp else np.array([0.0])
    ox = np.asarray(own_xs, dtype=np.float64)
    oy = np.asarray(own_ys, dtype=np.float64)
    if len(ox) > 0:
        edges = np.minimum(np.minimum(ox, 18.0 - ox), np.minimum(oy, 18.0 - oy)) + 1.0
        ed_m = float(edges.mean())
        ed_s = float(edges.std())
        f_l12 = float((edges <= 2).mean())
        f_l34 = float(((edges >= 3) & (edges <= 4)).mean())
        f_l5p = float((edges >= 5).mean())
        sp_xy = float(ox.std() + oy.std())
        bbox = float((ox.max() - ox.min() + 1.0) * (oy.max() - oy.min() + 1.0)) / 361.0
        if len(opp_xs) > 0:
            ex = np.asarray(opp_xs, dtype=np.float64)
            ey = np.asarray(opp_ys, dtype=np.float64)
            dmin = np.min(np.abs(ox[:, None] - ex[None, :]) + np.abs(oy[:, None] - ey[None, :]), axis=1)
            near_e_m = float(dmin.mean())
            near_e_s = float(dmin.std())
        else:
            near_e_m = 10.0
            near_e_s = 0.0
    else:
        ed_m = ed_s = f_l12 = f_l34 = f_l5p = sp_xy = bbox = near_e_m = near_e_s = 0.0
    return [float(ng_own), float(ng_opp), float(ng_own - ng_opp), float(ng_own) / max(ng_own + ng_opp, 1), float(og.mean()), float(og.std()), float(og.max()), float((og == 1).mean()), float((og <= 2).mean()), float(ol.sum()) / n_own, float(ol.mean()), float(ol.min()), float((ol <= 2).mean()), float(el.sum()) / n_opp, float(el.mean()), float((ol.sum() - el.sum()) / max(n_own + n_opp, 1)), float(n_own - n_opp), float(own_adj_own) / n_own, float(own_adj_opp) / n_own, float(own_diag_own) / n_own, ed_m, ed_s, f_l12, f_l34, f_l5p, sp_xy, bbox, near_e_m, near_e_s]

def get_canon_3x3(board, x, y, own_c):
    opp_c = 3 - own_c
    vals = []
    for dx, dy in OFF_3X3:
        nx, ny = (x + dx, y + dy)
        if 0 <= nx < 19 and 0 <= ny < 19:
            v = board[nx * 19 + ny]
            vals.append(1 if v == own_c else 2 if v == opp_c else 0)
        else:
            vals.append(3)
    best = None
    for perm in D4_PERMS_3X3:
        t = tuple((vals[i] for i in perm))
        if best is None or t < best:
            best = t
    return best

def get_canon_5x5_d(board, x, y, own_c):
    opp_c = 3 - own_c
    vals = []
    for dx, dy in OFF_5X5_D:
        nx, ny = (x + dx, y + dy)
        if 0 <= nx < 19 and 0 <= ny < 19:
            v = board[nx * 19 + ny]
            vals.append(1 if v == own_c else 2 if v == opp_c else 0)
        else:
            vals.append(3)
    best = None
    for perm in D4_PERMS_5X5:
        t = tuple((vals[i] for i in perm))
        if best is None or t < best:
            best = t
    return best

def get_canon_opp3x3_reply(board, ox, oy, dx_r, dy_r, own_c):
    opp_c = 3 - own_c
    vals = []
    for dx, dy in OFF_3X3:
        nx, ny = (ox + dx, oy + dy)
        if 0 <= nx < 19 and 0 <= ny < 19:
            v = board[nx * 19 + ny]
            vals.append(1 if v == own_c else 2 if v == opp_c else 0)
        else:
            vals.append(3)
    best = None
    for s, perm in enumerate(D4_PERMS_3X3):
        rdx, rdy = d4_vec(dx_r, dy_r, s)
        t = (tuple((vals[i] for i in perm)), rdx, rdy)
        if best is None or t < best:
            best = t
    return best

def extract_game_sgf_macro_fusion(sgf, target_col):
    raw_moves = []
    for m in MOVE_RE.finditer(sgf):
        c = 1 if m.group(1) == 'B' else 2
        s = m.group(2)
        raw_moves.append((c, ord(s[0]) - 97, ord(s[1]) - 97))
    own_c = 1 if target_col == 'B' else 2
    opp_c = 3 - own_c
    s_game = choose_game_d4(raw_moves)

    def build_hand_feats(use_d4):
        toks = Counter()
        q_visited = []
        q_trans_40 = np.zeros(16, dtype=np.float64)
        q_trans_all = np.zeros(16, dtype=np.float64)
        occ_open = np.zeros(361, dtype=np.float32)
        occ_mid = np.zeros(361, dtype=np.float32)
        occ_end = np.zeros(361, dtype=np.float32)
        prev_q = -1
        own_i = 0
        own_coords = []
        for ply_i, (c, x, y) in enumerate(raw_moves):
            tx, ty = d4_apply(x, y, s_game) if use_d4 else (x, y)
            if c != own_c:
                continue
            pos = tx * 19 + ty
            if ply_i < 40:
                occ_open[pos] += 1.0
            elif ply_i < 140:
                occ_mid[pos] += 1.0
            else:
                occ_end[pos] += 1.0
            if tx != 9 and ty != 9:
                q = (0 if tx < 9 else 1) if ty < 9 else 3 if tx < 9 else 2
                if q not in q_visited:
                    q_visited.append(q)
                    toks['QV', len(q_visited), tuple(q_visited)] += 1
                if prev_q >= 0:
                    q_trans_all[prev_q * 4 + q] += 1.0
                    if ply_i < 40:
                        q_trans_40[prev_q * 4 + q] += 1.0
                prev_q = q
            if own_i < 12:
                toks['OM', own_i, tx, ty] += 1
                if own_i < 6:
                    toks['OC', tx, ty] += 1
                own_coords.append((tx, ty))
            own_i += 1
        for i in range(min(5, len(own_coords))):
            for j in range(i + 1, min(6, len(own_coords))):
                toks['OP', i, j, own_coords[i], own_coords[j]] += 1
        if q_trans_40.sum() > 0:
            q_trans_40 /= q_trans_40.sum()
        if q_trans_all.sum() > 0:
            q_trans_all /= q_trans_all.sum()
        if occ_open.sum() > 0:
            occ_open /= occ_open.sum()
        if occ_mid.sum() > 0:
            occ_mid /= occ_mid.sum()
        if occ_end.sum() > 0:
            occ_end /= occ_end.sum()
        dense = np.concatenate([q_trans_40, q_trans_all, occ_open, occ_mid, occ_end]).astype(np.float32)
        return (toks, dense)
    hh_abs_cnt, hh_abs_dense = build_hand_feats(use_d4=False)
    hh_jd4_cnt, hh_jd4_dense = build_hand_feats(use_d4=True)
    fusk40_cnt = Counter()
    fseq = []
    own_open = []
    corner_first_own = [None, None, None, None]
    for ply_i, (c, x, y) in enumerate(raw_moves[:40]):
        tx, ty = d4_apply(x, y, s_game)
        sd = 1 if c == own_c else 0
        fseq.append((sd, tx, ty))
        if sd == 1:
            own_open.append((tx, ty))
            L_standard_temporal = len(fseq)
            if 2 <= L_standard_temporal <= 10:
                fusk40_cnt['FP_OWN', L_standard_temporal, tuple(fseq)] += 1
            for L in (2, 3, 4):
                if L_standard_temporal >= L:
                    fusk40_cnt['FG_OWN', L, tuple(fseq[-L:])] += 1
            if tx <= 8 and ty <= 8:
                qi, lx, ly = (0, tx, ty)
            elif tx >= 10 and ty <= 8:
                qi, lx, ly = (1, 18 - tx, ty)
            elif tx >= 10 and ty >= 10:
                qi, lx, ly = (2, 18 - tx, 18 - ty)
            elif tx <= 8 and ty >= 10:
                qi, lx, ly = (3, tx, 18 - ty)
            else:
                qi = -1
            if qi >= 0 and corner_first_own[qi] is None:
                corner_first_own[qi] = (min(lx, ly), max(lx, ly))
    c_sig = tuple(sorted([pt for pt in corner_first_own if pt is not None]))
    if len(c_sig) >= 2:
        fusk40_cnt['CSIG', c_sig] += 1
    oo = own_open[:10]
    for i in range(len(oo)):
        for j in range(i + 1, len(oo)):
            a, b = (oo[i], oo[j]) if oo[i] <= oo[j] else (oo[j], oo[i])
            fusk40_cnt['OP2', a, b] += 1
    for i in range(min(6, len(oo))):
        for j in range(i + 1, min(7, len(oo))):
            for k in range(j + 1, min(8, len(oo))):
                fusk40_cnt['OP3', tuple(sorted((oo[i], oo[j], oo[k])))] += 1
    board = bytearray(361)
    opp_reply_cnt = Counter()
    own_shape_cnt = Counter()
    snaps = {}
    snap_plies = (40, 80, 120, 160)
    last_opp = None
    yose_tot = 0
    yose_l12 = 0
    yose_cap = 0
    yose_tnk = 0
    total_own_caps = 0
    total_opp_caps = 0
    for ply_i, (c, x, y) in enumerate(raw_moves):
        pos = x * 19 + y
        ph = 0 if ply_i < 50 else 1 if ply_i < 140 else 2
        if c == own_c:
            own_shape_cnt['P3', ph, get_canon_3x3(board, x, y, own_c)] += 1
            own_shape_cnt['P5', ph, get_canon_5x5_d(board, x, y, own_c)] += 1
            if last_opp is not None:
                ox, oy = last_opp
                dx_r, dy_r = (x - ox, y - oy)
                d_ch = max(abs(dx_r), abs(dy_r))
                if d_ch <= 3:
                    opp_reply_cnt['OR', ph, get_canon_opp3x3_reply(board, ox, oy, dx_r, dy_r, own_c)] += 1
                if ply_i >= 140:
                    yose_tot += 1
                    ed = min(x, 18 - x, y, 18 - y) + 1
                    if ed <= 2:
                        yose_l12 += 1
                    if d_ch >= 6:
                        yose_tnk += 1
        board[pos] = c
        enemy = 3 - c
        cap_n = 0
        for nb in NEIGH[pos]:
            if board[nb] == enemy:
                has_lib, grp = has_liberty(board, nb)
                if not has_lib:
                    cap_n += len(grp)
                    for gp in grp:
                        board[gp] = 0
        if c == own_c:
            total_own_caps += cap_n
            if ply_i >= 140 and cap_n > 0:
                yose_cap += 1
        else:
            total_opp_caps += cap_n
            last_opp = (x, y)
        if ply_i + 1 in snap_plies:
            snaps[ply_i + 1] = board_macro_snapshot(board, own_c)
    end_snap = board_macro_snapshot(board, own_c)
    macro_vec = []
    for sp in snap_plies:
        macro_vec.extend(snaps.get(sp, end_snap))
    macro_vec.extend(end_snap)
    n_tot = max(len(raw_moves), 1)
    yt = max(yose_tot, 1)
    macro_vec.extend([float(np.log1p(len(raw_moves))), float(len(raw_moves) >= 160), float(len(raw_moves) < 120), float(np.log1p(total_own_caps)), float(np.log1p(total_opp_caps)), float(total_own_caps - total_opp_caps) / n_tot, float(yose_tot) / n_tot, float(yose_l12) / yt, float(yose_cap) / yt, float(yose_tnk) / yt])
    return (hh_abs_cnt, hh_abs_dense, hh_jd4_cnt, hh_jd4_dense, fusk40_cnt, opp_reply_cnt, own_shape_cnt, np.asarray(macro_vec, dtype=np.float64))

def prep_within_color_r10(X_all, is_black, n_ref=6000):
    X = X_all.astype(np.float64, copy=True)
    mus, sds = ({}, {})
    for cv in (True, False):
        mr = is_black[:n_ref] == cv
        ma = is_black == cv
        mu = X[:n_ref][mr].mean(0)
        sd = X[:n_ref][mr].std(0)
        sd = np.where(sd > 1e-06, sd, 1.0)
        X[ma] = (X[ma] - mu) / sd
        mus[cv] = mu
        sds[cv] = sd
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
    return (Xz, V, {'idf': idf, 'mu_B': mus[True], 'sd_B': sds[True], 'mu_W': mus[False], 'sd_W': sds[False]})

def score_sparse_idf_cos(counters_list, queries, len_fn, n_ref=6000, max_df=450):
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
                w_len = 1.0 + 0.35 * max(len_fn(t) - 2, 0)
                rows.append(c)
                cols.append(j)
                vals.append(np.log1p(cnt) * idf[j] * w_len)
    C_mat = csr_matrix((vals, (rows, cols)), shape=(600, V), dtype=np.float64)
    cn = np.sqrt(np.asarray(C_mat.multiply(C_mat).sum(axis=1)).ravel())
    C_cos = C_mat.multiply(1.0 / np.maximum(cn[:, None], 1e-12)).tocsr()
    qr, qc, qv = ([], [], [])
    for gi in range(n_ref, len(counters_list)):
        for t, cnt in counters_list[gi].items():
            j = vmap.get(t)
            if j is not None:
                w_len = 1.0 + 0.35 * max(len_fn(t) - 2, 0)
                qr.append(gi - n_ref)
                qc.append(j)
                qv.append(np.log1p(cnt) * idf[j] * w_len)
    Q_mat = csr_matrix((qv, (qr, qc)), shape=(len(counters_list) - n_ref, V), dtype=np.float64)
    qn = np.sqrt(np.asarray(Q_mat.multiply(Q_mat).sum(axis=1)).ravel())
    Q_cos = Q_mat.multiply(1.0 / np.maximum(qn[:, None], 1e-12)).tocsr()
    G_cos = (Q_cos @ C_cos.T).toarray().astype(np.float64)
    sc = np.empty((len(queries), 600), dtype=np.float64)
    for qi, gs in enumerate(queries):
        sc[qi] = G_cos[gs - n_ref].mean(axis=0)
    return (sc, V)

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

def pca_and_readouts_r10(X_f64, is_black, queries, bname, dim=512, n_ref=6000, do_ce=True):
    Xr = X_f64[:n_ref]
    mu_p = Xr.mean(0, keepdims=True)
    Xc = X_f64 - mu_p
    if Xc.shape[1] > dim:
        _, _, Vt = np.linalg.svd(Xc[:n_ref], full_matrices=False)
        V = Vt[:dim].T
        Z = Xc @ V
    else:
        V = np.eye(Xc.shape[1], dtype=np.float64)
        Z = Xc
    Z /= np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-08)
    D = Z.shape[1]
    gmu = Z[:n_ref].mean(0, keepdims=True)
    Zr0 = (Z[:n_ref] - gmu).reshape(600, 10, D)
    cm = Zr0.mean(axis=1)
    res = (Zr0 - cm[:, None, :]).reshape(n_ref, D)
    Wm = res.T @ res / (n_ref - 600.0)
    Wm = 0.5 * (Wm + Wm.T)
    Bm = cm.T @ cm / 600.0
    Bm = 0.5 * (Bm + Bm.T)
    ew, vw = np.linalg.eigh(Wm)
    wh = vw @ np.diag(np.maximum(ew, max(float(ew.max()) * 0.001, 1e-06)) ** (-0.5)) @ vw.T
    eb, vb = np.linalg.eigh(0.5 * (wh @ Bm @ wh + (wh @ Bm @ wh).T))
    eb = np.maximum(eb, 1e-05)
    P_lda = np.sqrt(eb / (1.0 + eb))[:, None] * (vb.T @ wh)
    U = (Z - gmu) @ P_lda.T
    U /= np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-08)
    Ur = U[:n_ref].reshape(600, 10, D).mean(axis=1)
    Ur /= np.maximum(np.linalg.norm(Ur, axis=1, keepdims=True), 1e-08)
    G_te = U[n_ref:] @ Ur.T
    sc_m1 = np.empty((len(queries), 600), dtype=np.float64)
    for qi, gs in enumerate(queries):
        sc_m1[qi] = G_te[gs - n_ref].mean(axis=0)
    isB = np.asarray(is_black, dtype=bool)
    muB = Z[:n_ref][isB[:n_ref]].mean(0, keepdims=True)
    muW = Z[:n_ref][~isB[:n_ref]].mean(0, keepdims=True)
    Zc = np.where(isB[:, None], Z - muB, Z - muW)
    Zcr = Zc[:n_ref].reshape(600, 10, D)
    col_r = isB[:n_ref].reshape(600, 10)
    SS_W = np.zeros((D, D), dtype=np.float64)
    df_W = 0.0
    for c in range(600):
        for cv in (True, False):
            m = col_r[c] == cv
            n = int(m.sum())
            if n >= 2:
                v0 = Zcr[c, m] - Zcr[c, m].mean(0, keepdims=True)
                SS_W += v0.T @ v0
                df_W += n - 1
    W_wc = SS_W / max(df_W, 1.0)
    W_wc = 0.5 * (W_wc + W_wc.T)
    ew2, vw2 = np.linalg.eigh(W_wc)
    wh2 = vw2 @ np.diag(np.maximum(ew2, max(float(ew2.max()) * 0.001, 1e-06)) ** (-0.5)) @ vw2.T
    Vall = Zc @ wh2.T
    Vr = Vall[:n_ref].reshape(600, 10, D)
    Bc = np.zeros((D, D), dtype=np.float64)
    nb_ = 0
    Bs = np.zeros((D, D), dtype=np.float64)
    ne_ = 0
    invs = 0.0
    for c in range(600):
        mB = col_r[c]
        mW = ~mB
        nB = int(mB.sum())
        nW = int(mW.sum())
        if nB >= 1:
            mb = Vr[c, mB].mean(0)
            Bs += np.outer(mb, mb)
            ne_ += 1
            invs += 1.0 / nB
        if nW >= 1:
            mw = Vr[c, mW].mean(0)
            Bs += np.outer(mw, mw)
            ne_ += 1
            invs += 1.0 / nW
        if nB >= 1 and nW >= 1:
            Bc += 0.5 * (np.outer(mb, mw) + np.outer(mw, mb))
            nb_ += 1
    Bc /= max(nb_, 1)
    Bc = 0.5 * (Bc + Bc.T)
    Bs = (Bs - invs * np.eye(D)) / max(ne_, 1)
    Bs = 0.5 * (Bs + Bs.T)
    es_tot, vs_e = np.linalg.eigh(Bs)
    ord_s = np.argsort(-es_tot)
    vs_e = vs_e[:, ord_s]
    e_same = np.maximum(es_tot[ord_s], 1e-05)
    e_cross_d = np.clip(np.diag(vs_e.T @ Bc @ vs_e), 1e-05, e_same)
    e_spec_d = np.maximum(e_same - e_cross_d, 0.0)
    M_2ch = vs_e.T @ wh2
    X2 = Zc @ M_2ch.T
    X2r = X2[:n_ref].reshape(600, 10, D)
    SB_r = np.zeros((600, D))
    SW_r = np.zeros((600, D))
    nB_r = col_r.sum(1).astype(np.float64)
    nW_r = (~col_r).sum(1).astype(np.float64)
    for c in range(600):
        if col_r[c].any():
            SB_r[c] = X2r[c, col_r[c]].sum(0)
        if (~col_r[c]).any():
            SW_r[c] = X2r[c, ~col_r[c]].sum(0)
    lp_r = log_marg_2ch_vec(SB_r, nB_r, SW_r, nW_r, e_cross_d, e_spec_d)
    sc_2ch = np.empty((len(queries), 600), dtype=np.float64)
    for qi, gs in enumerate(queries):
        gB = gs[isB[gs]]
        gW = gs[~isB[gs]]
        SB_q = X2[gB].sum(0) if len(gB) else np.zeros(D)
        SW_q = X2[gW].sum(0) if len(gW) else np.zeros(D)
        nB_q = float(len(gB))
        nW_q = float(len(gW))
        sc_2ch[qi] = log_marg_2ch_vec(SB_r + SB_q[None, :], nB_r + nB_q, SW_r + SW_q[None, :], nW_r + nW_q, e_cross_d, e_spec_d) - lp_r - float(log_marg_2ch_vec(SB_q, nB_q, SW_q, nW_q, e_cross_d, e_spec_d))
    out_s = {f'LDACos_M1__{bname}': sc_m1, f'TwoCh_BW_C3__{bname}': sc_2ch}
    out_p = {f'{bname}__Z512': Z, f'{bname}__mu_p': mu_p, f'{bname}__V': V, f'{bname}__gmu': gmu, f'{bname}__P_lda': P_lda, f'{bname}__Ur': Ur, f'{bname}__muB': muB, f'{bname}__muW': muW, f'{bname}__M_2ch': M_2ch, f'{bname}__e_cross': e_cross_d, f'{bname}__e_spec': e_spec_d}
    rec = {}
    if do_ce:
        mu_c = Xr.mean(0, keepdims=True)
        sd_c = np.where(Xr.std(0, keepdims=True) > 1e-06, Xr.std(0, keepdims=True), 1.0)
        Xs = np.clip((X_f64 - mu_c) / sd_c, -8.0, 8.0)
        Xs /= np.maximum(np.linalg.norm(Xs, axis=1, keepdims=True), 1e-08)
        X_tr = torch.from_numpy(Xs[:n_ref].astype(np.float32))
        X_te = torch.from_numpy(Xs[n_ref:].astype(np.float32))
        y_tr = torch.arange(600, dtype=torch.long).repeat_interleave(10)
        W = torch.zeros((600, Xs.shape[1]), dtype=torch.float32, requires_grad=True)
        b = torch.zeros(600, dtype=torch.float32, requires_grad=True)
        opt = torch.optim.LBFGS([W, b], lr=1.0, max_iter=80, history_size=20, line_search_fn='strong_wolfe')
        ll = [0.0]
        ne = [0]

        def closure():
            opt.zero_grad()
            loss = torch.nn.functional.cross_entropy(X_tr @ W.T + b, y_tr) + 0.5 * 0.02 * (W * W).sum() / 600.0
            loss.backward()
            ll[0] = float(loss.item())
            ne[0] += 1
            return loss
        opt.step(closure)
        gn = float(torch.sqrt((W.grad ** 2).sum() + (b.grad ** 2).sum()).item())
        with torch.no_grad():
            gl = (X_te @ W.T + b).numpy().astype(np.float64)
        sc_ce = np.empty((len(queries), 600), dtype=np.float64)
        for qi, gs in enumerate(queries):
            sc_ce[qi] = gl[gs - n_ref].mean(axis=0)
        out_s[f'FullCE_l0p02__{bname}'] = sc_ce
        rec[f'FullCE_l0p02__{bname}'] = {'loss': ll[0], 'grad_norm': gn, 'n_evals': ne[0]}
        out_p[f'{bname}__CE_mu'] = mu_c
        out_p[f'{bname}__CE_sd'] = sd_c
        out_p[f'{bname}__CE_W'] = W.detach().numpy().astype(np.float64)
        out_p[f'{bname}__CE_b'] = b.detach().numpy().astype(np.float64)
    spec_frac = float(e_spec_d.sum() / max(e_same.sum(), 1e-12))
    return (out_s, out_p, rec, spec_frac)
pool_sigs = {}
pool_meta = {}
all_receipts = {}
all_diags = {}

def load_parent_pair(pA, pB, key='scores'):
    return (np.load(pA)[key].astype(np.float64), np.load(pB)[key].astype(np.float64))
standalone = {}
ws_glob = [0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.1, 0.12, 0.15, 0.2]
ws_perq = [0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.1, 0.12, 0.15, 0.2]
integration = {}
