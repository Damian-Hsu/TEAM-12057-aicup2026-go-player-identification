import json, time, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import torch

def rowz(x):
    x = np.asarray(x, dtype=np.float64)
    return (x - x.mean(axis=1, keepdims=True)) / np.maximum(x.std(axis=1, keepdims=True), 1e-12)

def sl_gated_r4b(rr, top):
    z = (rr - rr.mean(1, keepdims=True)) / (rr.std(1, keepdims=True) + 1e-09)
    floor = z.min(1, keepdims=True) - 1.0
    full = np.broadcast_to(floor, (400, 600)).copy()
    full[np.arange(400)[:, None], top] = z
    return full
w_exp = np.exp(-np.arange(5, dtype=np.float64))

def util_vec(s, y):
    top5 = np.argsort(-s, axis=1, kind='stable')[:, :5]
    return (top5 == y[:, None]) @ w_exp * 100.0

def fixed_rowz_margin(s, y):
    Z = rowz(s)
    zt = Z[np.arange(len(y)), y]
    Zo = Z.copy()
    Zo[np.arange(len(y)), y] = -1000000000.0
    return float((zt - Zo.max(1)).mean())

def fit_ref_plda_unit(raw_f32, starts, counts):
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
    eb = np.maximum(eb, 1e-06)
    T = ((np.sqrt(eb) / np.sqrt(1.0 + eb))[:, None] * (vb.T @ wh)).astype(np.float32)
    unit = np.empty_like(x)
    for i in range(0, len(x), 50000):
        chunk = x[i:i + 50000] @ T.T
        unit[i:i + 50000] = chunk / np.maximum(np.linalg.norm(chunk, axis=1, keepdims=True), 1e-08)
    return unit
ARM_NAMES = ['Ctrl_3K_Ctx08', 'CoMatch_3Kmove_g25', 'CoMatch_3Kmove_g40', 'CoMatch_9Dmove_g25', 'CoMatch_DualMove_3K15_9D15', 'CoMatch_3Kmove_g25_NoCtx']
W_NAMES = ['unif', 'p120sq', 'p80sq', 'p120unif']
pool_data = {}
WEIGHTS = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3]

def eval_base(base_key, base_label):
    ya, yb = (pool_data['A']['y'], pool_data['B']['y'])
    qa, qb = (pool_data['A']['q'], pool_data['B']['q'])
    ba, bb = (pool_data['A'][base_key], pool_data['B'][base_key])
    ua0 = util_vec(ba, ya)
    ub0 = util_vec(bb, yb)
    ma0, mb0 = (float(ua0.mean()), float(ub0.mean()))
    m0 = 0.5 * (ma0 + mb0)
    rz_a, rz_b = (rowz(ba), rowz(bb))
    mg0 = 0.5 * (fixed_rowz_margin(ba, ya) + fixed_rowz_margin(bb, yb))
    print(f'\n=== SLDIFF ON {base_label} (Base={m0:.4f}, A={ma0:.4f}, B={mb0:.4f}, rowZ_margin={mg0:+.4f}) ===')
    rep = {}
    for nm in [k for k in pool_data['A']['sigs'].keys() if k.startswith('SLDIFF__')]:
        Da, Db = (pool_data['A']['sigs'][nm], pool_data['B']['sigs'][nm])
        uA = {w: util_vec(rz_a + w * Da if w > 0 else ba, ya) for w in WEIGHTS}
        uB = {w: util_vec(rz_b + w * Db if w > 0 else bb, yb) for w in WEIGHTS}
        rA = {w: float(uA[w].mean()) for w in WEIGHTS}
        rB = {w: float(uB[w].mean()) for w in WEIGHTS}
        wj = max(WEIGHTS, key=lambda w: 0.5 * (rA[w] + rB[w]))
        wA_s = max(WEIGHTS, key=lambda w: rA[w])
        wB_s = max(WEIGHTS, key=lambda w: rB[w])
        da_j = uA[wj] - ua0
        db_j = uB[wj] - ub0
        ci_j, p_j = paired_bootstrap_ci(da_j, db_j)
        mg_j = 0.5 * (fixed_rowz_margin(rz_a + wj * Da if wj > 0 else ba, ya) + fixed_rowz_margin(rz_b + wj * Db if wj > 0 else bb, yb)) - mg0
        rA_c, hA_c = (int((da_j > 0).sum()), int((da_j < 0).sum()))
        rB_c, hB_c = (int((db_j > 0).sum()), int((db_j < 0).sum()))
        da_la = uA[wB_s] - ua0
        db_la = uB[wA_s] - ub0
        ci_la, p_la = paired_bootstrap_ci(da_la, db_la)
        lopo_A = float(da_la.mean())
        lopo_B = float(db_la.mean())
        lopo_m = 0.5 * (lopo_A + lopo_B)
        da_lp = np.empty(400, dtype=np.float64)
        db_lp = np.empty(400, dtype=np.float64)
        pA, pB = ({}, {})
        for qv in [1, 2, 3, 5]:
            ma, mb = (qa == qv, qb == qv)
            rAq = {w: float(uA[w][ma].mean()) for w in WEIGHTS}
            rBq = {w: float(uB[w][mb].mean()) for w in WEIGHTS}
            wa_q = max(WEIGHTS, key=lambda w: rAq[w])
            wb_q = max(WEIGHTS, key=lambda w: rBq[w])
            pA[str(qv)] = wa_q
            pB[str(qv)] = wb_q
            da_lp[ma] = uA[wb_q][ma] - ua0[ma]
            db_lp[mb] = uB[wa_q][mb] - ub0[mb]
        ci_lp, p_lp = paired_bootstrap_ci(da_lp, db_lp)
        lp_dA = float(da_lp.mean())
        lp_dB = float(db_lp.mean())
        lp_dm = 0.5 * (lp_dA + lp_dB)
        jm = 0.5 * (rA[wj] + rB[wj])
        rep[nm] = {'Joint_w': wj, 'Joint_mean': jm, 'Joint_dMean': jm - m0, 'Joint_dA': rA[wj] - ma0, 'Joint_dB': rB[wj] - mb0, 'Joint_dMargin': mg_j, 'Joint_rA': rA_c, 'Joint_hA': hA_c, 'Joint_rB': rB_c, 'Joint_hB': hB_c, 'Joint_CI95': ci_j, 'Joint_Ppos': p_j, 'LOPO_AllQ_dMean': lopo_m, 'LOPO_AllQ_dA': lopo_A, 'LOPO_AllQ_dB': lopo_B, 'wA': wA_s, 'wB': wB_s, 'LOPO_AllQ_CI95': ci_la, 'LOPO_AllQ_Ppos': p_la, 'LOPO_perQ_dMean': lp_dm, 'LOPO_perQ_dA': lp_dA, 'LOPO_perQ_dB': lp_dB, 'pA': pA, 'pB': pB, 'LOPO_perQ_CI95': ci_lp, 'LOPO_perQ_Ppos': p_lp, 'grid_A': rA, 'grid_B': rB}
        print(f'  {nm:48s} | J(w={wj:.2f}): {jm:.4f} ({jm - m0:+.3f} A{rA[wj] - ma0:+.2f}[{rA_c}/{hA_c}]/B{rB[wj] - mb0:+.2f}[{rB_c}/{hB_c}] mg{mg_j:+.4f} P={p_j:.2f}) | LOPO-AllQ: {lopo_m:+.3f} (A{lopo_A:+.2f}/B{lopo_B:+.2f} P={p_la:.2f}) | LOPO-perQ: {lp_dm:+.3f} (A{lp_dA:+.2f}/B{lp_dB:+.2f} P={p_lp:.2f})')
    return rep
solo_rep = {}
