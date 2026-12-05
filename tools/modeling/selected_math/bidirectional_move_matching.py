import json, time, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.special import logsumexp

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

def build_gbin_r07(bg_mat, z_logN_bin):
    gbin = np.zeros((600, NBINS), dtype=np.float64)
    for b in range(NBINS):
        ym = bg_mat[:, b] - bg_mat[:, b].mean()
        xb = z_logN_bin[:, b]
        dv = float(xb @ xb)
        if dv > 1e-08:
            gbin[:, b] = float(xb @ ym / dv) * xb
    resid = bg_mat - bg_mat.mean(0, keepdims=True) - gbin
    return gbin + 0.7 * resid
ARM_NAMES = ['QR_Ctrl_Raw', 'QR_Ctrl_GBin_R07', 'QR_MoveCSLS05_Raw', 'QR_MoveCSLS05_GBin_R07', 'QR_MoveCSLS10_Raw', 'QR_MoveCSLS10_GBin_R07', 'RQ_Unif_Raw', 'RQ_p120sq_Raw', 'RQ_p120sq_HubSub05', 'RQ_p120sq_HubSub10', 'RQ_SigTop20_HubSub10', 'RQ_RefGameTop2_Raw', 'RQ_RefGameTop2_HubSub10', 'RQ_p120sq_Unif_HubSub10']
pool_data = {}
solo_rep = {}
int_rep = {}
