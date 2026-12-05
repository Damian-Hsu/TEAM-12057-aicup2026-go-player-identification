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

def top1_flips(s0, s1, y):
    h0 = np.argmax(s0, axis=1) == y
    h1 = np.argmax(s1, axis=1) == y
    return (int((~h0 & h1).sum()), int((h0 & ~h1).sum()))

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
SPACES = ['Ctx08', 'Co3K_g40']
SUB_NAMES = ['Raw', 'Z03', 'Z05', 'Z06', 'Z07', 'Z08', 'GBin_R03', 'GBin_R05', 'GBin_R07']
nested_k_report = {}
pool_data = {}
solo_rep = {}
WS = [0.0, 0.1, 0.15, 0.2, 0.25, 0.3]
BETAS = [0.0, 0.05, 0.06, 0.07, 0.08]
int_rep = {}
