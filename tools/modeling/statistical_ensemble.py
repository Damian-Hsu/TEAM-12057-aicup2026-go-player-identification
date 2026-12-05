"""Frozen source-statistical matching mathematics."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import torch
from .paths import resolve_path, project_root
from .temporal_cnn import file_sha256
from .reference_classifier import validate_roles
BINS, BIN_MOVES = (10, 40)

def zscore(s):
    s = np.asarray(s)
    sd = s.std(1, keepdims=True)
    if np.any(sd == 0):
        raise ValueError('Row standardization is undefined for constant scores')
    return (s - s.mean(1, keepdims=True)) / sd

def move_vectors(ckpt: Path, feats, turns, start, count, white):
    saved = torch.load(ckpt, map_location='cpu', weights_only=False)
    st = saved['best']
    W, b, shift = (st['net.weight'].double().numpy(), st['net.bias'].double().numpy(), st['shift'].double().numpy())
    mu, sd = (saved['mu'].astype(np.float64), saved['sd'].astype(np.float64))
    A = W / sd
    Ae, Al, Am = (A[:, :768], A[:, 768:1536], A[:, 1536:])
    game_of = np.repeat(np.arange(len(start)), count)
    order = np.concatenate([np.arange(s, s + c) for s, c in zip(start, count)])
    tr = turns[order]
    bins = np.minimum(tr // BIN_MOVES, BINS - 1)
    bc = np.zeros((len(start), BINS), np.int64)
    np.add.at(bc, (game_of, bins), 1)
    median_bin = (np.cumsum(bc, 1) >= (count / 2)[:, None]).argmax(1)
    early = bins <= median_bin[game_of]
    early_bins = np.arange(BINS)[None, :] <= median_bin[:, None]
    ne = (bc * early_bins).sum(1)
    nl = np.maximum((bc * ~early_bins).sum(1), 1)
    n = count.astype(np.float64)
    scale = np.where(early, n[game_of] / ne[game_of], n[game_of] / nl[game_of])
    v = np.empty((len(order), 256), np.float32)
    for a in range(0, len(order), 65536):
        tt = feats[order[a:a + 65536]].astype(np.float64)
        e = early[a:a + 65536, None]
        v[a:a + 65536] = np.where(e, tt @ Ae.T, tt @ Al.T) * scale[a:a + 65536, None] + tt @ Am.T
    const = b - W @ (mu / sd) - np.asarray(white, np.float64)[:, None] * (W @ shift)[None, :]
    v += const[game_of].astype(np.float32)
    return (v, np.concatenate([[0], np.cumsum(count)[:-1]]), game_of)

def nn_scores(v: np.ndarray, game_start, count, ci: np.ndarray, qi: list, fused: np.ndarray, short: int=50, k: int=1, symmetric: bool=False) -> np.ndarray:
    unit = torch.nn.functional.normalize(torch.from_numpy(v), dim=1)
    moves_of = [torch.arange(int(game_start[g]), int(game_start[g] + count[g])) for g in range(len(count))]
    cand = [torch.cat([moves_of[g] for g in ci[i * 10:(i + 1) * 10]]) for i in range(len(ci) // 10)]
    top = np.argsort(-fused, axis=1)[:, :short]
    raw = np.full(fused.shape, np.nan)
    with torch.no_grad():
        for qn, ix in enumerate(qi):
            qm = unit[torch.cat([moves_of[g] for g in ix])]
            for j in top[qn]:
                s = qm @ unit[cand[j]].T
                val = torch.topk(s, k, dim=1).values.mean()
                if symmetric:
                    val = (val + torch.topk(s.T, min(k, s.shape[0]), dim=1).values.mean()) / 2
                raw[qn, j] = float(val)
    mean, sd = (np.nanmean(raw, axis=1, keepdims=True), np.nanstd(raw, axis=1, keepdims=True) + 1e-09)
    z = (raw - mean) / sd
    floor = np.nanmin(z, axis=1, keepdims=True) - 1
    return np.where(np.isnan(z), floor, z)

def bayes_factor(cv, gstart, cc, ci, qi, kappa):
    gsum = np.add.reduceat(cv.astype(np.float64), gstart, axis=0)
    ncand = len(ci) // 10
    cg = ci.reshape(ncand, 10)
    gR, nR = (gsum[cg].sum(1), cc[cg].sum(1).astype(np.float64))
    mu = gR / nR[:, None]
    d = cv.shape[1]
    total = np.zeros((d, d))
    for g in ci:
        x = cv[gstart[g]:gstart[g] + cc[g]].astype(np.float64)
        total += x.T @ x
    nmoves = int(cc[ci].sum())
    W = (total - gR.T * (1 / nR) @ gR) / (nmoves - ncand)
    B = np.cov(mu.T, bias=False) - W * np.mean(1 / nR)
    ew, vw = np.linalg.eigh(W)
    ew = np.clip(ew, ew.max() * 1e-08, None)
    Wih = vw @ np.diag(ew ** (-0.5)) @ vw.T
    eb, vb = np.linalg.eigh(Wih @ B @ Wih)
    b = np.clip(eb, 1e-06, None)
    T = vb.T @ Wih
    gRt = gR @ T.T
    gQt = np.stack([gsum[ix].sum(0) for ix in qi]) @ T.T
    nQ = np.array([cc[ix].sum() for ix in qi], dtype=np.float64)
    k = kappa

    def F(g, n):
        prec = 1 / b + k * n[..., None]
        return (0.5 * (k * g) ** 2 / prec - 0.5 * np.log1p(b * k * n[..., None])).sum(-1)
    base = F(gRt, nR)
    out = np.empty((len(qi), ncand))
    for i in range(len(qi)):
        out[i] = F(gRt + gQt[i], nR + nQ[i]) - base
    return (out, {'b_top5': b[::-1][:5].tolist(), 'b_sum': float(b.sum()), 'dims': int(len(b))})

def bf_transform(cv, gstart, cc, ci):
    gsum = np.add.reduceat(cv.astype(np.float64), gstart, axis=0)
    ncand = len(ci) // 10
    cg = ci.reshape(ncand, 10)
    n = cc.astype(np.float64)
    gR, nR = (gsum[cg].sum(1), n[cg].sum(1))
    d = cv.shape[1]
    total = np.zeros((d, d))
    for g in ci:
        x = cv[gstart[g]:gstart[g] + cc[g]].astype(np.float64)
        total += x.T @ x
    W = (total - gR.T * (1 / nR) @ gR) / (int(n[ci].sum()) - ncand)
    B = np.cov((gR / nR[:, None]).T, bias=False) - W * np.mean(1 / nR)
    ew, vw = np.linalg.eigh(W)
    ew = np.clip(ew, ew.max() * 1e-08, None)
    Wih = vw @ np.diag(ew ** (-0.5)) @ vw.T
    eb, vb = np.linalg.eigh(Wih @ B @ Wih)
    return (vb.T @ Wih, np.clip(eb, 1e-06, None))

class _LinearHead(torch.nn.Module):

    def __init__(self, d, width):
        super().__init__()
        self.shift = torch.nn.Parameter(torch.zeros(d))
        self.net = torch.nn.Linear(d, width)
        self.log_tau = torch.nn.Parameter(torch.tensor(np.log(20.0), dtype=torch.float32))

    def forward(self, x, white):
        return torch.nn.functional.normalize(self.net(x - white[:, None] * self.shift), dim=1)

def head_scores(saved, features, white, refs, queries):
    systems = saved.get('systems', ('EL_all', 'M_all'))
    x = np.concatenate([features[s].astype(np.float32) for s in systems], axis=1)
    x = torch.from_numpy(((x - saved['mu']) / saved['sd']).astype(np.float32))
    if 'width' not in saved:
        raise ValueError('Source embedding head width is missing')
    model = _LinearHead(x.shape[1], saved['width'])
    model.load_state_dict(saved['best'])
    model.eval()
    with torch.no_grad():
        e = model(x, torch.from_numpy(white.astype(np.float32)))
        proto = torch.nn.functional.normalize(e[refs].mean(1), dim=1)
        query = torch.stack([torch.nn.functional.normalize(e[ix].mean(0), dim=0) for ix in queries])
        return zscore((query @ proto.T).numpy().astype(np.float64))

def produce(base13, game_features, moves, turns, bounds, centered, axes, checkpoint, recipe):
    candidates, qids, nq, refs, queries, colors = validate_roles(axes, len(bounds) - 1)
    sizes = np.diff(bounds)
    if bounds[0] != 0 or bounds[-1] != len(moves) or np.any(sizes <= 0) or (len(centered) != len(moves)) or (len(turns) != len(moves)):
        raise ValueError('Incomplete/misaligned full own-move banks')
    if moves.shape[1] != 768 or centered.shape[1] != 384:
        raise ValueError('The statistical ensemble expects 768 raw and 384 policy-centered HumanSL 3K features')
    if set(base13) != set(list(recipe['weights'])[:13]):
        raise ValueError('Need exactly13 named original frozen-source component scores')
    comp = {k: np.asarray(base13[k], dtype=np.float64) for k in recipe['weights'] if k in base13}
    if any((v.shape != (len(qids), len(candidates)) or not np.isfinite(v).all() for v in comp.values())):
        raise ValueError('Invalid base13 score axes')
    ci = refs.ravel()
    white = colors == 'W'
    start = np.asarray(bounds[:-1])
    count = np.asarray(sizes)
    comp['head'] = head_scores(checkpoint, game_features, white, refs, queries)
    shortlist = sum((recipe['shortlist_weights'][k] * comp[k] for k in recipe['shortlist_weights']))
    v, gs, _ = move_vectors(recipe['_checkpoint_path'], moves, turns, start, count, white)
    comp['moveset'] = nn_scores(v, gs, count, ci, queries, shortlist, short=recipe['shortlist'], k=1)
    cv = np.asarray(centered, dtype=np.float32).copy()
    cv -= cv.mean(0)
    comp['KC'] = nn_scores(cv, start, count, ci, queries, shortlist, short=recipe['shortlist'], k=1)
    gm = torch.nn.functional.normalize(torch.from_numpy(np.add.reduceat(cv, start, axis=0) / count[:, None]), dim=1)
    proto = torch.nn.functional.normalize(gm[refs].mean(1), dim=1)
    query = torch.stack([torch.nn.functional.normalize(gm[ix].mean(0), dim=0) for ix in queries])
    comp['MC'] = zscore((query @ proto.T).numpy().astype(np.float64))
    bf, info = bayes_factor(cv, start, count, ci, queries, 1.0)
    comp['BF1'] = zscore(bf)
    transform, b = bf_transform(cv, start, count, ci)
    cvw = (cv.astype(np.float64) @ transform.T * np.sqrt(b / (1 + b))).astype(np.float32)
    comp['KCw'] = nn_scores(cvw, start, count, ci, queries, shortlist, short=recipe['shortlist'], k=1)
    score = sum((recipe['weights'][k] * comp[k] for k in recipe['weights']))
    if not np.isfinite(score).all():
        raise FloatingPointError('The statistical ensemble produced nonfinite scores')
    return (score, comp, dict(BF1=info, reference_only_BF_covariance=True, centering='all current pool moves FP32, unlabeled', shortlist='14-channel shortlist with NumPy default argsort', head='source-only embedding head', base13_external=True))

def _load(spec, directory):
    path = resolve_path(spec['path'], directory)
    if spec.get('sha256') and file_sha256(path) != spec['sha256']:
        raise ValueError('Statistical ensemble input SHA-256 differs')
    if path.suffix == '.npy':
        return np.load(path, mmap_mode='r', allow_pickle=False)
    with np.load(path, allow_pickle=False) as z:
        if any((k in z.files for k in ('truth', 'answers', 'answer', 'query_labels'))):
            raise ValueError('Statistical ensemble inference inputs must exclude query answers')
        return {k: z[k] for k in z.files}
