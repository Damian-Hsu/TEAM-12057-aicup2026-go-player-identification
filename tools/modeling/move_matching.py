"""Compute the selected move-matching channels from real pool-local streams.

produce is the adapter used by inference.selected. It binds the declared
reference cohort/seed family, matches canonical queries against the source
enrolled shortlist, and exposes the shared later-refinement inputs. Raw feature
recipes, color gates and original matching formulas are retained in their
respective helpers; no historical official scores are ingested.
"""

from __future__ import annotations
import argparse, gc, json, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
from .selected_producers import PoolRegistry, load_round_functions, digest
from .reference_bins import correction as reference_bin_correction
EDGES = np.array([0, 20, 50, 100, 150, 220, 10000])

def rowz(x):
    x = np.asarray(x, float)
    return (x - x.mean(1, keepdims=True)) / np.maximum(x.std(1, keepdims=True), 1e-12)

def prepare_streams(registry, device='cpu'):
    axes, order = registry.canonical_axes()
    if not np.array_equal(order, np.arange(7100)):
        raise ValueError('Move matcher needs canonical metadata views')
    if 'shortlist' not in axes:
        raise ValueError('Move matching requires the frozen top-100 candidate shortlist')
    short = axes['shortlist']
    if short.shape != (400, 100) or short.dtype.kind not in 'iu' or np.any(short < 0) or np.any(short >= 600) or any((len(set(r)) != 100 for r in short)):
        raise ValueError('Invalid genuine shortlist')
    frame = pd.read_parquet(registry.path('bound_axes_parquet'))
    if not np.array_equal(frame.index.to_numpy(str), axes['game_keys']):
        raise ValueError('3K metadata axes differ')
    counts = (frame.stop - frame.start).to_numpy(np.int64)
    starts = np.r_[0, counts.cumsum()[:-1]]
    n = int(counts.sum())
    av = registry.numpy_view()
    ns = load_round_functions('cross_profile_move_control')
    with np.load(registry.path('relation_auxiliary_norm_npz'), allow_pickle=False) as file:
        mu = file['mu'][:384].astype(float)
        sd = file['sd'][:384].astype(float)
    ply = np.empty(n, np.int32)
    lp = np.empty(n, np.float32)
    raw = np.empty((n, 384), np.float32)
    context = np.empty_like(raw)
    for path, rows in frame.groupby('shard', sort=False):
        with av.load(path) as f:
            cc, ft, tt, ll = (f['centered'], f['feats'], f['turns'], f['logp'])
            for key, r in rows.iterrows():
                g = frame.index.get_loc(key)
                lo = int(starts[g])
                num = int(counts[g])
                s, e = (int(r.start), int(r.stop))
                raw[lo:lo + num] = cc[s:e]
                v = (ft[s:e, :384].astype(float) - mu) / sd
                v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
                context[lo:lo + num] = v
                ply[lo:lo + num] = tt[s:e]
                lp[lo:lo + num] = ll[s:e]
    del cc, ft, tt, ll
    ctx = torch.from_numpy(context).to(device)
    del context
    gc.collect()
    unit = ns['fit_ref_plda_unit'](raw, starts, counts)
    u = torch.from_numpy(unit).to(device)
    del raw, unit
    gc.collect()
    raw = np.empty((n, 384), np.float32)
    for path, rows in frame.groupby('shard', sort=False):
        with av.load(path) as f:
            ft = f['feats']
            for key, r in rows.iterrows():
                g = frame.index.get_loc(key)
                lo = int(starts[g])
                s, e = (int(r.start), int(r.stop))
                raw[lo:lo + e - s] = ft[s:e, 384:768]
    del ft
    unit = ns['fit_ref_plda_unit'](raw, starts, counts)
    u3 = torch.from_numpy(unit).to(device)
    del raw, unit
    gc.collect()
    raw = np.empty((n, 384), np.float32)
    folder = registry.path('f9d_pool_dir')
    index = pd.read_csv(folder / 'game_index.csv')
    if not np.array_equal(index['key'].to_numpy(str), axes['game_keys']):
        raise ValueError('9D metadata axes differ')
    for rel, rows in index.groupby('shard', sort=False):
        with av.load(folder / rel) as f:
            ft, tt = (f['feats'], f['turns'])
            for r in rows.itertuples(index=False):
                g = int(r.ordered_game_index)
                lo = int(starts[g])
                s, e = (int(r.shard_offset_start), int(r.shard_offset_stop_exclusive))
                np.testing.assert_array_equal(tt[s:e].astype(np.int32), ply[lo:lo + e - s])
                raw[lo:lo + e - s] = ft[s:e, 384:768]
    del ft, tt
    unit = ns['fit_ref_plda_unit'](raw, starts, counts)
    u9 = torch.from_numpy(unit).to(device)
    del raw, unit
    gc.collect()
    spans = [(int(starts[c * 10]), int(starts[c * 10 + 9] + counts[c * 10 + 9])) for c in range(600)]
    return dict(axes=axes, starts=starts, counts=counts, ply=ply, lp=lp, spans=spans, shortlist=short, queries=[r[r >= 0] for r in axes['question_game_rows']], q=axes['num_games'], u=u, context=ctx, u3=u3, u9=u9, functions=ns)

@torch.inference_mode()
def reference_cohort(u, context, spans, ply, seed_family):
    if seed_family not in ('A', 'B'):
        raise ValueError('Declare random_seed_family A/B before inference')
    end = spans[-1][1]
    bins = np.searchsorted(EDGES[1:], ply[:end])
    owners = np.empty(end, int)
    for c, (lo, hi) in enumerate(spans):
        owners[lo:hi] = c
    rng = np.random.default_rng(20261122 + (seed_family == 'B'))
    probe = np.concatenate([rng.choice(np.flatnonzero(bins == b), min(300, int(sum(bins == b))), replace=False) for b in range(6)])
    po, pb = (owners[probe], bins[probe])
    qu = u[probe]
    qc = context[probe]
    means = np.empty((2, 600, 6))
    for c, (lo, hi) in enumerate(spans):
        sw = qu @ u[lo:hi].T
        sc = qc @ context[lo:hi].T
        values = [sw.max(1).values.cpu().numpy(), (sw + 0.08 * (sc - 1)).max(1).values.cpu().numpy()]
        for b in range(6):
            valid = (po != c) & (pb == b)
            if not valid.any():
                raise ValueError('No nonself reference cohort in ply bin ' + str(b))
            for k, v in enumerate(values):
                means[k, c, b] = float(v[valid].mean())
    return (means, probe)

@torch.inference_mode()
def match_queries(prepared, cohort, query_indices=None, progress=None, candidate_positions=None):
    p = prepared
    u, context, u3, u9 = (p[k] for k in ('u', 'context', 'u3', 'u9'))
    short = p['shortlist']
    q = p['q']
    starts = p['starts']
    counts = p['counts']
    ply = p['ply']
    lp = p['lp']
    spans = p['spans']
    use = np.arange(400) if query_indices is None else np.asarray(query_indices, dtype=int)
    positions = np.arange(100) if candidate_positions is None else np.asarray(candidate_positions, dtype=int)
    raw14 = np.zeros((3, 2, 400, 100))
    q5 = np.zeros((400, 100))
    z07 = np.zeros((400, 100))
    rq = np.zeros((400, 100))
    qr = np.zeros((400, 100))
    raw6 = np.zeros((4, 400, 100))
    main_raw=np.full((400,100),np.nan)
    main_table,main_gbin,main_length=reference_bin_correction(cohort[1],spans,ply)
    for qi in use:
        gs = p['queries'][qi]
        ix = np.concatenate([np.arange(starts[g], starts[g] + counts[g]) for g in gs])
        pf = ply[ix].astype(float)
        w120 = np.exp(-pf / 120) * np.sqrt(np.clip(-lp[ix].astype(float), 0.05, 8))
        w120 /= w120.sum()
        w80 = np.exp(-pf / 80) * np.sqrt(np.clip(-lp[ix].astype(float), 0.05, 8))
        w80 /= w80.sum()
        bins = np.searchsorted(EDGES[1:], ply[ix])
        qu = u[ix]
        qc = context[ix]
        q3 = u3[ix] if q[qi] in (1, 2) else None
        q9 = u9[ix] if q[qi] in (1, 2) else None
        m = np.zeros((len(ix), 100))
        kc = np.zeros_like(m)
        m14 = np.zeros((3, len(ix), 100)) if q[qi] in (1, 2) else None
        for j in positions:
            c = short[qi, j]
            lo, hi = spans[c]
            sw = qu @ u[lo:hi].T
            s = sw + 0.08 * (qc @ context[lo:hi].T - 1)
            mq = s.max(1).values.cpu().numpy().astype(float)
            m[:, j] = mq
            kc[:, j] = sw.max(1).values.cpu().numpy()
            if q[qi] in (1, 2):
                s3 = q3 @ u3[lo:hi].T
                s9 = q9 @ u9[lo:hi].T
                for k, mat in enumerate((s + 0.4 * s3, s + 0.25 * s9, s + 0.15 * s3 + 0.15 * s9)):
                    m14[k, :, j] = mat.max(1).values.cpu().numpy()
            if q[qi] in (2, 3):
                qr[qi, j] = w120 @ mq
                if q[qi] == 2:
                    mr = s.max(0).values.cpu().numpy().astype(float)
                    vals = []
                    for g in range(c * 10, c * 10 + 10):
                        x, y = (int(starts[g]), int(starts[g] + counts[g]))
                        w = np.exp(-ply[x:y].astype(float) / 120) * np.sqrt(np.clip(-lp[x:y].astype(float), 0.05, 8))
                        w /= w.sum()
                        vals.append(float(w @ mr[x - lo:y - lo]))
                    rq[qi, j] = np.mean(sorted(vals, reverse=True)[:2])
        raw6[0, qi] = kc.mean(0)
        raw6[1, qi] = w120 @ kc
        raw6[2, qi] = w120 @ (kc - 0.5 * cohort[0, short[qi]].T[bins])
        raw6[3, qi] = w120 @ (m - 0.3 * cohort[1, short[qi]].T[bins])
        main_raw[qi,positions]=(w120 @ (m-main_table[short[qi]].T[bins]))[positions]
        if m14 is not None:
            for k in range(3):
                raw14[k, 0, qi] = m14[k].mean(0)
                raw14[k, 1, qi] = (w120 if k == 1 else w80) @ m14[k]
        if q[qi] == 3:
            z07[qi] = w120 @ (m - 0.7 * cohort[1, short[qi]].T[bins])
        if q[qi] == 5:
            a = w120 @ m
            b = m.mean(0)
            q5[qi] = (a - a.mean()) / (a.std() + 1e-09) - (b - b.mean()) / (b.std() + 1e-09)
        if progress:
            progress(int(qi))
    fn = p['functions']['sl_gated_r4b']
    mask = np.zeros((400, 600), bool)
    mask[np.arange(400)[:, None], short] = True
    extra = np.stack([rowz(np.where(mask, fn(raw14[k, 1], short) - fn(raw14[k, 0], short), 0)) for k in range(3)], -1)
    full5 = np.zeros((400, 600))
    full5[np.arange(400)[:, None], short] = q5
    dependencies=dict(raw6=raw6,raw14=raw14,rawmove_extra3=extra,Q5=full5,shortlist_mask=mask,processed_queries=use,
        main_context_raw=main_raw,main_subtraction_table=main_table,main_reference_bins=main_gbin,
        reference_length_logz=main_length)
    if np.isfinite(main_raw).all():dependencies['main_context_scores']=fn(main_raw,short)
    return (dict(context_conditioned_move_matching_q3=fn(z07, short), reverse_reference_game_matching_q2=fn(rq, short), forward_query_game_matching_q3=fn(qr, short)),dependencies)

def produce(registry, out, *, device='cpu'):
    """Write the three selected move-matching signals and shared refinement arrays.

    registry supplies canonical 7,100-game metadata, real 3K/9D streams, shortlist
    and seed family. out must be new; device selects the matching accelerator.
    Return (signals, axes, receipt, extras) for all 400 queries, with signal matrices
    (400,600) and the raw/cohort/shortlist dependencies required by foundation.
    Writes selected NPZs, progress JSON and a receipt. Uses two Torch/BLAS threads
    and disables TF32; it neither forwards a teacher network nor trains source
    weights. Missing streams, invalid seed/axes, or incomplete results fail.
    """
    tick = time.monotonic()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    with threadpool_limits(2, user_api='blas'):
        p = prepare_streams(registry, device)
        bg, probe = reference_cohort(p['u'], p['context'], p['spans'], p['ply'], registry.data.get('random_seed_family'))

        def progress(qi):
            if qi % 25 == 0:
                (out / 'progress.json').write_text(json.dumps(dict(query=qi, seconds=time.monotonic() - tick)) + '\n', encoding='utf-8')
        signals, extras = match_queries(p, bg, progress=progress)
    meta = {k: p['axes'][k] for k in ('candidates', 'question_ids', 'num_games')}
    target = out / 'move_suffix_signals.npz'
    np.savez(target, **signals, **meta)
    np.savez(out / 'shared_move_inputs.npz', **extras, cohort=bg, cohort_probe=probe, **meta)
    receipt = dict(passed=True, pool=registry.pool_name, selected_rules=list(signals), device=str(device), all400queries=True, own_R10_PLDA_and_cohort_refit=True, reference_cohort_seed_family=registry.data.get('random_seed_family'), query_answers_read=False, source_NN_training=False, teacher_forward=False, suffix='context_move_length_calibration Z07 (not GBinR07); bidirectional_move_matching reverse RefGameTop2 and QR', shared_later6_inputs=['raw6', 'rawmove_extra3', 'Q5'], score_artifact_sha256=digest(target), seconds=time.monotonic() - tick)
    (out / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
    return (signals, p['axes'], receipt, extras)

def kc_gamebf7(bf_uniform, game_bf, raw6, shortlist_mask, shortlist):
    if raw6.shape != (4, 400, 100) or shortlist.shape != (400, 100):
        raise ValueError('Invalid shared KC channels')
    values = [rowz(bf_uniform), rowz(shortlist_mask)]
    for rr in raw6:
        zz = (rr - rr.mean(1, keepdims=True)) / (rr.std(1, keepdims=True) + 1e-09)
        full = np.zeros((400, 600))
        full[np.arange(400)[:, None], shortlist] = zz
        values.append(rowz(full))
    values.append(rowz(game_bf))
    return np.stack(values, -1).astype(np.float32).astype(float)

def colour_gate(black, reference_rows, query_rows):
    nb = np.asarray(black)[reference_rows].sum(1)
    rows = []
    for gs in query_rows:
        rows.append(np.where(np.asarray(black)[gs, None], nb[None, :], 10 - nb[None, :]).min(0))
    return (np.stack(rows).astype(float) - 5) / 5

def shared128(logits, colours, queries):
    cols = (np.asarray(colours[:6000]) == 'B').reshape(600, 10)
    weights = np.zeros((600, 10))
    for ci in range(600):
        present = np.unique(cols[ci])
        for c in present:
            weights[ci, cols[ci] == c] = 10 / (len(present) * np.sum(cols[ci] == c))
    w = weights.ravel()
    v = np.asarray(logits, float)
    mu = np.average(v[:6000], axis=0, weights=w)
    sd = np.sqrt(np.average((v[:6000] - mu) ** 2, axis=0, weights=w))
    sd = np.maximum(sd, max(1e-06, 0.1 * np.median(sd)))
    z = (v - mu) / sd
    r = z[:6000]
    g = r.T * w @ r / 6000
    ev, basis = np.linalg.eigh((g + g.T) / 2)
    projection = basis[:, ::-1][:, :128]
    rp = r @ projection
    qp = z[6000:] @ projection
    gp = rp.T * w @ rp / 6000
    target = (rp.reshape(600, 10, 128) * weights[..., None]).sum(1).T / 6000
    coefficient = np.linalg.solve(gp + 100 * np.eye(128), target)
    game = qp @ coefficient
    return (np.stack([game[gs - 6000].mean(0) for gs in queries]), dict(mean=mu, scale=sd, projection=projection, coefficient=coefficient))

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--registry', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--device', default='cpu')
    a = p.parse_args(argv)
    print(json.dumps(produce(PoolRegistry.read(a.registry), a.out, device=a.device)[2], indent=2))
if __name__ == '__main__':
    main()
