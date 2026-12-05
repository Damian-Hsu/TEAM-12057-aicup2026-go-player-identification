"""Frozen source-parameter statistical matching mathematics."""
import numpy as np
PHASES = ('all', 'ply0_39', 'ply40_99', 'ply100_179', 'ply180plus')

def profile(lp, t):
    lp = np.asarray(lp, float)
    t = np.asarray(t, float)
    assert len(lp) > 0 and len(lp) == len(t) and np.isfinite(lp).all() and (lp.max() <= 0.001)
    values = []
    counts = []
    for mask in (np.ones(len(t), bool), t < 40, (t >= 40) & (t < 100), (t >= 100) & (t < 180), t >= 180):
        x = lp[mask]
        p = np.exp(np.clip(x, -30, 0))
        counts.append(len(x))
        if len(x):
            values.extend([x.mean(), x.std(), *np.quantile(x, [0.1, 0.5, 0.9]), (p > 0.5).mean(), (p < 0.05).mean(), (p < 0.01).mean()])
        else:
            values.extend([0.0] * 8)
    slope = float(np.polyfit(t / max(t.max(), 1), lp, 1)[0]) if len(t) >= 4 and t.std() > 1e-06 else 0.0
    ac = float(np.corrcoef(lp[:-1], lp[1:])[0, 1]) if len(lp) >= 4 and lp[:-1].std() > 1e-06 and (lp[1:].std() > 1e-06) else 0.0
    first, last = (lp[:10], lp[-10:])
    bad = lp < -3
    values.extend([slope, last.mean(), last.min(), first.mean(), last.mean() - first.mean(), ac, np.abs(np.diff(lp)).mean() if len(lp) > 1 else 0.0, np.sum(bad[:-1] & bad[1:]) / max(1, bad[:-1].sum())])
    return (np.array(values), np.array(counts))

def dimension_mask(counts):
    return np.concatenate((np.repeat(np.asarray(counts) > 0, 8, axis=-1), np.ones((*counts.shape[:-1], 8), bool)), axis=-1)

def fit_normalizer(values, counts, colours, refs):
    masks = dimension_mask(counts)
    mean = np.zeros((2, 48))
    sd = np.ones((2, 48))
    for c in range(2):
        rows = refs.ravel()[colours[refs.ravel()] == c]
        valid = masks[rows]
        n = valid.sum(0)
        assert (n > 1).all()
        mean[c] = (values[rows] * valid).sum(0) / n
        sd[c] = np.sqrt(((values[rows] - mean[c]) ** 2 * valid).sum(0) / n).clip(0.001)
    return (mean, sd)

def pair_features(values, counts, colours, refs, queries, mean, sd, return_mask=False):
    valid = dimension_mask(counts)
    x = (values - mean[colours]) / sd[colours]
    C = len(refs)
    rm = np.zeros((C, 2, 48))
    rn = np.zeros((C, 2, 48))
    stage_n = np.zeros((C, 2, 5))
    for c in range(2):
        mask = valid[refs] & (colours[refs] == c)[..., None]
        rn[:, c] = mask.sum(1)
        rm[:, c] = np.divide((x[refs] * mask).sum(1), rn[:, c], out=np.zeros((C, 48)), where=rn[:, c] > 0)
        stage_n[:, c] = ((counts[refs] > 0) & (colours[refs] == c)[..., None]).sum(1)
    result = np.zeros((len(queries), C, 58))
    observed = np.ones(result.shape, bool)
    for i, q in enumerate(queries):
        d = np.zeros((C, 48))
        n = np.zeros((C, 48))
        support = np.zeros((C, 5))
        coverage = np.zeros(5)
        for g in q:
            c = colours[g]
            ok = valid[g][None, :] & (rn[:, c] > 0)
            d += np.where(ok, -(x[g] - rm[:, c]) ** 2, 0)
            n += ok
            support += stage_n[:, c] / 10 * (counts[g] > 0)[None, :]
            coverage += counts[g] > 0
        result[i, :, :48] = np.divide(d, n, out=np.zeros_like(d), where=n > 0)
        observed[i, :, :48] = n > 0
        result[i, :, 48:53] = support / len(q)
        result[i, :, 53:] = coverage[None, :] / len(q)
    assert np.isfinite(result).all()
    return (result, observed) if return_mask else result
