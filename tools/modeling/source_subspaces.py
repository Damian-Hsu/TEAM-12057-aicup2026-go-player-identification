"""Frozen source-statistical matching mathematics."""
from pathlib import Path
import argparse, json
import numpy as np
from .bayesian import lda, color_plda
from .paths import resolve_path
from .temporal_cnn import file_sha256

def merge_reference_scatter(stats, candidate_values, candidate_ids):
    n = int(stats['n'])
    classes = int(stats['classes'])
    labels = np.asarray(candidate_ids).astype(str)
    if set(labels) & set(stats['source_player_ids'].astype(str)):
        raise ValueError('Source and new candidate IDs overlap; disjoint-class summary merge invalid')
    mu, sd = (stats['mu'], stats['sd'])
    z = (np.asarray(candidate_values, np.float64) - mu) / sd
    wc, bc = lda.scatter(z, labels)
    nc = len(z)
    kc = len(np.unique(labels))
    source_mean = stats['sum_z'] / n
    candidate_mean = z.sum(0) / nc
    delta = source_mean - candidate_mean
    sw = (stats['within_numerator'] + wc * (nc - kc)) / (n + nc - classes - kc)
    sb = (stats['between_numerator'] + bc * nc + n * nc / (n + nc) * np.outer(delta, delta)) / (n + nc)
    return (sw, sb)

def rank(stats, x, axes, k, bscale, colored=True):
    refs = np.asarray(axes['reference_rows'])
    queries = [r[r >= 0] for r in axes['question_game_rows']]
    ci = refs.ravel()
    ids = np.asarray(axes['candidates']).astype(str)
    colors = np.asarray(axes['game_color']) == 'W'
    sw, sb = merge_reference_scatter(stats, np.asarray(x)[ci], np.repeat(ids, 10))
    w, lam = lda.fit(sw, sb, k)
    z = (np.asarray(x, np.float64) - stats['mu']) / stats['sd'] @ w
    cand = z[refs]
    if colored:
        cw = colors[refs]
        shift = color_plda.white_shift(cand, cw)
        cand = cand - cw[..., None] * shift
        qq = [z[ix] - colors[ix][:, None] * shift for ix in queries]
        return color_plda.scores(cand, cw, qq, [colors[ix] for ix in queries], lam * bscale, 0.99)
    return lda.plda_scores(cand.mean(1), 10, np.stack([z[ix].mean(0) for ix in queries]), np.asarray(axes['num_games']), lam * bscale)
