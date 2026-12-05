"""Frozen source-parameter statistical matching mathematics."""
import argparse, json
from pathlib import Path
import numpy as np
from scipy.linalg import cho_solve
from scipy.special import logsumexp

def positive(matrix, floor=1e-05):
    matrix = (matrix + matrix.T) * 0.5
    vals, vec = np.linalg.eigh(matrix)
    limit = max(float(np.trace(matrix)) / len(matrix) * floor, 1e-10)
    return vec * np.maximum(vals, limit) @ vec.T

def invlog(matrix):
    chol = np.linalg.cholesky((matrix + matrix.T) * 0.5)
    return (cho_solve((chol, True), np.eye(len(matrix))), float(2 * np.log(np.diag(chol)).sum()))

def likelihood(query, predictive_mean, covariance):
    inverse, logdet = invlog(covariance)
    return query @ inverse @ predictive_mean.T - 0.5 * np.sum(predictive_mean @ inverse * predictive_mean, axis=1)[None] - 0.5 * np.sum(query @ inverse * query, axis=1)[:, None] - 0.5 * logdet

def component(ref, sign, query, q, t, g, w, mu, slope):
    dim = ref.shape[-1]
    wi, _ = invlog(w)
    centered = ref - mu[None, None, :dim] - sign[:, :, None] * mu[None, None, dim:]
    flat = centered.reshape(-1, dim)
    yy = (flat @ wi * flat).sum(1).reshape(len(ref), 10).sum(1)
    scores = np.empty((len(query), len(ref)))
    evidence = np.empty(len(ref))
    gi, ldg = invlog(g if slope else g[:dim, :dim])
    deltas = sign.sum(1) if slope else np.zeros(len(ref))
    for d in np.unique(deltas):
        candidates = np.flatnonzero(deltas == d)
        if slope:
            cov, ldp = invlog(gi + np.block([[10 * wi, d * wi], [d * wi, 10 * wi]]))
            rhs = np.concatenate([centered[candidates].sum(1) @ wi, (centered[candidates] * sign[candidates, :, None]).sum(1) @ wi], axis=1)
        else:
            cov, ldp = invlog(gi + 10 * wi)
            rhs = centered[candidates].sum(1) @ wi
        posterior = rhs @ cov
        evidence[candidates] = 0.5 * np.sum(rhs * posterior, axis=1) - 0.5 * (ldg + ldp) - 0.5 * yy[candidates]
        for n in [1, 2, 3, 5]:
            for signed in np.unique(t[q == n]):
                rows = np.flatnonzero((q == n) & (t == signed))
                population = mu[:dim] + signed * mu[dim:]
                if slope:
                    predmean = population + posterior[:, :dim] + signed * posterior[:, dim:]
                    predictive = cov[:dim, :dim] + signed * (cov[:dim, dim:] + cov[dim:, :dim]) + signed ** 2 * cov[dim:, dim:] + w / n
                else:
                    predmean = population + posterior
                    predictive = cov + w / n
                scores[np.ix_(rows, candidates)] = likelihood(query[rows], predmean, predictive)
    return (scores, evidence)

def mixture(ref, sign, query, q, t, priors, w, tracking, tag):
    scores = []
    evidence = []
    labels = []
    for index, (rank, mu, covariance, n) in enumerate(priors):
        dim = ref.shape[-1]
        independent = covariance.copy()
        independent[:dim, dim:] = 0
        independent[dim:, :dim] = 0
        for kind, g, slope in [('intercept', covariance, False), ('fullUV', covariance, True), ('independentUV', independent, True)]:
            s, e = component(ref, sign, query, q, t, g, w, mu, slope)
            scores.append(s)
            evidence.append(e)
            labels.append((rank, kind))
        tracking.log({tag + '/prior_complete': index + 1})
        print(tag, index + 1, '/', len(priors), flush=True)
    ev = np.stack(evidence, axis=1)
    lw = ev - logsumexp(ev, axis=1, keepdims=True)
    return (logsumexp(np.stack(scores, axis=2) + lw[None], axis=2), np.exp(lw), labels)

class Quiet:

    def log(self, *args, **kwargs):
        pass

def score_native_logits(logits, head_weight, head_bias, game_colors, axes, colour_prior, rank_prior):
    values = np.asarray(logits, dtype=np.float64)
    W = np.asarray(head_weight, dtype=np.float64)
    bias = np.asarray(head_bias, dtype=np.float64)
    latent = (values - bias) @ np.linalg.pinv(W.T)
    if np.max(abs(latent @ W.T + bias - values)) >= 0.001:
        raise ValueError('Native logits do not match the frozen affine head')
    V = (latent - colour_prior['mean']) / colour_prior['std']
    colors = np.asarray(game_colors)
    sign = np.where(colors == 'B', 1, -1)
    refs = np.asarray(axes['reference_rows'])
    rows = refs.ravel()
    for c in (-1, 1):
        ix = rows[sign[rows] == c]
        if not len(ix):
            raise ValueError('Rank centering requires both reference colours')
        V[sign == c] -= V[ix].mean(0)
    groups = [r[r >= 0] for r in axes['question_game_rows']]
    q = np.asarray(axes['num_games'])
    if any((len(r) != n for r, n in zip(groups, q))):
        raise ValueError('Query grouping/count disagreement')
    query = np.stack([V[r].mean(0) for r in groups])
    t = np.array([sign[r].mean() for r in groups])
    priors = [(str(n), mu, cov, 0) for n, mu, cov in zip(rank_prior['rank_names'], rank_prior['means'], rank_prior['covariances'])]
    return mixture(V[refs], sign[refs], query, q, t, priors, colour_prior['Wcal'], Quiet(), 'rank_reference_fit')
