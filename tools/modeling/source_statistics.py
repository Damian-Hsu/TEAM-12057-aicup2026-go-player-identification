"""Source-only sufficient-statistic merge for pool-adapted Bayesian matching."""
import hashlib
import numpy as np
from . import lda_plda


def merge_reference_scatter(stats, values, labels):
    labels = np.asarray(labels).astype(str)
    ids = np.unique(labels)
    hashes = {hashlib.sha256(s.encode()).hexdigest() for s in ids}
    if hashes & set(stats['source_player_sha256'].astype(str)):
        raise ValueError('Source/candidate classes overlap; disjoint summary merge is invalid')
    n, classes = int(stats['n']), int(stats['classes'])
    z = (np.asarray(values, np.float64)-stats['mu'])/stats['sd']
    wc, bc = lda_plda.scatter(z, labels)
    nc, kc = len(z), len(ids)
    delta = stats['sum_z']/n-z.sum(0)/nc
    sw = (stats['within_numerator']+wc*(nc-kc))/(n+nc-classes-kc)
    sb = (stats['between_numerator']+bc*nc+(n*nc/(n+nc))*np.outer(delta,delta))/(n+nc)
    return sw, sb


def rank(stats, values, axes, *, dimensions=128, between_scale=4.):
    refs = axes['reference_rows']
    query = [r[r>=0] for r in axes['question_game_rows']]
    sw, sb = merge_reference_scatter(stats, values[refs.ravel()], np.repeat(axes['candidates'], refs.shape[1]))
    w, eigenvalues = lda_plda.fit(sw, sb, dimensions)
    z = ((np.asarray(values,np.float64)-stats['mu'])/stats['sd'])@w
    return lda_plda.plda_scores(z[refs].mean(1), refs.shape[1], np.stack([z[r].mean(0) for r in query]),
                               axes['num_games'], eigenvalues*between_scale)
