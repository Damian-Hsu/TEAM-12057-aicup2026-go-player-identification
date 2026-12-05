"""Fit the native Deep50 colour and rank population priors from source games."""
import numpy as np

from ..modeling.rank_mixture import positive


def source_roles(owner, role, rank, color):
    """Recover the ordered 140/60 class split within each source rank."""
    owner, role, rank, color = map(np.asarray, (owner, role, rank, color))
    expected_owner = np.r_[np.repeat(np.arange(2000), 25), np.repeat(np.arange(2000), 2)]
    if (not np.array_equal(owner, expected_owner) or not np.array_equal(role, np.repeat(['train','validation'],[50000,4000]))
            or rank.shape != owner.shape or color.shape != owner.shape or not np.isin(color, ['B','W']).all()):
        raise ValueError('Expected the original 54,000-game Deep50 base panel')
    class_rank = rank[:50000:25]
    rank_names = np.unique(class_rank)
    groups = [np.flatnonzero(class_rank == name) for name in rank_names]
    if (len(groups)!=10 or any(len(group)!=200 for group in groups)
            or not np.array_equal(rank,class_rank[owner])
            or not np.array_equal(color[50000:],np.tile(['B','W'],2000))):
        raise ValueError('Original rank membership or source holdout colours differ')
    return np.concatenate([group[:140] for group in groups]), np.concatenate([group[140:] for group in groups])


def fit(embeddings, owner, role, rank, color):
    owner, role, rank, color = map(np.asarray, (owner, role, rank, color))
    people, monitor = source_roles(owner,role,rank,color)
    source = np.asarray(embeddings)
    if source.shape != (54000,256) or source.dtype != np.float32 or not np.isfinite(source).all():
        raise ValueError('Source requires ordered native FP32 Deep50 embeddings')
    train = np.isin(owner,people)&(role=='train')
    calibration = np.isin(owner,people)&(role=='validation')
    values = source.astype(float)
    mean = values[train].mean(0)
    std = values[train].std(0).clip(1e-6)
    z = (values-mean)/std
    means, counts, residuals, held, held_colors, inverse_n, noise = [], [], [], [], [], [], []
    for person in people:
        mask = train & (owner==person)
        hold = calibration & (owner==person)
        person_means, person_counts = [], []
        for c in ('B','W'):
            rows = np.flatnonzero(mask & (color==c))
            n = len(rows)
            if n<2:
                raise ValueError('Insufficient same-colour training games')
            by_color = z[rows].mean(0)
            person_means.append(by_color)
            person_counts.append(n)
            residuals.append(z[rows]-by_color)
            for j in np.flatnonzero(hold & (color==c)):
                held.append(z[j]-by_color);held_colors.append(c);inverse_n.append(1/n)
        means.append(person_means);counts.append(person_counts)
        b,w = person_counts
        noise.append(((1/b+1/w)/4,(1/b-1/w)/4))
    means = np.asarray(means)
    counts = np.asarray(counts)
    centered = means-means.mean(0)
    theta = np.concatenate(((centered[:,0]+centered[:,1])/2,(centered[:,0]-centered[:,1])/2),axis=1)
    residual = np.concatenate(residuals)
    wtrain = residual.T@residual/(len(residual)-2*len(people))
    held, held_colors = np.asarray(held), np.asarray(held_colors)
    for c in ('B','W'):
        held[held_colors==c] -= held[held_colors==c].mean(0)
    wcal = held.T@held/(len(held)-2)-wtrain*np.mean(inverse_n)
    a,b = np.mean(noise,axis=0)
    correction = np.block([[a*wtrain,b*wtrain],[b*wtrain,a*wtrain]])
    g = positive(theta.T@theta/(len(theta)-1)-correction)
    g = positive(.9*g+.1*np.diag(np.diag(g)))

    def regularize(w):
        w = positive(w)
        return positive(.95*w+.05*np.trace(w)/len(w)*np.eye(len(w)))

    wtrain,wcal = regularize(wtrain),regularize(wcal)
    colors = dict(mean=mean,std=std,G=g,Wtrain=wtrain,Wcal=wcal,gradient_players=people,monitor_players=monitor)
    player_ranks = rank[:50000:25][people]
    rank_names = np.unique(player_ranks)
    priors, covariances = [], []
    for name in rank_names:
        mask = player_ranks==name
        n = counts[mask]
        mu = theta[mask].mean(0)
        within = theta[mask]-mu
        a = np.mean((1/n[:,0]+1/n[:,1])/4)
        b = np.mean((1/n[:,0]-1/n[:,1])/4)
        correction = np.block([[a*wtrain,b*wtrain],[b*wtrain,a*wtrain]])
        rank_covariance = positive(within.T@within/(len(within)-1)-correction)
        priors.append(mu)
        covariances.append(positive(.5*g+.5*rank_covariance))
    np.testing.assert_allclose(np.mean(priors,axis=0),0,atol=1e-10)
    return colors, dict(means=np.stack(priors),covariances=np.stack(covariances),rank_names=rank_names.astype(str))
