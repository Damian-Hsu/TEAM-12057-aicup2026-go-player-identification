"""Reference-only two-color game-unit Bayesian evidence, fixed correlation 0.65."""
import numpy as np

def game_fit(sums, mass, colours, refs, queries):
    C = len(refs)
    valid = mass > 1e-06
    assert valid.all()
    G = sums / mass[:, None]
    means_colour = []
    for colour in ('B', 'W'):
        ix = refs.ravel()[colours[refs.ravel()] == colour]
        mu = G[ix].mean(0)
        G[colours == colour] -= mu
        means_colour.append(mu)
    rmean = G[refs].mean(1)
    res = (G[refs] - rmean[:, None, :]).reshape(-1, 384)
    W = res.T @ res / (C * 9)
    W = 0.95 * W + 0.05 * np.diag(np.diag(W))
    B = np.cov(rmean.T) - W / 10
    ev, v = np.linalg.eigh(W)
    white = v * ev.clip(ev.max() * 0.0001) ** (-0.5) @ v.T
    eb, basis = np.linalg.eigh(white @ B @ white)
    eb = eb.clip(1e-06)
    T = basis.T @ white
    black = colours == 'B'
    rb = black[refs]
    rw = ~rb
    sB = (G[refs] * rb[:, :, None]).sum(1) @ T.T
    sW = (G[refs] * rw[:, :, None]).sum(1) @ T.T
    nB = rb.sum(1)[:, None]
    nW = rw.sum(1)[:, None]

    def F(sb, nb, sw, nw, rho):
        k = 1 - rho * rho
        D = 1 + eb * (nb + nw) + eb * eb * k * nb * nw
        return 0.5 * np.sum(eb / D * ((1 + eb * k * nw) * sb * sb + (1 + eb * k * nb) * sw * sw + 2 * rho * sb * sw) - np.log(D), axis=-1)
    rho = 0.65
    base = F(sB, nB, sW, nW, rho)
    scores = []
    rho1error = 0.0
    for ix in queries:
        bb = black[ix]
        qB = G[ix[bb]].sum(0) @ T.T
        qW = G[ix[~bb]].sum(0) @ T.T
        qb = int(bb.sum())
        qw = len(ix) - qb
        scores.append(F(sB + qB, nB + qb, sW + qW, nW + qw, rho) - base)
        sh = sB + sW + qB + qW
        nh = nB + nW + qb + qw
        direct = 0.5 * np.sum(sh * sh / (1 / eb + nh) - np.log1p(eb * nh), axis=-1)
        err = float(abs(F(sB + qB, nB + qb, sW + qW, nW + qw, 1.0) - direct).max())
        assert err < 1e-07
        rho1error = max(rho1error, err)
    return (np.stack(scores), dict(within=W, between=B, transform=T, prior_eigen=eb, colour_means=np.stack(means_colour)), rho1error)
