import numpy as np
ROUTES = {'paired_logits_gplda_q1': ('3K3K__GPLDA_Cos', 'cos384'), 'paired_logits_hellinger_q2': ('3K3K__HellT4_d256', 'hell256')}

def rowz(x):
    x = np.asarray(x, dtype=np.float64)
    return (x - x.mean(1, keepdims=True)) / np.maximum(x.std(1, keepdims=True), 1e-12)

def regenerate(raw, axes, colours, kind):
    X = rowz(raw) if kind == 'cos384' else np.sqrt(np.exp(raw / 4 - (raw / 4).max(1, keepdims=True)) / np.exp(raw / 4 - (raw / 4).max(1, keepdims=True)).sum(1, keepdims=True))
    if kind == 'cos384':
        mu = X[:6000].mean(0)
        X = X - mu
        d = 384
    else:
        X = X.copy()
        mu = np.stack([X[:6000][colours[:6000] == c].mean(0) for c in ('B', 'W')])
        d = 256
        for j, c in enumerate(('B', 'W')):
            X[colours == c] -= mu[j]
    _, singular, Vt = np.linalg.svd(X[:6000], full_matrices=False)
    P = Vt[:d].T
    Z = X @ P
    Z /= np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-12)
    center = Z[:6000].mean(0)
    Z -= center
    ref = Z[:6000].reshape(600, 10, d)
    means = ref.mean(1)
    delta = ref - means[:, None, :]
    W = np.einsum('gkd,gke->de', delta, delta) / 5400.0
    W = (W + W.T) / 2
    W = 0.95 * W + 0.05 * (np.trace(W) / d) * np.eye(d)
    B = np.cov(means.T) - W / 10
    B = (B + B.T) / 2
    ew, Vw = np.linalg.eigh(W)
    ew = np.maximum(ew, ew.max() * 1e-05)
    Wh = Vw @ np.diag(ew ** (-0.5)) @ Vw.T
    eb, Vb = np.linalg.eigh(Wh @ B @ Wh)
    phi = np.maximum(eb, 1e-06)
    T = Vb.T @ Wh
    U = Z @ T.T
    sr = U[:6000].reshape(600, 10, d).sum(1)
    scores = np.zeros((400, 600))
    rp = sr * (phi / (1 + 10 * phi))
    rp /= np.maximum(np.linalg.norm(rp, axis=1, keepdims=True), 1e-12)
    pen = 0.5 * (sr ** 2 * (phi / (1 + 10 * phi))).sum(1)
    for qi, gs in enumerate(axes['question_game_rows']):
        gs = gs[gs >= 0]
        Q = len(gs)
        sq = U[gs].sum(0)
        if kind == 'cos384':
            qp = sq * (phi / (1 + Q * phi))
            qp /= max(np.linalg.norm(qp), 1e-12)
            scores[qi] = rp @ qp
        else:
            wj = phi / (1 + (10 + Q) * phi)
            scores[qi] = sr @ (wj * sq) + 0.5 * (sr ** 2 * wj).sum(1) - pen
    params = dict(input_mean=mu, projection=P, post_lnorm_mean=center, transform=T, phi=phi, sum_reference=sr, singular_values=singular)
    return (scores, params)

def selected_signal(rule, raw, axes, colours):
    if rule not in ROUTES:
        raise ValueError('Unsupported selected rule: ' + str(rule))
    raw = np.asarray(raw, dtype=np.float64)
    colours = np.asarray(colours)
    if raw.shape != (7100, 2000) or colours.shape != (7100,):
        raise ValueError('Require canonical7100x2000 raw and7100 colours')
    if not np.isfinite(raw).all() or set(colours[:6000]) != {'B', 'W'}:
        raise ValueError('Invalid raw or referencecolour coverage')
    queries = np.asarray(axes['question_game_rows'])
    if queries.shape != (400, 5):
        raise ValueError('Require400 queries, paddedto5games')
    valid = queries[queries >= 0]
    if valid.min() < 6000 or valid.max() >= 7100:
        raise ValueError('Query/reference axes mixed')
    return regenerate(raw, axes, colours, ROUTES[rule][1])
