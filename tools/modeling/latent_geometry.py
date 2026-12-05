"""Reference-only latent classification and support geometry preparation."""
import numpy as np

def objective(parameters, x, labels, weights, classes, l2=0.0125):
    d = x.shape[1]
    matrix = parameters[:d * classes].reshape(d, classes)
    bias = parameters[d * classes:]
    logits = x @ matrix + bias
    maximum = logits.max(1, keepdims=True)
    exponentials = np.exp(logits - maximum)
    total = exponentials.sum(1, keepdims=True)
    ce = float(np.mean(weights * (maximum[:, 0] + np.log(total[:, 0]) - logits[np.arange(len(x)), labels])))
    loss = ce + l2 * float(np.sum(matrix * matrix))
    residual = exponentials / total
    residual[np.arange(len(x)), labels] -= 1
    residual *= weights[:, None] / len(x)
    return (loss, np.r_[(x.T @ residual + 2 * l2 * matrix).ravel(), residual.sum(0)])

def design(x, colors):
    sign = np.where(colors == 'B', 0.5, -0.5)
    return np.concatenate((x, x * sign[..., None]), axis=-1)

def pack_reference(z, colors):
    rows = []
    weight = []
    for candidate in range(600):
        available = sum((np.any(colors[candidate] == c) for c in ('B', 'W')))
        for c in ('B', 'W'):
            indices = np.flatnonzero(colors[candidate] == c)
            if len(indices):
                rows.append(design(z[candidate, indices], colors[candidate, indices]))
                weight.extend([10 / (available * len(indices))] * len(indices))
    values = np.concatenate(rows)
    weight = np.asarray(weight, dtype=np.float64)
    center = values.mean(0)
    np.testing.assert_allclose(weight.reshape(600, 10).mean(1), 1, atol=1e-14, rtol=0)
    return (values - center, center, weight)

def fit_reference_geometry(reference, colors):
    """Same default compact PCA preparation as original reference_fitter.

    Original packs each candidate's black games before its white games,
    computes float32 unweighted mean/std, then float64 scatter eigendecomposition.
    There is no reference color shift removal, PCA whitening, or query fitting.
    """
    assert reference.shape == (600, 10, 2000)
    packed = np.concatenate([reference[i, colors[i] == c] for i in range(600) for c in ('B', 'W')])
    assert packed.shape == (6000, 2000) and packed.dtype == np.float32
    center = packed.mean(0)
    scale = packed.std(0).clip(min=1e-06)
    standardized = ((packed - center) / scale).astype(np.float64)
    scatter = standardized.T @ standardized
    eigenvalues, basis = np.linalg.eigh(scatter)
    projection = basis[:, -128:].astype(np.float32)
    fraction = float(eigenvalues[-128:].sum() / eigenvalues.sum())
    return (center, scale, projection, fraction)
