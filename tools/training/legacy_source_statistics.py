"""Original-format refit: normalize on train, estimate scatter over the original source roles."""
from __future__ import annotations

import hashlib

import numpy as np

from ..modeling.bayesian import lda

ROLE_ORDER = {
    "EL_all": ("train", "internal", "dev"),
    "M_all": ("train", "internal", "dev"),
    "MS": ("train", "pool"),
}


def summarize(block, parts):
    """Use role-specific ordered matrix views, without reading old fitted statistics.

    parts maps each role to (sliceable matrix, ordered player IDs). The caller
    binds game identity and source hashes before passing matrices here.
    """
    order = ROLE_ORDER[block]
    if set(parts) != set(order):
        raise ValueError("Missing or extra original-format source role")
    ordered = [(parts[role][0], np.asarray(parts[role][1]).astype(str)) for role in order]
    expected_width = 768 if block == "M_all" else 1536
    if any(len(x) == 0 or x.shape != (len(y), expected_width) or y.ndim != 1
           or (y == "").any() for x, y in ordered):
        raise ValueError("Original-format source axes and feature widths must align")
    n = sum(len(x) for x, _ in ordered)
    ids = np.unique(np.concatenate([y for _, y in ordered]))
    classes = len(ids)
    if classes >= n:
        raise ValueError("Repeated source identities are required for scatter")
    mu, sd = lda.column_stats(ordered[0][0])
    sw, sb = lda.scatter_parts(ordered, mu, sd)
    total = np.zeros_like(mu)
    for x, _ in ordered:
        for start in range(0, len(x), lda.BLOCK):
            total += ((np.asarray(x[start:start + lda.BLOCK], np.float64) - mu) / sd).sum(0)
    result = dict(mu=mu, sd=sd, n=np.array(n, np.int64), classes=np.array(classes, np.int64),
                  sum_z=total, within_numerator=sw * (n - classes), between_numerator=sb * n,
                  source_player_sha256=np.array([hashlib.sha256(i.encode()).hexdigest() for i in ids]))
    if not all(np.isfinite(v).all() for k, v in result.items() if k != "source_player_sha256"):
        raise ValueError("Non-finite original-format statistics")
    return result
