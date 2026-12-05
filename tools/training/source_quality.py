"""Fit source-only policy profiles and masked query/reference normalization."""
import numpy as np

from ..modeling.quality_pairs import game_bank
from ..modeling.quality_profile import fit_normalizer, pair_features

DEPTHS = (1, 2, 3, 5)


def source_axes(candidates, owners, refs, nested):
    """Recover the original Q-major source panel from five ordered query games."""
    candidates, owners = np.asarray(candidates), np.asarray(owners)
    refs, nested = np.asarray(refs), np.asarray(nested)
    if (candidates.shape != (250,) or len(set(candidates)) != 250 or owners.shape != (3750,)
            or refs.shape != (250, 10) or nested.shape != (250, 5)):
        raise ValueError('Expected the original 250-player source panel')
    selected = np.r_[refs.ravel(), nested.ravel()]
    if (not np.array_equal(np.sort(selected), np.arange(3750))
            or not np.all(owners[refs] == candidates[:, None]) or not np.all(owners[nested] == candidates[:, None])):
        raise ValueError('Source panel must cover each game once under its owning player')
    return [rows for depth in DEPTHS for rows in nested[:, :depth]]


def fit(logp, turns, colours, candidates, owners, refs, nested):
    queries = source_axes(candidates, owners, refs, nested)
    colours = np.asarray(colours)
    if (colours.shape != (3750,) or not np.isin(colours, ('B', 'W')).all()
            or any(np.asarray(values).dtype != np.float16 for values in logp)):
        raise ValueError('Source quality requires native FP16 logp and SGF target colours')
    colour_codes = (colours == 'W').astype(np.int64)
    if (not np.all(colour_codes[refs].sum(1) == 5)
            or not np.array_equal(colour_codes[nested], np.tile((0, 1, 0, 1, 0), (250, 1)) ^ (np.arange(250)[:, None] % 2))):
        raise ValueError('Source reference and nested query colour layout differs')
    values, counts = game_bank(logp, turns)
    mean, sd = fit_normalizer(values, counts, colour_codes, refs)
    raw, observed = pair_features(values, counts, colour_codes, refs, queries, mean, sd, True)
    n = observed.sum((0, 1))
    if np.any(n <= 1):
        raise ValueError('Source pairs lack enough observed values for normalization')
    pair_mean = (raw * observed).sum((0, 1)) / n
    pair_sd = np.sqrt(((raw - pair_mean) ** 2 * observed).sum((0, 1)) / n).clip(1e-6)
    return (dict(mean=mean, sd=sd, source_candidates=np.asarray(candidates)),
            dict(mean=pair_mean, sd=pair_sd, source_candidates=np.asarray(candidates), counts=n))
