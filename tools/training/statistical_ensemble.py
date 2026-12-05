"""Fit composition weights on the labeled source simulation pool."""

import json
from pathlib import Path

import numpy as np
import torch

from .. import MODELS_DIR


def fit(scores, targets):
    """Fit nonnegative weights with the original full-batch objective."""
    theta = torch.full((scores.shape[2],), .5413, dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS([theta], max_iter=200, line_search_fn='strong_wolfe')

    def closure():
        optimizer.zero_grad()
        weights = torch.nn.functional.softplus(theta)
        loss = torch.nn.functional.cross_entropy(scores @ weights, targets) + 1e-3 * (weights * weights).sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    return torch.nn.functional.softplus(theta).detach().numpy()


def fit_channel_group(scores, targets, folds):
    """Return five-fold held-out scores and the fit over all source questions."""
    heldout = np.empty(scores.shape[:2], dtype=np.float64)
    for fold in range(5):
        train = folds != fold
        weight = fit(torch.from_numpy(scores[train]), torch.from_numpy(targets[train]))
        heldout[~train] = scores[~train] @ weight
    full = fit(torch.from_numpy(scores), torch.from_numpy(targets))
    return heldout, full


def rebuild(source, output):
    """Fit both channel groups and write a separate inference recipe.

    The NPZ contains X (questions, candidates, channels), names (channel keys),
    target (correct candidate-column indices), and answer (source player IDs).
    Questions from one player stay in the same validation fold. The output
    recipe uses a fit over all source questions after cross-validation.
    """
    recipe = json.loads((MODELS_DIR / 'ensemble/statistical.json').read_bytes())
    with np.load(source, allow_pickle=False) as bank:
        names = bank['names'].tolist()
        scores = bank['X'].astype(np.float64, copy=False)
        targets = bank['target']
        _, player = np.unique(bank['answer'], return_inverse=True)
    folds = (np.random.default_rng(20261241).permutation(player.max() + 1) % 5)[player]

    metrics = {}
    threads = torch.get_num_threads()
    torch.set_num_threads(10)
    for name in ('weights', 'shortlist_weights'):
        channels = list(recipe[name])
        values = np.stack([scores[:, :, names.index(k)] for k in channels], axis=2)
        out_of_fold, weights = fit_channel_group(values, targets, folds)
        order = np.argsort(-out_of_fold, axis=1, kind='stable')
        ranks = np.argmax(order == targets[:, None], axis=1)
        metrics[name] = {
            'out_of_fold_top1': float(np.mean(ranks == 0)),
            'out_of_fold_top5': float(np.mean(ranks < 5)),
            'out_of_fold_utility': float(np.where(ranks < 5, np.exp(-ranks.astype(float)), 0).mean()),
        }
        recipe[name] = dict(zip(channels, weights.tolist(), strict=True))
    torch.set_num_threads(threads)

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8', newline='\n') as handle:
        json.dump(recipe, handle, indent=2)
        handle.write('\n')
    return metrics
