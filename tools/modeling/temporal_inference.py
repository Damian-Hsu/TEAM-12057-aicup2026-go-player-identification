"""Shared batched inference for temporal CNNs."""

import numpy as np
import torch

from ..progress import track
from .temporal_cnn import features


@torch.inference_mode()
def infer_game_models(models, bank, normalization, rows=None, batch_size=64, device='cpu',
                      mask_mode='masked_fill', *, progress_desc=None):
    models = {name: model.to(device).eval() for name, model in models.items()}
    rows = np.arange(len(bank.bounds) - 1) if rows is None else np.asarray(rows)
    embeddings = {name: [] for name in models}
    logits = {name: [] for name in models}
    batches = range(0, len(rows), batch_size)
    if progress_desc is not None:
        batches = track(batches, desc=progress_desc, unit='batch')
    for start in batches:
        x,mask=bank.batch(rows[start:start+batch_size],normalization,device,mask_mode)
        for name,model in models.items():
            h = features(model,x,mask)
            logits[name].append(model.logits(h).cpu().numpy())
            embeddings[name].append(h.cpu().numpy())
    axes = dict(game_indices=rows)
    if bank.game_keys is not None:axes['game_keys']=bank.game_keys[rows]
    if bank.game_color is not None:axes['game_color']=bank.game_color[rows]
    return {name: dict(**axes, game_embeddings=np.concatenate(embeddings[name]),
                       game_logits=np.concatenate(logits[name])) for name in models}

