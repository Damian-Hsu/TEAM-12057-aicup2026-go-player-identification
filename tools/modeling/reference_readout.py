"""Standard-network game summaries and source identity projection."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def summarize_game(moves):
    moves = np.asarray(moves)
    if (moves.dtype != np.float32 or moves.ndim != 2 or moves.shape[1] != 768
            or len(moves) < 2 or not np.isfinite(moves).all()):
        raise ValueError('At least two finite normalized FP32 768D moves are required')
    half = len(moves)//2
    return np.concatenate((moves[:half].mean(0), moves[half:].mean(0), moves.mean(0)))


def normalize_summaries(raw, train_white, players):
    count = players*25
    if (raw.shape != (players*27, 2304) or raw.dtype != np.float32
            or train_white.shape != (count,) or train_white.dtype != np.bool_
            or not np.isfinite(raw).all()):
        raise ValueError('Ordered 25 train and two held summaries per source player are required')
    paired = raw[:count].reshape(players, 25, -1)
    masks = train_white.reshape(players, 25, 1)
    if np.any(masks.sum(1) == 0) or np.any((~masks).sum(1) == 0):
        raise ValueError('Every source player must have both training colors')
    # Keep NumPy FP32 sums and integer-count division in the source order.
    shift = ((paired*masks).sum(1)/masks.sum(1)
             - (paired*~masks).sum(1)/(~masks).sum(1)).mean(0).astype(np.float32)
    train = raw[:count]-train_white[:, None]*shift
    mean = train.mean(0)
    scale = train.std(0).clip(min=1e-6)
    validation = raw[count:]-np.tile([False, True], players)[:, None]*shift
    return ((train-mean)/scale, (validation-mean)/scale,
            dict(mean=mean, scale=scale, color_shift=shift))


class ReferenceReadout(nn.Module):
    def __init__(self, players):
        super().__init__()
        self.projection = nn.Linear(2304, 256)
        self.classifier = nn.Linear(256, players, bias=False)

    def forward(self, inputs, scale=16):
        return scale*F.normalize(self.projection(inputs), dim=1) @ F.normalize(self.classifier.weight).T

    def export(self, statistics):
        return dict(statistics, weight=self.projection.weight.detach().cpu().numpy(),
                    bias=self.projection.bias.detach().cpu().numpy())
