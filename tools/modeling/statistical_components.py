"""Frozen source-statistical matching mathematics."""
from __future__ import annotations
import argparse, json, math
from pathlib import Path
import numpy as np
import torch
from torch import nn
from .bayesian import lda, behavior, repertoire, local_shapes
from .source_subspaces import rank
from .statistical_ensemble import zscore, _load
from .temporal_cnn import file_sha256
from .paths import resolve_path

class MetricNet(nn.Module):

    def __init__(self, mu, sd):
        super().__init__()
        self.register_buffer('mu', torch.tensor(mu, dtype=torch.float32))
        self.register_buffer('sd', torch.tensor(sd, dtype=torch.float32))
        self.net = nn.Sequential(nn.Linear(len(mu) + 2, 192), nn.GELU(), nn.Dropout(0.1), nn.Linear(192, 128))
        self.log_scale = nn.Parameter(torch.tensor(math.log(16.0)))

    def forward(self, x, color):
        return self.net(torch.cat(((x - self.mu) / self.sd, nn.functional.one_hot(color, 2).float()), dim=1))

def dense_features(tokens, vocabulary):
    lookup = np.full(local_shapes.WIDTH, -1, np.int32)
    lookup[vocabulary] = np.arange(len(vocabulary))
    x = np.zeros((len(tokens), len(vocabulary)), np.float32)
    for i, row in enumerate(tokens):
        code, count = np.unique(row, return_counts=True)
        dst = lookup[code]
        valid = dst >= 0
        x[i, dst[valid]] = np.sqrt(count[valid] / max(len(row), 1))
    return x

def human_components(human, axes, stats):
    def score(block, width, between):
        space = 'human_'+block
        print('Source statistical reference fit:',space,'dimension',width,flush=True)
        return zscore(rank(stats[space],human[block],axes,width,between,True))

    early_late = score('EL_all',128,4.)
    mean = score('M_all',128,4.)
    sampled = score('MS',128,.12)
    return dict(H=zscore(early_late+.5*mean+sampled), hEL=score('EL_all',64,.25),
                hM=score('M_all',256,.25), hMS=sampled)


def produce(axes, standard, human, enc_cont, enc_final, sgfs, stats, neural_state, shape3_vocab, shape5_vocab):
    from .reference_classifier import validate_roles
    ids, qids, q, refs, queries, colors = validate_roles(axes, len(sgfs))
    white = colors == 'W'
    ci = refs.ravel()
    component = {}
    if len(set(axes['game_keys'])) != len(sgfs):
        raise ValueError('Duplicate game identity')

    def r(space, x, k, b, colored=True):
        print('Source statistical reference fit:',space,'dimension',k,flush=True)
        return zscore(rank(stats[space], x, axes, k, b, colored))
    component['T'] = zscore(r('standard_EL_all', standard['EL_all'], 128, 4.0) + 0.5 * r('standard_M_all', standard['M_all'], 128, 4.0) + r('standard_MS', standard['MS'], 128, 0.12))
    cg = [[(sgfs[g], str(colors[g])) for g in rr] for rr in refs]
    qg = [[(sgfs[g], str(colors[g])) for g in rr] for rr in queries]
    component['Op'] = zscore(repertoire.combined_scores(cg, qg))
    geometry = np.stack([behavior.game_features(s, str(c)) for s, c in zip(sgfs, colors)])
    component['G'] = r('behavior', geometry, 128, 0.12, False)
    model = MetricNet(neural_state['mu'].numpy(), neural_state['sd'].numpy())
    model.load_state_dict(neural_state)
    model.eval()
    with torch.no_grad():
        x = torch.from_numpy(standard['MS'][:, :768].copy())
        col = torch.from_numpy(white.astype(np.int64))
        e = torch.cat([model(x[a:a + 1024], col[a:a + 1024]) for a in range(0, len(x), 1024)])
        c = torch.nn.functional.normalize(e[refs].mean(1), dim=1)
        qq = torch.nn.functional.normalize(torch.stack([e[ix].mean(0) for ix in queries]), dim=1)
        component['N'] = zscore((qq @ c.T).numpy())
    tokens = [local_shapes.game_tokens(s, str(c)) for s, c in zip(sgfs, colors)]
    shapes = np.concatenate([dense_features([row[i] for row in tokens], v) for i, v in enumerate((shape3_vocab, shape5_vocab))], axis=1)
    component['Sh'] = r('shape', shapes, 128, 0.12)
    component['Or'] = zscore(repertoire.orientation_scores(cg, qg, 1.0))
    component.update(human_components(human,axes,stats))
    component['E'] = r('encoder_cont', enc_cont.astype(np.float64), 128, 0.12)
    component['Ef'] = r('encoder_final', enc_final.astype(np.float64), 128, 0.12)
    x = enc_final.astype(np.float64)
    unit = x / np.linalg.norm(x, axis=1, keepdims=True)
    c = unit[refs].mean(1)
    c /= np.linalg.norm(c, axis=1, keepdims=True)
    qq = np.stack([unit[ix].mean(0) for ix in queries])
    qq /= np.linalg.norm(qq, axis=1, keepdims=True)
    component['Ec'] = zscore(qq @ c.T)
    return component
