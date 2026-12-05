"""Source-only color-conditioned metric training mathematics."""
import random

import numpy as np
import torch
from torch import nn

from ..modeling.statistical_components import MetricNet


def aggregate(x, segments, count):
    segments=segments.to(x.device)
    totals = torch.zeros(count, x.shape[1], dtype=x.dtype,device=x.device).index_add_(0, segments, x)
    sizes = torch.bincount(segments, minlength=count).clamp(min=1).unsqueeze(1)
    return nn.functional.normalize(totals / sizes, dim=1)


def episode(rng, groups, black_counts, query_colors, size=128):
    support, query, support_seg, query_seg = [], [], [], []
    for j, p in enumerate(rng.choice(len(groups), size=size, replace=False)):
        black, white = groups[p]
        for _ in range(1000):
            nb = int(rng.choice(black_counts))
            colors = query_colors[int(rng.integers(len(query_colors)))]
            qb, qw = colors.count('B'), colors.count('W')
            if len(black) >= nb + qb and len(white) >= 10 - nb + qw:
                break
        else:
            raise ValueError('cannot draw a disjoint episode for this player')
        b = rng.choice(black, nb + qb, replace=False)
        w = rng.choice(white, 10 - nb + qw, replace=False)
        s = np.r_[b[:nb], w[:10-nb]]
        q = np.r_[b[nb:], w[10-nb:]]
        assert len(s) == 10 and not np.intersect1d(s, q).size
        support.extend(s.tolist()); query.extend(q.tolist())
        support_seg.extend([j] * 10); query_seg.extend([j] * len(q))
    return tuple(torch.tensor(x, dtype=torch.long) for x in (support, query, support_seg, query_seg))


def initialize(mu,sd,*,model_seed=20261123,data_seed=20261121,horizon=600,device='cpu'):
    torch.manual_seed(model_seed);np.random.seed(model_seed);random.seed(model_seed)
    rng=np.random.default_rng(data_seed);model=MetricNet(mu,sd).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda s:float(min(1.,(s+1)/100)*.5*(1+np.cos(np.pi*min(s,horizon)/horizon))))
    return model,optimizer,scheduler,rng


def step(model,optimizer,scheduler,rng,x,colors,groups,black_counts,query_colors,*,size=128):
    model.train();si,qt,ss,qs=episode(rng,groups,black_counts,query_colors,size=size)
    support=aggregate(model(x[si],colors[si]),ss,size)
    query=aggregate(model(x[qt],colors[qt]),qs,size)
    loss=nn.functional.cross_entropy(model.log_scale.exp()*(query@support.T),torch.arange(size,device=query.device))
    if not torch.isfinite(loss):raise ValueError('Nonfinite source metric loss')
    optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step();scheduler.step()
    return float(loss.detach()),(si,qt,ss,qs)
