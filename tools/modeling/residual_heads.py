"""Frozen source-parameter statistical matching mathematics."""
import numpy as np
import torch
from torch.nn import functional as F

def rowz(x):
    x = np.asarray(x, np.float64)
    return (x - x.mean(1, keepdims=True)) / x.std(1, keepdims=True).clip(1e-12)

@torch.inference_mode()
def predict(h, native_scalar, bf, depth, turns, normalizer, state, batch=20, extra=None, multi=None, profile=False, skip=False, linear_only=False, joint=True, quality_mode='full'):
    native_scalar = np.asarray(native_scalar)
    bf = np.asarray(bf)
    if h.ndim != 3 or h.shape[2] != 256 or native_scalar.shape != h.shape[:2] or (bf.shape != h.shape[:2]):
        raise ValueError('Misaligned h256/native/BF shapes')
    if np.shape(depth) != (len(h),) or np.shape(turns) != (len(h),):
        raise ValueError('Misaligned query quality axes')
    if not np.isin(depth, [1, 2, 3, 5]).all() or np.any(np.asarray(turns) <= 0):
        raise ValueError('Invalid query quality values')
    tensors = {k: torch.as_tensor(v, dtype=torch.float32, device='cpu') for k, v in state.items() if k.startswith('net.')}
    if set(tensors) != {'net.0.weight', 'net.0.bias', 'net.2.weight', 'net.2.bias'}:
        raise ValueError('Unknown checkpoint layout')
    input_width = tensors['net.0.weight'].shape[1]
    if input_width not in (515, 573):
        raise ValueError('Unsupported frozen head width')
    if input_width == 573:
        if np.shape(extra) != (*h.shape[:2], 58) or np.shape(multi) != (*h.shape[:2], 3):
            raise ValueError('Missing or misaligned 573-input extra/skip feature channels')
        if 'skip_weight' not in state:
            raise ValueError('Missing skip weights')
    elif profile or skip or linear_only:
        raise ValueError('Profile/skip options require the 573-input checkpoint')
    hm = torch.as_tensor(normalizer['h_mean'], dtype=torch.float32)
    hs = torch.as_tensor(normalizer['h_sd'], dtype=torch.float32)
    if hm.shape != (256,) or hs.shape != (256,) or torch.any(hs <= 0):
        raise ValueError('Invalid frozen source normalizer')
    q = np.stack((depth, np.log1p(turns)), axis=1)
    q = (q - normalizer['quality_mean']) / normalizer['quality_sd']
    if quality_mode == 'bf1_only':
        q[:] = 0
    elif quality_mode == 'bf1_depth':
        q[:, 1] = 0
    elif quality_mode == 'bf1_turns':
        q[:, 0] = 0
    elif quality_mode != 'full':
        raise ValueError('Unknown quality feature mask')
    b = rowz(bf)
    parts = []
    for j in range(0, len(h), batch):
        hh = torch.as_tensor(np.array(h[j:j + batch], dtype=np.float32, copy=True))
        if not torch.isfinite(hh).all():
            raise ValueError('Nonfinite pair feature')
        hh = ((hh - hm) / hs).clamp(-8, 8)
        bb = torch.tensor(b[j:j + batch], dtype=torch.float32)
        if not joint:
            bb = torch.zeros_like(bb)
        qq = torch.tensor(q[j:j + batch], dtype=torch.float32)
        values = [hh, bb[..., None], bb[..., None] * hh, bb[..., None] * qq[:, None, :]]
        if input_width == 573:
            ee = torch.as_tensor(np.asarray(extra[j:j + batch], dtype=np.float32))
            if not torch.isfinite(ee).all():
                raise ValueError('Nonfinite extra feature')
            values.append(ee if profile else torch.zeros_like(ee))
        xx = torch.cat(values, -1)
        if linear_only:
            d = torch.zeros(xx.shape[:2], dtype=torch.float32)
        else:
            z = F.linear(xx, tensors['net.0.weight'], tensors['net.0.bias']).relu()
            d = F.linear(z, tensors['net.2.weight'], tensors['net.2.bias']).squeeze(-1).tanh()
        if skip:
            mm = torch.as_tensor(np.asarray(multi[j:j + batch], dtype=np.float32))
            if not torch.isfinite(mm).all():
                raise ValueError('Nonfinite BF skip feature')
            d = d + (mm * torch.as_tensor(state['skip_weight'], dtype=torch.float32)).sum(-1)
        parts.append(d.numpy().astype(np.float64))
    delta = np.concatenate(parts)
    if not np.isfinite(delta).all():
        raise ValueError('Nonfinite head output')
    return (rowz(native_scalar) + delta, delta)

def midrank_fraction(scores):
    n, candidates = scores.shape
    order = np.argsort(-scores, axis=1, kind='stable')
    values = np.take_along_axis(scores, order, axis=1)
    position = np.broadcast_to(np.arange(candidates), (n, candidates))
    start = np.concatenate((np.ones((n, 1), bool), values[:, 1:] != values[:, :-1]), axis=1)
    end = np.concatenate((values[:, 1:] != values[:, :-1], np.ones((n, 1), bool)), axis=1)
    left = np.maximum.accumulate(np.where(start, position, 0), axis=1)
    right = np.minimum.accumulate(np.where(end, position, candidates)[:, ::-1], axis=1)[:, ::-1]
    rank = np.empty(scores.shape, dtype=np.float64)
    np.put_along_axis(rank, order, 0.5 * (left + right), axis=1)
    return rank / max(candidates - 1, 1)

def context_features(raw_hs, raw_bf, *, standardize=rowz):
    hs, bf = (standardize(raw_hs), standardize(raw_bf))
    assert hs.shape == bf.shape and hs.ndim == 2 and np.isfinite(hs).all() and np.isfinite(bf).all()
    rh, rb = (midrank_fraction(hs), midrank_fraction(bf))
    return np.stack((hs, bf, hs - hs.max(1, keepdims=True), bf - bf.max(1, keepdims=True), rh, rb, rb - rh, abs(rb - rh)), -1)
import numpy as np
import torch
from torch.nn import functional as F

@torch.inference_mode()
def predict_context(h, native, bf, depth, turns, normalizer, context_normalizer, state, mode='score_context', batch=20):
    if h.ndim != 3 or h.shape[-1] != 256 or np.shape(native) != h.shape[:2] or (np.shape(bf) != h.shape[:2]):
        raise ValueError('Misaligned context head inputs')
    if np.shape(depth) != (len(h),) or np.shape(turns) != (len(h),) or (not np.isin(depth, [1, 2, 3, 5]).all()) or (np.asarray(turns) <= 0).any():
        raise ValueError('Invalid query metadata')
    if mode not in ('masked', 'score_context', 'rank_context'):
        raise ValueError('Unknown context mode')
    c = np.clip((context_features(native, bf) - context_normalizer['mean']) / context_normalizer['sd'], -8, 8).astype(np.float32)
    if mode == 'masked':
        c[:] = 0
    elif mode == 'score_context':
        c[..., 4:] = 0
    q = np.stack((depth, np.log1p(turns)), 1)
    q = ((q - normalizer['quality_mean']) / normalizer['quality_sd']).astype(np.float32)
    b = rowz(bf).astype(np.float32)
    w = {k: torch.as_tensor(v, dtype=torch.float32, device='cpu') for k, v in state.items() if k.startswith('net.') or k == 'context_proj.weight'}
    hm = torch.as_tensor(normalizer['h_mean'], dtype=torch.float32)
    hs = torch.as_tensor(normalizer['h_sd'], dtype=torch.float32)
    result = []
    for lo in range(0, len(h), batch):
        x = torch.as_tensor(np.array(h[lo:lo + batch], dtype=np.float32, copy=True))
        x = ((x - hm) / hs).clamp(-8, 8)
        bb = torch.as_tensor(b[lo:lo + batch])
        qq = torch.as_tensor(q[lo:lo + batch])
        cc = torch.as_tensor(c[lo:lo + batch])
        xx = torch.cat((x, bb[..., None], bb[..., None] * x, bb[..., None] * qq[:, None, :]), -1)
        hidden = (F.linear(xx, w['net.0.weight'], w['net.0.bias']) + F.linear(cc, w['context_proj.weight'])).relu()
        d = F.linear(hidden, w['net.2.weight'], w['net.2.bias']).squeeze(-1).tanh()
        result.append(d.numpy().astype(np.float64))
    delta = np.concatenate(result)
    if not np.isfinite(delta).all():
        raise ValueError('Nonfinite context correction')
    return (rowz(native) + delta, delta)
