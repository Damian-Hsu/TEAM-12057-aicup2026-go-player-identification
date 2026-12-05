"""Frozen residual-head foundation signals, with functional parameter names."""
import json
from pathlib import Path
import numpy as np
from .residual_heads import predict,predict_context,rowz
from .paths import project_root
def read(path):return json.loads(Path(path).read_text(encoding='utf8'))

def preanchor(h, raw, bf, depth, turns, assets):
    """All22selected source-head operations plus the FP32 final-affine term."""
    root = project_root()
    recipe = read(root / 'models/ensemble/foundation_preanchor_heads.json')
    ops = read(root / 'models/ensemble/foundation_preanchor_operations.json')
    models = {}
    heads = {}
    for rec in recipe:
        family, name = (rec['family'], rec['name'])
        key = family + '__' + name
        if key in heads:
            continue
        cp = assets.checkpoint('sourcehead::' + family + '::' + name)
        normal = assets.normalizer(family + '::source_normalizer.npz')
        if family == 'candidate_context_midrank':
            context = assets.normalizer(family + '::source_context_normalizer.npz')
            values, _ = predict_context(h, raw, bf, depth, turns, normal, context, cp['state'], cp['context_mode'])
        else:
            values, delta = predict(h, raw, bf, depth, turns, normal, cp['state'], joint=cp['arm'] == 'joint', quality_mode=cp.get('quality_mode', 'full'))
            if family == 'single_query_specialist':
                delta[depth != 1] = 0
                values = rowz(raw) + delta
        heads[key] = values
        models[key] = cp
    native = rowz(raw)
    signals = {}
    for j, rec in enumerate(recipe):
        value = heads[rec['family'] + '__' + rec['name']]
        w = rec['value']
        mode = rec['mode']
        signals[str(j)] = w * (rowz(value) - rowz(native)) if mode == 'delta' else w * (value - native) if mode == 'bounded_delta' else w * rowz(value) if mode == 'mixture' else None
        if signals[str(j)] is None:
            raise ValueError('Unknown source-head integration mode')
    cp = assets.checkpoint('relation_auxiliary')
    state = cp['ema']
    w = state['readout.weight'].numpy().reshape(256)
    bias = state['readout.bias'].numpy().reshape(())
    affine = np.concatenate([(np.asarray(h[i:i + 20], np.float32) @ w + bias).astype(float) for i in range(0, len(h), 20)])
    signals[str(len(recipe))] = 0.5 * (rowz(affine) - native)
    if set(signals) != {op['signal'] for op in ops}:
        raise ValueError('Preanchor fixed operation/signal mismatch')
    return (heads, signals, ops, dict(affine_fp32=affine))

def capacity(h, raw, bf, depth, turns, weighted, quality58, assets):
    root = project_root()
    recipe = read(root / 'models/ensemble/foundation_capacity_heads.json')
    expected_ops = read(root / 'models/ensemble/foundation_capacity_operations.json')
    multi = np.stack([rowz(bf), rowz(weighted['ply80']), rowz(weighted['sqrt_surprisal'])], -1).astype(np.float32)
    heads = {}
    signals = {}
    ops = []
    for stage in recipe['stages']:
        family = stage['models']
        for q, rule in stage['rules'].items():
            if rule is None:
                continue
            name = rule['checkpoint']
            key = family + '__' + name
            if key not in heads:
                cp = assets.checkpoint('sourcehead::' + family + '::' + name)
                normal = assets.normalizer(family + '::source_normalizer.npz')
                b = bf
                if family == 'weighted_bayes_pair_heads':
                    if cp['BF_input'] == 'new_uniform':
                        b = weighted['uniform']
                    elif cp['BF_input'] == 'weighted':
                        b = 0.75 * rowz(weighted['ply80']) + 0.25 * rowz(weighted['sqrt_surprisal'])
                    else:
                        raise ValueError('Unknown BF input contract')
                heads[key] = predict(h, raw, b, depth, turns, normal, cp['state'], extra=quality58, multi=multi, profile=cp.get('profile', False), skip=cp.get('skip', False), linear_only=cp.get('linear_only', False))[0]
            hh = heads[key]
            w = rule['value']
            mode = rule['mode']
            base = rowz(raw)
            s = w * (rowz(hh) - rowz(base)) if mode == 'delta' else w * (hh - base) if mode == 'bounded_delta' else w * rowz(hh)
            sig = str(len(ops))
            signals[sig] = s
            ops.append(dict(stage=stage['stage'], q=int(q), kind='normalized' if mode == 'mixture' else 'add', coefficient=1 - w if mode == 'mixture' else 1.0, signal=sig))
    if ops != expected_ops:
        raise ValueError('Capacity fixed operation manifest mismatch')
    return (heads, signals, ops, {})
