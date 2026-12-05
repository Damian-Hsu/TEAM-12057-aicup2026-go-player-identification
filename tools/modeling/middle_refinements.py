"""Frozen middle refinements from fresh move evidence and source coefficients."""
import json
import numpy as np
from .residual_heads import rowz

def json_asset(assets, id):
    return json.loads(assets.file(id).read_text(encoding='utf-8-sig'))

def combine(raw_hs, X, extras, Q5, gate, coefficients):
    """Preserve source producer's original FP32 base/feature boundaries."""
    if X.shape != (400, 600, 7) or extras.shape != (400, 600, 3) or Q5.shape != (400, 600) or (gate.shape != (400, 600)):
        raise ValueError('Invalid later6 feature geometry')
    base = rowz(raw_hs).astype(np.float32).astype(float)
    x10 = np.concatenate((X, extras), -1)
    signals = {}
    operations = []

    def add(stage, depth, s, kind='normalized', coefficient=1.0):
        key = str(len(operations))
        signals[key] = s
        operations.append(dict(stage=stage, q=depth, kind=kind, coefficient=coefficient, signal=key))
    add('conditional_choice_pooling', 5, 0.2 * Q5)
    lin = coefficients['linear']
    hc = {k: base + (X[..., :6] * np.asarray(m['weights'])).sum(-1) for k, m in lin.items()}
    add('whitened_choice_contrast', 2, 0.5 * (rowz(hc['KC_evidence_s50']) - rowz(hc['BF_baseline_s50'])))
    control = base + (X[..., :6] * np.asarray(coefficients['control']['weights'])).sum(-1)
    add('game_bayes_control', 2, 0.05 * rowz(control), coefficient=0.95)
    xx = X[..., [0, 6]]
    hc = {}
    for k, m in coefficients['colour'].items():
        w = np.array(m['weights'])
        hc[k] = base + (xx * w[:2]).sum(-1) + gate * (xx * w[2:]).sum(-1)
    add('color_gate_contrast', 2, rowz(hc['augmented_gate_s10']) - rowz(hc['original_global_s10']))
    models = coefficients['rawmove']
    for depth, model_id, alpha, ctrl_id in [(1, 'addBoth_s10', -0.5, 'old7_s10'), (2, 'add9D_s25', -1.0, 'old7_s25')]:
        h = base + (x10 * np.asarray(models[model_id]['weights'])).sum(-1)
        c = base + (x10 * np.asarray(models[ctrl_id]['weights'])).sum(-1)
        add('cross_profile_rawmove_contrast', depth, alpha * (rowz(h) - rowz(c)))
    return (signals, operations)

def source_coefficients(assets):
    raw = json_asset(assets, 'move_evidence::source_coefficients')
    return dict(rawmove={m['id']: m for m in raw['models']}, linear={k: json_asset(assets, 'later6::whitened_choice_linear_readouts::' + k + '_coefficients') for k in ('KC_evidence_s50', 'BF_baseline_s50')}, colour={k: json_asset(assets, 'later6::color_gate_heads::' + k + '_coefficients') for k in ('augmented_gate_s10', 'original_global_s10')}, control=json_asset(assets, 'later6::game_bayes_linear_heads::KC_control6_s0_coefficients'), clip=json_asset(assets, 'later6::color_gate_clip::source_gate_clip_before_AB'))
