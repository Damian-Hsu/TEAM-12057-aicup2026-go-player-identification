"""Frozen ordered score refinements; only caller-generated arrays are consumed."""
import numpy as np

def _root_z(x):
    x = np.asarray(x, dtype=np.float64)
    return (x - x.mean(1, keepdims=True)) / np.maximum(x.std(1, keepdims=True), 1e-12)

def predict_root(inputs, depth, recipe):
    baseline = np.asarray(inputs['baseline'], dtype=np.float64)
    depth = np.asarray(depth)
    if baseline.ndim != 2 or depth.shape != (len(baseline),) or (not np.isfinite(baseline).all()) or (not np.isin(depth, [1, 2, 3, 5]).all()):
        raise ValueError('Invalid root baseline/depth')

    def leaf(name):
        x = np.asarray(inputs[name])
        if x.dtype.kind not in 'fiu' or x.shape != baseline.shape or (not np.isfinite(x).all()):
            raise ValueError('Root leaf shape/nonfinite: ' + name)
        return x
    output = np.empty_like(baseline)
    for q in (1, 2, 3, 5):
        mask = depth == q
        if not mask.any():
            continue
        rule = recipe[str(q)]
        if rule['kind'] == 'mixture':
            lam = float(rule['lambda'])
            value = (1 - lam) * _root_z(baseline) + lam * _root_z(leaf(rule['leaf']))
        elif rule['kind'] == 'components':
            w = rule['weights']
            inside = w['standard_temporal_fraction'] * leaf('standard_temporal') + (1 - w['standard_temporal_fraction']) * leaf('angle_' + str(int(w['angle']))) + w['aux'] * leaf('aux')
            value = _root_z(_root_z(inside) + w['evidence_ensemble'] * leaf('evidence_ensemble')) + w['relation_auxiliary'] * _root_z(leaf('relation_auxiliary')) + w['rank'] * _root_z(leaf('rank'))
            if w['new'] != 0:
                value += w['new'] * _root_z(leaf('new'))
            if q == 5:
                value = baseline + (w['new'] * _root_z(leaf('new')) if w['new'] != 0 else 0)
        else:
            raise ValueError('Unknown frozen root kind')
        output[mask] = value[mask]
    if not np.isfinite(output).all():
        raise ValueError('Nonfinite root output')
    return output

def _operation_rowz(scores):
    scores = np.asarray(scores, dtype=np.float64)
    return (scores - scores.mean(1, keepdims=True)) / scores.std(1, keepdims=True).clip(1e-12)

def predict_operations(anchor, depth, operations, signals, active=None, return_stages=False):
    anchor = np.asarray(anchor)
    depth = np.asarray(depth)
    if anchor.ndim != 2 or depth.shape != (len(anchor),):
        raise ValueError('Expected query-by-candidate anchor and one depth per query')
    if not np.isfinite(anchor).all() or not np.isin(depth, [1, 2, 3, 5]).all():
        raise ValueError('Invalid anchor or query depth')
    identifiers = [op['signal'] for op in operations]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError('Each operation must have a unique signal identifier')
    stages = {op['stage'] for op in operations}
    active = stages if active is None else set(active)
    if not active <= stages:
        raise ValueError('Unknown active stage')
    for op in operations:
        if op['stage'] not in active:
            continue
        if op['kind'] not in ('add', 'normalized') or op['q'] not in (1, 2, 3, 5):
            raise ValueError('Unknown operation')
        s = np.asarray(signals[op['signal']])
        if s.shape != anchor.shape or not np.isfinite(s).all():
            raise ValueError('Invalid signal shape or nonfinite values')
        if not np.isfinite(op['coefficient']):
            raise ValueError('Nonfinite parent coefficient')
    scores = np.array(anchor, dtype=np.float64, copy=True)
    history = {}
    for op in operations:
        if op['stage'] not in active:
            continue
        mask = depth == op['q']
        if mask.any():
            parent = scores[mask]
            if op['kind'] == 'normalized':
                parent = _operation_rowz(parent)
            scores[mask] = op['coefficient'] * parent + np.asarray(signals[op['signal']])[mask]
        if return_stages:
            history[op['stage']] = scores.copy()
    return (scores, history) if return_stages else scores

def rowz(x):
    x = np.asarray(x, dtype=np.float64)
    return (x - x.mean(1, keepdims=True)) / np.maximum(x.std(1, keepdims=True), 1e-12)

def predict(base, depth, raw, cosine_baseline, qown, zlogn, rules, active, return_stages=False):
    s = np.asarray(base, dtype=np.float64).copy()
    q = np.asarray(depth)
    active = set(active)
    if s.shape != (len(q), 600) or not np.isin(q, [1, 2, 3, 5]).all():
        raise ValueError('Invalid full32 axes')
    if set(raw) != active or len(active) != 32:
        raise ValueError('Require exact locked32 raw signals')
    if any((np.asarray(v).shape != s.shape or not np.isfinite(v).all() for v in raw.values())):
        raise ValueError('Signal shape/nonfinite')
    zln = np.broadcast_to(np.asarray(zlogn, dtype=float), s.shape)
    old = rowz(cosine_baseline)
    a = 0.2 * np.minimum(1, np.asarray(qown, dtype=float) / 128)
    stages = {}
    for rid, stage, rq, name, alpha, u9 in rules:
        if rid not in active:
            continue
        m = q == rq
        z = rowz(s[m])
        sig = rowz(raw[rid])
        if rid == 'context_conditioned_move_matching_q3':
            s[m] = z - 0.07 * zln[m] + alpha * sig[m]
        elif rid == 'temporal_cnn_residual_q1':
            s[m] = z + alpha * (sig - old)[m]
        elif rid == 'wide_context_vlad_gplda_q1':
            s[m] = z + a[m, None] * sig[m]
        else:
            s[m] = z + alpha * sig[m]
        if return_stages:
            stages[rid] = s.copy()
    if not np.isfinite(s).all():
        raise ValueError('Nonfinite full32 output')
    return (s, stages) if return_stages else s

def compose(root_inputs, depth, preanchor_signals, capacity_signals, later_signals, selected_raw, cosine_baseline, qown, zlogn, *, config, return_stages=False):
    root = predict_root(root_inputs, depth, config['root'])
    pre = predict_operations(root, depth, config['preanchor_operations'], preanchor_signals)
    capacity = predict_operations(pre, depth, config['capacity_operations'], capacity_signals)
    foundation = predict_operations(capacity, depth, config['later_operations'], later_signals)
    final = predict(foundation, depth, selected_raw, cosine_baseline, qown, zlogn, config['rules38'], config['active32'], return_stages)
    if return_stages:
        final, suffix = final
        stages = dict(conditional_choice_root=root, relation_residuals=pre, capacity_residuals=capacity, refinement_foundation=foundation)
        stages.update({'suffix.' + k: v for k, v in suffix.items()})
        return (final, stages)
    return final

def release_channels(refinement_auxiliary_relation, calibrated_auxiliary_counterterm):
    full = np.asarray(refinement_auxiliary_relation)
    old = np.asarray(calibrated_auxiliary_counterterm)
    if full.ndim != 2 or full.shape != old.shape or full.shape[1] != 600:
        raise ValueError('Misaligned ordered_refinement/oldcalibrated_ensemble auxiliary_relation release channels')
    if not np.isfinite(full).all() or not np.isfinite(old).all():
        raise ValueError('Nonfinite release channel')
    return dict(ordered_refinement_auxiliary_relation=full, calibrated_ensemble_auxiliary_relation_counterterm=old)
