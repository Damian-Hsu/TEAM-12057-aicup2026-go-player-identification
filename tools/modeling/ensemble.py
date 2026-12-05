"""Frozen final ensemble arithmetic and capacity-constrained Top-5 ranking."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from .ordered_refinement import predict as full32
def rowz(values):
    values = np.asarray(values, dtype=np.float64)
    return (values - values.mean(1, keepdims=True)) / values.std(1, keepdims=True).clip(1e-12)

def upstream(a: dict, q, aux, hs, bf_delta):
    s29 = rowz(rowz((a['standard_temporal'] + (a['temporal_cosine_a'] + a['temporal_cosine_b']) / 2) / 2 + aux) + a['evidence_ensemble']) + 0.125 * rowz(hs) + 0.125 * rowz(a['rank_density'])
    q5 = q == 5
    s29[q5] = (rowz(rowz((a['standard_temporal'] + a['temporal_deep50']) / 2 + aux) + a['evidence_ensemble']) + 0.125 * rowz(hs))[q5]
    s32 = s29 + bf_delta
    s34 = rowz(s32) - 0.07 * a['reference_length_logz'][None, :] + 0.2 * rowz(a['context_match'])
    s35 = s34.copy()
    m = q == 1
    s35[m] = rowz(s34[m]) + 0.5 * (rowz(a['temporal_tuned_a'])[m] - rowz(a['temporal_cosine_a'])[m])
    m = q == 2
    s35[m] = rowz(s34[m]) + 0.06 * rowz(a['temporal_tuned_b'])[m]
    return {'base_ensemble': s29, 'bayes_corrected_ensemble': s32, 'length_corrected_ensemble': s34, 'calibrated_ensemble': s35}

def cap2(scores):
    s = np.asarray(scores, dtype=np.float64)
    if s.ndim != 2 or s.shape[1] < 5 or (not np.isfinite(s).all()):
        raise ValueError('Invalid complete score matrix')
    n, c = s.shape
    if n > 2 * c:
        raise ValueError('Insufficient candidate Top1 capacity')
    weights = np.exp(-np.arange(5, dtype=np.float64))
    order = np.argsort(-s, axis=1, kind='stable')
    top = order[:, :5]
    values = np.take_along_axis(s, top, axis=1)
    objective = s + (values[:, :4] * weights[1:]).sum(1)[:, None]
    for rank in range(4):
        tail = np.delete(values, rank, axis=1)
        objective[np.arange(n), top[:, rank]] = values[:, rank] + tail @ weights[1:]
    rows, slots = linear_sum_assignment(np.repeat(objective, 2, axis=1), maximize=True)
    np.testing.assert_array_equal(rows, np.arange(n))
    first = slots // 2
    output = np.stack([np.r_[first[i], order[i][order[i] != first[i]][:4]] for i in range(n)])
    if np.bincount(first, minlength=c).max() > 2:
        raise AssertionError('Cap2 solver violated capacity')
    optimum = float(objective[np.arange(n), first].sum())
    literal = float((np.take_along_axis(s, output, axis=1) * weights).sum())
    if abs(optimum - literal) >= 1e-08:
        raise AssertionError('Forced-first objective differs from literal weighted Top5')
    return (output, {'cap_only_Top1': 2, 'weighted_score_objective': optimum, 'raw_Top1_changed': int(np.sum(first != order[:, 0])), 'ordered_Top5_changed': int(np.any(output != top, axis=1).sum())})

def combine_pool(a: dict, axes: dict, config: dict):
    shape = (len(axes['question_ids']), len(axes['candidates']))
    vectors = {'reference_length_logz', 'query_target_moves', 'refinement_reference_length_logz'}
    for key, value in a.items():
        if key in vectors:
            expected = (shape[0],) if key == 'query_target_moves' else (shape[1],)
        else:
            expected = shape
        if np.asarray(value).shape != expected or not np.isfinite(value).all():
            raise ValueError(f'Invalid constituent {key}: expected {expected}')
    q = axes['num_games']
    np.testing.assert_array_equal(a['refinement_cosine_baseline'], a['temporal_cosine_a'])
    np.testing.assert_array_equal(a['refinement_reference_length_logz'], a['reference_length_logz'])
    aux = 0.25 * rowz(a['reference_embedding']) + 0.125 * a['reference_move_match'].astype(float)
    if 'aux_exact' in a:
        np.testing.assert_array_equal(aux, a['aux_exact'])
        aux = a['aux_exact']
    if config['bf_mode'] == 'historical_subtraction':
        bf_delta = a['bf_bayes_corrected_ensemble_exact'] - a['native_base_ensemble_exact']
    elif config['bf_mode'] == 'constituent_scores':
        bf_delta = np.zeros(shape, dtype=float)
        for depth, coefficient, name in [(1, 0.425, 'bf_sqrt_surprisal'), (2, 0.375, 'bf_sqrt_surprisal'), (3, 0.225, 'bf_ply80')]:
            bf_delta[q == depth] = coefficient * rowz(a[name])[q == depth]
    else:
        raise ValueError('Unknown BF input mode')
    keep = upstream(a, q, aux, a['relation_main'], bf_delta)
    dropped_aux = aux - 0.25 * rowz(a['reference_embedding'])
    dropped = upstream(a, q, dropped_aux, a['relation_main'], bf_delta)
    counterterm_rebuilt = upstream(a, q, aux, a['relation_auxiliary'], bf_delta)['calibrated_ensemble']
    counterterm = counterterm_rebuilt
    if config['counterterm_mode'] == 'exact_archived_intermediate':
        counterterm = a['auxiliary_relation_counterterm_exact']
        error = float(abs(counterterm - counterterm_rebuilt).max())
        if error >= 1e-11:
            raise ValueError(f'auxiliary_relation counterterm reconstruction gate failed: {error}')
    elif config['counterterm_mode'] == 'recomputed':
        error = 0.0
    else:
        raise ValueError('Unknown counterterm mode')
    full, suffix_stages = full32(a['refinement_foundation'], q, {rid: a[rid] for rid in config['active32']}, a['refinement_cosine_baseline'], a['query_target_moves'], a['refinement_reference_length_logz'], config['rules'], config['active32'], True)
    innovation = 0.2 * (rowz(full) - rowz(counterterm))
    embedding_retained = keep['calibrated_ensemble'] + innovation
    final_scores = dropped['calibrated_ensemble'] + innovation
    keep_top, keep_receipt = cap2(embedding_retained)
    drop_top, drop_receipt = cap2(final_scores)
    stages = {**{'keep_' + k: v for k, v in keep.items()}, **{'drop_' + k: v for k, v in dropped.items()}, **{'ordered_refinement_' + k: v for k, v in suffix_stages.items()}, 'ordered_refinement': full, 'auxiliary_relation_counterterm_recomputed': counterterm_rebuilt, 'auxiliary_relation_counterterm_used': counterterm, 'innovation': innovation, 'embedding_retained_ensemble': embedding_retained, 'final_ensemble': final_scores}
    return {'axes': axes, 'stages': stages, 'embedding_retained_ensemble_top5': keep_top, 'top5': drop_top, 'receipt': {'embedding_retained_ensemble_cap2': keep_receipt, 'final_ensemble_cap2': drop_receipt, 'counterterm_max_reconstruction_error': error, 'ordered_refinement_foundation_generated_here': False, 'selected_suffix_rules_recomputed': 32}}
