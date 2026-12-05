"""Portable reference-only PCA/color/CE enrollment over frozen CNN logits.

Candidate labels come from ten reference games per candidate. Mathematical
functions preserve the original FP32/FP64 operation order.
"""
from __future__ import annotations
import argparse
import contextlib
import json
import os
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from .paths import resolve_path
from .temporal_cnn import file_sha256


def validate_roles(axes, game_count):
    """Read reference and query axes with ten reference games per candidate."""
    required=('candidates','question_ids','num_games','reference_rows','question_game_rows','game_color')
    if any(k not in axes for k in required):raise ValueError('Missing reference or query axes')
    candidates=np.asarray(axes['candidates']).astype(str);qids=np.asarray(axes['question_ids']).astype(str);q=np.asarray(axes['num_games']);refs=np.asarray(axes['reference_rows']);queries=np.asarray(axes['question_game_rows']);colors=np.asarray(axes['game_color']).astype(str)
    if candidates.ndim!=1 or not len(candidates) or len(set(candidates))!=len(candidates):raise ValueError('Invalid candidate order')
    if qids.ndim!=1 or len(set(qids))!=len(qids) or q.shape!=qids.shape or q.dtype.kind not in 'iu' or not np.isin(q,[1,2,3,5]).all():raise ValueError('Invalid Q1/2/3/5 question axes')
    if refs.shape!=(len(candidates),10) or refs.dtype.kind not in 'iu' or np.any(refs<0) or np.any(refs>=game_count):raise ValueError('Expected candidate-major Cx10 reference rows')
    if queries.ndim!=2 or len(queries)!=len(q) or queries.dtype.kind not in 'iu' or colors.shape!=(game_count,) or not np.isin(colors,['B','W']).all():raise ValueError('Invalid query rows or target-player colors')
    rows=[]
    for n,rr in zip(q,queries):
        if int(np.sum(rr>=0))!=n or np.any(rr[:n]<0) or np.any(rr[n:]!=-1):raise ValueError('Query rows must contain n valid games then -1 padding')
        if np.any(rr[:n]>=game_count):raise ValueError('Query game index out of range')
        rows.append(rr[:n])
    flat=np.concatenate(rows)
    if len(set(refs.ravel()))!=refs.size or len(set(flat))!=len(flat) or set(refs.ravel())&set(flat):raise ValueError('Duplicate physical game or reference/query overlap')
    return candidates,qids,q,refs,rows,colors


def question_mean(game_scores,num_games):
    q=np.asarray(num_games)
    if game_scores.ndim!=2 or len(game_scores)!=int(q.sum()):raise ValueError('Query game scores do not match Q axes')
    return np.add.reduceat(game_scores,np.r_[0,q.cumsum()[:-1]],axis=0)/q[:,None]


def normalize_question_scores(scores,family):
    if family in ('cur','native'):
        # Original standardize_rows: no implicit cast and floor1e-6.
        return (scores-scores.mean(axis=1,keepdims=True))/scores.std(axis=1,keepdims=True).clip(min=1e-6)
    scores=np.asarray(scores,dtype=np.float64)
    if family=='angular':
        sd=scores.std(1,keepdims=True)
        if np.any(sd==0):raise ValueError('Historical angular row_z is undefined on constant rows')
        return (scores-scores.mean(1,keepdims=True))/sd
    if family=='hpo':return (scores-scores.mean(1,keepdims=True))/scores.std(1,keepdims=True).clip(min=1e-12)
    raise ValueError('Unknown actual-producer score normalization family')


def score_games_with_head(values,query_colors,head,color_scale=.5,squared_weight=0.):
    features=((values-head['reference_mean'])/head['reference_scale'])@head['reference_projection']
    if squared_weight:features=append_squared_components(features,*head['square_transform'])
    sign=np.where(np.asarray(query_colors)=='B',color_scale,-color_scale).astype(np.float32)
    design=np.concatenate((features,features*sign[:,None]),axis=1)
    return ((design-head['mean'])/head['scale'])@head['weight'].T+head['bias']


def enroll_logits(values,axes,*,compact_width=128,reference_l2=.0125,reference_color_scale=.5,research_head=True):
    """Fit a candidate head on frozen logits from ten reference games per candidate."""
    values=np.asarray(values)
    if values.ndim!=2 or values.dtype!=np.float32 or not np.isfinite(values).all():raise ValueError('Expected finite FP32 old-class logits')
    if torch.get_default_dtype()!=torch.float32:raise ValueError('Historical candidate head requires Torch default FP32')
    candidates,qids,q,refs,queries,colors=validate_roles(axes,len(values));flat=np.concatenate(queries);order=np.r_[refs.ravel(),flat]
    # Keys carry known registration colors only; player/query answer is never read.
    references=[[('',str(c),str(g),str(colors[g])) for g in rr] for c,rr in zip(candidates,refs)]
    start=time.perf_counter()
    with torch.inference_mode(False),torch.enable_grad():
        games,head=score_reference_head(values[order],references,colors[flat],research_head,compact_width=compact_width,reference_l2=reference_l2,reference_color_scale=reference_color_scale,return_head=True)
    replay=score_games_with_head(values[flat],colors[flat],head,reference_color_scale)
    np.testing.assert_array_equal(games,replay)
    return dict(raw_question_scores=question_mean(games,q),game_scores=games,head=head,head_reference_rows=refs,head_reference_colors=colors[refs],
        candidates=candidates,question_ids=qids,num_games=q,receipt=dict(reference_games=int(refs.size),candidates=len(candidates),old_source_classes=values.shape[1],query_games=len(flat),R=10,compact_width=compact_width,L2=reference_l2,color_scale=reference_color_scale,reference_only_fit=True,query_truth_accessed=False,seconds=time.perf_counter()-start))


def _read_array(spec,directory,expected_game_keys=None,expected_colors=None,binding=None):
    path=resolve_path(spec['path'],directory)
    if spec.get('sha256') and file_sha256(path)!=spec['sha256']:raise ValueError('Reference input hash mismatch')
    data=np.load(path,mmap_mode='r' if path.suffix=='.npy' else None,allow_pickle=False)
    if isinstance(data,np.ndarray):
        if binding is not None:binding.update(embedded_game_keys=False,legacy_positional_contract=True)
        return data
    try:
        if any(k in data.files for k in ('truth','answers','query_labels')):raise ValueError('Query answers must not enter reference inference artifacts')
        value=data[spec.get('key','game_logits')];order=None
        if 'game_keys' in data.files:
            if expected_game_keys is None:raise ValueError('Logits contain game_keys but role axes do not; do not discard game identity')
            keys=data['game_keys'].astype(str);expected=np.asarray(expected_game_keys).astype(str)
            if len(set(keys))!=len(keys) or set(keys)!=set(expected):raise ValueError('CNN logits/role game keys do not cover the same games')
            if not np.array_equal(keys,expected):
                if not spec.get('align_game_keys',False):raise ValueError('CNN game order differs from roles; use canonical prepare-pool or explicitly enable align_game_keys')
                lookup={k:i for i,k in enumerate(keys)};order=np.array([lookup[k] for k in expected]);value=value[order]
            if binding is not None:binding.update(embedded_game_keys=True,explicit_game_key_reorder=order is not None)
            if expected_colors is not None and 'game_color' in data.files:
                colors=data['game_color'];colors=colors if order is None else colors[order];np.testing.assert_array_equal(colors,expected_colors)
        elif binding is not None:binding.update(embedded_game_keys=False,legacy_positional_contract=True)
        for key in ('checkpoint_sha256','normalization_sha256'):
            if key in spec:
                if key not in data.files or str(data[key])!=spec[key]:raise ValueError('CNN source '+key+' mismatch')
        return value
    finally:data.close()


def run_manifest(manifest,directory):
    directory=Path(directory);spec=manifest['axes'];path=resolve_path(spec['path'],directory)
    if spec.get('sha256') and file_sha256(path)!=spec['sha256']:raise ValueError('Role axis hash mismatch')
    with np.load(path,allow_pickle=False) as f:
        if any(k in f.files for k in ('truth','answers','query_labels')):raise ValueError('Separate query truth from inference role axes')
        axes={k:f[k] for k in f.files}
    torch.set_num_threads(int(manifest.get('torch_threads',2)))
    backend=manifest.get('backend',{});models={};pins={str(path):file_sha256(path)};bindings={}
    for name,source in manifest['models'].items():
        bindings[name]={};models[name]=enroll_logits(_read_array(source,directory,axes.get('game_keys'),axes.get('game_color'),bindings[name]),axes,**backend);pins[str(resolve_path(source['path'],directory))]=file_sha256(resolve_path(source['path'],directory))
    family=manifest['family']
    if family=='cur' and len(models)!=2:raise ValueError('The standard temporal readout requires both submitted Teacher CNNs')
    if family!='cur' and len(models)!=1:raise ValueError('Native/angular/HPO branch requires its one specified frozen CNN')
    # Average unnormalized question scores first; never average independently row-normalized heads.
    raw=sum(m['raw_question_scores'] for m in models.values())/len(models)
    normalized=normalize_question_scores(raw,family)
    return dict(scores=normalized,raw_scores=raw,models=models,axes={k:axes[k] for k in ('candidates','question_ids','num_games')},receipt=dict(family=family,torch_threads=torch.get_num_threads(),numpy=np.__version__,torch=torch.__version__,input_sha256=pins,game_axis_bindings=bindings,blas_environment={k:os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS')},precision='FP32 reference center/scale/design/head; FP64 scatter/eigh then FP32 projection. No artificial PCA rank reduction.',aggregation='Mean raw query-game scores per question; cur averages both raw CNN question matrices before rowZ.',historical_matrix_bit_identity_not_assumed=True,query_truth_accessed=False))


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--manifest',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--heads-out',type=Path);a=p.parse_args(argv)
    manifest=json.loads(a.manifest.read_text(encoding='utf-8'));result=run_manifest(manifest,a.manifest.parent);a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('xb') as f:np.savez(f,**result['axes'],scores=result['scores'],raw_scores=result['raw_scores'])
    if a.heads_out:
        a.heads_out.mkdir(parents=True,exist_ok=False)
        for name,m in result['models'].items():
            if Path(name).name!=name:raise ValueError('Unsafe model output name')
            np.savez(a.heads_out/(name+'_R10_head.npz'),**m['head'],candidates=m['candidates'],reference_rows=m['head_reference_rows'],reference_colors=m['head_reference_colors'])
    receipt={**result['receipt'],'models':{k:v['receipt'] for k,v in result['models'].items()}}
    a.output.with_suffix('.receipt.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8');print(json.dumps(receipt,indent=2))


def fit_head(reference, query, device, *, standardize=True, l2=0.025, reference_weights=None, solve_lbfgs=False, color_penalty=None, fit_bias=True):
    accounts, games, width = reference.shape
    flat = reference.reshape(-1, width)
    center = flat.mean(axis=0)
    scale = flat.std(axis=0).clip(min=1e-06) if standardize else np.ones(width, dtype=flat.dtype)
    x = torch.from_numpy((flat - center) / scale).to(device)
    standardized_query = (query - center) / scale
    y = torch.arange(accounts, device=device).repeat_interleave(games)
    weights = None
    if reference_weights is not None:
        if reference_weights.shape != (accounts, games) or not np.isfinite(reference_weights).all():
            raise ValueError('Invalid reference weights')
        if (reference_weights < 0).any() or not np.allclose(reference_weights.mean(axis=1), 1):
            raise ValueError('Reference weights must be nonnegative and average one per account')
        weights = torch.as_tensor(reference_weights.reshape(-1), dtype=x.dtype, device=device)
    head = torch.nn.Linear(width, accounts, device=device)
    penalty = None
    if color_penalty is not None:
        if width % 2 or color_penalty.shape != (accounts,) or (color_penalty < 1).any():
            raise ValueError('Expected one color penalty multiplier >=1 per candidate')
        penalty = torch.as_tensor(color_penalty - 1, dtype=x.dtype, device=device)
    with torch.no_grad():
        head.weight.zero_()
        head.bias.zero_()
    head.bias.requires_grad_(fit_bias)
    start = time.perf_counter()

    def objective():
        logits = head(x)
        if weights is None:
            ce = F.cross_entropy(logits, y)
        else:
            ce = (F.cross_entropy(logits, y, reduction='none') * weights).mean()
        squared = head.weight.square()
        regularizer = squared.sum()
        if penalty is not None:
            regularizer = regularizer + (penalty * squared[:, width // 2:].sum(dim=1)).sum()
        return ce + l2 * regularizer
    if solve_lbfgs:
        optimizer = torch.optim.LBFGS([parameter for parameter in head.parameters() if parameter.requires_grad], max_iter=100, line_search_fn='strong_wolfe')

        def closure():
            optimizer.zero_grad(set_to_none=True)
            loss = objective()
            loss.backward()
            return loss
        optimizer.step(closure)
    else:
        optimizer = torch.optim.AdamW(head.parameters(), lr=0.003, weight_decay=0)
        for _ in range(160):
            loss = objective()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    with torch.inference_mode():
        scores = head(torch.from_numpy(standardized_query).to(device)).cpu().numpy()
        accuracy = (head(x).argmax(axis=1) == y).float().mean().item()
        final_loss = objective().item()
    return (scores, {'seconds': time.perf_counter() - start, 'reference_top1': accuracy, 'reference_loss': final_loss}, {'weight': head.weight.detach().cpu().numpy(), 'bias': head.bias.detach().cpu().numpy(), 'mean': center, 'scale': scale})


def fit_color_head(reference, query, color_scale, *, compact=False, projection=None, support_mask=None, reference_weights=None, color_penalty=None, weighted_standardization=False, color_intercept=False, l2=0.025, compact_width=128, solve_lbfgs=False, remove_color_shift=False, fit_bias=True, score_scale_calibration=False, within_reference_whitening=False, squared_weight=0.0, weighted_pca=False):
    accounts, _, _, width = reference.shape
    if support_mask is None:
        support_mask = np.ones(reference.shape[:-1], dtype=bool)
    offset = None
    if remove_color_shift:
        counts = support_mask.sum(axis=2, keepdims=True)
        means = (reference * support_mask[..., None]).sum(axis=2) / counts
        offset = ((means[:, 1] - means[:, 0]).mean(axis=0) / 2).astype(reference.dtype)
        signed_offset = np.stack((offset, -offset))[None, :, None]
        reference = reference + signed_offset
        query = query + signed_offset
    flat = reference[support_mask]
    if weighted_standardization:
        weights = reference_weights.reshape(-1)
        center = np.average(flat, axis=0, weights=weights)
        variance = np.average(np.square(flat - center), axis=0, weights=weights)
        scale = np.sqrt(variance).clip(min=1e-06)
    else:
        center, scale = (flat.mean(axis=0), flat.std(axis=0).clip(min=1e-06))
    color = np.asarray([color_scale, -color_scale], dtype=np.float32)[None, :, None, None]
    if compact and projection is None:
        standardized = ((flat - center) / scale).astype(np.float64)
        if weighted_pca:
            weights = np.asarray(reference_weights, dtype=np.float64).reshape(-1)
            standardized -= np.average(standardized, axis=0, weights=weights)
            standardized *= np.sqrt(weights)[:, None]
        scatter = standardized.T @ standardized
        _, basis = np.linalg.eigh(scatter)
        projection = basis[:, -compact_width:].astype(np.float32)
    if within_reference_whitening:
        if projection is None:
            raise ValueError('Within-reference whitening requires a compact basis')
        counts = support_mask.sum(axis=2, keepdims=True)
        if np.any(counts < 2):
            raise ValueError('Within-reference whitening needs at least two references per color')
        values = (reference - center) / scale @ projection
        means = (values * support_mask[..., None]).sum(axis=2) / counts
        residuals = (values - means[:, :, None])[support_mask].astype(np.float64)
        scatter = residuals.T @ residuals
        eigenvalues, eigenvectors = np.linalg.eigh(scatter)
        ridge = max(float(eigenvalues.mean()), 1e-12)
        factors = (np.maximum(eigenvalues, 0) + ridge) ** (-0.5)
        factors /= np.sqrt(np.mean(factors ** 2))
        correction = eigenvectors * (0.5 + 0.5 * factors) @ eigenvectors.T
        projection = (projection @ correction).astype(np.float32)
    square_transform = None
    if squared_weight:
        if projection is None:
            raise ValueError('Squared components require a fixed projection')
        support = (flat - center) / scale @ projection
        squared = support ** 2
        square_transform = (squared.mean(axis=0), squared_weight * support.std(axis=0) / squared.std(axis=0).clip(min=1e-06))

    def design(values):
        features = (values - center) / scale
        if projection is not None:
            features = features @ projection
        if square_transform is not None:
            features = append_squared_components(features, *square_transform)
        blocks = [features, features * color]
        if color_intercept:
            blocks.append(np.broadcast_to(2 * color, (*features.shape[:-1], 1)))
        return np.concatenate(blocks, axis=-1)
    selected = design(reference)[support_mask]
    scores, timing, head = fit_head(selected.reshape(accounts, -1, selected.shape[-1]), design(query).reshape(accounts * query.shape[1] * query.shape[2], -1), torch.device('cpu'), standardize=False, reference_weights=reference_weights, color_penalty=color_penalty, l2=l2, solve_lbfgs=solve_lbfgs, fit_bias=fit_bias)
    if projection is not None:
        head['reference_projection'] = projection
    if offset is not None:
        head['reference_color_offset'] = offset
    if score_scale_calibration:
        reference_scores = (selected - head['mean']) / head['scale'] @ head['weight'].T + head['bias']
        labels = np.repeat(np.arange(accounts), len(selected) // accounts)
        non_target = labels[:, None] != np.arange(accounts)[None, :]
        background = np.where(non_target, reference_scores, 0)
        count = non_target.sum(axis=0)
        background_mean = background.sum(axis=0) / count
        variance = np.maximum(np.square(background).sum(axis=0) / count - np.square(background_mean), 1e-10)
        scale_factor = (np.median(variance) / variance).astype(np.float32) ** 0.25
        scores = scores * scale_factor
        head['score_scale_factor'] = scale_factor
    head.update(reference_mean=center, reference_scale=scale)
    if square_transform is not None:
        head['square_transform'] = square_transform
    return (scores, timing, head)


def append_squared_components(values, center, scale):
    return np.concatenate((values, (values ** 2 - center) * scale), axis=-1)


def score_reference_head(values, references, query_colors, research_head, compact_width=128, projection=None, *, reference_l2=None, reference_color_scale=0.5, squared_weight=0.0, weighted_pca=False, return_head=False):
    accounts = len(references)
    dimensions = values.shape[-1]
    reference_games = len(references[0])
    if reference_games == 0 or any((len(candidate) != reference_games for candidate in references)):
        raise ValueError('Expected the same positive number of reference games per candidate')
    ref = np.zeros((accounts, 2, reference_games, dimensions), dtype=np.float32)
    mask = np.zeros((accounts, 2, reference_games), dtype=bool)
    for i, candidate in enumerate(references):
        for color, letter in enumerate(('B', 'W')):
            chosen = [index for index, key in enumerate(candidate) if key[3] == letter]
            ref[i, color, :len(chosen)] = values[reference_games * i + np.asarray(chosen, dtype=int)]
            mask[i, color, :len(chosen)] = True
    counts = mask.sum(axis=2, keepdims=True)
    color_mass = reference_games / (counts > 0).sum(axis=1, keepdims=True)
    weights = np.broadcast_to(color_mass / counts.clip(min=1), mask.shape)[mask].reshape(accounts, reference_games)
    l2 = reference_l2 if reference_l2 is not None else 0.0125 if research_head else 0.025
    _, _, head = fit_color_head(ref, np.zeros((accounts, 2, 1, dimensions), dtype=np.float32), reference_color_scale, compact=True, support_mask=mask, reference_weights=weights.astype(np.float32), l2=l2, solve_lbfgs=research_head, compact_width=compact_width, projection=projection, squared_weight=squared_weight, weighted_pca=weighted_pca)
    game_vectors = (values[accounts * reference_games:] - head['reference_mean']) / head['reference_scale']
    features = game_vectors @ head['reference_projection']
    if squared_weight:
        features = append_squared_components(features, *head['square_transform'])
    sign = np.where(query_colors == 'B', reference_color_scale, -reference_color_scale).astype(np.float32)
    design = np.concatenate((features, features * sign[:, None]), axis=1)
    scores = (design - head['mean']) / head['scale'] @ head['weight'].T + head['bias']
    return (scores, head) if return_head else scores


if __name__=='__main__':main()
