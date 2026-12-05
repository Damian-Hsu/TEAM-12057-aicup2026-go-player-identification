"""Rebuild the shared support correction on A/B reference-only folds."""

import argparse
import hashlib
import json
from pathlib import Path

from filelock import FileLock
import numpy as np
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits
import torch

from .. import PROJECT_ROOT
from ..features.index import file_sha256
from ..inference.artifacts import publishing_directory
from ..modeling.latent_geometry import objective
from ..modeling.residual_heads import rowz
from ..modeling import support_geometry as support
from ..progress import track
from ..storage import require_capacity
from .asset_registries import FROZEN_POLICY, candidate_records
from .source_support_inputs import bind, digest_rows, input_pins, reference_logits

NAME = 'source_support_corrector'
OUTPUT = Path('models/retrained/frozen_library') / NAME
SCHEMA = 'frozen-source-support-corrector.v1'
MODEL = 'support_corrector.npz'


def fold_slots(pool, candidates, slots, seed):
    """Assign each original reference to one held-out fold using its historical alias."""
    aliases = (f'{pool}_c{i:03d}' for i in range(candidates))
    return np.stack([np.random.default_rng(int.from_bytes(
        hashlib.sha256(f'{seed}|{pool}|{alias}'.encode()).digest()[:8], 'little'
    )).permutation(slots) for alias in aliases])


def fit_fold(reference, colors, held, held_colors, width):
    """Fit one R9 PCA and balanced weighted CE head, then score only withheld games."""
    candidates, slots, _ = reference.shape
    orders = [np.r_[np.flatnonzero(row == 'B'), np.flatnonzero(row == 'W')] for row in colors]
    packed = reference[np.arange(candidates)[:, None], orders].reshape(candidates * slots, -1)
    mean = packed.mean(axis=0)
    scale = packed.std(axis=0).clip(min=1e-6)
    standardized = ((packed - mean) / scale).astype(np.float64)
    _, basis = np.linalg.eigh(standardized.T @ standardized)
    projection = basis[:, -width:].astype(np.float32)
    rz = ((reference - mean) / scale) @ projection
    qz = ((held - mean) / scale) @ projection
    rows, weights = [], []
    for p, order in enumerate(orders):
        shades = colors[p, order]
        counts = np.array([np.count_nonzero(shades == color) for color in shades])
        weights.extend(slots / (len(set(shades)) * counts))
        rows.append(support.design(rz[p, order].astype(float), shades))
    x = np.concatenate(rows)
    center = x.mean(axis=0)
    x -= center
    d = x.shape[1]
    selection = minimize(objective, np.zeros(d*candidates+candidates),
        args=(x, np.repeat(np.arange(candidates), slots), np.array(weights), candidates),
        jac=True, method='L-BFGS-B', options=dict(maxiter=100, ftol=1e-9, gtol=1e-7, maxls=30, maxcor=100))
    matrix = selection.x[:d*candidates].reshape(d, candidates)
    bias = selection.x[d*candidates:]
    scores = (support.design(qz.astype(float), held_colors) - center) @ matrix + bias
    return support.geometry(rz, colors, qz, held_colors), rowz(scores), int(selection.nit)


def crossfit(pool, raw, colors, cfg):
    """Generate per-fold FP32 geometry and FP64 offsets from the newly computed logits."""
    candidates, slots = colors.shape
    held = fold_slots(pool, candidates, slots, cfg['seed'])
    features = np.empty((slots*candidates, candidates, len(support.FEATURES)), np.float32)
    base = np.empty(features.shape[:2], np.float64)
    players = np.arange(candidates)
    iterations = []
    for j in track(range(slots), desc=f'{pool} cross-fit reference folds', unit='fold'):
        fold = held[:, j]
        refs = np.stack([np.delete(np.arange(slots), i) for i in fold])
        keep = (players[:, None], refs)
        test = (players, fold)
        dest = slice(j*candidates, (j+1)*candidates)
        features[dest], base[dest], count = fit_fold(
            raw[keep], colors[keep], raw[test], colors[test], cfg['compact_width'])
        iterations.append(count)
    return features, base, dict(folds=slots, reference_games=candidates*slots, lbfgs_iterations=iterations,
        held_slots_sha256=digest_rows(held.tolist()), reference_logits_sha256=hashlib.sha256(raw).hexdigest())


def scale_for_offsets(base, labels):
    """Fit the common temperature by the original positive derivative search."""
    def derivative(scale):
        logits = scale * base
        weights = np.exp(logits - logits.max(axis=1, keepdims=True))
        weights /= weights.sum(axis=1, keepdims=True)
        return np.mean((weights*base).sum(axis=1) - base[np.arange(len(labels)), labels])

    lo, hi = 1e-6, 1.
    if derivative(lo) >= 0:
        return lo
    while derivative(hi) < 0 and hi < 1024:
        hi *= 2
    if derivative(hi) < 0:
        return hi
    for _ in range(64):
        mid = (lo+hi)/2
        if derivative(mid) < 0:
            lo = mid
        else:
            hi = mid
    return (lo+hi)/2


def fit_model(data, cfg):
    """Select one common epoch on held-out reference players, then refit from initialization."""
    seed, n = cfg['seed'], cfg['candidates_per_pool']
    slots, train = cfg['reference_games_per_candidate'], cfg['training_candidates_per_pool']
    players = np.random.default_rng(seed).permutation(n)
    cols, held = np.sort(players[:train]), np.sort(players[train:])
    train_rows = np.concatenate([j*n+cols for j in range(slots)])
    held_rows = np.concatenate([j*n+held for j in range(slots)])
    mapper = np.full(n, -1, dtype=int)
    mapper[cols] = np.arange(train)
    all_cols = np.arange(n)
    total = np.zeros(len(support.FEATURES))
    square = np.zeros_like(total)
    for features, _ in data.values():
        for chunk in np.array_split(train_rows, 40):
            x = np.asarray(features[chunk][:, cols], dtype=float).reshape(-1, len(total))
            total += x.sum(axis=0)
            square += (x*x).sum(axis=0)
    pairs = len(train_rows)*train*len(data)
    mean = total/pairs
    std = np.sqrt(np.maximum(square/pairs-mean**2, 0)).clip(min=1e-6)
    base = np.concatenate([scores[train_rows][:, cols] for _, scores in data.values()])
    labels = np.tile(mapper[train_rows % n], len(data))
    scale = scale_for_offsets(base, labels)
    del base

    def batch(pool, rows, columns):
        features, scores = data[pool]
        x = np.asarray(features[rows][:, columns], dtype=float)
        return np.clip((x-mean)/std, -8, 8), scores[rows][:, columns]

    def evaluate(theta):
        metrics = {}
        for pool in data:
            utility = ce = 0.
            for rows in np.array_split(held_rows, 38):
                x, offset = batch(pool, rows, all_cols)
                y = rows % n
                score = offset + support.correction(theta, x)
                target = score[np.arange(len(rows)), y]
                rank = 1+((score > target[:, None])
                          | ((score == target[:, None]) & (all_cols[None] < y[:, None]))).sum(axis=1)
                utility += float((np.exp(-np.minimum(rank-1, 100))*(rank <= 5)).sum())
                logits = scale*score
                maximum = logits.max(axis=1)
                ce += float((maximum + np.log(np.exp(logits-maximum[:, None]).sum(axis=1))
                             - logits[np.arange(len(rows)), y]).sum())
            metrics[pool] = dict(utility_pct=100*utility/len(held_rows), cross_entropy=ce/len(held_rows))
        return metrics

    def run(epochs, rows, columns, remap, points):
        rng = np.random.default_rng(seed)
        theta = support.initial(seed=seed)
        m = np.zeros_like(theta)
        v = np.zeros_like(theta)
        step = 0
        batch_size = cfg['adam_batch_size']
        reports = {0: evaluate(theta)} if 0 in points else {}
        for epoch in track(range(1, epochs+1), desc='Support corrector fit', unit='epoch'):
            schedule = []
            for pool in data:
                shuffled = rng.permutation(rows)
                schedule.extend((pool, shuffled[i:i+batch_size]) for i in range(0, len(rows), batch_size))
            for index in rng.permutation(len(schedule)):
                pool, selected = schedule[index]
                x, scores = batch(pool, selected, columns)
                _, gradient = support.loss_gradient(theta, x, scores, remap[selected % n], scale)
                step += 1
                m = .9*m + .1*gradient
                v = .999*v + .001*gradient**2
                theta -= cfg['adam_lr']*(m/(1-.9**step))/(np.sqrt(v/(1-.999**step))+1e-8)
            if epoch in points:
                reports[epoch] = evaluate(theta)
        return theta, reports

    points = cfg['checkpoints']
    _, results = run(max(points), train_rows, cols, mapper, points)
    selected = max(points, key=lambda k: (
        np.mean([r['utility_pct'] for r in results[k].values()]),
        -np.mean([r['cross_entropy'] for r in results[k].values()]), -k))
    theta, _ = run(selected, np.arange(n*slots), all_cols, all_cols, ())
    model = dict(theta=theta, feature_mean=mean, feature_std=std, positive_scale=scale, selected_epoch=selected,
        feature_names=np.array(support.FEATURES), epsilon=support.EPSILON, seed=seed,
        hidden=16, parameter_count=len(theta))
    return model, dict(selected_epoch=selected, reference_only_validation=results, normalization_pairs=pairs)


def preflight(root=PROJECT_ROOT):
    """Report the original reference inputs and missing rebuilt dependencies without CUDA."""
    root = Path(root).resolve()
    cfg, galleries = bind(root)
    records = candidate_records(FROZEN_POLICY, root=root)
    missing = [name for name in cfg['dependencies'] if name not in records]
    return dict(ready=not missing, missing=missing, asset_name=NAME,
        reference_games={pool: len(rows) for pool, rows in galleries.items()}, official_queries_used=False)


def _code(root):
    return {name: file_sha256(root / name) for name in (
        'tools/training/source_support_corrector.py', 'tools/training/source_support_inputs.py',
        'tools/modeling/support_geometry.py', 'tools/modeling/latent_geometry.py',
        'tools/modeling/temporal_cnn.py', 'tools/modeling/temporal_inference.py',
        'tools/modeling/indexed_bank.py', 'tools/modeling/residual_heads.py')}


def audit_inputs(manifest, *, root=PROJECT_ROOT):
    """Check the published model against the original gallery and its rebuilt inputs."""
    root = Path(root).resolve()
    source = json.loads(manifest.read_bytes())
    cfg, galleries = bind(root)
    expected = input_pins(root, cfg, galleries)
    output = OUTPUT / MODEL
    if (manifest != root/OUTPUT/'source_manifest.json' or source['schema'] != SCHEMA
            or source['asset_name'] != NAME or source['data_origin'] != FROZEN_POLICY
            or source['inputs'] != expected or source['code'] != _code(root)
            or source['model_path'] != output.as_posix() or source['output_sha256'] != file_sha256(root/output)):
        raise ValueError('Support corrector source or selected weights differ')
    return dict(source, passed=True)


def rebuild(root=PROJECT_ROOT):
    """Fit and publish the original two-gallery procedure using rebuilt CNN outputs."""
    from .registry import register

    root = Path(root).resolve()
    target = root / OUTPUT
    target.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(target)+'.rebuild.lock', timeout=0):
        if not target.exists():
            cfg, galleries = bind(root)
            pins = input_pins(root, cfg, galleries)
            print('Verified rebuilt cosine weights and both historical A/B reference galleries.', flush=True)
            require_capacity(root/'_features', 2**20, reserve_gib=12, margin_gib=.25)
            torch.set_num_threads(cfg['blas_threads'])
            torch.backends.cuda.matmul.allow_tf32 = False
            with threadpool_limits(cfg['blas_threads']), publishing_directory(target) as work:
                work.mkdir()
                data = {}
                folds = {}
                for pool, logits, colors in reference_logits(root, cfg, galleries, pins):
                    print(f'{pool}: completed {logits.shape[0]*logits.shape[1]:,} reference-only forwards.', flush=True)
                    features, base, folds[pool] = crossfit(pool, logits, colors, cfg)
                    data[pool] = features, base
                    print(f'{pool}: completed {folds[pool]["folds"]} reference folds.', flush=True)
                model, training = fit_model(data, cfg)
                model_file = work / MODEL
                np.savez_compressed(model_file, **model)
                source = dict(schema=SCHEMA, asset_name=NAME, data_origin=FROZEN_POLICY, model_path=(OUTPUT/MODEL).as_posix(),
                    output_sha256=file_sha256(model_file), code=_code(root), inputs=pins, crossfit=folds, training=training,
                    runtime=dict(torch=str(torch.__version__), numpy=str(np.__version__), device=cfg['device'],
                        gpu=torch.cuda.get_device_name(cfg['device']), cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version()),
                    reference_only_fit=True, true_query_logits_or_answers_read=False)
                manifest = work/'source_manifest.json'
                manifest.write_text(json.dumps(source, indent=2)+'\n', encoding='utf8')
                receipt = dict(asset_name=NAME, passed=True, complete=True, acceptance_eligible=True,
                    data_origin=FROZEN_POLICY, data_policy=FROZEN_POLICY, historical_checkpoints_loaded=False,
                    historical_statistics_loaded=False, historical_feature_values_read=True, fresh_sgf_extraction=False,
                    source_selection_verified=True, full_input_provenance_bound=True,
                    source_manifest=(OUTPUT/manifest.name).as_posix(), source_manifest_sha256=file_sha256(manifest),
                    output_sha256=source['output_sha256'], selected_epoch=training['selected_epoch'])
                (work/'receipt.json').write_text(json.dumps(receipt, indent=2)+'\n', encoding='utf8')
        register(NAME, OUTPUT/MODEL, OUTPUT/'receipt.json', root=root, data_policy=FROZEN_POLICY)
    return target


def main():
    """Report prerequisites or run the complete reference-only rebuild."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    print(rebuild() if args.execute else json.dumps(preflight(), indent=2))


if __name__ == '__main__':
    main()
