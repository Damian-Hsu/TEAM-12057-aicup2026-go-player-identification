"""Fit two original-source Bayesian readouts over the rebuilt relation model."""

import argparse
from collections import defaultdict
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path

from filelock import FileLock
import numpy as np
from threadpoolctl import threadpool_limits
import torch
from torch.nn import functional as F

from .. import PROJECT_ROOT
from ..features.extract import FeatureReader
from ..features.index import file_sha256
from ..modeling.bayes_factors import reference_fit_scores
from ..modeling.game_bayes import game_fit
from ..modeling.residual_heads import rowz as weighted_rowz
from ..storage import require_capacity
from .acceptance import validate_record
from .asset_registries import FROZEN_POLICY, candidate_records
from .portability import project_path
from .source_quality_workflow import EXTRACTOR, _write
from .source_residual_bayes import source_panel
from .source_residual_relation import DEPENDENCIES, OUTPUT as PAIRS, rebuild as rebuild_pairs


BASELINE = 'later6::whitened_choice_linear_readouts::BF_baseline_s50_coefficients'
GLOBAL = 'later6::color_gate_heads::original_global_s10_coefficients'
SCHEMA = 'source-original-linear-heads.v1'
OUTPUT = Path('models/retrained/frozen_library/source_original_linear_heads')
SOURCE_INPUTS = Path('_features/recovery/source_original_linear_heads')
INPUT_SCHEMA = 'source-original-linear-head-inputs.v1'
SETTINGS = {
    BASELINE: dict(step=50, channels=6, active=[0], inputs=['uniform'], gate_l2=0, memory_fraction=.3,
                   original_trainer_sha256='9e794ca85087a4a357c01aa8a4309b294edcdc56a8838c8ce7d1aa774ae579bf'),
    GLOBAL: dict(step=10, channels=4, active=[0, 1], inputs=['uniform_anchored', 'game'], gate_l2=.01, memory_fraction=.25,
                 original_trainer_sha256='0686c01ae1ab750b177393874166d6901fdf77f9681932bd549df1f4315a5802'),
}
ORIGINAL_FEATURE_PRODUCERS = dict(
    per_move_bayes='a3e41222a83bdeb7e7ba87572dfc1ae62c741737668c95aa2ac78a08d6a15de9',
    per_game_bayes='723fd21b3c7a41a3903ef6b35ae507a5292b06c41df5158b244c7b974ee96748',
    whitened_choice_inputs='7b95ba3bdfe931ef533e6269f18ea52b6f0c2cfb8dd9871d6d8f2a1df4c57589',
    global_choice_inputs='183ac5fa53733b81e95bf1f1fdbcd01d3a33686095bbb16437202686f3ba970b',
)
CODE_PATHS = (
    'tools/training/source_linear_heads.py', 'tools/training/source_residual_bayes.py',
    'tools/modeling/bayes_factors.py', 'tools/modeling/game_bayes.py',
    'tools/modeling/residual_heads.py', 'tools/features/extract.py', 'tools/features/index.py',
)


def source_rowz(values):
    """Normalize each question across its complete source candidate axis."""
    values = np.asarray(values, dtype=np.float64)
    scale = values.std(1, keepdims=True)
    return np.divide(values-values.mean(1, keepdims=True), scale,
                     out=np.zeros_like(values), where=scale>1e-14)


def source_arrays(root, panel):
    """Build uniform per-move BF and ply-weighted per-game BF from the 250-player panel."""
    _, rows, fields, candidates, refs, queries = panel
    colours = np.array([row['color'] for row in rows])
    if not np.all((colours[refs]=='B').sum(1)==5):
        raise ValueError('Original source references require five games of each color')
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[row['path']].append(i)
    counts = np.array([row['n_rows'] for row in rows], dtype=np.float64)
    sums = np.empty((len(rows),384), dtype=np.float64)
    anchored_sums = np.empty_like(sums)
    weighted_sums = np.empty_like(sums)
    mass = np.empty(len(rows), dtype=np.float64)
    gram = np.zeros((384,384), dtype=np.float64)
    anchored_gram = np.zeros_like(gram)
    reference = np.zeros(len(rows), dtype=bool)
    reference[refs.ravel()] = True
    with threadpool_limits(limits=4, user_api='blas'):
        with closing(FeatureReader(EXTRACTOR, root/'_features', read_only=True, mmap_stored=True)) as reader:
            first = rows[refs[0, 0]]
            key = (first['game_id'], first['color'])
            anchor = reader.get([key], ['policy_centered384'])[0]['policy_centered384'][0].astype(np.float64)
            for _, indices in sorted(groups.items()):
                keys = [(rows[i]['game_id'], rows[i]['color']) for i in indices]
                blocks = reader.get(keys, ['policy_centered384'])
                reference_parts = []
                for i, block in zip(indices, blocks, strict=True):
                    turns = block['turns']
                    centered = block['policy_centered384']
                    if (turns.dtype!=np.dtype('<i4') or centered.dtype!=np.float16
                            or hashlib.sha256(turns.tobytes()).hexdigest()!=fields[i]['own_turns_sha256']):
                        raise ValueError('Source Bayesian feature storage or SGF plies differ')
                    values = centered.astype(np.float64)
                    weights = np.exp(-turns.astype(np.float64)/150)
                    sums[i] = values.sum(0)
                    anchored = values-anchor
                    anchored_sums[i] = anchored.sum(0)
                    mass[i] = weights.sum()
                    weighted_sums[i] = weights @ values
                    if reference[i]:
                        gram += values.T @ values
                        reference_parts.append(anchored)
                if reference_parts:
                    joined = np.concatenate(reference_parts)
                    anchored_gram += joined.T @ joined
        uniform = weighted_rowz(reference_fit_scores(sums, counts, gram, colours, refs, queries))
    with threadpool_limits(limits=2, user_api='blas'):
        uniform_anchored = reference_fit_scores(anchored_sums, counts, anchored_gram, colours, refs, queries)
        game, _, _ = game_fit(weighted_sums, mass, colours, refs, queries)
    query_rows = np.stack([np.pad(q, (0,5-len(q)), constant_values=-1) for q in queries])
    return dict(candidates=candidates, depth=np.array([len(q) for q in queries]), refs=refs, queries=query_rows,
                original_game_keys=np.array([field['original_game_key'] for field in fields]),
                uniform=source_rowz(uniform).astype(np.float32),
                uniform_anchored=source_rowz(uniform_anchored).astype(np.float32),
                game=source_rowz(game).astype(np.float32))


def _code(root):
    return {path:file_sha256(root/path) for path in CODE_PATHS}


def _auth_source(root, source):
    path = project_path(SOURCE_INPUTS/'features.npz', root=root)
    receipt = json.loads(project_path(SOURCE_INPUTS/'receipt.json', root=root).read_bytes())
    if receipt!=dict(schema=INPUT_SCHEMA, source=source, code=_code(root),
                     original_feature_producers=ORIGINAL_FEATURE_PRODUCERS, output_sha256=file_sha256(path)):
        raise ValueError('The bounded Bayesian source fit no longer matches its panel')
    return path, receipt


def prepare(*, root=PROJECT_ROOT):
    """Publish the two source-only evidence arrays independently of GPU training."""
    root = Path(root).resolve()
    panel = source_panel(root)
    out = project_path(SOURCE_INPUTS, root=root, must_exist=False)
    pending = out.with_suffix('.pending')
    with FileLock(str(out)+'.lock', timeout=0):
        if not out.exists():
            require_capacity(root/'_features', 4*2**20, reserve_gib=12, margin_gib=1)
            arrays = source_arrays(root, panel)
            pending.mkdir()
            with (pending/'features.npz').open('xb') as handle:
                np.savez(handle, **arrays)
                handle.flush()
                os.fsync(handle.fileno())
            _write(pending/'receipt.json', dict(schema=INPUT_SCHEMA, source=panel[0], code=_code(root),
                                                 original_feature_producers=ORIGINAL_FEATURE_PRODUCERS,
                                                 output_sha256=file_sha256(pending/'features.npz')))
            pending.rename(out)
        return _auth_source(root, panel[0])


def _native_inputs(root, source):
    records = candidate_records(FROZEN_POLICY, root=root)
    dependencies = {name:records[name] for name in DEPENDENCIES}
    for name, record in dependencies.items():
        validate_record(name, record, root=root, data_policy=FROZEN_POLICY)
    receipt_path = project_path(PAIRS/'receipt.json', root=root)
    receipt = json.loads(receipt_path.read_bytes())
    native_path = project_path(PAIRS/'native_scores.npy', root=root)
    if (receipt['schema']!='source-residual-relation.v1' or receipt['source']!=source
            or receipt['dependencies']!=dependencies or receipt['forward_precision']!='bf16'
            or receipt['historical_checkpoints_loaded'] or receipt['outputs'][native_path.name]!=file_sha256(native_path)):
        raise ValueError('Native relation scores must be regenerated from the newly published model on the source panel')
    return native_path, dict(dependencies=dependencies, receipt_sha256=file_sha256(receipt_path),
                             native_sha256=receipt['outputs'][native_path.name])


def fit(name, base, *features, device='cuda:0'):
    """Run original full-batch FP32 Adam to the chosen update and export effective weights."""
    cfg = SETTINGS[name]
    base = torch.as_tensor(base, dtype=torch.float32, device=device)
    widths = cfg['channels']
    if name==BASELINE:
        values = torch.zeros((*base.shape, widths), dtype=torch.float32, device=device)
        values[..., 0] = torch.as_tensor(features[0], dtype=torch.float32, device=device)
    else:
        values = torch.as_tensor(np.stack(features, axis=-1), dtype=torch.float32, device=device)
        gate = torch.zeros_like(base)
    target = torch.arange(base.shape[1], device=device).repeat(base.shape[0]//base.shape[1])
    weights = torch.nn.Parameter(torch.tensor([.741177]+[0.]*(widths-1), dtype=torch.float32, device=device))
    log_scale = torch.nn.Parameter(torch.tensor(np.log(2.64373756), dtype=torch.float32, device=device))
    active = torch.zeros_like(weights)
    active[cfg['active']] = 1
    optimizer = torch.optim.Adam([weights, log_scale], lr=.01)
    for _ in range(cfg['step']):
        optimizer.zero_grad(set_to_none=True)
        effective = weights*active
        if name==GLOBAL:
            scores = base+(values*effective[:2]).sum(-1)+gate*(values*effective[2:]).sum(-1)
            ce = F.cross_entropy(log_scale.exp().clamp(1,30)*scores, target)
            loss = ce+cfg['gate_l2']*effective[2:].square().sum()
        else:
            scores = base+(values*effective).sum(-1)
            loss = F.cross_entropy(log_scale.exp().clamp(1,30)*scores, target)
        loss.backward()
        optimizer.step()
    return dict(weights=(weights*active).detach().cpu().tolist())


def preflight(name, *, root=PROJECT_ROOT):
    """Report the original selection and any unpublished relation prerequisite."""
    records = candidate_records(FROZEN_POLICY, root=root)
    missing = [key for key in DEPENDENCIES if key not in records]
    return dict(asset_name=name, ready=not missing, missing_assets=missing, selection=SETTINGS[name],
                device='cuda', precision='float32', source_views=3750, source_questions=1000,
                source_candidates=250, source_features_prepared=(root/SOURCE_INPUTS/'receipt.json').is_file())


def _artifact_directory(name):
    return OUTPUT/name.split('::')[-1]


def rebuild(name, *, root=PROJECT_ROOT):
    """Fit and register the selected coefficients from the frozen library and new native offset."""
    from .registry import register

    root = Path(root).resolve()
    report = preflight(name, root=root)
    if report['missing_assets']:
        raise FileNotFoundError('Publish the relation prerequisites: '+', '.join(report['missing_assets']))
    directory = _artifact_directory(name)
    out = project_path(directory, root=root, must_exist=False)
    out.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(out)+'.lock', timeout=0):
        if not out.exists():
            source_path, source = prepare(root=root)
            if not (root/PAIRS/'receipt.json').exists():
                rebuild_pairs(root)
            native_path, relation = _native_inputs(root, source['source'])
            require_capacity(root/'_features', 2**20, reserve_gib=12, margin_gib=1)
            torch.set_num_threads(2)
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.cuda.set_per_process_memory_fraction(SETTINGS[name]['memory_fraction'], 0)
            with np.load(source_path, allow_pickle=False) as arrays:
                base = source_rowz(np.load(native_path, allow_pickle=False)).astype(np.float32)
                weights = fit(name, base, *(arrays[key] for key in SETTINGS[name]['inputs']))
            pending = out.with_suffix('.pending')
            pending.mkdir()
            target = pending/'coefficients.json'
            _write(target, weights)
            manifest = pending/'source_manifest.json'
            _write(manifest, dict(schema=SCHEMA, asset_name=name, data_origin=FROZEN_POLICY, source=source,
                                  relation=relation, recipe=SETTINGS[name], code=_code(root),
                                  runtime=dict(gpu=torch.cuda.get_device_name(0), torch=str(torch.__version__),
                                               device='cuda', precision='float32', matmul_allow_tf32=False),
                                  output_sha256=file_sha256(target)))
            step = SETTINGS[name]['step']
            _write(pending/'receipt.json', dict(
                asset_name=name, passed=True, complete=True, acceptance_eligible=True,
                data_origin=FROZEN_POLICY, data_policy=FROZEN_POLICY, source_selection_verified=True,
                full_input_provenance_bound=True, historical_feature_values_read=True, historical_scores_loaded=False,
                historical_statistics_loaded=False, historical_checkpoints_loaded=False, fresh_sgf_extraction=False,
                source_manifest=(directory/manifest.name).as_posix(), source_manifest_sha256=file_sha256(manifest),
                output_sha256=file_sha256(target), completed_steps=step, selected_checkpoint_step=step,
            ))
            pending.rename(out)
        register(name, directory/'coefficients.json', directory/'receipt.json', root=root, data_policy=FROZEN_POLICY)
    return out


def audit_inputs(manifest, *, root=PROJECT_ROOT):
    """Check regenerated source feature and model provenance for the selected output."""
    source = json.loads(manifest.read_bytes())
    name = source['asset_name']
    out = root/_artifact_directory(name)
    panel = source_panel(root)
    _, measured = _auth_source(root, panel[0])
    _, relation = _native_inputs(root, panel[0])
    if (manifest!=out/'source_manifest.json' or source['schema']!=SCHEMA or source['data_origin']!=FROZEN_POLICY
            or source['recipe']!=SETTINGS[name] or source['code']!=_code(root) or source['source']!=measured
            or source['relation']!=relation or source['runtime']['device']!='cuda'
            or source['runtime']['precision']!='float32' or source['runtime']['matmul_allow_tf32']
            or source['output_sha256']!=file_sha256(out/'coefficients.json')):
        raise ValueError('Original source linear coefficient provenance differs')
    return dict(source, passed=True)


def main():
    """Prepare source evidence, report readiness, or fit on CUDA."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--asset', choices=SETTINGS, default=BASELINE)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--prepare', action='store_true')
    mode.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if args.prepare:
        print(prepare()[0])
    elif args.execute:
        print(rebuild(args.asset))
    else:
        print(json.dumps(preflight(args.asset), indent=2))


if __name__=='__main__':
    main()
