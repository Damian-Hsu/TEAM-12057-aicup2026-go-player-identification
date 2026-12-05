"""Adapt explicit pool registries to the selected distribution-scoring producers.

PoolRegistry aligns Public2 and Private2 references and queries with local files.
ArrayView/VirtualNPZ expose real NPY arrays through the snapshot-facing NumPy
interface without silently coercing dtypes. load_round_functions and
selected_frontend_prefix load/configure the retained mathematical sources.

produce_* adapters receive a PoolRegistry and new output directory, emit finite
(400,600) named signals with explicit IDs, and return signals, axes, a receipt
and, for dependent groups, reusable intermediate arrays. Per-group parameters
and ordering remain in the canonical configs and retained mathematical sources;
the outer inference.selected module handles signatures and atomic publication.
"""

from __future__ import annotations
import argparse
import ast
from dataclasses import dataclass
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import sys
import time
from collections.abc import Mapping
import numpy as np
import pandas as pd
PACKAGE_ROOT = Path(__file__).resolve().parents[2]
PATH_FIELDS = ('bound_axes_parquet', 'f9d_pool_dir', 'inference_inputs_npz', 'candidate_games_parquet', 'query_games_parquet', 'paired256_pool_dir', 'hpo_logits_dir', 'relation_auxiliary_norm_npz', 'out_scratch_root', 'source_scr_root')

class VirtualNPZ(Mapping):
    """Lazy fields backed by read-only NPY memmaps, with NpzFile-like access."""

    def __init__(self, fields, owner):
        self.fields = fields.get('fields', fields)
        self.owner = owner
        self.files = list(self.fields)
        self._fields = {}

    def __iter__(self):
        return iter(self.files)

    def __len__(self):
        return len(self.files)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def close(self):
        pass

    def __getitem__(self, key):
        if key in self._fields:
            return self._fields[key]
        spec = self.fields[key]
        if 'values' in spec:
            value = np.asarray(spec['values'], dtype=spec.get('dtype'))
        else:
            path = resolve_path(spec['npy'], self.owner.directory)
            if path not in self.owner.banks:
                self.owner.banks[path] = np.load(path, mmap_mode='r', allow_pickle=False)
            value = self.owner.banks[path]
            if 'rows' in spec:
                value = value[slice(*spec['rows'])]
            if 'columns' in spec:
                value = value[:, slice(*spec['columns'])]
            if 'column' in spec:
                value = value[:, int(spec['column'])]
            if 'dtype' in spec and np.dtype(spec['dtype']) != value.dtype:
                raise ValueError('Virtual feature dtype conversion is not implicit: ' + key)
        self._fields[key] = value
        return value

class ArrayView:
    """NumPy facade mapping virtual NPZ paths to existing immutable NPY fields."""

    def __init__(self, manifest):
        manifest = Path(manifest).resolve()
        self.directory = manifest.parent
        raw = json.loads(manifest.read_text(encoding='utf-8'))
        views = raw.get('views', {})
        self.views = {str(resolve_path(k, self.directory)).casefold(): v for k, v in views.items()}
        self.banks = {}

    def __getattr__(self, name):
        return getattr(np, name)

    def load(self, path, *args, **kwargs):
        if isinstance(path, (str, Path)):
            key = str(Path(path).resolve()).casefold()
            if key in self.views:
                spec = self.views[key]
                if 'npy' in spec:
                    source = resolve_path(spec['npy'], self.directory)
                    if source not in self.banks:
                        self.banks[source] = np.load(source, mmap_mode='r', allow_pickle=False)
                    value = self.banks[source]
                    if 'row_indices' in spec:
                        rows = spec['row_indices']
                        if isinstance(rows, str):
                            rows = np.load(resolve_path(rows, self.directory), allow_pickle=False)
                        rows = np.asarray(rows, dtype=np.int64)
                        value = value[rows]
                    if 'dtype' in spec and value.dtype != np.dtype(spec['dtype']):
                        raise ValueError('Mapped NPY dtype mismatch')
                    value.flags.writeable = False
                    return value
                return VirtualNPZ(spec, self)
        return np.load(path, *args, **kwargs)

def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def resolve_path(value, directory):
    value = str(value).replace('${PACKAGE_ROOT}', str(PACKAGE_ROOT))
    value = os.path.expandvars(value)
    if re.search('\\$\\{[^}]+\\}', value):
        raise ValueError('Unresolved registry path variable: ' + value)
    path = Path(value).expanduser()
    return (path if path.is_absolute() else directory / path).resolve()

def _source_record(identifier):
    manifest = json.loads((PACKAGE_ROOT / 'models/ensemble/producer_sources.json').read_text(encoding='utf8'))
    matches = [v for v in manifest['source_files'] if v['id'] == identifier]
    if len(matches) != 1:
        raise ValueError('Unknown selected mathematical module: ' + identifier)
    return matches[0]

def _load_verified(identifier, override=None):
    record = _source_record(identifier)
    path = Path(override) if override is not None else PACKAGE_ROOT / record['snapshot']
    if digest(path) != record['snapshot_sha256']:
        raise ValueError('Source SHA mismatch: ' + identifier)
    name = '_player_identity_' + hashlib.sha256(identifier.encode()).hexdigest()[:12]
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return (module, path, record)

@dataclass
class PoolRegistry:
    """Explicit local paths; canonical view reorders arrays in RAM only."""
    data: dict
    directory: Path

    @classmethod
    def read(cls, path):
        """Read a pool registry JSON, require pool_name, and resolve its directory anchor."""
        path = Path(path).resolve()
        data = json.loads(path.read_text(encoding='utf-8'))
        if not data.get('pool_name'):
            raise ValueError('pool_name is required')
        return cls(data, path.parent)

    @property
    def pool_name(self):
        """Return the registry's explicit pool identifier as a string."""
        return str(self.data['pool_name'])

    def path(self, key, required=True):
        """Resolve a named registry path, raising ValueError when a required path is absent."""
        value = self.data.get('paths', {}).get(key)
        if value is None:
            if key == 'source_scr_root':
                return PACKAGE_ROOT / 'tools/modeling/selected_math'
            if required:
                raise ValueError('Missing registry path: ' + key)
            return None
        return resolve_path(value, self.directory)

    def canonical_axes(self):
        """Return validated canonical axes and the physical-row permutation that produces them.

        Each pool has 600 unique candidates with ten references each and 400
        queries of one, two, three or five games. All 7,100 game keys are distinct.
        Metadata may declare canonical_reference_first in place of reference_rows. Query rows
        use -1 padding. Reorder only per-game arrays in RAM; input files remain unchanged.
        Answer fields, inconsistent depths, repeated IDs or incomplete coverage raise
        ValueError. Optional game_color, counts and shortlist are retained when present.
        """
        path = self.path('inference_inputs_npz')
        with np.load(path, allow_pickle=False) as file:
            required = ('candidates', 'question_ids', 'num_games', 'question_game_rows', 'game_keys')
            axes = {key: file[key] for key in required}
            if any((k in file.files for k in ('truth', 'answers', 'answer'))):
                raise ValueError('Answer fields are forbidden in inference metadata')
            if 'reference_rows' in file:
                refs = file['reference_rows']
            elif self.data.get('canonical_reference_first') is True:
                refs = np.arange(6000).reshape(600, 10)
            else:
                raise ValueError('reference_rows required, or explicitly declare canonical_reference_first')
            for key in ('game_color', 'counts', 'shortlist'):
                if key in file:
                    axes[key] = file[key]
        ids = axes['candidates']
        qids = axes['question_ids']
        q = axes['num_games']
        qr = axes['question_game_rows']
        if refs.shape != (600, 10) or len(ids) != 600 or len(set(ids)) != 600:
            raise ValueError('Expected 600 candidates with ten reference games each')
        if q.shape != (400,) or qr.shape != (400, 5) or len(set(qids)) != 400 or (not np.isin(q, [1, 2, 3, 5]).all()):
            raise ValueError('Need400 unique queries Q1/2/3/5')
        groups = [r[r >= 0] for r in qr]
        if any((len(r) != n for r, n in zip(groups, q))):
            raise ValueError('Query row lengths differ from num_games')
        order = np.r_[refs.ravel(), np.concatenate(groups)]
        if len(order) != 7100 or not np.array_equal(np.sort(order), np.arange(7100)):
            raise ValueError('References and queries must cover all 7,100 game rows exactly once')
        if len(axes['game_keys']) != 7100 or len(set(axes['game_keys'])) != 7100:
            raise ValueError('Need7100 unique physical-game keys')
        canonical = np.full((400, 5), -1, np.int64)
        standard_temporalsor = 6000
        for i, n in enumerate(q):
            canonical[i, :n] = np.arange(standard_temporalsor, standard_temporalsor + n)
            standard_temporalsor += int(n)
        output = {**axes, 'reference_rows': np.arange(6000).reshape(600, 10), 'question_game_rows': canonical, 'game_keys': axes['game_keys'][order]}
        for key in ('game_color', 'counts'):
            if key in output:
                output[key] = output[key][order]
        return (output, order)

    def registry_paths(self, scratch):
        m, _, _ = _load_verified('producer_support')
        fields = {}
        for key in PATH_FIELDS:
            if key == 'out_scratch_root':
                continue
            value = self.path(key, required=key in ('bound_axes_parquet', 'inference_inputs_npz'))
            fields[key] = value if value is not None else Path(scratch) / 'not_supplied' / key
        fields['out_scratch_root'] = Path(scratch).resolve()
        return (m, m.PoolInputPaths(pool_name=self.pool_name, tag_name=str(self.data.get('tag_name', self.pool_name)), **fields))

    def numpy_view(self):
        """Return the configured virtual-array NumPy facade, or plain NumPy when none is declared."""
        path = self.path('array_views_json', required=False)
        return ArrayView(path) if path is not None else np

def load_round_functions(round_tag, source_scr_root=None):
    """Load a configured mathematical snapshot namespace without running its CLI.

    round_tag selects a file through producer_modules.json under selected_math.
    The namespace receives __file__/a non-main __name__, then the source executes
    its module-level definitions. Return the resulting dictionary. Snapshot bytes
    and selection formulas are not rewritten by this adapter.
    """
    metadata = PACKAGE_ROOT / 'models/ensemble/producer_modules.json'
    records = json.loads(metadata.read_text(encoding='utf8'))
    path = PACKAGE_ROOT / 'tools/modeling/selected_math' / records[round_tag]
    namespace = {'__file__': str(path), '__name__': 'selected_' + round_tag}
    exec(compile(path.read_text(encoding='utf8'), str(path), 'exec'), namespace)
    return namespace

def selected_frontend_prefix(registry, round_tag, scratch, stop_target='sigs'):
    """Bind a producer intake to actual pool paths and its declared seed family.

    registry supplies canonical paths and array views; round_tag/stop_target select
    the configured intake prefix, and scratch scopes temporary artifacts. Replace
    path placeholders and the A/B seed branch in its AST, rejecting missing seed
    family or answer references. Return namespace, bound source text and path
    bindings. Does not execute the returned intake or search alternative settings.
    """
    _, paths = registry.registry_paths(scratch)
    recipes = json.loads((PACKAGE_ROOT / 'models/ensemble/producer_intakes.json').read_text(encoding='utf8'))
    code = recipes[round_tag][stop_target]
    values = {'__BOUND_AXES__': paths.bound_axes_parquet, '__NINE_DIR__': paths.f9d_pool_dir, '__AXES__': paths.inference_inputs_npz, '__CANDIDATE_GAMES__': paths.candidate_games_parquet, '__QUERY_GAMES__': paths.query_games_parquet, '__PAIRED_DIR__': paths.paired256_pool_dir, '__HPO_DIR__': paths.hpo_logits_dir, '__SCRATCH_DIR__': paths.out_scratch_root, '__NORMALIZER__': paths.relation_auxiliary_norm_npz, '__SGF_DIR__': paths.candidate_games_parquet.parent, '__POOL_NAME__': registry.pool_name, '__TAG_NAME__': str(registry.data.get('tag_name', registry.pool_name))}

    class Bind(ast.NodeTransformer):

        def visit_Constant(self, node):
            if isinstance(node.value, str):
                for key, value in values.items():
                    node.value = node.value.replace(key, str(value))
            return node

        def visit_Compare(self, node):
            self.generic_visit(node)
            if isinstance(node.left, ast.Name) and node.left.id == 'pool' and (len(node.ops) == 1) and isinstance(node.ops[0], ast.Eq) and (len(node.comparators) == 1) and isinstance(node.comparators[0], ast.Constant) and (node.comparators[0].value == 'A'):
                family = registry.data.get('random_seed_family')
                if family not in ('A', 'B'):
                    raise ValueError('Declare the locked random seed family')
                return ast.copy_location(ast.Constant(family == 'A'), node)
            return node
    tree = Bind().visit(ast.parse(code))
    ast.fix_missing_locations(tree)
    code = ast.unparse(tree)
    if 'truth' in code:
        raise ValueError('Answer reference in selected intake')
    ns = load_round_functions(round_tag)
    ns.update(np=registry.numpy_view(), pd=pd, Path=Path, pool=registry.pool_name, tag=str(registry.data.get('tag_name', registry.pool_name)), tp=time.monotonic(), SCR=paths.out_scratch_root, OUT=Path(scratch), E=Path(scratch) / 'artifact_aliases', ROOT=PACKAGE_ROOT, NORM=paths.relation_auxiliary_norm_npz, F9D=paths.f9d_pool_dir, LOGP=paths.paired256_pool_dir, HPO=paths.hpo_logits_dir, context_move_length_calibration=paths.out_scratch_root / 'context_move_length_calibration')
    return (ns, code, paths)

def produce_paired_profile_gplda(registry, out):
    tick = time.monotonic()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    axes, order = registry.canonical_axes()
    folder = registry.path('paired256_pool_dir')
    index = pd.read_csv(folder / 'game_index.csv', dtype={'key': str, 'color': str})
    if len(index) != 7100 or not index.key.is_unique:
        raise ValueError('Paired game index must have7100 unique keys')
    if not np.array_equal(index.key.to_numpy(str)[order], axes['game_keys']):
        raise ValueError('Paired logit game order differs from inference axes')
    colours = index.color.to_numpy(str)[order]
    if not np.isin(colours, ['B', 'W']).all():
        raise ValueError('Invalid target colour')
    if 'game_color' in axes and (not np.array_equal(axes['game_color'], colours)):
        raise ValueError('Target colour axes disagree')
    raw_path = folder / str(registry.data.get('paired3k_filename', '3k3k_game_logits.npy'))
    raw = registry.numpy_view().load(raw_path, mmap_mode='r', allow_pickle=False)
    if raw.shape != (7100, 2000) or raw.dtype != np.float32:
        raise ValueError('Need original FP32[7100,2000] old-class logits')
    raw = np.asarray(raw[order], dtype=np.float64)
    router, path, record = _load_verified('paired_gplda_router')
    signals = {}
    fits = {}
    for rid in ('paired_logits_gplda_q1', 'paired_logits_hellinger_q2'):
        scores, parameters = router.selected_signal(rid, raw, axes, colours)
        if scores.shape != (400, 600) or not np.isfinite(scores).all():
            raise ValueError('Invalid selected signal')
        signals[rid] = scores
        fits[rid] = parameters
        np.savez(out / (rid + '_R10_parameters.npz'), **parameters)
    target = out / 'paired_profile_gplda_selected_signals.npz'
    np.savez(target, **signals, **{k: axes[k] for k in ('candidates', 'question_ids', 'num_games')})
    receipt = dict(passed=True, pool=registry.pool_name, selected_rules=list(signals), own_R10_fit=True, reference_games=6000, candidate_count=600, query_count=400, input_shape=[7100, 2000], no_A_B_name_dispatch=True, no_original_round_search_or_main=True, source_router_sha256=digest(path), source_original_sha256=record['source_sha256'], inference_axes_sha256=digest(registry.path('inference_inputs_npz')), raw_logits_sha256=digest(raw_path) if raw_path.is_file() else None, virtual_logit_mapping_sha256=digest(registry.path('array_views_json')) if not raw_path.is_file() else None, game_index_sha256=digest(folder / 'game_index.csv'), canonical_reordering_sha256=hashlib.sha256(order.tobytes()).hexdigest(), score_artifact_sha256=digest(target), query_answers_read=False, source_NN_training=False, GPU=False, seconds=time.monotonic() - tick)
    (out / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
    return (signals, axes, receipt)

def produce_choice_statistics(registry, out):
    import torch
    from threadpoolctl import threadpool_limits
    tick = time.monotonic()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    axes, order = registry.canonical_axes()
    if not np.array_equal(order, np.arange(7100)):
        raise ValueError('choice_statistics requires canonical metadata views; run prepare_pool first (raw banks must remain in place)')
    bound = pd.read_parquet(registry.path('bound_axes_parquet'))
    if not np.array_equal(bound.index.to_numpy(str), axes['game_keys']):
        raise ValueError('3K bound metadata is not canonical')
    ns, code, paths = selected_frontend_prefix(registry, 'choice_statistics', out / 'scratch')
    torch.set_num_threads(6)
    with threadpool_limits(2, user_api='blas'):
        exec(compile(code, '<portable-selected-choice_statistics-intake>', 'exec'), ns)
        keep = ('B3_CenterSurpSplit', 'B2_CenterPhase4', 'SUPER_CenterRich')
        ns['blocks'] = {k: ns['blocks'][k] for k in keep}
        releaser, _, _ = _load_verified('array_lifetime')
        released = releaser.retain_selected_namespace(ns, {'blocks', 'queries', 'ain'})
        queries = ns['queries']
        blocks = ns['blocks']
        signals = dict(surprisal_stratified_choice_ce_q1=ns['score_lbfgs_ce'](blocks['B3_CenterSurpSplit'], queries, lams=(0.02,))[0.02][0], phase_stratified_choice_gplda_q2=ns['score_gplda'](blocks['B2_CenterPhase4'], queries)[0], choice_supervector_gplda_q3=ns['score_gplda'](blocks['SUPER_CenterRich'], queries)[0])
    if any((s.shape != (400, 600) or not np.isfinite(s).all() for s in signals.values())):
        raise ValueError('Invalid choice_statistics selected signal')
    target = out / 'choice_statistics_selected_signals.npz'
    np.savez(target, **signals, **{k: axes[k] for k in ('candidates', 'question_ids', 'num_games')})
    dependencies = {'choice_statistics_Rich': blocks['SUPER_CenterRich']}
    receipt = dict(passed=True, pool=registry.pool_name, selected_rules=list(signals), own_R10_fit=True, source_NN_training=False, query_answers_read=False, GPU=False, source_round='choice_statistics', no_original_round_search_or_main=True, selected_settings=dict(Q1='CE lambda.02 max_iter120 FP32', Q2='PCA512 GPLDA Phase4', Q3='PCA512 GPLDA Rich', Torch_threads=6, BLAS_threads=2), virtual_array_views=registry.path('array_views_json', required=False) is not None, inference_axes_sha256=digest(registry.path('inference_inputs_npz')), bound_metadata_sha256=digest(registry.path('bound_axes_parquet')), score_artifact_sha256=digest(target), dependency_blocks_in_RAM_only=['choice_statistics_Rich'], seconds=time.monotonic() - tick)
    (out / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
    return (signals, axes, receipt, dependencies)

def produce_corner_early_fusion(registry, out, *, choice_statistics_rich=None):
    import torch
    from threadpoolctl import threadpool_limits
    from .reference_pca import fit_pca_r10
    tick = time.monotonic()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    axes, order = registry.canonical_axes()
    if not np.array_equal(order, np.arange(7100)):
        raise ValueError('corner_early_fusion requires canonical metadata views from prepare_pool')
    if choice_statistics_rich is None:
        choice_statistics_rich = produce_choice_statistics(registry, out / 'choice_statistics_dependency')[3]['choice_statistics_Rich']
    if choice_statistics_rich.shape != (7100, 3516) or not np.isfinite(choice_statistics_rich).all():
        raise ValueError('Invalid same-pool choice_statistics Rich')
    ns, code, paths = selected_frontend_prefix(registry, 'corner_early_fusion', out / 'scratch')
    ns['extract_choice_statistics_center_rich'] = lambda tag: choice_statistics_rich
    torch.set_num_threads(6)
    with threadpool_limits(2, user_api='blas'):
        exec(compile(code, '<portable-selected-corner_early_fusion-intake>', 'exec'), ns)
        releaser, _, _ = _load_verified('array_lifetime')
        releaser.retain_selected_namespace(ns, {'sc_rare_cos', 'X_EARLY_3K_SGF', 'X_choice_statistics_Rich_u', 'queries', 'ain'})
        with threadpool_limits(6, user_api='blas'):
            z = fit_pca_r10(ns['X_EARLY_3K_SGF'], max_dim=512)
        signals = dict(rare_corner_sequence_bm25_q1=ns['sc_rare_cos'], sgf_choice_early_fusion_gplda_q2=ns['score_gplda_on_Z'](z, ns['queries']), choice_supervector_ce_correction_q3=ns['score_lbfgs_ce_on_X'](ns['X_choice_statistics_Rich_u'], ns['queries'], lams=(0.1,))[0][0.1])
    if any((s.shape != (400, 600) or not np.isfinite(s).all() for s in signals.values())):
        raise ValueError('Invalid corner_early_fusion selected signal')
    target = out / 'corner_early_fusion_selected_signals.npz'
    np.savez(target, **signals, **{k: axes[k] for k in ('candidates', 'question_ids', 'num_games')})
    receipt = dict(passed=True, pool=registry.pool_name, selected_rules=list(signals), own_R10_fit=True, source_NN_training=False, query_answers_read=False, GPU=False, no_original_round_search_or_main=True, selected_settings=dict(Q1='RareCorner BM25 cosine', Q2='PCA512 exact dualGram GPLDA Early3K+SGF', Q3='RichCE lambda.10', Torch_threads=6, BLAS_threads=2, PCA_BLAS_threads=6), source_round='corner_early_fusion', same_pool_choice_statistics_Rich_RAM_dependency=True, score_artifact_sha256=digest(target), seconds=time.monotonic() - tick)
    (out / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
    return (signals, axes, receipt)

def produce_choice_fisher(registry, out):
    import torch
    from threadpoolctl import threadpool_limits
    from .reference_pca import fit_pca_r10
    tick = time.monotonic()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    axes, order = registry.canonical_axes()
    if not np.array_equal(order, np.arange(7100)):
        raise ValueError('choice_fisher needs canonical metadata views from prepare_pool')
    ns, code, paths = selected_frontend_prefix(registry, 'choice_fisher', out / 'scratch', stop_target='V_C_k32')
    torch.set_num_threads(4)
    with threadpool_limits(2, user_api='blas'):
        exec(compile(code, '<portable-selected-choice_fisher-intake>', 'exec'), ns)
        releaser, _, _ = _load_verified('array_lifetime')
        releaser.retain_selected_namespace(ns, {'V_C_f12', 'queries', 'ain'})
        with threadpool_limits(6, user_api='blas'):
            z = fit_pca_r10(ns['V_C_f12'], max_dim=512)
        scores = ns['score_gplda_on_Z'](z, ns['queries'])
    signals = dict(choice_fisher_vector_gplda_q1=scores, choice_fisher_vector_gplda_q3=scores)
    if scores.shape != (400, 600) or not np.isfinite(scores).all():
        raise ValueError('Invalid choice_fisher selected signal')
    target = out / 'choice_fisher_selected_signals.npz'
    np.savez(target, **signals, **{k: axes[k] for k in ('candidates', 'question_ids', 'num_games')})
    receipt = dict(passed=True, pool=registry.pool_name, selected_rules=list(signals), own_R10_fit=True, source_NN_training=False, query_answers_read=False, GPU=False, no_original_round_search_or_main=True, random_seed_family=registry.data['random_seed_family'], selected_settings='C_Fisher16_1st2nd PCA512 exact dualGram GPLDA; identical Q1/Q3 raw signal', score_artifact_sha256=digest(target), seconds=time.monotonic() - tick)
    (out / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
    return (signals, axes, receipt)

def produce_context_vlad(registry, out):
    import torch
    from threadpoolctl import threadpool_limits
    from .reference_pca import fit_pca_r10
    tick = time.monotonic()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    axes, order = registry.canonical_axes()
    if not np.array_equal(order, np.arange(7100)):
        raise ValueError('context_vlad needs canonical metadata views from prepare_pool')
    ns, code, paths = selected_frontend_prefix(registry, 'context_vlad', out / 'scratch')
    code = re.sub('^V_ctx16_shuf, _ = .*$', 'V_ctx16_shuf = None', code, flags=re.M)
    torch.set_num_threads(6)
    with threadpool_limits(2, user_api='blas'):
        exec(compile(code, '<portable-selected-context_vlad-intake>', 'exec'), ns)
        keys = ('VLAD_WIDE_K32', 'CtxOcc_K16_Only', 'K1_PLDA_p120_384')
        ns['blocks'] = {k: ns['blocks'][k] for k in keys}
        releaser, _, _ = _load_verified('array_lifetime')
        releaser.retain_selected_namespace(ns, {'blocks', 'queries', 'ain'})
        with threadpool_limits(6, user_api='blas'):
            z = fit_pca_r10(ns['blocks']['VLAD_WIDE_K32'], max_dim=512)
        signals = dict(wide_context_vlad_gplda_q1=ns['score_gplda_on_Z'](z, ns['queries']), context_occupancy_ce_correction_q2=ns['score_lbfgs_ce_on_X'](ns['blocks']['CtxOcc_K16_Only'], ns['queries'], lams=(0.02,))[0][0.02])
    if any((s.shape != (400, 600) or not np.isfinite(s).all() for s in signals.values())):
        raise ValueError('Invalid context_vlad selected signal')
    target = out / 'context_vlad_selected_signals.npz'
    np.savez(target, **signals, **{k: axes[k] for k in ('candidates', 'question_ids', 'num_games')})
    receipt = dict(passed=True, pool=registry.pool_name, selected_rules=list(signals), own_R10_fit=True, source_NN_training=False, query_answers_read=False, GPU=False, no_original_round_search_or_main=True, random_seed_family=registry.data['random_seed_family'], selected_settings='WIDE32 PCA512 exact dualGram GPLDA; occupancy16 CE lambda.02', score_artifact_sha256=digest(target), seconds=time.monotonic() - tick)
    (out / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
    return (signals, axes, receipt, dict(K1_context_vlad=ns['blocks']['K1_PLDA_p120_384']))

def _ce_game_logits(z, lam):
    import torch
    x = torch.from_numpy(z[:6000].astype(np.float32))
    q = torch.from_numpy(z[6000:].astype(np.float32))
    y = torch.repeat_interleave(torch.arange(600), 10)
    w = torch.zeros((600, z.shape[1]), requires_grad=True)
    b = torch.zeros(600, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=120, history_size=25, line_search_fn='strong_wolfe', tolerance_grad=1e-06, tolerance_change=1e-09)

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(x @ w.T + b, y) + 0.5 * lam * (w * w).sum() / 600
        loss.backward()
        return loss
    opt.step(closure)
    with torch.no_grad():
        return ((q @ w.T + b).numpy().astype(float), (x @ w.T + b).numpy().astype(float), w.detach().numpy(), b.detach().numpy())

def produce_nonlinear_normalization(registry, out):
    import torch
    from threadpoolctl import threadpool_limits
    from scipy.linalg import cho_factor, cho_solve, solve_triangular
    tick = time.monotonic()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    axes, order = registry.canonical_axes()
    if not np.array_equal(order, np.arange(7100)):
        raise ValueError('nonlinear_normalization needs canonical metadata/logit views')
    ns, code, paths = selected_frontend_prefix(registry, 'nonlinear_normalization', out / 'scratch')
    threads = int(registry.data.get('torch_threads_by_round', {}).get('nonlinear_normalization', 6))
    if threads < 1 or threads > os.cpu_count():
        raise ValueError('Invalid explicit nonlinear_normalization CPU thread count')
    torch.set_num_threads(threads)
    with threadpool_limits(2, user_api='blas'):
        exec(compile(code, '<portable-selected-nonlinear_normalization-intake>', 'exec'), ns)
        z3 = ns['Z_cnn_3k']
        z = ns['Z_vlad']
        queries = ns['queries']
        releaser, _, _ = _load_verified('array_lifetime')
        releaser.retain_selected_namespace(ns, {'Z_cnn_3k', 'Z_vlad', 'queries', 'ain'})
        gte, gtr, w, b = _ce_game_logits(z3, 0.002)
        _, _, asn, _, _ = ns['apply_asnorm'](gte, gtr, queries, k_top=150)
        r = z[:6000]
        q = z[6000:]
        kr = np.exp(-4 * (1 - r @ r.T))
        kq = np.exp(-4 * (1 - q @ r.T))
        y = np.zeros((6000, 600))
        y[np.arange(6000), np.repeat(np.arange(600), 10)] = 1
        a = kr.copy()
        a[np.diag_indices(6000)] += 0.25
        cf = cho_factor(a, overwrite_a=True, check_finite=False)
        alpha = cho_solve(cf, y, check_finite=False)
        gte = kq @ alpha
        linv = solve_triangular(cf[0], np.eye(6000), lower=cf[1], check_finite=False)
        invdiag = (linv ** 2).sum(axis=0) if cf[1] else (linv ** 2).sum(axis=1)
        loo = (y - 0.25 * alpha) / np.maximum(0.25 * invdiag, 0.0001)[:, None]
        _, zn, _, mz, sz = ns['apply_asnorm'](gte, loo, queries, k_top=150)
    signals = dict(cnn_reference_ce_adaptive_normalization_correction_q2=asn, dual_vlad_rbf_normalization_correction_q3=zn)
    if any((s.shape != (400, 600) or not np.isfinite(s).all() for s in signals.values())):
        raise ValueError('Invalid nonlinear_normalization selected signal')
    target = out / 'nonlinear_normalization_selected_signals.npz'
    np.savez(target, **signals, **{k: axes[k] for k in ('candidates', 'question_ids', 'num_games')})
    receipt = dict(passed=True, pool=registry.pool_name, selected_rules=list(signals), own_R10_fit=True, source_NN_training=False, query_answers_read=False, GPU=False, no_original_round_search_or_main=True, random_seed_family=registry.data['random_seed_family'], selected_settings='CNN3K HellingerT6 PCA256 CE.002 nonselfASNorm150; independent DUAL PCA512 RBFgamma4 ridge.25 exactLOO ZNorm', archive_AB_CE_head_reused=False, Torch_threads=threads, context_vlad_DUAL_substituted=False, cross_color_dual_channel_dependency='same fresh pool nonlinear_normalization VLAD cast FP32 before downstream fit', score_artifact_sha256=digest(target), seconds=time.monotonic() - tick)
    (out / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
    return (signals, axes, receipt, dict(nonlinear_normalization_VLAD=z.astype(np.float32)))

def produce_cross_color_dual_channel(registry, out, *, nonlinear_normalization_vlad=None):
    from threadpoolctl import threadpool_limits
    tick = time.monotonic()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    axes, order = registry.canonical_axes()
    if not np.array_equal(order, np.arange(7100)):
        raise ValueError('cross_color_dual_channel needs canonical metadata/logit views')
    if nonlinear_normalization_vlad is None:
        nonlinear_normalization_vlad = produce_nonlinear_normalization(registry, out / 'nonlinear_normalization_dependency')[3]['nonlinear_normalization_VLAD']
    if nonlinear_normalization_vlad.shape != (7100, 512) or nonlinear_normalization_vlad.dtype != np.float32:
        raise ValueError('Need same-pool nonlinear_normalization FP32 VLAD512, not context_vlad DUAL')
    ns = load_round_functions('cross_color_dual_channel')
    av = registry.numpy_view()
    folder = registry.path('paired256_pool_dir')
    index = pd.read_csv(folder / 'game_index.csv')
    black = index['color'].to_numpy(str) == 'B'
    if not np.array_equal(index['key'].to_numpy(str), axes['game_keys']):
        raise ValueError('CNNcat game key order differs')
    qs = [r[r >= 0] for r in axes['question_game_rows']]
    with threadpool_limits(2, user_api='blas'):
        h = [ns['hellinger_T'](av.load(folder / (teacher + '_game_logits.npy')).astype(float), T=6.0) for teacher in ('3k3k', '3k9d')]
        z, mu, sd, v = ns['pca_r10_unit_f64'](np.concatenate(h, axis=1), dim=512)
        del h
        s, params, _ = ns['run_4way_twochannel_suite'](z, black, qs, 'CNN_CAT_3K9D')
        signals = {'paired_policy_cnn_cross_color_subspace_q1': s['CNN_CAT_3K9D__C2_CrossColor_Subspace']}
        s, params, _ = ns['run_4way_twochannel_suite'](nonlinear_normalization_vlad.astype(float), black, qs, 'VLAD_DUAL_3K')
        signals['dual_vlad_within_color_plda_q3'] = s['VLAD_DUAL_3K__C1_WithinColCent_TwoCov']
    if any((s.shape != (400, 600) or not np.isfinite(s).all() for s in signals.values())):
        raise ValueError('Invalid cross_color_dual_channel selected signal')
    target = out / 'cross_color_dual_channel_selected_signals.npz'
    np.savez(target, **signals, **{k: axes[k] for k in ('candidates', 'question_ids', 'num_games')})
    receipt = dict(passed=True, pool=registry.pool_name, selected_rules=list(signals), own_R10_fit=True, source_NN_training=False, query_answers_read=False, GPU=False, no_original_round_search_or_main=True, same_pool_nonlinear_normalization_VLAD_RAM_dependency=True, selected_settings='CNNcat C2 CrossColorSubspace; nonlinear_normalizationVLAD C1 WithinColCentTwoCov', score_artifact_sha256=digest(target), seconds=time.monotonic() - tick)
    (out / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
    return (signals, axes, receipt)

def produce_expert_covariance(registry, out):
    from threadpoolctl import threadpool_limits
    import gc
    tick = time.monotonic()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    axes, order = registry.canonical_axes()
    if not np.array_equal(order, np.arange(7100)):
        raise ValueError('expert_covariance needs canonical metadata views')
    folder = registry.path('f9d_pool_dir')
    idx = pd.read_csv(folder / 'game_index.csv')
    if not np.array_equal(idx['key'].to_numpy(str), axes['game_keys']):
        raise ValueError('9D game order differs')
    counts = idx['own_move_length'].to_numpy(np.int64)
    starts = idx['packed_offset_start'].to_numpy(np.int64)
    if not np.array_equal(starts, np.r_[0, counts.cumsum()[:-1]]):
        raise ValueError('9D packed offsets are not canonical')
    n = int(counts.sum())
    cc = np.empty((n, 384), np.float32)
    lp = np.empty(n, np.float32)
    ply = np.empty(n, np.int32)
    av = registry.numpy_view()
    for rel, group in idx.groupby('shard', sort=False):
        with av.load(folder / 'fused_9D_v1' / Path(rel).name) as file:
            c = file['centered_9d']
            l = file['logp_9d']
            p = file['turns']
            for r in group.itertuples(index=False):
                a, b = (int(r.packed_offset_start), int(r.packed_offset_stop_exclusive))
                s, e = (int(r.shard_offset_start), int(r.shard_offset_stop_exclusive))
                cc[a:b] = c[s:e]
                lp[a:b] = l[s:e]
                ply[a:b] = p[s:e]
    del c, l, p
    ns = load_round_functions('expert_covariance')
    qs = [r[r >= 0] for r in axes['question_game_rows']]
    with threadpool_limits(2, user_api='blas'):
        u, par = ns['fit_move_plda_r10_std'](cc, starts, counts, dim_out=64)
        del cc
        gc.collect()
        raw = np.zeros((7100, 64))
        wr = np.exp(-ply.astype(float) / 120) * np.sqrt(np.clip(-lp.astype(float), 0.05, 8.0))
        for g, (lo, num) in enumerate(zip(starts, counts)):
            lo = int(lo)
            num = int(num)
            if num == 1:
                raw[g] = u[lo].astype(float)
            elif num > 1:
                w = wr[lo:lo + num] / max(wr[lo:lo + num].sum(), 1e-12)
                raw[g] = w @ u[lo:lo + num].astype(float)
        x, mu, sd = ns['prep_r10_f64'](raw, signed_sqrt=False)
        s, par, rec = ns['run_readouts_r10'](x, qs, 'Ctrl_Mean64__c9d', do_ce=False)
        signals = {'expert_choice_mean_bayes_plda_q1': s['TwoCovQ__Ctrl_Mean64__c9d']}
    if signals['expert_choice_mean_bayes_plda_q1'].shape != (400, 600) or not np.isfinite(signals['expert_choice_mean_bayes_plda_q1']).all():
        raise ValueError('Invalid expert_covariance selected signal')
    target = out / 'expert_covariance_selected_signals.npz'
    np.savez(target, **signals, **{k: axes[k] for k in ('candidates', 'question_ids', 'num_games')})
    receipt = dict(passed=True, pool=registry.pool_name, selected_rules=list(signals), own_R10_fit=True, source_NN_training=False, query_answers_read=False, GPU=False, no_original_round_search_or_main=True, selected_settings='Native9D centered weighted mean64 TwoCovQ', score_artifact_sha256=digest(target), seconds=time.monotonic() - tick)
    (out / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
    return (signals, axes, receipt)

def produce_covariance_matching_multimodal_classifier(registry, out):
    import torch
    from threadpoolctl import threadpool_limits
    tick = time.monotonic()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    axes, order = registry.canonical_axes()
    if not np.array_equal(order, np.arange(7100)):
        raise ValueError('covariance_matching/multimodal_classifier need canonical metadata views')
    ns, code, paths = selected_frontend_prefix(registry, 'covariance_matching', out / 'scratch')
    provider, _, _ = _load_verified('producer_support')
    provider.ensure_context_move_length_calibration_z_logN_stub(paths)
    torch.set_num_threads(4)
    with threadpool_limits(2, user_api='blas'):
        exec(compile(code, '<portable-selected-covariance_matching-intake>', 'exec'), ns)
        releaser, _, _ = _load_verified('array_lifetime')
        releaser.retain_selected_namespace(ns, {'X_d_c3k', 'X_spd_super', 'queries', 'ain'})
        qs = ns['queries']
        dscore, dpar, _ = ns['run_readouts_r10'](ns['X_d_c3k'], qs, 'Ctrl_DiagCov64__c3k', do_ce=False)
        signals = {'choice_diagonal_covariance_bayes_plda_q1': dscore['TwoCovQ__Ctrl_DiagCov64__c3k']}
        _, spar, _ = ns['run_readouts_r10'](ns['X_spd_super'], qs, 'SPD_BILINEAR_3K_SUPER', do_ce=False)
        z = spar['SPD_BILINEAR_3K_SUPER__Z512']
        multimodal_classifier = load_round_functions('multimodal_classifier')
        x, mu, sd = multimodal_classifier['prep_r10_unit_f64'](z)
        w, b, fit = multimodal_classifier['fit_full_ce_proper_f64'](x[:6000], np.repeat(np.arange(600), 10), lam_per_class=0.01, max_iter=120)
        games = x @ w.T + b
        signals['joint_multimodal_ce_q1'] = np.stack([games[g].mean(0) for g in qs])
    if any((s.shape != (400, 600) or not np.isfinite(s).all() for s in signals.values())):
        raise ValueError('Invalid covariance_matching/multimodal_classifier selected signal')
    target = out / 'covariance_matching_multimodal_classifier_selected_signals.npz'
    np.savez(target, **signals, **{k: axes[k] for k in ('candidates', 'question_ids', 'num_games')})
    receipt = dict(passed=True, pool=registry.pool_name, selected_rules=list(signals), own_R10_fit=True, source_NN_training=False, query_answers_read=False, GPU=False, no_original_round_search_or_main=True, selected_settings='DiagCov64 TwoCovQ + SPDsuper properCE F64 lambda.01 maxiter120', multimodal_classifier_fit=fit, score_artifact_sha256=digest(target), seconds=time.monotonic() - tick)
    (out / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
    return (signals, axes, receipt)

def _fuseki_tokens(text, color, ns):
    from collections import Counter
    import itertools
    move = re.compile(';([BW])\\[([a-s]{2})\\]')
    moves = [(1 if m.group(1) == 'B' else 2, ord(m.group(2)[0]) - 97, ord(m.group(2)[1]) - 97) for m in itertools.islice(move.finditer(text), 24)]
    sym = ns['choose_game_d4'](moves)
    own = 1 if color == 'B' else 2
    seq = []
    oo = []
    cnt = Counter()
    for c, x, y in moves:
        xy = ns['d4_apply'](x, y, sym)
        side = int(c == own)
        seq.append((side, *xy))
        if side:
            oo.append(xy)
            for n in range(2, min(len(seq), 8) + 1):
                cnt['FP', n, tuple(seq[:n])] += 1
            for n in (2, 3, 4):
                if len(seq) >= n:
                    cnt['FG', n, tuple(seq[-n:])] += 1
    oo = oo[:8]
    for i in range(len(oo)):
        for j in range(i + 1, len(oo)):
            a, b = sorted((oo[i], oo[j]))
            cnt['OP2', a, b] += 1
    for i in range(min(5, len(oo))):
        for j in range(i + 1, min(6, len(oo))):
            for k in range(j + 1, min(7, len(oo))):
                cnt['OP3', tuple(sorted((oo[i], oo[j], oo[k])))] += 1
    return cnt

def produce_opening_choice_split(registry, out):
    import gc
    from threadpoolctl import threadpool_limits
    tick = time.monotonic()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    axes, order = registry.canonical_axes()
    if not np.array_equal(order, np.arange(7100)):
        raise ValueError('opening_choice_split needs canonical metadata views')
    ns = load_round_functions('opening_choice_split')
    qs = [r[r >= 0] for r in axes['question_game_rows']]
    games = pd.concat([pd.read_parquet(registry.path('candidate_games_parquet')), pd.read_parquet(registry.path('query_games_parquet'))], ignore_index=True)
    if len(games) != 7100:
        raise ValueError('Need canonical7100 SGF games')
    black = games['color'].to_numpy(str) == 'B'
    counters = [_fuseki_tokens(s, c, ns) for s, c in zip(games['sgf_content'], games['color'])]
    with threadpool_limits(2, user_api='blas'):
        x, tf = ns['build_tfidf_r10'](counters, 3500, black)
        signals = {}
        signals['whole_board_opening_tfidf_gplda_q3'], par = ns['run_pca_gplda_r10'](x, qs, dim=512)
        del x, counters
        gc.collect()
        df = pd.read_parquet(registry.path('bound_axes_parquet'))
        if not np.array_equal(df.index.to_numpy(str), axes['game_keys']):
            raise ValueError('opening_choice_split 3K axes differ')
        counts = (df.stop - df.start).to_numpy(np.int64)
        starts = np.r_[0, counts.cumsum()[:-1]]
        n = int(counts.sum())
        raw = np.empty((n, 384), np.float32)
        lp = np.empty(n, np.float32)
        ply = np.empty(n, np.int32)
        av = registry.numpy_view()
        for path, group in df.groupby('shard', sort=False):
            with av.load(path) as file:
                cc = file['centered']
                ll = file['logp']
                pp = file['turns']
                for key, r in group.iterrows():
                    g = df.index.get_loc(key)
                    lo = int(starts[g])
                    num = int(counts[g])
                    a, b = (int(r.start), int(r.stop))
                    raw[lo:lo + num] = cc[a:b]
                    lp[lo:lo + num] = ll[a:b]
                    ply[lo:lo + num] = pp[a:b]
        del cc, ll, pp
        u, cm, p = ns['fit_move_plda_r10'](raw, starts, counts, dim_out=384)
        del raw
        gc.collect()
        wr = np.exp(-ply.astype(float) / 120) * np.sqrt(np.clip(-lp.astype(float), 0.05, 8.0))
        k = np.zeros((7100, 384))
        for g, (lo, num) in enumerate(zip(starts, counts)):
            lo = int(lo)
            num = int(num)
            if num:
                w = wr[lo:lo + num] / max(wr[lo:lo + num].sum(), 1e-12)
                k[g] = (w[:, None] * u[lo:lo + num].astype(float)).sum(0)
        del u
        gc.collect()
        mu = k[:6000].mean(0, keepdims=True)
        sd = k[:6000].std(0, keepdims=True)
        sd = np.where(sd > 1e-06, sd, 1.0)
        x = np.clip((k - mu) / sd, -8, 8)
        x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-08)
        signals['choice_kernel_gplda_q5'], par = ns['run_pca_gplda_r10'](x, qs, dim=512)
    if any((s.shape != (400, 600) or not np.isfinite(s).all() for s in signals.values())):
        raise ValueError('Invalid opening_choice_split selected signal')
    target = out / 'opening_choice_split_selected_signals.npz'
    np.savez(target, **signals, **{k: axes[k] for k in ('candidates', 'question_ids', 'num_games')})
    receipt = dict(passed=True, pool=registry.pool_name, selected_rules=list(signals), own_R10_fit=True, source_NN_training=False, query_answers_read=False, GPU=False, no_original_round_search_or_main=True, selected_settings='First24 board-plies FusekiTFIDF3500 GPLDA; distinct full384 native3K K1 GPLDA', score_artifact_sha256=digest(target), seconds=time.monotonic() - tick)
    (out / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
    return (signals, axes, receipt)

def produce_expert_vlad_fisher_query_count_plda(registry, out):
    import gc, torch
    from threadpoolctl import threadpool_limits
    tick = time.monotonic()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    axes, order = registry.canonical_axes()
    if not np.array_equal(order, np.arange(7100)):
        raise ValueError('expert_vlad_fisher/query_count_plda need canonical metadata views')
    ns, code, paths = selected_frontend_prefix(registry, 'expert_vlad_fisher', out / 'scratch', stop_target='XTX')

    class DropUnused(ast.NodeTransformer):

        def visit_BoolOp(self, node):
            node.values = [v for v in node.values if not any((isinstance(x, ast.Name) and x.id in ('c3k', 'f1_9d') for x in ast.walk(v)))]
            if len(node.values) == 1:
                return self.visit(node.values[0])
            return self.generic_visit(node)

        def visit_Assign(self, node):
            for target in node.targets:
                while isinstance(target, ast.Subscript):
                    target = target.value
                if isinstance(target, ast.Name) and target.id in ('c3k', 'f1_9d'):
                    return None
            return self.generic_visit(node)
    tree = DropUnused().visit(ast.parse(code))
    ast.fix_missing_locations(tree)
    provider, _, _ = _load_verified('producer_support')
    provider.ensure_context_move_length_calibration_z_logN_stub(paths)
    torch.set_num_threads(4)
    with threadpool_limits(2, user_api='blas'):
        exec(compile(tree, '<portable-selected-expert_vlad_fisher-intake>', 'exec'), ns)
        c9d = ns.pop('c9d')
        f0 = ns.pop('f0_9d')
        ply = ns['ply']
        lp9 = ns['lp9d']
        starts = ns['starts']
        counts = ns['counts']
        n = ns['N']
        end = ns['end_ref']
        qs = ns['queries']
        mu = f0[:end].mean(0, dtype=float)
        cov = np.zeros((384, 384))
        for i in range(0, end, 50000):
            x = f0[i:min(i + 50000, end)].astype(float) - mu
            cov += x.T @ x
        cov /= end
        d, v = np.linalg.eigh((cov + cov.T) * 0.5)
        ix = np.argsort(-d)[:64]
        p = v[:, ix] / np.sqrt(np.maximum(d[ix], 1e-06))[None, :]
        pm = float(ply[:end].mean())
        ps = max(float(ply[:end].std()), 1.0)
        key = np.empty((n, 65), np.float32)
        for i in range(0, n, 50000):
            z = (f0[i:i + 50000] - mu.astype(np.float32)) @ p.astype(np.float32)
            pf = (ply[i:i + 50000].astype(np.float32) - pm) / ps * 0.5
            blk = np.column_stack([z, pf])
            blk /= np.maximum(np.linalg.norm(blk, axis=1, keepdims=True), 1e-08)
            key[i:i + len(blk)] = blk
        c = ns['fit_kmeans_cosine_r10'](key[:end], K=32, seed=20261122)
        val, cm, t = ns['fit_move_plda_r10'](c9d, starts, counts, dim_out=384)
        val128 = val[:, :128].copy()
        del c9d, f0, val
        gc.collect()
        w = np.exp(-ply.astype(float) / 120) * np.sqrt(np.clip(-lp9.astype(float), 0.05, 8))
        wn = np.empty_like(w)
        for lo, num in zip(starts, counts):
            lo = int(lo)
            num = int(num)
            wn[lo:lo + num] = w[lo:lo + num] / max(w[lo:lo + num].sum(), 1e-12)
        choice, _, meta = ns['compute_fisher_vlad'](key, val128, wn, c, starts, counts, end, tau=10.0, want_2nd=False)
        behavior, behmu, behsd = ns['compute_behav9d_dynamics'](lp9, ns['lp3k'], ns['ent9d'], ns['maxp9d'], ns['win9d'], ns['scr9d'], ply, starts, counts)
        sc, par = ns['run_pca_gplda_r10'](choice, qs, dim=512)
        sb, bpar = ns['run_pca_gplda_r10'](behavior, qs, dim=512)
        signals = {'expert_choice_vlad_gplda_q1': sc, 'expert_behavior_dynamics_gplda_q2': sb}
        query_count_plda = load_round_functions('query_count_plda')
        suite, params = query_count_plda['run_6way_q_plda_suite'](par['Z_ref_te'], qs, counts, 'expert_vlad_fisher_Choice9D32')
        for rid, name in [('length_weighted_choice_bayes_plda_q1', 'expert_vlad_fisher_Choice9D32__M6_LenWt_TwoCov_Q_Bayes'), ('choice_lda_cosine_score_mean_q3', 'expert_vlad_fisher_Choice9D32__M1_LDACos_ScoreMean'), ('query_aware_choice_bayes_plda_q5', 'expert_vlad_fisher_Choice9D32__M5_ExactTwoCov_Q_Bayes')]:
            signals[rid] = suite[name]
    if any((s.shape != (400, 600) or not np.isfinite(s).all() for s in signals.values())):
        raise ValueError('Invalid expert_vlad_fisher/query_count_plda selected signal')
    target = out / 'expert_vlad_fisher_query_count_plda_selected_signals.npz'
    np.savez(target, **signals, **{k: axes[k] for k in ('candidates', 'question_ids', 'num_games')})
    receipt = dict(passed=True, pool=registry.pool_name, selected_rules=list(signals), own_R10_fit=True, source_NN_training=False, query_answers_read=False, GPU=False, no_original_round_search_or_main=True, same_pool_Choice32_query_count_plda_dependency=True, selected_settings='Choice9D32 GPLDA; Behav9D dynamics GPLDA; Choice32 M6/M1/M5 Q-dependent readouts', score_artifact_sha256=digest(target), seconds=time.monotonic() - tick)
    (out / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
    return (signals, axes, receipt)
_sgf_macro_fusion_SIMULATOR = None

def _sgf_macro_fusion_macro_game(args):
    global _sgf_macro_fusion_SIMULATOR
    if _sgf_macro_fusion_SIMULATOR is None:
        ns = load_round_functions('sgf_macro_fusion')
        ns['NEIGH'] = tuple((tuple((j for j in (i - 19 if i // 19 > 0 else -1, i + 19 if i // 19 < 18 else -1, i - 1 if i % 19 > 0 else -1, i + 1 if i % 19 < 18 else -1) if j >= 0)) for i in range(361)))
        ns['OFF_3X3'] = [(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if (dx, dy) != (0, 0)]
        ns['OFF_5X5_D'] = [(dx, dy) for dx in range(-2, 3) for dy in range(-2, 3) if 0 < abs(dx) + abs(dy) <= 2]
        for field, offset in [('D4_PERMS_3X3', 'OFF_3X3'), ('D4_PERMS_5X5', 'OFF_5X5_D')]:
            ns[field] = [tuple((ns[offset].index(ns['d4_vec'](dx, dy, s)) for dx, dy in ns[offset])) for s in range(8)]
        _sgf_macro_fusion_SIMULATOR = ns
    return _sgf_macro_fusion_SIMULATOR['extract_game_sgf_macro_fusion'](*args)[-1]

def produce_sgf_macro_fusion(registry, out):
    import torch
    from threadpoolctl import threadpool_limits
    from concurrent.futures import ProcessPoolExecutor
    tick = time.monotonic()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    axes, order = registry.canonical_axes()
    if not np.array_equal(order, np.arange(7100)):
        raise ValueError('sgf_macro_fusion needs canonical metadata views')
    games = pd.concat([pd.read_parquet(registry.path('candidate_games_parquet')), pd.read_parquet(registry.path('query_games_parquet'))], ignore_index=True)
    if len(games) != 7100:
        raise ValueError('Need canonical7100 SGF games')
    black = games['color'].to_numpy(str) == 'B'
    args = list(zip(games['sgf_content'], games['color']))
    workers = int(registry.data.get('sgf_workers', 2))
    if workers < 1 or workers > os.cpu_count():
        raise ValueError('Invalid SGF worker count')
    if workers == 1:
        raw = np.asarray([_sgf_macro_fusion_macro_game(a) for a in args], dtype=np.float64)
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            raw = np.asarray(list(executor.map(_sgf_macro_fusion_macro_game, args, chunksize=20)), dtype=np.float64)
    ns = load_round_functions('sgf_macro_fusion')
    qs = [r[r >= 0] for r in axes['question_game_rows']]
    threads = int(registry.data.get('torch_threads_by_round', {}).get('sgf_macro_fusion', 3))
    torch.set_num_threads(threads)
    with threadpool_limits(2, user_api='blas'):
        x, mus, sds = ns['prep_within_color_r10'](raw, black)
        mu = x[:6000].mean(0, keepdims=True)
        sd = np.where(x[:6000].std(0, keepdims=True) > 1e-06, x[:6000].std(0, keepdims=True), 1.0)
        xs = np.clip((x - mu) / sd, -8, 8)
        xs /= np.maximum(np.linalg.norm(xs, axis=1, keepdims=True), 1e-08)
        xt = torch.from_numpy(xs[:6000].astype(np.float32))
        xq = torch.from_numpy(xs[6000:].astype(np.float32))
        y = torch.arange(600, dtype=torch.long).repeat_interleave(10)
        w = torch.zeros((600, xs.shape[1]), dtype=torch.float32, requires_grad=True)
        b = torch.zeros(600, dtype=torch.float32, requires_grad=True)
        opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=80, history_size=20, line_search_fn='strong_wolfe')

        def closure():
            opt.zero_grad()
            loss = torch.nn.functional.cross_entropy(xt @ w.T + b, y) + 0.5 * 0.02 * (w * w).sum() / 600.0
            loss.backward()
            return loss
        opt.step(closure)
        with torch.no_grad():
            gl = (xq @ w.T + b).numpy().astype(np.float64)
        signals = {'sgf_macro_board_ce_q1': np.stack([gl[g - 6000].mean(0) for g in qs])}
    if signals['sgf_macro_board_ce_q1'].shape != (400, 600) or not np.isfinite(signals['sgf_macro_board_ce_q1']).all():
        raise ValueError('Invalid sgf_macro_fusion selected signal')
    target = out / 'sgf_macro_fusion_selected_signals.npz'
    np.savez(target, **signals, **{k: axes[k] for k in ('candidates', 'question_ids', 'num_games')})
    receipt = dict(passed=True, pool=registry.pool_name, selected_rules=list(signals), own_R10_fit=True, source_NN_training=False, query_answers_read=False, GPU=False, no_original_round_search_or_main=True, selected_settings='PureSGF macroboard physics within-color normalization + FullCE.02 maxiter80', archived_AB_CE_head_reused=False, sgf_workers=workers, Torch_threads=threads, score_artifact_sha256=digest(target), seconds=time.monotonic() - tick)
    (out / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
    return (signals, axes, receipt)

def produce_tuned_temporal_readouts(registry, out):
    import torch
    from threadpoolctl import threadpool_limits
    from .reference_classifier import enroll_logits, normalize_question_scores
    tick = time.monotonic()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    axes, order = registry.canonical_axes()
    if not np.array_equal(order, np.arange(7100)):
        raise ValueError('tuned_temporal_readouts needs canonical logit metadata views')
    if 'game_color' not in axes:
        games = pd.concat([pd.read_parquet(registry.path('candidate_games_parquet')), pd.read_parquet(registry.path('query_games_parquet'))], ignore_index=True)
        axes['game_color'] = games['color'].to_numpy(str)
    av = registry.numpy_view()
    folder = registry.path('hpo_logits_dir')
    signals = {}
    fit_receipts = {}
    settings = json.loads((PACKAGE_ROOT / 'models/neural/encoders.json').read_text(encoding='utf-8'))
    torch.set_num_threads(2)
    for rid, label in [('temporal_cnn_residual_q1', 'temporal_tuned_a'), ('temporal_cnn_additive_q2', 'temporal_tuned_b')]:
        spec = registry.data.get('hpo_files', {}).get(label, label + '_game_logits.npy')
        if isinstance(spec, str):
            spec = {'path': spec}
        path = resolve_path(spec['path'], folder)
        value = av.load(path, mmap_mode='r', allow_pickle=False)
        if not isinstance(value, np.ndarray):
            if any((k in value for k in ('truth', 'answers', 'query_labels'))):
                raise ValueError('Query answers forbidden in HPO source artifact')
            if 'game_keys' in value:
                np.testing.assert_array_equal(value['game_keys'].astype(str), axes['game_keys'])
            value = value[spec.get('key', 'game_logits')]
        if value.shape != (7100, 2000) or value.dtype != np.float32:
            raise ValueError('Need canonical FP32 HPO [7100,2000] logits')
        limit = settings[label]['reference_blas_threads']
        with threadpool_limits(limit, user_api='blas'):
            result = enroll_logits(value, axes, compact_width=128, reference_l2=0.0125, reference_color_scale=0.5, research_head=True)
        result['receipt']['reference_blas_threads'] = limit
        signals[rid] = normalize_question_scores(result['raw_question_scores'], 'hpo')
        fit_receipts[rid] = result['receipt']
        np.savez(out / (label + '_R10_head.npz'), **result['head'])
    target = out / 'tuned_temporal_readouts_selected_signals.npz'
    np.savez(target, **signals, **{k: axes[k] for k in ('candidates', 'question_ids', 'num_games')})
    receipt = dict(passed=True, pool=registry.pool_name, selected_rules=list(signals), own_R10_fit=True, source_NN_training=False, query_answers_read=False, GPU=False, no_original_round_search_or_main=True, fit_receipts=fit_receipts, selected_settings='Frozen temporal_tuned_a and temporal_tuned_b; PCA128 color-balanced CE L2.0125 scale.5; HPO rowZ', score_artifact_sha256=digest(target), seconds=time.monotonic() - tick)
    (out / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
    return (signals, axes, receipt)

def produce_all_selected(registry, out, *, device='cpu'):
    import gc
    from .move_matching import produce as produce_move
    tick = time.monotonic()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    axes, _ = registry.canonical_axes()
    raw = {}
    reports = {}
    rich = None
    vlad = None
    jobs = [('paired_profile_gplda', produce_paired_profile_gplda), ('tuned_temporal_readouts', produce_tuned_temporal_readouts), ('choice_statistics', produce_choice_statistics), ('corner_early_fusion', produce_corner_early_fusion), ('context_vlad', produce_context_vlad), ('choice_fisher', produce_choice_fisher), ('nonlinear_normalization', produce_nonlinear_normalization), ('cross_color_dual_channel', produce_cross_color_dual_channel), ('expert_vlad_fisher_query_count_plda', produce_expert_vlad_fisher_query_count_plda), ('opening_choice_split', produce_opening_choice_split), ('sgf_macro_fusion', produce_sgf_macro_fusion), ('covariance_matching_multimodal_classifier', produce_covariance_matching_multimodal_classifier), ('expert_covariance', produce_expert_covariance), ('MOVE', produce_move)]
    for name, fn in jobs:
        kwargs = {'device': device} if name == 'MOVE' else {'choice_statistics_rich': rich} if name == 'corner_early_fusion' else {'nonlinear_normalization_vlad': vlad} if name == 'cross_color_dual_channel' else {}
        result = fn(registry, out / name, **kwargs)
        signals, standard_temporalrent, receipt = result[:3]
        for key in ('candidates', 'question_ids', 'num_games'):
            np.testing.assert_array_equal(standard_temporalrent[key], axes[key])
        for key, value in signals.items():
            if key in raw:
                raise ValueError('Duplicate selected leaf ' + key)
            raw[key] = value
        if name == 'choice_statistics':
            rich = result[3]['choice_statistics_Rich']
        elif name == 'corner_early_fusion':
            rich = None
        elif name == 'nonlinear_normalization':
            vlad = result[3]['nonlinear_normalization_VLAD']
        elif name == 'cross_color_dual_channel':
            vlad = None
        reports[name] = receipt
        (out / 'progress.json').write_text(json.dumps(dict(completed=list(reports), selected_signals=len(raw), seconds=time.monotonic() - tick), indent=2) + '\n', encoding='utf-8')
        del result, signals
        gc.collect()
    active = json.loads((PACKAGE_ROOT / 'models/ensemble/final.json').read_text(encoding='utf-8'))
    if isinstance(active, dict):
        active = active['active32']
    if set(raw) != set(active):
        raise ValueError('Active32 producer coverage mismatch: ' + str(set(active) ^ set(raw)))
    target = out / 'selected32_raw.npz'
    np.savez(target, **raw, **{k: axes[k] for k in ('candidates', 'question_ids', 'num_games')})
    receipt = dict(passed=True, pool=registry.pool_name, selected32_complete=True, selected_rules=active, stages=reports, full32_roots_or_final_graph_completed=False, query_answers_read=False, source_NN_training=False, teacher_forward=False, no_original_round_search_or_main=True, device=str(device), score_artifact_sha256=digest(target), seconds=time.monotonic() - tick)
    (out / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
    return (raw, axes, receipt)

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--registry', type=Path, required=True)
    p.add_argument('--round', choices=('paired_profile_gplda', 'choice_statistics', 'corner_early_fusion', 'context_vlad', 'choice_fisher', 'nonlinear_normalization', 'opening_choice_split', 'cross_color_dual_channel', 'sgf_macro_fusion', 'expert_covariance', 'covariance_matching_multimodal_classifier', 'expert_vlad_fisher_query_count_plda', 'tuned_temporal_readouts', 'MOVE', 'ALL32'), required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--device', default='cpu')
    args = p.parse_args(argv)
    r = PoolRegistry.read(args.registry)
    if args.round == 'MOVE':
        from .move_matching import produce
        result = produce(r, args.out, device=args.device)
    elif args.round == 'ALL32':
        result = produce_all_selected(r, args.out, device=args.device)
    else:
        result = {'paired_profile_gplda': produce_paired_profile_gplda, 'choice_statistics': produce_choice_statistics, 'corner_early_fusion': produce_corner_early_fusion, 'context_vlad': produce_context_vlad, 'choice_fisher': produce_choice_fisher, 'nonlinear_normalization': produce_nonlinear_normalization, 'opening_choice_split': produce_opening_choice_split, 'cross_color_dual_channel': produce_cross_color_dual_channel, 'sgf_macro_fusion': produce_sgf_macro_fusion, 'expert_covariance': produce_expert_covariance, 'covariance_matching_multimodal_classifier': produce_covariance_matching_multimodal_classifier, 'expert_vlad_fisher_query_count_plda': produce_expert_vlad_fisher_query_count_plda, 'tuned_temporal_readouts': produce_tuned_temporal_readouts}[args.round](r, args.out)
    print(json.dumps(result[2], indent=2))
if __name__ == '__main__':
    main()
