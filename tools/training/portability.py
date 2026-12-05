"""Resolve training inputs without absolute paths or links outside the project."""
from pathlib import Path,PureWindowsPath
import json
from .. import PROJECT_ROOT
from ..modeling.temporal_cnn import file_sha256

def project_path(reference,*,root=PROJECT_ROOT,base=None,must_exist=True):
    text=str(reference)
    if Path(text).is_absolute() or PureWindowsPath(text).drive or '${' in text:
        raise ValueError('Portable references must be project-contained relative paths: '+text)
    root=Path(root).resolve();base=Path(base or root).resolve();base.relative_to(root)
    path=(base/text.replace('\\','/')).resolve()
    try:path.relative_to(root)
    except ValueError:raise ValueError('Resolved path escapes project, including link targets: '+text) from None
    if must_exist and not path.exists():raise FileNotFoundError(path)
    return path

def checked_record(record,*,root=PROJECT_ROOT,base=None,verify_hash=True):
    path=project_path(record['path'],root=root,base=base)
    if verify_hash and record.get('sha256') and file_sha256(path)!=record['sha256']:
        raise ValueError('Pinned input SHA mismatch: '+record['path'])
    return path

def raw_config_preflight(config,*,root=PROJECT_ROOT,verify_hashes=True):
    root=Path(root).resolve();config=project_path(config,root=root)
    spec=json.loads(config.read_text(encoding='utf8'))
    checked_record(spec['roster'],root=root,verify_hash=verify_hashes)
    for record in spec['raw_sources']:checked_record(record,root=root,verify_hash=verify_hashes)
    checked_record(spec['extractor']['checkpoint'],root=root,verify_hash=verify_hashes)
    project_path(spec['output'],root=root,must_exist=False)
    return dict(passed=True,origin='raw_sgf_project',relative_references_only=True,resolved_targets_inside_project=True,
        unavailable_external_paths_required=False,raw_source_files=len(spec['raw_sources']))

def audit_bank(manifest,*,root=PROJECT_ROOT,data_policy='raw_sgf_project'):
    root=Path(root).resolve();manifest=Path(manifest).resolve();manifest.relative_to(root)
    spec=json.loads(manifest.read_text(encoding='utf8'))
    if spec.get('schema')=='frozen-legacy-source-statistics.v1':
        if data_policy!='verified_frozen_feature_library':
            raise ValueError('Original-format statistics require the verified frozen library')
        from .legacy_source_workflow import audit_inputs
        return audit_inputs(manifest,root=root)
    if spec.get('schema')=='reference-readout-rebuild.v1':
        if spec.get('data_origin')!=data_policy:raise ValueError('Reference readout requires its selected input policy')
        from .reference_readout import audit
        return audit(manifest,root=root)
    if spec.get('schema')=='frozen-source-metric-encoder.v1':
        if data_policy!='verified_frozen_feature_library':raise ValueError('Source metric weights require explicit frozen-library policy')
        from .metric_encoder import audit_inputs
        return audit_inputs(manifest,root=root)
    if spec.get('schema')=='frozen-source-color-gate-clip.v1':
        if data_policy!='verified_frozen_feature_library':raise ValueError('Colour gate requires explicit frozen-library policy')
        from .color_gate import audit
        return audit(manifest,root=root)
    if spec.get('schema')=='source-game-bayes-initializer.v1':
        if data_policy!='verified_frozen_feature_library':raise ValueError('Game Bayes initializer requires explicit frozen-library policy')
        from .game_bayes_control import audit
        return audit(manifest,root=root)
    if spec.get('schema')=='frozen-source-support-corrector.v1':
        if data_policy!='verified_frozen_feature_library':raise ValueError('Support corrector requires explicit frozen-library policy')
        from .source_support_corrector import audit_inputs
        return audit_inputs(manifest,root=root)
    if spec.get('schema')=='frozen-retrieval-training.v1':
        if data_policy!='verified_frozen_feature_library':raise ValueError('Retrieval weights require explicit frozen-library policy')
        from .frozen_retrieval import audit_inputs
        return audit_inputs(manifest,root=root)
    if spec.get('schema')=='source-original-linear-heads.v1':
        if data_policy!='verified_frozen_feature_library':raise ValueError('Source linear heads require explicit frozen-library policy')
        from .source_linear_heads import audit_inputs
        return audit_inputs(manifest,root=root)
    if spec.get('schema')=='frozen-source-candidate-score-context.v1':
        if data_policy!='verified_frozen_feature_library':raise ValueError('Candidate score context requires explicit frozen-library policy')
        from .candidate_context_head import audit_inputs
        return audit_inputs(manifest,root=root)
    if spec.get('schema')=='frozen-capacity-source-normalizers.v1':
        if data_policy!='verified_frozen_feature_library':raise ValueError('Capacity normalizers require explicit frozen-library policy')
        from .capacity_source_normalizers import audit_inputs
        return audit_inputs(manifest,root=root)
    if spec.get('schema') in {'frozen-source-weighted-pair-head.v1','frozen-source-reference-redraw-heads.v1'}:
        if data_policy!='verified_frozen_feature_library':raise ValueError('Source residual heads require explicit frozen-library policy')
        if spec['schema']=='frozen-source-weighted-pair-head.v1':
            from .weighted_pair_heads import audit_inputs
        else:
            from .reference_redraw_heads import audit_inputs
        return audit_inputs(manifest,root=root)
    if spec.get('schema')=='frozen-quality-skip-heads.v1':
        if data_policy!='verified_frozen_feature_library':raise ValueError('Quality skip heads require explicit frozen-library policy')
        from .quality_skip_heads import audit_inputs
        return audit_inputs(manifest,root=root)
    if spec.get('schema')=='frozen-source-augmented-color-gate.v1':
        if data_policy!='verified_frozen_feature_library':raise ValueError('Augmented color gate requires explicit frozen-library policy')
        from .augmented_color_gate import audit_inputs
        return audit_inputs(manifest,root=root)
    if spec.get('schema')=='frozen-source-move-readout-coefficients.v1':
        if data_policy!='verified_frozen_feature_library':raise ValueError('Move readouts require explicit frozen-library policy')
        from .source_move_coefficients import audit_inputs
        return audit_inputs(manifest,root=root)
    if spec.get('schema') in {'frozen-board-encoder.v1','frozen-board-source-subspace.v1'}:
        if data_policy!='verified_frozen_feature_library':raise ValueError('Board rebuilds require explicit frozen-library policy')
        if spec['schema']=='frozen-board-encoder.v1':
            from .board_encoder_training import audit_inputs
        else:
            from .board_encoder_subspaces import audit_inputs
        return audit_inputs(manifest,root=root)
    if spec.get('schema')=='frozen-game-source-subspace.v1':
        if data_policy!='verified_frozen_feature_library':raise ValueError('Frozen game source statistics require explicit input policy')
        from .frozen_source_subspaces import audit_inputs
        return audit_inputs(manifest,root=root)
    if spec.get('schema')=='frozen-source-quality-normalizers.v1':
        if data_policy!='verified_frozen_feature_library':raise ValueError('Source quality normalization requires explicit frozen-library policy')
        from .source_quality_workflow import audit
        return audit(manifest,root=root)
    if spec.get('schema')=='frozen-source-rank-priors.v1':
        if data_policy!='verified_frozen_feature_library':raise ValueError('Source rank priors require explicit frozen-library policy')
        from .source_rank_workflow import audit
        return audit(manifest,root=root)
    if spec.get('schema')=='frozen-conditional-gru-rebuild.v1':
        if data_policy!='verified_frozen_feature_library':raise ValueError('Conditional GRU requires explicit frozen-library policy')
        from .conditional_choice_workflow import audit
        return audit(manifest,root=root)
    if spec.get('schema')=='frozen-relation-normalizer-inputs.v1':
        if data_policy!='verified_frozen_feature_library':raise ValueError('Relation normalization requires the explicit frozen-library policy')
        from .frozen_relation_normalizers import audit_inputs
        return audit_inputs(manifest,root=root)
    if spec.get('schema')=='frozen-relation-publication.v1':
        if data_policy!='verified_frozen_feature_library':raise ValueError('Relation EMA requires the explicit frozen-library policy')
        from .relation_publication import audit
        return audit(manifest,root=root)
    if spec.get('schema')=='frozen-strong-pair-residual.v1':
        if data_policy!='verified_frozen_feature_library':raise ValueError('Strong pair residual training requires explicit frozen-library policy')
        from .strong_pair_residual import audit_inputs
        return audit_inputs(manifest,root=root)
    if spec.get('schema')=='frozen-candidate-context-normalizers.v1':
        if data_policy!='verified_frozen_feature_library':
            raise ValueError('Candidate context normalization requires the verified frozen library')
        from .candidate_context_normalizers import audit_inputs
        return audit_inputs(manifest,root=root)
    if spec.get('schema')=='frozen-derived-cnn-publication.v1':
        if data_policy!='verified_frozen_feature_library':raise ValueError('Derived CNN weights require the explicit frozen-library policy')
        from .cnn_derived_publication import audit
        return audit(manifest,root=root)
    if spec.get('schema')=='frozen-cnn-publication.v1':
        if data_policy!='verified_frozen_feature_library':
            raise ValueError('Frozen CNN weights require the explicit frozen-library policy')
        from .cnn_publication import audit
        return audit(manifest,root=root)
    if spec.get('schema')=='paired-cnn-terminal.v1':
        if spec.get('data_origin')!=data_policy:
            raise ValueError('Paired CUDA terminal manifest requires its selected input policy')
        from .paired_model_publication import audit_inputs
        return audit_inputs(manifest,root=root)
    if spec.get('schema')=='raw-sgf-paired-normalizer.v1':
        from .paired_raw_normalizer_run import audit_inputs
        return audit_inputs(manifest,root=root)
    if spec.get('schema')=='frozen-paired-normalizer.v1':
        if data_policy!='verified_frozen_feature_library':raise ValueError('Paired normalization requires explicit frozen-library policy')
        from .paired_normalizer_publication import audit_inputs
        return audit_inputs(manifest,root=root)
    if spec.get('schema')=='frozen-cnn-normalizer-inputs.v1':
        if data_policy!='verified_frozen_feature_library':
            raise ValueError('Frozen feature inputs require an explicit frozen-library policy')
        from .normalizer_revalidation import audit
        return audit(manifest,root=root)
    if spec.get('schema')=='primary-index-source-bank.v1' or spec.get('origin')=='historical_import':
        raise ValueError('Historical indexed source banks are comparison-only, not acceptance training inputs')
    if spec.get('schema')=='raw-sgf-source-aggregates.v1':
        return audit_source_aggregates(manifest,root=root)
    if spec.get('schema')=='raw-sgf-cnn-normalizer-inputs.v1':
        from .cnn_normalizer_run import audit_inputs
        return audit_inputs(manifest,root=root)
    if spec.get('schema') in ('raw-sgf-balanced-cnn-publication.v1','raw-sgf-residual-cnn-publication.v1'):
        from .raw_standard_publication import audit
        return audit(manifest,root=root)
    if spec.get('schema')=='primary-index-fresh-source-bank.v1':
        from ..modeling.fresh_source_bank import FreshIndexedSourceBank
        with FreshIndexedSourceBank(manifest,spec['feature_profile'],root=root) as bank:
            return bank.audit()
    if spec.get('data_origin')!='raw_sgf_project' or not spec.get('complete'):
        raise ValueError('Training bank is not a complete project raw-SGF rebuild')
    for record in spec['banks']:checked_record(record,root=root,base=manifest.parent)
    checked_record(spec['layout'],root=root,base=manifest.parent)
    config=checked_record(spec['raw_rebuild_manifest'],root=root,base=manifest.parent)
    raw_config_preflight(config.relative_to(root),root=root)
    return dict(passed=True,manifest_sha256=file_sha256(manifest),data_origin='raw_sgf_project')


def audit_source_aggregates(manifest,*,root=PROJECT_ROOT):
    """Validate complete raw-SGF behavior data."""
    import numpy as np
    import pandas as pd
    root=Path(root).resolve()
    manifest=Path(manifest).resolve();manifest.relative_to(root)
    spec=json.loads(manifest.read_text(encoding='utf8'))
    from . import geometric_behavior,local_shape_data
    providers={module.SPACE:module for module in (geometric_behavior,local_shape_data)}
    if spec.get('space') not in providers:
        raise ValueError('Unsupported raw-SGF aggregate family')
    provider=providers[spec['space']];SPACE=provider.SPACE;plan=provider.plan
    if (spec['schema']!='raw-sgf-source-aggregates.v1' or spec['space']!=SPACE
            or spec['data_origin']!='raw_sgf_project' or spec['complete'] is not True
            or spec['smoke_only'] is not False
            or spec['historical_feature_values_read'] is not False or spec['model_weights_read'] is not False):
        raise ValueError('Source aggregates are not a complete independent raw-SGF rebuild')
    config=checked_record(spec['source_config'],root=root)
    expected=plan(config.relative_to(root),root=root)
    if (not expected['ready'] or spec['inputs']!=expected['inputs']
            or spec['feature_code']!=expected['feature_code']
            or spec['games']!=expected['games'] or spec['players']!=expected['players']
            or spec['raw_sources']!=expected['_raw_sources']):
        raise ValueError('Source aggregate recipe or full roster differs')
    paths={name:checked_record(record,root=root,base=manifest.parent) for name,record in spec['files'].items()}
    values=np.load(paths['values.npy'],mmap_mode='r',allow_pickle=False)
    if values.shape!=(expected['games'],expected['width']) or values.dtype!=np.float32:
        raise ValueError('Source aggregate dimensions or precision differ')
    metadata=pd.read_parquet(paths['source_rows.parquet'])
    pd.testing.assert_frame_equal(metadata,expected['_rows'])
    with np.load(paths['layout.npz'],allow_pickle=False) as layout:
        if str(layout['role'])!='source_training':
            raise ValueError('Source-training role layout is required')
        np.testing.assert_array_equal(layout['training'],np.arange(len(metadata)))
        np.testing.assert_array_equal(layout['labels'],metadata.player_id.to_numpy(dtype=str))
    return dict(passed=True,manifest_sha256=file_sha256(manifest),data_origin='raw_sgf_project',
        space=SPACE,games=expected['games'],players=expected['players'],acceptance_eligible=False)

def comparison_output(path,*,root=PROJECT_ROOT):
    root=Path(root).resolve();path=Path(path).resolve();path.relative_to(root)
    file=root/'models/training/comparison_runs.json'
    if not file.exists():return False
    data=json.loads(file.read_text(encoding='utf8'))
    return any(path.is_relative_to(project_path(p,root=root,must_exist=False)) for p in data['excluded_output_roots'])
