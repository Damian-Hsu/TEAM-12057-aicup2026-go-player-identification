"""Validate newly rebuilt inference assets independently of archived model banks."""
from pathlib import Path
import hashlib
import json
import os
import tempfile
from .. import MODELS_DIR,PROJECT_ROOT
from ..modeling.temporal_cnn import file_sha256
from .portability import project_path,comparison_output,audit_bank
from .asset_registries import RAW_POLICY, FROZEN_POLICY, registry_path, raw_registry_for_read, candidate_records, read_records

def validate_record(name, record, *, root=PROJECT_ROOT, data_policy='raw_sgf_project'):
    """Validate one completed rebuild."""
    if data_policy not in {'raw_sgf_project','verified_frozen_feature_library'}:
        raise ValueError('Unknown rebuild input policy')
    root=Path(root).resolve();rebuilt=root/'models/retrained'
    path=project_path(record['path'],root=root);path.relative_to(rebuilt)
    receipt=project_path(record['receipt'],root=root);receipt.relative_to(rebuilt)
    if comparison_output(path,root=root) or comparison_output(receipt,root=root):
        raise ValueError('Cache-backed comparison output is not clean acceptance: '+name)
    if file_sha256(receipt)!=record['receipt_sha256']:
        raise ValueError('Rebuilt receipt SHA mismatch: '+name)
    proof=json.loads(receipt.read_text(encoding='utf8'))
    if (proof.get('acceptance_eligible') is not True or proof.get('passed') is not True
            or proof.get('complete') is not True or proof.get('historical_checkpoints_loaded') is not False):
        raise ValueError('Asset is not a completed independent rebuild: '+name)
    allowed={'raw_sgf_project'} if data_policy=='raw_sgf_project' else {'raw_sgf_project','verified_frozen_feature_library'}
    if proof.get('data_origin') not in allowed:
        raise ValueError('Missing clean raw-SGF training provenance: '+name)
    frozen=proof.get('data_origin')=='verified_frozen_feature_library'
    roster_only = (name == 'later6::color_gate_clip::source_gate_clip_before_AB'
                   and proof.get('historical_roster_values_read') is True
                   and proof.get('historical_feature_values_read') is False)
    initialization_only = (name == 'later6::game_bayes_linear_heads::KC_control6_s0_coefficients'
                           and proof.get('source_recipe_initialization_only') is True
                           and proof.get('historical_feature_values_read') is False
                           and proof.get('historical_roster_values_read') is False)
    if frozen and (proof.get('data_policy')!=data_policy or proof.get('fresh_sgf_extraction') is not False
            or (not (roster_only or initialization_only) and proof.get('historical_feature_values_read') is not True)
            or proof.get('historical_statistics_loaded') is not False):
        raise ValueError('Frozen-library rebuild policy or newly fitted parameter provenance differs: '+name)
    if name in {'local_shape3_vocabulary','local_shape5_vocabulary'}:
        if (proof.get('asset_name')!=name or proof.get('space')!='source_subspace_local_shapes'
                or proof.get('full_input_provenance_bound') is not True
                or proof.get('historical_statistics_loaded') is not False):
            raise ValueError('Local-shape vocabulary family or provenance differs: '+name)
    if name.startswith('source_subspace_'):
        if (proof.get('space')!=name or proof.get('historical_statistics_loaded') is not False
                or proof.get('full_input_provenance_bound') is not True
                or proof.get('source_selection_verified') is not True):
            raise ValueError('Source-statistic family or provenance differs: '+name)
    source=project_path(proof['source_manifest'],root=root)
    if file_sha256(source)!=proof['source_manifest_sha256']:
        raise ValueError('Rebuilt source manifest SHA mismatch: '+name)
    source_proof=audit_bank(source,root=root,data_policy=data_policy) if frozen else audit_bank(source,root=root)
    if frozen and source_proof.get('data_origin')!='verified_frozen_feature_library':
        raise ValueError('Frozen-library asset and source manifest origins differ')
    raw_cnn_steps={'temporal_balanced2000':37500,'temporal_residual1000':12500}
    if name=='reference_embedding' and (proof.get('asset_name')!=name or source_proof.get('schema')!='reference-readout-rebuild.v1'
            or source_proof.get('asset_name')!=name or source_proof.get('model_path')!=path.relative_to(root).as_posix()
            or proof.get('completed_steps')!=2352 or proof.get('selected_checkpoint_step')!=2352
            or proof.get('source_selection_verified') is not True or proof.get('full_input_provenance_bound') is not True):
        raise ValueError('Reference readout terminal CUDA rebuild provenance differs')
    if not frozen and name in raw_cnn_steps and (
            proof.get('asset_name')!=name or source_proof.get('asset_name')!=name
            or source_proof.get('model_path')!=path.relative_to(root).as_posix()
            or proof.get('completed_steps')!=raw_cnn_steps[name] or source_proof.get('completed_steps')!=raw_cnn_steps[name]
            or proof.get('selected_checkpoint_step')!=source_proof.get('selected_checkpoint_step')):
        raise ValueError('Raw-SGF Standard CNN family, weights or completed selection differs')
    if frozen and name.startswith('source_subspace_') and (source_proof.get('space')!=name
            or source_proof.get('statistics_path')!=path.relative_to(root).as_posix()):
        raise ValueError('Source-statistic family or published output differs')
    if name in {'board_encoder_continuation','board_encoder_final'}:
        if (not frozen or source_proof['schema']!='frozen-board-encoder.v1'
                or proof['asset_name']!=name or source_proof['asset_name']!=name
                or proof['completed_steps']!=source_proof['completed_steps']
                or proof['selected_checkpoint_step']!=source_proof['selected_checkpoint_step']
                or source_proof['model_path']!=path.relative_to(root).as_posix()):
            raise ValueError('Board encoder training, lineage or checkpoint selection differs: '+name)
    if name.startswith('legacy_standard_') and (
            not frozen or proof.get('asset_name')!=name or source_proof.get('asset_name')!=name
            or source_proof.get('statistics_path')!=path.relative_to(root).as_posix()
            or proof.get('source_selection_verified') is not True or proof.get('full_input_provenance_bound') is not True):
        raise ValueError('Original-format source statistics provenance differs: '+name)
    if frozen:
        catalog=json.loads((root/'models/training/catalog.json').read_text(encoding='utf8'))
        cnn_names={r['name'] for r in catalog['assets'] if r.get('family')=='source_cnn'}
        if name in cnn_names and (proof.get('asset_name')!=name or proof.get('asset_family')!='source_cnn'
                or source_proof.get('asset_name')!=name or source_proof.get('asset_family')!='source_cnn'
                or source_proof.get('model_path')!=path.relative_to(root).as_posix()
                or proof.get('completed_steps')!=source_proof.get('completed_steps')
                or proof.get('selected_checkpoint_step')!=source_proof.get('selected_checkpoint_step')
                or proof.get('full_input_provenance_bound') is not True
                or proof.get('source_selection_verified') is not True):
            raise ValueError('CNN family, selected weights or completed training provenance differs: '+name)
    if name in {'human_normalizer','standard_normalizer'}:
        if (proof.get('asset_name')!=name or source_proof.get('asset_name')!=name
                or proof.get('full_input_provenance_bound') is not True
                or proof.get('source_selection_verified') is not True
                or proof.get('historical_statistics_loaded') is not False):
            raise ValueError('CNN normalization family or fresh source provenance differs: '+name)
    if name in {'paired_same_profile','paired_cross_profile'}:
        if (proof.get('asset_name')!=name or proof.get('asset_family')!='paired_cnn'
                or source_proof.get('asset_name')!=name or source_proof.get('model_path')!=path.relative_to(root).as_posix()
                or source_proof.get('completed_steps')!=36075 or proof.get('completed_steps')!=36075
                or proof.get('selected_checkpoint_step')!=36075
                or proof.get('full_input_provenance_bound') is not True or proof.get('source_selection_verified') is not True):
            raise ValueError('Paired CNN original terminal model or source provenance differs: '+name)
    if name in {'paired_3k_normalizer','paired_9d_normalizer'}:
        if (proof.get('asset_name')!=name or source_proof.get('asset_name')!=name
                or source_proof.get('normalization_path')!=path.relative_to(root).as_posix()
                or proof.get('counts')!=source_proof.get('counts')
                or proof.get('full_input_provenance_bound') is not True
                or proof.get('source_selection_verified') is not True):
            raise ValueError('Paired normalization family, output or fit scope differs: '+name)
    if name in {'relation_main_normalizer','relation_auxiliary_normalizer'}:
        if (proof.get('asset_name')!=name or source_proof.get('asset_name')!=name
                or source_proof.get('normalization_path')!=path.relative_to(root).as_posix()
                or proof.get('counts')!=source_proof.get('counts')
                or proof.get('full_input_provenance_bound') is not True or proof.get('source_selection_verified') is not True):
            raise ValueError('Relation normalization family, output or source fit scope differs: '+name)
    residual_families={'strong_pair_residual','residual_width_controls','matched_pair_control',
        'quality_factorial','single_query_specialist','negative_pair_residual','regularized_pair_residual',
        'independent_seed_pair_residual'}
    if name.removeprefix('sourcehead::').split('::',1)[0] in residual_families:
        if (not frozen or proof.get('asset_name')!=name or source_proof.get('schema')!='frozen-strong-pair-residual.v1'
                or source_proof.get('outputs',{}).get(name)!=dict(path=path.relative_to(root).as_posix(),sha256=record['sha256'])
                or proof.get('full_input_provenance_bound') is not True or proof.get('source_selection_verified') is not True):
            raise ValueError('Strong pair residual output or source training provenance differs: '+name)
    if frozen and name in {'relation_main','relation_auxiliary'}:
        if (proof.get('asset_name')!=name or source_proof.get('schema')!='frozen-relation-publication.v1'
                or source_proof.get('asset_name')!=name or source_proof.get('model_path')!=path.relative_to(root).as_posix()
                or proof.get('completed_steps')!=source_proof.get('completed_steps')
                or proof.get('selected_checkpoint_step')!=source_proof.get('selected_checkpoint_step')
                or proof.get('full_input_provenance_bound') is not True or proof.get('source_selection_verified') is not True):
            raise ValueError('Relation family, selected EMA or input provenance differs: '+name)
    if name in {'source_game_quality_normalizer','source_pair_quality_normalizer'}:
        if (proof.get('asset_name')!=name or source_proof.get('schema')!='frozen-source-quality-normalizers.v1'
                or source_proof.get('outputs',{}).get(name)!=dict(path=path.relative_to(root).as_posix(),sha256=record['sha256'])
                or proof.get('full_input_provenance_bound') is not True or proof.get('source_selection_verified') is not True):
            raise ValueError('Source quality normalization output or provenance differs: '+name)
    if name == 'later6::color_gate_clip::source_gate_clip_before_AB':
        if (not frozen or not roster_only or proof['asset_name']!=name
                or source_proof.get('schema')!='frozen-source-color-gate-clip.v1'
                or source_proof['outputs'][name]!=dict(path=path.relative_to(root).as_posix(),sha256=record['sha256'])):
            raise ValueError('Colour gate source role fit or published bounds differ: '+name)
    if name == 'later6::game_bayes_linear_heads::KC_control6_s0_coefficients':
        if (not frozen or not initialization_only or proof['asset_name']!=name
                or source_proof.get('schema')!='source-game-bayes-initializer.v1'
                or proof['completed_steps']!=0 or proof['selected_checkpoint_step']!=0
                or source_proof['outputs'][name]!=dict(path=path.relative_to(root).as_posix(),sha256=record['sha256'])):
            raise ValueError('Game Bayes step-zero recipe or published coefficients differ: '+name)
    if name == 'source_support_corrector':
        if (not frozen or proof['asset_name']!=name or source_proof.get('schema')!='frozen-source-support-corrector.v1'
                or source_proof['asset_name']!=name or source_proof['model_path']!=path.relative_to(root).as_posix()
                or source_proof['training']['selected_epoch']!=proof['selected_epoch']):
            raise ValueError('Support corrector cross-fit or published parameters differ: '+name)
    if name in {'standalone_human_retrieval','source_reference_embedding'}:
        if (not frozen or source_proof['schema']!='frozen-retrieval-training.v1'
                or proof['asset_name']!=name or source_proof['asset_name']!=name
                or source_proof['model_path']!=path.relative_to(root).as_posix()
                or proof['completed_steps']!=source_proof['completed_steps']
                or proof['selected_checkpoint_step']!=source_proof['selected_checkpoint_step']):
            raise ValueError('Retrieval source roles or published checkpoint differ: '+name)
    if name in {'later6::whitened_choice_linear_readouts::BF_baseline_s50_coefficients',
                'later6::color_gate_heads::original_global_s10_coefficients'}:
        if (not frozen or source_proof['schema']!='source-original-linear-heads.v1'
                or proof['asset_name']!=name or source_proof['asset_name']!=name
                or proof['completed_steps']!=source_proof['recipe']['step']
                or proof['selected_checkpoint_step']!=proof['completed_steps']
                or source_proof['output_sha256']!=record['sha256']):
            raise ValueError('Source linear head training or published coefficients differ: '+name)
    if name == 'sourcehead::candidate_context_midrank::score_context_w64_lr0.003_s250':
        if (not frozen or source_proof['schema']!='frozen-source-candidate-score-context.v1'
                or proof['asset_name']!=name or source_proof['asset_name']!=name
                or source_proof['model_path']!=path.relative_to(root).as_posix()
                or proof['completed_steps']!=500 or proof['selected_checkpoint_step']!=250
                or source_proof['output_sha256']!=record['sha256']):
            raise ValueError('Candidate score context training or selected checkpoint differs: '+name)
    if name in {'linear_capacity_control::source_normalizer.npz','opposite_color_redraw_heads::source_normalizer.npz',
                'quality_skip_heads::source_normalizer.npz','reference_redraw_heads::source_normalizer.npz',
                'weighted_bayes_pair_heads::source_normalizer.npz'}:
        if (not frozen or source_proof['schema']!='frozen-capacity-source-normalizers.v1'
                or proof['asset_name']!=name
                or source_proof['outputs'][name]!=dict(path=path.relative_to(root).as_posix(),sha256=record['sha256'])):
            raise ValueError('Capacity-source fitted parameters or provenance differ: '+name)
    if name.startswith(('sourcehead::reference_redraw_heads::','sourcehead::opposite_color_redraw_heads::')):
        if (not frozen or source_proof['schema']!='frozen-source-reference-redraw-heads.v1'
                or proof['asset_name']!=name or proof['completed_steps']!=500
                or proof['selected_checkpoint_step']!=source_proof['selection'][name]['step']
                or source_proof['outputs'][name]!=dict(path=path.relative_to(root).as_posix(),sha256=record['sha256'])):
            raise ValueError('Reference redraw source training or published step differs: '+name)
    if name.startswith('sourcehead::weighted_bayes_pair_heads::'):
        if (not frozen or source_proof['schema']!='frozen-source-weighted-pair-head.v1'
                or proof['asset_name']!=name or source_proof['asset_name']!=name
                or proof['completed_steps']!=500 or source_proof['model_path']!=path.relative_to(root).as_posix()
                or proof['selected_checkpoint_step']!=source_proof['selected_checkpoint_step']
                or source_proof['output_sha256']!=record['sha256']):
            raise ValueError('Weighted Bayesian training or published step differs: '+name)
    if name.startswith(('sourcehead::quality_skip_heads::','sourcehead::linear_capacity_control::')):
        if (not frozen or source_proof['schema']!='frozen-quality-skip-heads.v1'
                or proof['asset_name']!=name or proof['completed_steps']!=500
                or proof['selected_checkpoint_step']!=source_proof['selected'][name]['step']
                or source_proof['outputs'][name]!=dict(path=path.relative_to(root).as_posix(),sha256=record['sha256'])):
            raise ValueError('Quality source training or published step differs: '+name)
    if name=='later6::color_gate_heads::augmented_gate_s10_coefficients':
        if (not frozen or source_proof['schema']!='frozen-source-augmented-color-gate.v1'
                or proof['asset_name']!=name or source_proof['asset_name']!=name
                or proof['completed_steps']!=500 or proof['selected_checkpoint_step']!=10
                or source_proof['output_sha256']!=record['sha256']):
            raise ValueError('Augmented colour gate training or published step differs: '+name)
    if name in {'later6::whitened_choice_linear_readouts::KC_evidence_s50_coefficients','move_evidence::source_coefficients'}:
        if (not frozen or source_proof['schema']!='frozen-source-move-readout-coefficients.v1'
                or proof['asset_name']!=name or source_proof['asset_name']!=name
                or proof['completed_steps_per_arm']!=500
                or proof['checkpoint_steps']!=source_proof['recipe']['snapshot_steps']
                or source_proof['output_sha256']!=record['sha256']):
            raise ValueError('Source move readout training or published coefficients differ: '+name)
    if name in {'candidate_context_midrank::source_normalizer.npz',
                'candidate_context_midrank::source_context_normalizer.npz'}:
        if (not frozen or proof.get('asset_name')!=name or source_proof.get('schema')!='frozen-candidate-context-normalizers.v1'
                or source_proof.get('outputs',{}).get(name)!=dict(path=path.relative_to(root).as_posix(),sha256=record['sha256'])
                or proof.get('full_input_provenance_bound') is not True or proof.get('source_selection_verified') is not True):
            raise ValueError('Candidate context normalization output or provenance differs: '+name)
    if name in {'source_color_covariance','source_rank_covariances'}:
        if (proof.get('asset_name')!=name or source_proof.get('schema')!='frozen-source-rank-priors.v1'
                or source_proof.get('outputs',{}).get(name)!=dict(path=path.relative_to(root).as_posix(),sha256=record['sha256'])
                or proof.get('full_input_provenance_bound') is not True or proof.get('source_selection_verified') is not True):
            raise ValueError('Source rank prior output or Deep50 provenance differs: '+name)
    if name in {'conditional_choice_fold_0','conditional_choice_fold_1'}:
        if (proof.get('asset_name')!=name or source_proof.get('schema')!='frozen-conditional-gru-rebuild.v1'
                or source_proof.get('asset_name')!=name or source_proof.get('model_path')!=path.relative_to(root).as_posix()
                or proof.get('completed_steps')!=500 or proof.get('selected_checkpoint_step')!=500
                or proof.get('full_input_provenance_bound') is not True or proof.get('source_selection_verified') is not True):
            raise ValueError('Conditional GRU ordered terminal weight or fold provenance differs: '+name)
    if frozen and name=='source_mean_encoder':
        if (proof.get('asset_name')!=name or source_proof.get('asset_name')!=name
                or proof.get('asset_family')!='source_representation'
                or source_proof.get('model_path')!=path.relative_to(root).as_posix()
                or proof.get('completed_steps')!=400 or source_proof.get('completed_steps')!=400
                or proof.get('selected_checkpoint_step')!=400 or source_proof.get('selected_checkpoint_step')!=400
                or proof.get('full_input_provenance_bound') is not True or proof.get('source_selection_verified') is not True):
            raise ValueError('Source mean encoder family, terminal weights or input provenance differs')
    if name in {'local_shape3_vocabulary','local_shape5_vocabulary'}:
        spec=json.loads(source.read_text(encoding='utf8'))
        key='shape'+name[len('local_shape')]+ '_vocabulary.npy'
        if spec['files'][key]['sha256']!=record['sha256']:
            raise ValueError('Vocabulary differs from its source representation: '+name)
    if file_sha256(path)!=record['sha256'] or proof['output_sha256']!=record['sha256']:
        raise ValueError('Rebuilt asset SHA mismatch: '+name)
    return proof


def validate_assets(manifest=None,*,data_policy='raw_sgf_project'):
    explicit=manifest is not None
    if not explicit:
        manifest=raw_registry_for_read() if data_policy==RAW_POLICY else registry_path(data_policy)
    manifest=Path(manifest).resolve()
    manifest.relative_to((MODELS_DIR/'retrained').resolve())
    records=read_records(manifest) if explicit else candidate_records(data_policy)
    catalog=json.loads((MODELS_DIR/'training/catalog.json').read_text(encoding='utf8'))
    required={item['name'] for item in catalog['assets']}
    if required-set(records):raise RuntimeError('Missing rebuilt inference assets: '+', '.join(sorted(required-set(records))))
    for name in sorted(required):
        validate_record(name,records[name],data_policy=data_policy)
    if not explicit and data_policy==FROZEN_POLICY and records!=read_records(manifest):
        return _write_combined_manifest(manifest.parent, {name:records[name] for name in sorted(required)})
    return manifest


def _write_combined_manifest(directory, records):
    """Publish the exact validated selection when both registries supplied assets."""
    contents=(json.dumps(records,indent=2,sort_keys=True)+'\n').encode()
    digest=hashlib.sha256(contents).hexdigest()
    target=directory/f'assets_verified_frozen_{digest}.json'
    if not target.exists():
        with tempfile.NamedTemporaryFile(dir=directory, prefix='assets-selection-', suffix='.tmp', delete=False) as handle:
            handle.write(contents)
            handle.flush()
            os.fsync(handle.fileno())
        Path(handle.name).replace(target)
    if target.read_bytes()!=contents:
        raise ValueError('Existing combined registry does not match the validated selection')
    return target
