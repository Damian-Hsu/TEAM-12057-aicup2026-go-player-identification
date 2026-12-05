"""Build supported source assets and require the complete set for acceptance."""
from pathlib import Path
import argparse
import json
import subprocess
import sys
from .. import MODELS_DIR,PROJECT_ROOT
from .acceptance import validate_assets,validate_record
from .asset_registries import candidate_records, registry_path, raw_registry_for_read
from .strong_pair_residual import ASSETS as STRONG_PAIR_ASSETS
from .legacy_source_workflow import ASSETS as LEGACY_STANDARD_ASSETS
from .candidate_context_normalizers import ASSETS as CONTEXT_NORMALIZERS
from .candidate_context_head import ASSET as CONTEXT_HEAD
from .capacity_source_normalizers import ASSETS as CAPACITY_NORMALIZERS
from .source_linear_heads import SETTINGS as SOURCE_LINEAR_HEADS
from .weighted_pair_heads import ASSETS as WEIGHTED_PAIR_HEADS
from .reference_redraw_heads import ASSETS as REFERENCE_REDRAW_HEADS
from .quality_skip_heads import ASSETS as QUALITY_HEADS
from .augmented_color_gate import ASSET as AUGMENTED_GATE
from .source_move_coefficients import KC as MOVE_KC, RAW as MOVE_RAW

CPU_SOURCES={'source_subspace_geometric_behavior','source_subspace_local_shapes',
    'local_shape3_vocabulary','local_shape5_vocabulary','human_normalizer','standard_normalizer'}
FROZEN_SUBSPACES={
    'source_subspace_human_early_late', 'source_subspace_human_mean',
    'source_subspace_human_sampled_distribution', 'source_subspace_standard_early_late',
    'source_subspace_standard_mean', 'source_subspace_standard_sampled_distribution',
}
FROZEN_RELATION_NORMALIZERS={'relation_auxiliary_normalizer','relation_main_normalizer'}
PAIRED_NORMALIZERS={'paired_3k_normalizer','paired_9d_normalizer'}
FROZEN_QUALITY={'source_game_quality_normalizer','source_pair_quality_normalizer'}
COLOR_GATE_CLIP={'later6::color_gate_clip::source_gate_clip_before_AB'}
GAME_BAYES_CONTROL={'later6::game_bayes_linear_heads::KC_control6_s0_coefficients'}
SOURCE_RETRIEVAL={'standalone_human_retrieval','source_reference_embedding'}
SUPPORT_CORRECTOR={'source_support_corrector'}
CAPACITY_HEADS=WEIGHTED_PAIR_HEADS.keys()|REFERENCE_REDRAW_HEADS.keys()|QUALITY_HEADS.keys()
BOARD_SUBSPACES={'source_subspace_board_continuation':'board_encoder_continuation',
                 'source_subspace_board_final':'board_encoder_final'}
BOARD_ENCODERS=set(BOARD_SUBSPACES.values())
FROZEN_CPU_SOURCES=FROZEN_SUBSPACES|FROZEN_RELATION_NORMALIZERS|FROZEN_QUALITY|LEGACY_STANDARD_ASSETS.keys()|CONTEXT_NORMALIZERS.keys()|CAPACITY_NORMALIZERS.keys()|COLOR_GATE_CLIP|GAME_BAYES_CONTROL|SOURCE_RETRIEVAL|BOARD_SUBSPACES.keys()
CPU_SOURCES=CPU_SOURCES|PAIRED_NORMALIZERS
FROZEN_CNN={'temporal_balanced2000','temporal_residual1000','temporal_deep50'}
DERIVED_CNN={'temporal_cosine_a','temporal_cosine_b','temporal_tuned_a','temporal_tuned_b'}
FROZEN_RELATION={'relation_main','relation_auxiliary'}
FROZEN_RANK={'source_color_covariance','source_rank_covariances'}
FROZEN_CONDITIONAL={'conditional_choice_fold_0','conditional_choice_fold_1'}
GPU_SOURCES=FROZEN_CNN|DERIVED_CNN|FROZEN_RELATION|FROZEN_RANK|FROZEN_CONDITIONAL|STRONG_PAIR_ASSETS.keys()|SUPPORT_CORRECTOR|SOURCE_LINEAR_HEADS.keys()|CAPACITY_HEADS|{'source_mean_encoder',CONTEXT_HEAD,AUGMENTED_GATE}
MOVE_COEFFICIENTS={MOVE_KC,MOVE_RAW}
GPU_SOURCES=GPU_SOURCES|MOVE_COEFFICIENTS|BOARD_ENCODERS
RAW_CNN={'temporal_balanced2000','temporal_residual1000'}
PAIRED_GPU={'paired_same_profile','paired_cross_profile'}
READOUT_GPU={'reference_embedding'}
SUPPORTED=CPU_SOURCES|FROZEN_CPU_SOURCES|GPU_SOURCES|PAIRED_GPU|READOUT_GPU
POLICIES=('raw_sgf_project','verified_frozen_feature_library')

def fit_statistical_ensemble(source, output):
    """Fit the 19-channel ensemble and 14-channel shortlist on simulation scores."""
    from .statistical_ensemble import rebuild
    return rebuild(source, output)


def preflight(catalog=None,*,data_policy='raw_sgf_project'):
    """Inspect registered rebuild assets and report per-asset blockers without training.

    catalog defaults to models/training/catalog.json. data_policy selects independent
    raw SGFs or the explicit verified frozen library. Return ready/blocked/rebuilt
    names and supported entry lists after validating available records. Unsupported
    policy raises ValueError. This can read manifests, receipts and source evidence,
    but performs no large allocation, fitting, model forward or parameter update.
    """
    if data_policy not in POLICIES:raise ValueError('Unknown rebuild input policy')
    path=Path(catalog or MODELS_DIR/'training/catalog.json')
    data=json.loads(path.read_text(encoding='utf8'));blocked=[]
    records=candidate_records(data_policy)
    rebuilt=[]
    for item in data['assets']:
        name=item['name']
        entry=(f'python -m tools.training.workflow --asset {name} --execute'
               if data_policy==POLICIES[0] and name in RAW_CNN else item.get('entry'))
        if data_policy==POLICIES[0] and name=='temporal_deep50':
            entry='python -m tools.training.raw_deep50'
        if name not in records:
            blocked.append(dict(name=name,entry=entry,reasons=item['blockers']))
            continue
        try:
            validate_record(name,records[name],data_policy=data_policy)
        except (KeyError, ValueError, OSError, RuntimeError) as error:
            blocked.append(dict(name=name,entry=entry,reasons=[str(error)]))
        else:
            rebuilt.append(name)
    cpu_entries=CPU_SOURCES|FROZEN_CPU_SOURCES if data_policy==POLICIES[1] else CPU_SOURCES
    return dict(ready=not blocked,assets=len(data['assets']),blocked=blocked,
        rebuilt=rebuilt,supported_cpu_entries=sorted(cpu_entries),
        supported_gpu_entries=sorted((GPU_SOURCES if data_policy==POLICIES[1] else RAW_CNN)|PAIRED_GPU|READOUT_GPU),
        reference_fit_branches=len(data['reference_fit_branches']),large_allocation_started=False,data_policy=data_policy)

def rebuild_models(catalog=None,*,targets=None,data_policy='raw_sgf_project'):
    """Rebuild selected supported source assets in dependency order.

    Args:
        catalog: Optional training catalog used for final readiness checks.
        targets: Explicit asset names, or None for the supported set and complete
            final manifest validation.
        data_policy: raw_sgf_project or verified_frozen_feature_library; the policies
            keep independent extraction and historical-import evidence distinct.

    Return the policy's validated registry Path; explicit targets return the registry
    without claiming that all catalog assets are ready. Adds required normalizers,
    terminal Deep50 or auxiliary-relation parents before dispatching family builders.
    Can regenerate metadata, fit statistics, train on GPU, write logs/checkpoints and
    publish assets. Unknown targets raise NotImplementedError, invalid policy mixes
    raise ValueError, and missing/incomplete family prerequisites propagate. Archived
    submitted weights are not a fallback for a missing newly rebuilt source asset.
    """
    if data_policy not in POLICIES:raise ValueError('Unknown rebuild input policy')
    selected=(SUPPORTED if data_policy==POLICIES[1] else CPU_SOURCES|PAIRED_GPU|RAW_CNN|READOUT_GPU) if targets is None else set(targets)
    if not selected or not selected<=SUPPORTED:
        raise NotImplementedError('Training entries not yet assembled: '+', '.join(sorted(selected-SUPPORTED)))
    if selected&((GPU_SOURCES-RAW_CNN)|FROZEN_CPU_SOURCES) and data_policy!=POLICIES[1]:
        raise ValueError('These rebuild targets require the explicit verified_frozen_feature_library policy')
    if selected&SUPPORT_CORRECTOR:
        selected.add('temporal_cosine_a')
    if selected&(DERIVED_CNN|FROZEN_RANK):
        selected.add('temporal_deep50')
    if CONTEXT_HEAD in selected:
        selected.update(CONTEXT_NORMALIZERS)
    if selected&CAPACITY_HEADS:
        selected.update(CAPACITY_NORMALIZERS)
    if selected&(STRONG_PAIR_ASSETS.keys()|CONTEXT_NORMALIZERS.keys()|CAPACITY_NORMALIZERS.keys()|SOURCE_LINEAR_HEADS.keys()):
        selected.add('relation_auxiliary')
    if AUGMENTED_GATE in selected:
        selected.add('relation_auxiliary')
    if selected&MOVE_COEFFICIENTS:
        selected.update({'relation_auxiliary','standalone_human_retrieval'})
    selected.update(BOARD_SUBSPACES[name] for name in selected&BOARD_SUBSPACES.keys())
    selected.update(name+'_normalizer' for name in sorted(selected&FROZEN_RELATION))
    if selected&PAIRED_GPU:
        selected.add('paired_3k_normalizer')
        if 'paired_cross_profile' in selected:selected.add('paired_9d_normalizer')
    if 'source_subspace_geometric_behavior' in selected:
        from .behavior_workflow import rebuild
        rebuild()
    if selected&{'source_subspace_local_shapes','local_shape3_vocabulary','local_shape5_vocabulary'}:
        from .local_shape_workflow import rebuild
        rebuild()
    normalizers=selected&{'human_normalizer','standard_normalizer'}
    if selected&{'temporal_balanced2000','temporal_residual1000'}:normalizers.add('standard_normalizer')
    if data_policy==POLICIES[1] and selected&READOUT_GPU:normalizers.add('standard_normalizer')
    if 'temporal_deep50' in selected:normalizers.add('human_normalizer')
    if data_policy==POLICIES[0] and selected&RAW_CNN:normalizers.discard('standard_normalizer')
    if normalizers:
        if data_policy=='verified_frozen_feature_library':
            from .normalizer_workflow import prepare_sources
            from .frozen_normalizers import rebuild
            config=prepare_sources(execute=True)
            for name in sorted(normalizers):
                rebuild(name,'models/retrained/frozen_library/'+name,config.relative_to(PROJECT_ROOT))
        else:
            from .normalizer_workflow import rebuild
            rebuild(normalizers)
    if selected&FROZEN_SUBSPACES:
        from .frozen_source_subspaces import rebuild
        for name in sorted(selected&FROZEN_SUBSPACES):rebuild(name)
    if selected&LEGACY_STANDARD_ASSETS.keys():
        from .legacy_source_workflow import rebuild
        for name in sorted(selected&LEGACY_STANDARD_ASSETS.keys()):rebuild(name)
    if selected&FROZEN_RELATION_NORMALIZERS:
        from .frozen_relation_normalizers import rebuild
        for name in sorted(selected&FROZEN_RELATION_NORMALIZERS):rebuild(name)
    if selected&FROZEN_QUALITY:
        from .source_quality_workflow import rebuild
        rebuild()
    if selected&COLOR_GATE_CLIP:
        from .color_gate import rebuild
        rebuild()
    if selected&GAME_BAYES_CONTROL:
        from .game_bayes_control import rebuild
        rebuild()
    if selected&PAIRED_NORMALIZERS:
        if data_policy==POLICIES[1]:
            from .paired_normalizer_publication import rebuild
        else:
            from .paired_raw_normalizer_run import rebuild
        for name in sorted(selected&PAIRED_NORMALIZERS):rebuild(name)
    if selected&FROZEN_CNN:
        if data_policy==POLICIES[0]:
            from .raw_standard_workflow import rebuild
            for name in sorted(selected&RAW_CNN):rebuild(asset=name)
        else:
            from .cnn_workflow import rebuild
            for name in sorted(selected&FROZEN_CNN):rebuild(name)
    if selected&DERIVED_CNN:
        from .cnn_derived_workflow import rebuild
        for name in sorted(selected&DERIVED_CNN):rebuild(name)
    if selected&SUPPORT_CORRECTOR:
        from .source_support_corrector import rebuild
        rebuild()
    if selected&FROZEN_RANK:
        from .source_rank_workflow import rebuild
        rebuild()
    if selected&PAIRED_GPU:
        from .paired_model_publication import rebuild
        for name in sorted(selected&PAIRED_GPU):rebuild(name,data_policy=data_policy)
    if selected&FROZEN_RELATION:
        from .relation_publication import rebuild
        for name in sorted(selected&FROZEN_RELATION):rebuild(name)
    if AUGMENTED_GATE in selected or selected&MOVE_COEFFICIENTS:
        from .source_residual_relation import OUTPUT as pair_output, rebuild as rebuild_pairs
        if not (PROJECT_ROOT/pair_output/'receipt.json').is_file():rebuild_pairs()
    if selected&STRONG_PAIR_ASSETS.keys():
        from .strong_pair_residual import rebuild
        rebuild()
    if selected&CONTEXT_NORMALIZERS.keys():
        from .candidate_context_normalizers import rebuild
        rebuild()
    if CONTEXT_HEAD in selected:
        from .candidate_context_head import rebuild
        rebuild()
    if selected&CAPACITY_NORMALIZERS.keys():
        from .capacity_source_normalizers import rebuild
        rebuild()
    if selected&WEIGHTED_PAIR_HEADS.keys():
        from .weighted_pair_heads import rebuild
        for name in sorted(selected&WEIGHTED_PAIR_HEADS.keys()):rebuild(name)
    if selected&REFERENCE_REDRAW_HEADS.keys():
        from .reference_redraw_heads import rebuild
        rebuild()
    if selected&QUALITY_HEADS.keys():
        from .quality_skip_heads import rebuild
        rebuild()
    if selected&SOURCE_LINEAR_HEADS.keys():
        from .source_linear_heads import rebuild
        for name in sorted(selected&SOURCE_LINEAR_HEADS.keys()):rebuild(name)
    if AUGMENTED_GATE in selected:
        from .augmented_color_gate import rebuild
        rebuild()
    if selected&FROZEN_CONDITIONAL:
        from .conditional_choice_workflow import rebuild
        rebuild(selected&FROZEN_CONDITIONAL)
    if selected&READOUT_GPU:
        from .reference_readout import rebuild
        rebuild(data_policy=data_policy)
    if 'source_mean_encoder' in selected:
        from .metric_encoder import rebuild
        rebuild()
    for name in sorted(selected&SOURCE_RETRIEVAL):
        subprocess.run([sys.executable,'-X','utf8','-m','tools.training.frozen_retrieval',
                        '--asset',name,'--execute'],cwd=PROJECT_ROOT,check=True)
    if selected&MOVE_COEFFICIENTS:
        from .source_kc_move_bank import feature_inputs
        from .source_move_coefficients import rebuild
        feature_inputs(execute=True)
        if MOVE_RAW in selected:
            from .source_raw_move_bank import raw_feature_inputs
            raw_feature_inputs(execute=True)
        for name in sorted(selected&MOVE_COEFFICIENTS):rebuild(name)
    if selected&BOARD_ENCODERS:
        from .board_encoder_training import rebuild
        rebuild(selected&BOARD_ENCODERS)
    if selected&BOARD_SUBSPACES.keys():
        from .board_encoder_subspaces import rebuild
        for name in sorted(selected&BOARD_SUBSPACES.keys()):rebuild(name)
    manifest=raw_registry_for_read() if data_policy==POLICIES[0] else registry_path(data_policy)
    if targets is not None:return manifest
    if candidate_records(data_policy):return validate_assets(data_policy=data_policy)
    report=preflight(catalog,data_policy=data_policy)
    if not report['ready']:
        raise RuntimeError(f"Training graph is not bound: {len(report['blocked'])}/{report['assets']} source assets require verified rebuild inputs/entries; run tools.training.workflow for details")
    raise RuntimeError('Training outputs are not yet registered in models/retrained/assets.json')

def main():
    """Inspect rebuild readiness, or execute explicitly selected supported assets with --execute."""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute',action='store_true')
    parser.add_argument('--asset',action='append',choices=sorted(SUPPORTED))
    parser.add_argument('--data-policy',choices=POLICIES,default='raw_sgf_project')
    parser.add_argument('--statistical-scores',type=Path,help='Fit on a labeled source simulation NPZ')
    parser.add_argument('--coefficients-output',type=Path,
                        default=MODELS_DIR/'retrained/statistical_ensemble/statistical.json')
    args=parser.parse_args()
    if args.statistical_scores is not None:
        print(json.dumps(fit_statistical_ensemble(args.statistical_scores,args.coefficients_output),indent=2))
    elif args.execute:print(rebuild_models(targets=args.asset,data_policy=args.data_policy))
    else:print(json.dumps(preflight(data_policy=args.data_policy),indent=2))

if __name__=='__main__':main()
