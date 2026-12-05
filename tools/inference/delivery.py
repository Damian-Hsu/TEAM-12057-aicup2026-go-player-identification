"""Select submitted or rebuilt parameters and validate a generated submission.

prepare_delivery constructs the shared Pipeline; run_delivery executes it and
cleans cheap inputs after successful CSV validation. preflight inspects assets,
historical coverage, runtime, and capacity, or lists rebuild-entry gaps.
verify_submission enforces legality and records exact comparison separately.
"""
from dataclasses import replace
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
from uuid import uuid4

from .. import FEATURES_DIR, PROJECT_ROOT
from ..features.index import FeatureIndex, file_sha256
from ..features.human_official_aggregates import NAME as HUMAN_AGGREGATES
from ..progress import track
from ..training.asset_registries import FROZEN_POLICY
from ..training.portability import checked_record
from ..validate.submission import ORIGINAL_SUBMISSION_SHA256, compare, read
from .submission import validate_rankings


ORIGINAL_BRANCHES = {'historical_teacher_original_official_game_aggregates':
    'legacy_standard_early_late, legacy_standard_mean, legacy_standard_sampled_distribution'}
UPDATED_BRANCHES = {
    'historical_teacher_standard_official': 'temporal_balanced2000, temporal_residual1000, reference_move_match',
    'historical_teacher_updated_official_game_aggregates': 'evidence_ensemble standard statistics',
    HUMAN_AGGREGATES: 'evidence_ensemble HumanSL head and source statistics',
    'historical_human_centered_3k': 'standalone_human_retrieval, HumanSL CNNs, relations and 3K policy producers',
    'historical_human_moveset_3k': 'evidence_ensemble move-set nearest-neighbor branch',
    'historical_human_raw_9d': 'paired_cross_profile and 9D feature banks',
    'historical_human_policy_9d_official': '9D policy producers',
    'historical_board_encoder_continuation_game_aggregates': 'board_encoder_continuation',
    'historical_board_encoder_final_game_aggregates': 'board_encoder_final',
}


def _historical_view_counts(db, root, pools):
    """Count exact indexed archive slices with an available shard, once per pool and recipe."""
    counts = Counter()
    if not db.execute("SELECT 1 FROM sqlite_master WHERE name='historical_view_axes'").fetchone():
        return counts
    recipes = (*ORIGINAL_BRANCHES, *UPDATED_BRANCHES)
    # Scan the source-keyed archive table once, then look up each pool membership and slice.
    rows = db.execute(f"""
        WITH matched AS (
            SELECT DISTINCT m.pool,a.game_id,a.color,a.extractor_id,a.shard_id
            FROM historical_view_axes a
            CROSS JOIN extractors e USING(extractor_id)
            CROSS JOIN memberships m ON m.game_id=a.game_id AND m.color=a.color
            CROSS JOIN features f ON (f.game_id,f.color,f.extractor_id,f.shard_id,f.row_start,f.n_rows)
                                   = (a.game_id,a.color,a.extractor_id,a.shard_id,a.row_start,a.n_rows)
            CROSS JOIN historical_sources h USING(source_key)
            WHERE h.origin='historical_import' AND m.dataset='official'
              AND m.pool IN ({','.join('?' for _ in pools)})
              AND e.name IN ({','.join('?' for _ in recipes)})
        )
        SELECT matched.pool,e.name,s.path,COUNT(*) FROM matched
        JOIN extractors e USING(extractor_id) JOIN shards s USING(shard_id,extractor_id)
        GROUP BY matched.pool,matched.extractor_id,matched.shard_id
        """, (*pools, *recipes))
    for pool, recipe, relative, count in rows:
        path = (root / relative).resolve()
        if path.is_relative_to(root) and path.is_file():
            counts[pool, recipe] += count
    return counts


def submitted_feature_coverage(features_dir=FEATURES_DIR, *, pools=('pub','priv','pub2','priv2')):
    """Report indexed historical coverage for the requested official pools.

    Args:
        features_dir: Library root containing index.sqlite and relative shard paths.
        pools: Official pool names; old and updated formats use different recipes.

    Returns:
        A dictionary with per-pool coverage and ``missing_features`` records naming
        the pool, dependent branches, recipe, and missing view count.

    The index is opened read-only. Availability requires a historical_import source,
    a contained existing shard, and the expected indexed membership. This is a
    metadata/existence check, not a new full-array SHA or numeric parity audit.
    """
    from ..validate.features import fresh_coverage
    root = Path(features_dir).resolve()
    report = {}
    missing = []
    pools = tuple(pools)
    with FeatureIndex(root/'index.sqlite',read_only=True) as index:
        historical = _historical_view_counts(index.db, root, pools)
        for pool in pools:
            branches = UPDATED_BRANCHES if pool in ('pub2','priv2') else ORIGINAL_BRANCHES
            report[pool] = fresh_coverage(root,pools=(pool,),names=tuple(branches))
            for recipe, branch in branches.items():
                info = report[pool][f'{pool}/{recipe}']
                available = historical[pool, recipe]
                count = max(info['missing_views'],info['views']-available)
                info.update(original_available_views=available,missing_views=count)
                if count:
                    missing.append(dict(pool=pool,branch=branch,recipe=recipe,missing_views=count))
    return dict(pools=report,missing_features=missing)


def require_submitted_features(features_dir, *, pools=('pub','priv','pub2','priv2')):
    """Return historical coverage or raise LookupError listing missing pool/branch/recipe views."""
    report = submitted_feature_coverage(features_dir,pools=pools)
    if report['missing_features']:
        details = '\n'.join(f"{item['pool']} | {item['branch']} | {item['recipe']} | missing {item['missing_views']} views"
                            for item in report['missing_features'])
        raise LookupError(f'Missing original submitted features:\n{details}')
    return report


def submitted_assets(root=PROJECT_ROOT):
    """Verify bundled submitted parameters and return their manifest path.

    ``root`` must contain models/assets.json and the functional training catalog.
    Every manifest name must match the catalog; checked_record verifies each file's
    recorded identity. Parameters must live under models outside retrained/training
    with a supported extension. Mismatches raise ValueError; file errors propagate.
    Only reads files and displays parameter-verification progress.
    """
    manifest = root/'models/assets.json'
    records = json.loads(manifest.read_bytes())
    catalog = json.loads((root/'models/training/catalog.json').read_bytes())
    if set(records)!={item['name'] for item in catalog['assets']}:
        raise ValueError('The submitted assets do not match the functional training catalog')
    for name,record in track(records.items(),desc='Verifying submitted parameters',unit='asset'):
        file = checked_record(record,root=root)
        relative = file.relative_to(root/'models')
        if relative.parts[0] in ('retrained','training') or file.suffix not in ('.pt','.npz','.json','.npy'):
            raise ValueError('Unexpected submitted inference input: '+name)
    return manifest


def verify_submission(output, reference, data_root):
    """Validate a generated CSV and write its adjacent comparison JSON.

    Args:
        output: Existing generated CSV to validate; its bytes are never modified.
        reference: Optional separate CSV, read only after output validation.
        data_root: Official pool files and submission template used for legality.

    Returns:
        A report whose top-level ``passed`` means legality passed. SHA equality and
        ordered Top-5 agreement are informational; when a reference is supplied,
        ``comparison.passed`` and ``exact_match`` retain the exact-match result.

    Raises:
        ValueError: The CSV has an invalid header, rows, IDs, pool candidates, repeated
            choices, template order, or overlapping reference/output/report paths.

    Writes ``output.with_suffix('.comparison.json')``. CSV reading errors propagate.
    No score, fitting parameter, prediction, or CSV row is changed to match reference.
    """
    output = Path(output)
    path = output.with_suffix('.comparison.json')
    _check_reference_path(output, reference)
    if reference is not None:
        comparison = compare(output, reference, data_root=data_root, require_template_order=True)
        digest = comparison['csv_sha256']
        questions = comparison['questions']
        comparison_fields = dict(comparison=comparison, exact_match=comparison['passed'],
                                 **{k: v for k, v in comparison.items() if k != 'passed'})
    else:
        rankings = read(output)
        template = validate_rankings(rankings, data_root)
        if list(rankings) != template:
            raise ValueError('Submission rows must follow the official template order')
        digest = file_sha256(output)
        questions = len(rankings)
        comparison_fields = {}
    exact = digest==ORIGINAL_SUBMISSION_SHA256
    report = dict(passed=True,validation_policy='official_submission_legality',
        questions=questions,csv_sha256=digest,csv_sha256_equal=exact,
        ordered_top5_matches=questions if exact else None,comparison_informational=True)
    report.update(comparison_fields)
    path.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    return report


def _check_reference_path(output, reference):
    if reference is not None and Path(reference).resolve() in {
        output.resolve(), output.with_suffix('.comparison.json').resolve()
    }:
        raise ValueError('The internal reference CSV must be separate from both generated outputs')


def scratch_entries(root=PROJECT_ROOT):
    """Return catalog rebuild-entry counts, missing names, and source-input preflights without training."""
    from ..training.workflow import SUPPORTED
    from ..training.legacy_source_workflow import ASSETS as legacy_assets, preflight as legacy_preflight
    from ..training.candidate_context_normalizers import preflight as context_preflight
    from ..training.board_encoder_training import preflight as board_preflight
    rows = json.loads((root/'models/training/catalog.json').read_bytes())['assets']
    required = {item['name'] for item in rows}
    legacy_inputs = [legacy_preflight(name, root=root) for name in sorted(required & legacy_assets.keys())]
    board = board_preflight(root=root)
    board_inputs = {key:board[key] for key in ('ready','gpu','control_ready','capacity_ready','minimum_free_bytes')}
    return dict(required=len(required),implemented=len(required & SUPPORTED),missing=sorted(required-SUPPORTED),
                legacy_standard_inputs=legacy_inputs,candidate_context_inputs=context_preflight(root),
                board_encoder_inputs=board_inputs)


def preflight(*, train_from_scratch=False):
    """Inspect the selected delivery mode without producing predictions.

    ``train_from_scratch=False`` verifies submitted assets, the pinned reference CPU
    runtime, the disk plan, and historical-feature coverage. True returns rebuild
    entry/source prerequisites instead. Missing files and invalid identities fail
    normally; the returned disk estimate does not allocate its planned bytes.
    """
    if train_from_scratch:
        return scratch_entries()
    from .temporal_runtime import preflight as reference_preflight
    manifest = submitted_assets()
    return dict(assets=len(json.loads(manifest.read_bytes())),reference_runtime=reference_preflight(),
                disk_plan=disk_plan(),**submitted_feature_coverage())


def disk_plan(features_dir=FEATURES_DIR):
    """Estimate additional inference storage from indexed updated-pool positions.

    Return per-position materialization widths, input/work bytes, free bytes, and
    the minimum free space under the same capacity policy used by writers. The
    estimate assumes same-run raw-array sharing and includes a 6 GiB output/work
    allowance. Reads the primary index and run-capacity policy.
    """
    import shutil
    from ..storage import capacity_policy
    root=Path(features_dir).resolve()
    positions={}
    with FeatureIndex(root/'index.sqlite',read_only=True) as index:
        for pool in ('pub2','priv2'):
            positions[pool]=index.db.execute('''SELECT coalesce(sum(f.n_rows),0) FROM features f JOIN extractors e USING(extractor_id)
                WHERE e.name='historical_human_centered_3k' AND EXISTS(SELECT 1 FROM memberships m
                WHERE m.game_id=f.game_id AND m.color=f.color AND m.dataset='official' AND m.pool=?)''',(pool,)).fetchone()[0]
    per_position=dict(cpu_reference=1536,paired_additional_raw=1536,standard_fp32=3072,
                      three_k_bank_nonraw=776,nine_d_bank_nonraw=796,moveset=1536)
    feature_bytes=sum(positions.values())*sum(per_position.values())
    additional=feature_bytes+6*1024**3
    reserve,margin=capacity_policy(root)
    return dict(positions=positions,materialized_input_bytes=feature_bytes,output_and_work_margin_bytes=6*1024**3,
                additional_bytes=additional,reserve_gib=reserve,margin_gib=margin,
                minimum_free_bytes=additional+int((reserve+margin)*1024**3),free_bytes=shutil.disk_usage(root).free,
                input_bytes_per_position=per_position)


def prepare_delivery(*, train_from_scratch=False, reference_csv=None, output=None,
                     statistical_coefficients='submitted'):
    """Construct a submitted or independently rebuilt-asset Pipeline.

    Args:
        train_from_scratch: Select the explicit frozen-library rebuild route when
            True; False selects the original submitted parameters.
        reference_csv: Optional independent comparison file for the validation stage.
        output: New CSV path, or None for a timestamp/UUID name in _submissions.
        statistical_coefficients: Use the submitted or separately retrained 19/14-channel recipe.

    Returns:
        A configured Pipeline; inference stages have not run yet.

    Raises:
        FileExistsError: The proposed CSV already exists.
        NotImplementedError: A required rebuild entry is still missing.
        ValueError: Reference and output/report paths overlap.

    True can train/fit and publish assets after the complete-entry gate; no archived
    submitted parameter is substituted for a missing rebuild. Rebuild errors
    propagate before inference. False only constructs the configuration.
    """
    from ..pipeline import Pipeline,RunConfig
    from .statistical_coefficients import coefficients_path

    coefficients_path(statistical_coefficients)
    purpose = 'retrained' if train_from_scratch else 'submitted'
    tag=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid4().hex[:8]
    output = Path(output) if output is not None else PROJECT_ROOT/'_submissions'/f'{purpose}_{tag}.csv'
    config = RunConfig(purpose=purpose,training_data_policy=FROZEN_POLICY,output=output,
        reference_csv=reference_csv,statistical_coefficients=statistical_coefficients)
    _check_reference_path(output, reference_csv)
    for path in (output, output.with_suffix('.comparison.json')):
        if path.exists():
            raise FileExistsError(path)
    if train_from_scratch:
        from ..training.workflow import rebuild_models
        missing = scratch_entries()['missing']
        if missing:
            raise NotImplementedError(f'{len(missing)} training or fit entries still need wiring: '+', '.join(missing))
        config = replace(config,rebuilt_assets=rebuild_models(data_policy=config.training_data_policy))
    return Pipeline(config)


def run_delivery(*, train_from_scratch=False, reference_csv=None, output=None,
                 statistical_coefficients='submitted'):
    """Execute the shared Pipeline and release cheap inputs after legality passes.

    Accept the same keyword arguments as prepare_delivery and return its stage
    results plus ``cleanup``. Missing prerequisites or stage failures propagate and
    skip cleanup, preserving completed work. Success creates a new CSV, comparison
    report, and cleanup receipt; only the allowlisted input materializations are
    removed, while scores, embeddings, model weights, and checkpoints remain.
    """
    from .cleanup import cleanup_materializations
    pipeline=prepare_delivery(train_from_scratch=train_from_scratch,reference_csv=reference_csv,output=output,
                              statistical_coefficients=statistical_coefficients)
    result=pipeline.run()
    result['cleanup']=cleanup_materializations(pipeline.inference_run_directory,result['validate'],features_dir=pipeline.features_dir)
    return result
