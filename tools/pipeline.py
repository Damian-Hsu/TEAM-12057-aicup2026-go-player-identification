"""Orchestrate the same ordered stages for CLI and Notebook execution.

RunConfig selects submitted, retrained, raw acceptance, or control behavior.
Pipeline.run executes all stages; run_stage exposes those same implementations
for Notebook cells and explicit recovery. Numerical formulas remain in the
inference, modeling, feature, and training modules.
"""
from dataclasses import dataclass
from pathlib import Path
import json
import tempfile
import time
import numpy as np

from . import FEATURES_DIR, SUBMISSIONS_DIR, PROJECT_ROOT
from .features.official_raw import RAW_NAMES, use_raw_official
from .inference.workspace import pool_directory, use_data_root, use_run_directory


@dataclass(frozen=True)
class RunConfig:
    """Store paths, input policy, device settings, and execution purpose.

    ``purpose`` is control, submitted, retrained, or acceptance. Submitted mode uses
    the bundled asset manifest and requires historical features; retrained mode uses
    ``rebuilt_assets`` and ``training_data_policy``. Raw acceptance additionally
    requires independent feature provenance and a separate reference CSV.

    ``features_dir`` contains the primary index and run artifacts; ``data_root``
    contains official CSVs and the template; ``output`` names the new submission.
    ``device``, worker counts, local batch/benchmark settings, and optional Colab
    settings are passed to the applicable stages without unifying branch recipes.
    ``reference_csv`` is for post-generation comparison, not score production.
    ``statistical_coefficients`` selects the coefficient recipe for both updated pools.
    """

    purpose: str = 'control'
    rebuilt_assets: Path | None = None
    features_dir: Path = FEATURES_DIR
    output: Path = SUBMISSIONS_DIR/'submission.csv'
    device: str = 'cuda'
    local_gpu: bool = True
    use_colab: bool = False
    colab_workers: int = 1
    cpu_workers: int = 20
    local_batch_positions: int = 512
    local_cudnn_benchmark: bool = False
    reference_csv: Path | None = None
    original_feature_profile: str | None = None
    data_root: Path = PROJECT_ROOT
    training_data_policy: str = 'raw_sgf_project'
    statistical_coefficients: str = 'submitted'


class Pipeline:
    """Execute the fixed stage graph with pool-local outputs and asset scope.

    Public methods are describe, preflight, assert_complete, run, and run_stage.
    ``config`` is the immutable RunConfig, ``features_dir`` its resolved library root,
    and ``inference_run_directory`` the output root allocated on first execution.
    Explicit recovery may restore that directory before calling run_stage; each
    stage still applies its own input identities and completion checks.
    """

    # Every required stage must have an implementation before full-run acceptance.
    # Pending stages are explicit, so a notebook cannot silently omit ensemble leaves.
    STAGES = (
        ('prepare','_prepare'),
        ('extract_original','_extract_original'),
        ('extract_updated','_extract_updated'),
        ('audit_updated_features','_audit_updated_features'),
        ('neural_updated','_neural_updated'),
        ('reference_moves_updated','_reference_moves_updated'),
        ('statistics_updated','_statistics_updated'),
        ('banks_updated','_banks_updated'),
        ('evidence_updated','_evidence_updated'),
        ('latent_support_updated','_latent_support_updated'),
        ('conditional_choice_updated','_conditional_choice_updated'),
        ('selected_producers','_selected_producers'),
        ('ordered_foundation','_ordered_foundation'),
        ('updated_ensemble','_updated_ensemble'),
        ('original_scores','_original_scores'),
        ('submission','_submission'),
        ('validate','_validate'),
    )

    def __init__(self,config=None):
        """Store the configuration and reject nonpositive worker or local batch counts."""
        self.config=config or RunConfig()
        if self.config.cpu_workers<1 or self.config.colab_workers<1 or self.config.local_batch_positions<1:
            raise ValueError('Worker counts must be positive')
        self.features_dir=Path(self.config.features_dir).resolve()
        self.inference_run_directory = None
        self._fresh_pools = set()

    def describe(self):
        """Return ordered stage names and whether each has an implementation."""
        return [dict(stage=name,implemented=method is not None) for name,method in self.STAGES]

    def preflight(self):
        """Inspect this configuration through acceptance_preflight without running stages."""
        from .validate.acceptance_preflight import inspect
        return inspect(self.config)

    def assert_complete(self):
        """Raise RuntimeError if any required stage lacks an implementation."""
        pending=[name for name,method in self.STAGES if method is None]
        if pending:
            raise RuntimeError('Full notebook inference is not ready; remaining stages: '+', '.join(pending))

    def _use_frozen_features(self):
        return self.config.purpose=='submitted' or (self.config.purpose in ('acceptance','retrained')
            and self.config.training_data_policy=='verified_frozen_feature_library')

    def _manifest(self):
        if self.config.purpose=='submitted':
            from .inference.delivery import submitted_assets
            return submitted_assets()
        from .training.acceptance import validate_assets
        return validate_assets(self.config.rebuilt_assets,data_policy=self.config.training_data_policy)

    def run(self):
        """Execute every stage and return a stage-name-to-result dictionary.

        Submitted/retrained/acceptance modes validate the selected asset manifest and
        allocate an isolated run directory. Acceptance also checks its reference file
        before execution. Stages run in STAGES order with scoped data-root, recipe, and
        asset contexts. File, provenance, capacity, validation, and worker errors are
        propagated; completed artifacts remain available for explicit recovery.

        This method produces scores, a new CSV, and validation JSON. Input-cache cleanup
        is performed by the delivery wrapper or the Notebook's final cleanup cell.
        """
        self.assert_complete()
        if self.config.purpose=='acceptance':
            from .validate.acceptance_preflight import verify_original_reference
            verify_original_reference(self._acceptance_reference())
        if self.config.purpose in ('acceptance','submitted','retrained'):
            from .modeling.assets import use_manifest
            manifest=self._manifest()
            self.inference_run_directory = self._new_inference_run()
            with use_manifest(manifest), use_run_directory(self.inference_run_directory):
                return self._run_stages()
        if self.config.purpose!='control':raise ValueError('Unknown run purpose')
        return self._run_stages()

    def _run_stages(self):
        return {stage:self._execute_stage(stage,method) for stage,method in self.STAGES}

    def _new_inference_run(self):
        from .inference.statistical_coefficients import read_coefficients
        _,coefficients=read_coefficients(self.config.statistical_coefficients)
        parent = (self.features_dir / 'inference' / 'acceptance').resolve()
        parent.relative_to(self.features_dir)
        parent.mkdir(parents=True, exist_ok=True)
        directory = Path(tempfile.mkdtemp(prefix='run-', dir=parent))
        (directory/'statistical_coefficients.json').write_text(json.dumps(coefficients,indent=2)+'\n',encoding='utf8')
        print(f'Acceptance inference directory: {directory}', flush=True)
        return directory

    def run_stage(self,name,*,pool=None):
        """Execute one named stage with the same contexts used by run.

        Args:
            name: A key from STAGES, such as ``neural_updated`` or ``validate``.
            pool: Optional official pool to process in this stage only. Preparation
                supports all four pools. Scoring and feature stages require the
                appropriate task format; submission and validation require all pools.

        Returns:
            The stage's native result, usually paths, a report, or None.

        Raises:
            ValueError: The name is unknown.
            RuntimeError: The stage is not implemented.

        Model stages verify the selected manifest and create an isolated run directory
        if none is set. This method does not infer whether preceding stages were run;
        the requested stage validates its own files. It can write library metadata,
        run-local artifacts, logs, or the configured CSV as that stage requires.
        """
        stages=dict(self.STAGES)
        if name not in stages:raise ValueError('Unknown pipeline stage: '+name)
        if stages[name] is None:raise RuntimeError('Pipeline stage still needs integration: '+name)
        if pool is not None:
            if name in ('submission','validate'):
                raise ValueError(f'{name} requires all four pools')
            original = ('pub','priv')
            updated = ('pub2','priv2')
            allowed = original if name in ('extract_original','original_scores') else updated
            if pool not in (original + updated if name == 'prepare' else allowed):
                raise ValueError(f'Invalid pool {pool!r} for stage {name}')
        if self.config.purpose in ('acceptance','submitted','retrained') and name not in ('prepare','extract_original','extract_updated','audit_updated_features'):
            from .modeling.assets import use_manifest
            manifest = self._manifest()
            if self.inference_run_directory is None:
                self.inference_run_directory = self._new_inference_run()
            with use_manifest(manifest), use_run_directory(self.inference_run_directory):
                return self._execute_stage(name, stages[name], pool=pool)
        return self._execute_stage(name, stages[name], pool=pool)

    def _execute_stage(self, name, method, *, pool=None):
        started=time.monotonic()
        if self.config.purpose in ('submitted','retrained'):
            print(f'Started {name}',flush=True)
        raw_sgf = self.config.purpose == 'acceptance' and self.config.training_data_policy == 'raw_sgf_project'
        with use_data_root(self.config.data_root), use_raw_official(raw_sgf, self.config.data_root):
            stage = getattr(self,method)
            result = stage() if pool is None else stage(pools=(pool,))
        print(f'Completed {name} in {time.monotonic()-started:.1f}s',flush=True)
        return result

    def _prepare(self, *, pools=None):
        from .preprocessing import prepare
        summary=prepare(data_root=self.config.data_root,features_dir=self.features_dir,training=False,pools=pools)
        if self.config.purpose=='acceptance' and not self._use_frozen_features():
            updated = ('pub2','priv2') if pools is None else tuple(p for p in pools if p in ('pub2','priv2'))
            if updated:
                self._check_updated_feature_receipts(updated)
        return summary

    def _check_updated_feature_receipts(self, pools=('pub2','priv2')):
        from .validate.features import UPDATED_FRESH_RAW, UPDATED_FRESH_POLICY, fresh_coverage, reject_unproven_views
        reject_unproven_views(fresh_coverage(self.features_dir, pools=pools, names=UPDATED_FRESH_RAW + UPDATED_FRESH_POLICY))

    def _updated_inputs(self, pools):
        for pool in pools:
            fresh = pool in self._fresh_pools
            archive = self._use_frozen_features() and not fresh
            raw = fresh or (self.config.purpose=='acceptance' and not archive)
            with use_raw_official(raw,self.config.data_root):
                yield pool,archive

    def _extract(self,extractors,pools,batch_positions=None,*,fresh=False):
        from .features import extract
        return extract(extractors,dataset='official',pool=pools,features_dir=self.features_dir,
            local_gpu=self.config.local_gpu,use_colab=self.config.use_colab,
            colab_workers=self.config.colab_workers,cpu_workers=self.config.cpu_workers,
            local_batch_positions=batch_positions or self.config.local_batch_positions,
            local_cudnn_benchmark=self.config.local_cudnn_benchmark,
            data_root=self.config.data_root,record_fresh=fresh or self.config.purpose=='acceptance')

    def _original_extractor(self):
        profile = self.config.original_feature_profile
        if profile is None:
            return 'katago_standard_compiled' if self.config.purpose == 'acceptance' else 'katago_standard'
        if profile not in ('katago_standard','katago_standard_compiled'):
            raise ValueError('Invalid original-format feature profile')
        if self.config.purpose == 'acceptance' and profile != 'katago_standard_compiled':
            raise ValueError('Acceptance requires the original compiled extraction profile')
        return profile

    def _extract_original(self, *, pools=('pub','priv')):
        if self.config.purpose=='submitted':
            from .inference.delivery import require_submitted_features
            return require_submitted_features(self.features_dir,pools=pools)
        pools = list(pools)
        if self._use_frozen_features():
            from .validate.features import fresh_coverage
            from .inference.legacy import FrozenOriginalPool
            coverage=fresh_coverage(self.features_dir,pools=pools,names=(FrozenOriginalPool.extractor,))
            pools=[pool for pool in pools if coverage[f'{pool}/{FrozenOriginalPool.extractor}']['missing_views']]
            if not pools:
                return coverage
            self._fresh_pools.update(pools)
        name = 'katago_standard_compiled' if self._use_frozen_features() else self._original_extractor()
        compiled = name == 'katago_standard_compiled'
        if compiled and self.config.local_gpu:
            from torch.utils._triton import has_triton
            if not has_triton():
                raise RuntimeError('Original-format compiled extraction requires a CUDA TorchInductor/Triton '
                                   'environment; select a compatible GPU worker with local_gpu=False.')
        return self._extract(name,pools,batch_positions=2048 if compiled else None,fresh=self._use_frozen_features())

    def _extract_updated(self, *, pools=('pub2','priv2')):
        if self.config.purpose=='submitted':
            from .inference.delivery import require_submitted_features
            return require_submitted_features(self.features_dir,pools=pools)
        if self._use_frozen_features():
            from .features.recipes import OFFICIAL_STANDARD_CNN, UPDATED_STANDARD_COMPILED
            from .validate.features import fresh_coverage,reject_unproven_views
            from .validate.acceptance_preflight import FROZEN_ARCHIVE_RECIPES
            from .validate.features import UPDATED_FRESH_RAW,UPDATED_FRESH_POLICY
            missing = [pool for pool in pools if any(r['missing_views'] for r in fresh_coverage(
                self.features_dir,pools=(pool,),names=FROZEN_ARCHIVE_RECIPES[pool]).values())]
            if not missing:
                return self._audit_updated_features(pools=pools)
            self._fresh_pools.update(missing)
            reject_unproven_views(fresh_coverage(self.features_dir,pools=missing,names=UPDATED_FRESH_RAW+UPDATED_FRESH_POLICY))
            requests = [([RAW_NAMES['humansl_3k'],RAW_NAMES['humansl_9d']],32),
                ([RAW_NAMES['humansl_3k_policy_centered_fp32'],RAW_NAMES['humansl_9d_policy_centered_fp32']],32),
                (OFFICIAL_STANDARD_CNN,32),(UPDATED_STANDARD_COMPILED,2048)]
            return [self._extract(names,missing,batch_positions=batch,fresh=True) for names,batch in requests]
        raw_acceptance = self.config.purpose == 'acceptance'
        if raw_acceptance:
            self._check_updated_feature_receipts(pools)
        names=['humansl_3k','humansl_9d']
        centered_names=['humansl_3k_policy_centered_fp32','humansl_9d_policy_centered_fp32']
        if raw_acceptance:
            names=[RAW_NAMES[name] for name in names]
            centered_names=[RAW_NAMES[name] for name in centered_names]
        else:
            names.extend(('katago_standard','katago_standard_hd'))
        raw=self._extract(names,list(pools),batch_positions=32 if raw_acceptance else None)
        centered=self._extract(centered_names,list(pools),batch_positions=32)
        result = dict(raw=raw,policy_centered=centered)
        if raw_acceptance:
            from .features.recipes import OFFICIAL_STANDARD_CNN, UPDATED_STANDARD_COMPILED
            result['standard_cnn'] = self._extract(OFFICIAL_STANDARD_CNN,list(pools),batch_positions=32)
            result['standard_statistics'] = self._extract(UPDATED_STANDARD_COMPILED,list(pools),batch_positions=2048)
        return result

    def _neural_updated(self, *, pools=('pub2','priv2')):
        from .inference import neural_pool
        for pool,archive in self._updated_inputs(pools):
            args=dict(device=self.config.device,features_dir=self.features_dir,archive_features=archive)
            neural_pool.run(pool,**args)

    def _audit_updated_features(self, *, pools=('pub2','priv2')):
        from .validate.features import audit, fresh_coverage
        if self._use_frozen_features():
            from .validate.acceptance_preflight import FROZEN_ARCHIVE_RECIPES
            coverage = {}
            for pool,archive in self._updated_inputs(pools):
                if archive:
                    coverage.update(fresh_coverage(self.features_dir,pools=(pool,),names=FROZEN_ARCHIVE_RECIPES[pool]))
                else:
                    coverage[pool] = audit(self.features_dir,pools=(pool,),require_fresh=True,project_root=self.config.data_root)
            missing = {name: row['missing_views'] for name,row in coverage.items() if row.get('missing_views')}
            if missing:
                raise LookupError(f'Missing frozen updated-pool features: {missing}')
            return dict(data_origin='historical_import', coverage=coverage)
        return audit(self.features_dir,pools=pools,require_fresh=self.config.purpose=='acceptance',project_root=self.config.data_root)

    def _reference_moves_updated(self, *, pools=('pub2','priv2')):
        from .inference.reference_moves import score
        return {pool:score(pool,features_dir=self.features_dir,device=self.config.device,
                           archive_features=archive) for pool,archive in self._updated_inputs(pools)}

    def _selected_producers(self, *, pools=('pub2','priv2')):
        from .inference.selected import score
        standalone=self.config.purpose in ('submitted','retrained')
        return {pool:score(pool,features_dir=self.features_dir,device=self.config.device,
                           standalone_retrieval=standalone,
                           statistical_coefficients=self.config.statistical_coefficients) for pool in pools}

    def _updated_ensemble(self, *, pools=('pub2','priv2')):
        from .inference.ensemble import score
        return {pool:score(pool,features_dir=self.features_dir) for pool in pools}

    def _ordered_foundation(self, *, pools=('pub2','priv2')):
        from .inference.foundation import score
        return {pool:score(pool,features_dir=self.features_dir,archive_features=archive)
                for pool,archive in self._updated_inputs(pools)}

    def _statistics_updated(self, *, pools=('pub2','priv2')):
        from .inference import statistics,refinements
        for pool,archive in self._updated_inputs(pools):
            options=dict(features_dir=self.features_dir,archive_features=archive)
            statistics.bayes_and_quality(pool,**options)
            statistics.rank_prior(pool,**options)
            refinements.choice_statistics(pool,**options)

    def _banks_updated(self, *, pools=('pub2','priv2')):
        from .inference import banks
        for pool,archive in self._updated_inputs(pools):
            extractors=('humansl_3k','humansl_9d') if archive else ('humansl_3k','humansl_9d','katago_standard_hd')
            banks.export(pool,extractors=extractors,features_dir=self.features_dir,archive_features=archive)
            banks.bind_logits(pool,features_dir=self.features_dir)

    def _evidence_updated(self, *, pools=('pub2','priv2')):
        from .inference import evidence
        for pool,archive in self._updated_inputs(pools):
            options = dict(features_dir=self.features_dir, archive_features=archive)
            compiled=pool in self._fresh_pools or (self.config.purpose=='acceptance' and not archive)
            evidence.aggregate(pool,'human',**options)
            evidence.aggregate(pool,'standard',compiled=compiled,**options)
            evidence.encode_boards(pool,require_archive=self.config.purpose=='submitted',
                                   rebuilt=self.config.purpose=='retrained',**options)
            evidence.score(pool,compiled=compiled,statistical_coefficients=self.config.statistical_coefficients,**options)

    def _latent_support_updated(self, *, pools=('pub2','priv2')):
        from .inference.latent_support import score
        return {pool:score(pool,features_dir=self.features_dir) for pool in pools}

    def _conditional_choice_updated(self, *, pools=('pub2','priv2')):
        from .inference.conditional_choice import run
        from .inference.pools import load_pool
        from .modeling.assets import asset
        from .modeling.temporal_cnn import file_sha256
        from .inference.artifacts import passed_receipt
        outputs={}
        for pool in pools:
            root=pool_directory(self.features_dir, pool)
            out=root/'conditional_choice';target=out/'gru_scores.npz'
            receipt_path=out/'receipt.json'
            if passed_receipt(out):
                receipt=json.loads(receipt_path.read_text(encoding='utf8'))
                if not receipt.get('passed'):raise ValueError('Incomplete conditional choice output')
                for name,record in receipt['assets'].items():
                    if file_sha256(asset(name))!=record['sha256']:raise ValueError('Stale conditional choice model')
                axes=load_pool(pool,self.features_dir).axes
                with np.load(target,allow_pickle=False) as saved:
                    for key in ('candidates','question_ids','num_games'):np.testing.assert_array_equal(saved[key],axes[key])
            else:
                run(root/'banks/pool_registry.json',out,device=self.config.device)
            outputs[pool]=target
        return outputs

    def _original_scores(self, *, pools=('pub','priv')):
        from .inference.legacy import score
        return {pool:score(pool,features_dir=self.features_dir,
            extractor='katago_standard_compiled' if pool in self._fresh_pools else self._original_extractor(),
            archive_features=self._use_frozen_features() and pool not in self._fresh_pools) for pool in pools}

    def _submission(self):
        from .inference.submission import from_scores
        files={pool:pool_directory(self.features_dir, pool)/'final_scores.npz' for pool in ('pub','priv','pub2','priv2')}
        # The updated ensemble adapter must write final scores and constrained top5.
        for pool in ('pub2','priv2'):
            with np.load(files[pool],allow_pickle=False) as saved:
                if 'top5' not in saved.files:raise ValueError('Updated final scores must preserve constrained Top-5')
        return from_scores(files,output=self.config.output,data_root=self.config.data_root)

    def _acceptance_reference(self):
        if self.config.reference_csv is None:
            raise ValueError('Acceptance requires a path to the original submission CSV')
        reference = Path(self.config.reference_csv)
        if reference.resolve() == Path(self.config.output).resolve():
            raise ValueError('The original submission CSV must be separate from the output')
        if not reference.is_file():
            raise FileNotFoundError(f'Original submission CSV is missing: {reference}')
        return reference

    def _validate(self):
        from .inference.delivery import verify_submission
        reference=self._acceptance_reference() if self.config.purpose=='acceptance' else self.config.reference_csv
        report=verify_submission(self.config.output,reference,self.config.data_root)
        return dict(report,purpose=self.config.purpose,output=str(self.config.output),
                    acceptance_eligible=self.config.purpose=='acceptance')
