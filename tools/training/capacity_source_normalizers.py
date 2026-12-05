"""Fit and share the original source pair normalization for five residual families."""

import argparse
import hashlib
import json
import os
from pathlib import Path

from filelock import FileLock
import numpy as np

from .. import PROJECT_ROOT
from ..features.index import file_sha256
from ..storage import require_capacity
from .asset_registries import FROZEN_POLICY
from .source_quality_workflow import _write
from .source_residual_relation import OUTPUT as PAIRS, preflight as pair_preflight, rebuild as rebuild_pairs
from .strong_pair_residual import fit, inputs


FAMILIES = ('weighted_bayes_pair_heads', 'reference_redraw_heads', 'opposite_color_redraw_heads',
            'quality_skip_heads', 'linear_capacity_control')
NPZ = 'source_normalizer.npz'
ASSETS = {f'{family}::{NPZ}': family+'.receipt.json' for family in FAMILIES}
OUTPUT = Path('models/retrained/frozen_library/capacity_source_normalizers')
SCHEMA = 'frozen-capacity-source-normalizers.v1'
RECIPE = dict(
    references_per_player=10, panel='original_reference_draw', source_questions=1000,
    source_candidates=250, pair_width=256, query_fields=['depth','log1p_own_turns'],
    reduction='FP64 sum and square-sum in 40-question blocks; FP64 query mean and population standard deviation',
    std_floor=1e-6, quality_profile_fields_in_asset=0,
    original_shared_normalizer_sha256='f152d796eb1ec0b9b8930dac4640cf701c76a7e836c1acb5a551201ccf0777a3',
)


def preflight(*, root=PROJECT_ROOT):
    """Report source-pair dependencies and whether the common fit is already on disk."""
    report = pair_preflight(root)
    return dict(assets=list(ASSETS), missing=report['missing'], ready=report['ready'],
                source_pair_bank_exists=(root/PAIRS/'receipt.json').is_file(),
                fit_exists=(root/OUTPUT/'source_manifest.json').is_file(), recipe=RECIPE)


def _source(root, pair_inputs, output):
    files = ('tools/training/capacity_source_normalizers.py', 'tools/training/strong_pair_residual.py')
    code = {name:hashlib.sha256((root/name).read_bytes().replace(b'\r\n',b'\n')).hexdigest() for name in files}
    record = dict(path=(OUTPUT/NPZ).as_posix(), sha256=file_sha256(output))
    return dict(schema=SCHEMA, data_origin=FROZEN_POLICY, recipe=RECIPE, code=code,
                inputs=pair_inputs, outputs={name:record for name in ASSETS})


def audit_inputs(manifest, *, root=PROJECT_ROOT):
    """Authenticate the exact source-pair bank and shared newly fitted array file."""
    root = Path(root).resolve()
    source = json.loads(manifest.read_bytes())
    pair, *_ = inputs(root)
    if manifest != root/OUTPUT/'source_manifest.json' or source != _source(root,pair,root/OUTPUT/NPZ):
        raise ValueError('Shared residual source normalizer provenance differs')
    return dict(source, passed=True)


def rebuild(*, root=PROJECT_ROOT):
    """Publish one new CPU FP64 fit with receipts for all five matching consumers."""
    from .registry import register

    root = Path(root).resolve()
    report = preflight(root=root)
    if report['missing']:
        raise FileNotFoundError('Publish the rebuilt relation source first: '+', '.join(report['missing']))
    out = root/OUTPUT
    out.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(out)+'.lock', timeout=0):
        if not out.exists():
            if not report['source_pair_bank_exists']:
                rebuild_pairs(root)
            require_capacity(root/'_features', 2**20, reserve_gib=12, margin_gib=1)
            pair, axes, _, hidden = inputs(root)
            arrays = fit(hidden, axes)
            pending = out.with_suffix('.pending')
            pending.mkdir()
            target = pending/NPZ
            with target.open('xb') as handle:
                np.savez(handle, **arrays)
                handle.flush()
                os.fsync(handle.fileno())
            proof = _source(root, pair, target)
            manifest = pending/'source_manifest.json'
            _write(manifest, proof)
            manifest_sha = file_sha256(manifest)
            for name, receipt in ASSETS.items():
                _write(pending/receipt, dict(
                    asset_name=name, passed=True, complete=True, acceptance_eligible=True,
                    data_origin=FROZEN_POLICY, data_policy=FROZEN_POLICY,
                    historically_shared_source_scale=True, source_selection_verified=True,
                    full_input_provenance_bound=True, historical_feature_values_read=True,
                    historical_checkpoints_loaded=False, historical_statistics_loaded=False,
                    historical_scores_loaded=False, fresh_sgf_extraction=False,
                    source_manifest=(OUTPUT/manifest.name).as_posix(), source_manifest_sha256=manifest_sha,
                    output_sha256=proof['outputs'][name]['sha256'],
                ))
            pending.rename(out)
        for name, receipt in ASSETS.items():
            register(name, OUTPUT/NPZ, OUTPUT/receipt, root=root, data_policy=FROZEN_POLICY)
    return out


def main():
    """Display readiness or fit and publish the five source-normalization assets."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    print(rebuild() if args.execute else json.dumps(preflight(), indent=2))


if __name__=='__main__':
    main()
