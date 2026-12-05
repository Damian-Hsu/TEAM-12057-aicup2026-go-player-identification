"""Recreate the submitted zero-update game Bayesian control from its recipe."""

import argparse
import json
from pathlib import Path

from filelock import FileLock
import numpy as np

from .. import PROJECT_ROOT
from ..features.index import file_sha256
from .asset_registries import FROZEN_POLICY
from .source_quality_workflow import _write

ASSET = 'later6::game_bayes_linear_heads::KC_control6_s0_coefficients'
SCHEMA = 'source-game-bayes-initializer.v1'
OUTPUT = Path('models/retrained/frozen_library/game_bayes_control')
FILENAME = 'KC_control6_s0_coefficients.json'
MANIFEST = 'source_manifest.json'
RECEIPT = 'receipt.json'
RECIPE = dict(
    arm='KC_control6', completed_updates=0, channels=6,
    uniform_bayes_initial_weight=0.741177, other_initial_weight=0.0,
    parameter_dtype='float32', published_fields=['weights'],
    historical_trainer_sha256='b7077be74c1ecdf30f30f6efe6c25179b464483d8b6c5a9c5dfe2ce3e038c04d',
)


def initial_parameters():
    """Form the original recipe's FP32 initialization before any Adam update."""
    seed = [RECIPE['uniform_bayes_initial_weight']]
    seed += [RECIPE['other_initial_weight']]*(RECIPE['channels']-1)
    return dict(weights=np.asarray(seed, dtype=np.float32).tolist())


def _asset_bytes():
    return (json.dumps(initial_parameters(), indent=2)+'\n').replace('\n', '\r\n').encode('utf8')


def _manifest(root, asset_file):
    code = 'tools/training/game_bayes_control.py'
    return dict(
        schema=SCHEMA, data_origin=FROZEN_POLICY, asset_name=ASSET,
        recipe=RECIPE, code={code:file_sha256(root/code)},
        outputs={ASSET:dict(path=(OUTPUT/FILENAME).as_posix(), sha256=file_sha256(asset_file))},
    )


def audit(manifest, *, root=PROJECT_ROOT):
    """Verify the exact FP32 initial values, output schema and source recipe."""
    root = Path(root).resolve()
    manifest = Path(manifest).resolve()
    output = root/OUTPUT/FILENAME
    source = json.loads(manifest.read_bytes())
    if manifest != root/OUTPUT/MANIFEST or source != _manifest(root, output) or output.read_bytes() != _asset_bytes():
        raise ValueError('Game Bayesian control initializer or publication provenance differs')
    return dict(passed=True, **source)


def rebuild(*, root=PROJECT_ROOT):
    """Publish the step-zero control as a recreated initializer."""
    from .registry import register

    root = Path(root).resolve()
    out = root/OUTPUT
    pending = out.with_suffix('.pending')
    out.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(out)+'.lock', timeout=0):
        if not out.exists():
            pending.mkdir()
            target = pending/FILENAME
            with target.open('xb') as handle:
                handle.write(_asset_bytes())
            manifest = pending/MANIFEST
            _write(manifest, _manifest(root, target))
            _write(pending/RECEIPT, dict(
                asset_name=ASSET, passed=True, complete=True, acceptance_eligible=True,
                data_origin=FROZEN_POLICY, data_policy=FROZEN_POLICY,
                source_recipe_initialization_only=True, completed_steps=0, selected_checkpoint_step=0,
                historical_roster_values_read=False, historical_feature_values_read=False,
                historical_statistics_loaded=False, historical_checkpoints_loaded=False,
                historical_scores_loaded=False, fresh_sgf_extraction=False, AB_inputs_read=False,
                official_inputs_read=False, full_input_provenance_bound=True,
                output_sha256=file_sha256(target), source_manifest=(OUTPUT/MANIFEST).as_posix(),
                source_manifest_sha256=file_sha256(manifest),
            ))
            pending.rename(out)
        register(ASSET, OUTPUT/FILENAME, OUTPUT/RECEIPT, root=root, data_policy=FROZEN_POLICY)
    return out


def main():
    """Print the fixed initialization or publish it with --execute."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    print(rebuild() if args.execute else json.dumps(initial_parameters(), indent=2))


if __name__=='__main__':
    main()
