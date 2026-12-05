"""Prepare original Standard CNN CUDA recipes from indexed raw-SGF features."""
import argparse
import json
from pathlib import Path

from filelock import FileLock
import numpy as np

from .. import PROJECT_ROOT
from ..features.index import file_sha256
from . import cnn_normalizer_bank, cnn_source_axes, normalizer_workflow
from .portability import project_path


ASSET = 'temporal_balanced2000'
RESIDUAL = 'temporal_residual1000'
SUPPORTED = (ASSET, RESIDUAL)
RECIPE = f'models/training/{ASSET}_gpu.json'
WORKSPACE = f'_features/recovery/rosters/raw_cnn/{ASSET}'
NORMALIZER = 'standard_normalizer'
MANIFEST = 'source_bank.json'
CONFIG = 'training.json'


def prepare(*, asset=ASSET, execute=False, root=PROJECT_ROOT):
    root = Path(root).resolve()
    if asset not in SUPPORTED:
        raise ValueError('Unknown raw-SGF Standard CNN: '+asset)
    residual = asset==RESIDUAL
    workspace = f'_features/recovery/rosters/raw_cnn/{asset}'
    recipe_reference = f'models/training/{asset}_gpu.json'
    settings = normalizer_workflow.prepare_sources(execute=execute, root=root)
    if isinstance(settings, dict):
        return dict(ready=False, asset=asset, source_binding=settings)
    binding = json.loads(settings.read_bytes())['source_binding']
    source = (cnn_source_axes.residual_source(binding,execute=execute,root=root) if residual
              else dict(family='balanced_player_source', binding=binding))
    out = project_path(workspace, root=root, must_exist=False)
    recipe = project_path(recipe_reference, root=root)
    cfg = json.loads(recipe.read_bytes())
    frame, layout, proof = cnn_source_axes.load(source, root=root, include_schedule=residual)
    training, holdout = layout['training'], layout['holdout']
    if (len(training) != cfg['expected_roles']['training_games']
            or len(holdout) != cfg['expected_roles']['holdout_games']
            or not np.array_equal(np.unique(layout['labels']), np.arange(cfg['model']['classes']))):
        raise ValueError('Standard CNN roster differs from the original roles or classes')
    if not (proof['source_selection_rebuilt'] and proof['raw_sgfs_verified']):
        raise ValueError('Standard CNN requires a regenerated roster bound to raw SGF')

    coverage = cnn_normalizer_bank.preflight(frame, NORMALIZER, root=root)
    result = dict(ready=coverage['ready'], asset=asset, recipe=recipe_reference, recipe_sha256=file_sha256(recipe),
                  training_games=len(training), holdout_games=len(holdout), source=proof, coverage=coverage,
                  training_config=f'{workspace}/{CONFIG}', device=cfg['execution']['device'])
    schedule = cfg['inputs']['schedule']
    if residual:
        schedule = dict(schedule,path='schedule.npy')
        if (schedule['sha256']!=proof['schedule_npy_sha256'] or
                layout['schedule'].shape!=(cfg['training']['total_steps'],cfg['training']['batch_size'])):
            raise ValueError('Original CUDA recipe and regenerated residual schedule disagree')
        result.update(schedule_shape=list(layout['schedule'].shape),schedule_sha256=schedule['sha256'])
    if not execute:
        return result
    if not coverage['ready']:
        raise ValueError('Standard CNN fresh training inputs are incomplete: '
                         + json.dumps(coverage, sort_keys=True))

    from ..modeling.fresh_source_bank import SCHEMA

    manifest = dict(schema=SCHEMA, data_origin='raw_sgf_project', complete=True,
                    feature_profile=cfg['feature_profile'], index='_features/index.sqlite',
                    normalizer_asset=NORMALIZER, source=source)
    cfg['inputs'] = dict(bank_manifest=MANIFEST, normalization=dict(asset=NORMALIZER),
                         schedule=schedule)
    cfg['full_roster_verified'] = True
    documents = {MANIFEST: manifest, CONFIG: cfg}
    out.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(out.with_suffix('.lock')), timeout=0):
        if out.exists():
            if any(json.loads((out / name).read_bytes()) != value for name, value in documents.items()):
                raise ValueError('Existing Standard CNN configuration differs from the verified source')
            if residual and file_sha256(out/'schedule.npy')!=schedule['sha256']:
                raise ValueError('Existing residual CNN schedule differs from the verified source')
        else:
            pending = out.with_suffix('.pending')
            pending.mkdir()
            for name, value in documents.items():
                (pending / name).write_text(json.dumps(value, indent=2) + '\n', encoding='utf8', newline='\n')
            if residual:
                np.save(pending/'schedule.npy',layout['schedule'],allow_pickle=False)
                if file_sha256(pending/'schedule.npy')!=schedule['sha256']:
                    raise ValueError('Regenerated residual CNN schedule differs from the verified source')
            pending.rename(out)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--asset', choices=SUPPORTED, default=ASSET)
    args = parser.parse_args()
    print(json.dumps(prepare(asset=args.asset, execute=args.execute), indent=2))


if __name__ == '__main__':
    main()
