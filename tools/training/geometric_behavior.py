"""Prepare source-training behavior vectors directly from project raw SGFs on CPU."""
from __future__ import annotations

import argparse
import inspect
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd

from .. import PROJECT_ROOT
from ..features.index import file_sha256
from ..modeling.bayesian import behavior
from ..preprocessing.rosters.raw_catalog import source_plan
from ..preprocessing.rosters.selection import RANKS
from ..preprocessing.rosters.selection import geometric_behavior_sources
from ..preprocessing.rosters.source_sgfs import bind_raw
from ..storage import require_capacity
from .portability import checked_record, project_path

SPACE = 'source_subspace_geometric_behavior'


def feature_code():
    return dict(behavior_sha256=file_sha256(Path(behavior.__file__)),
        parse_moves_sha256=hashlib.sha256(inspect.getsource(behavior.teacher.parse_moves).encode()).hexdigest())


def role_generation(recipe, inputs, *, root):
    record = recipe.get('role_generation')
    if record is None:
        return None
    config = checked_record(record['config'], root=root)
    settings = json.loads(config.read_text(encoding='utf8'))
    receipt_path = project_path(record['receipt'], root=root)
    receipt_path.relative_to(root/'_features/recovery/rosters')
    receipt = json.loads(receipt_path.read_text(encoding='utf8'))
    if (receipt.get('complete') is not True or receipt.get('role_selection_rebuilt') is not True
            or receipt.get('historical_roles_used_as_input') is not False
            or receipt.get('historical_feature_values_read') is not False
            or receipt.get('availability_rebuilt_from_raw') is not False
            or receipt.get('config_sha256') != file_sha256(config)
            or receipt.get('inputs') != settings['inputs']
            or settings['inputs']['raw_catalog'] != inputs['raw_catalog']):
        raise ValueError('Generated source role provenance differs from the role contract')
    for key, name in [('parent_player_roles', 'balanced_roles.parquet'),
                      ('player_roles', 'candidate_matched_roles_02.parquet')]:
        path = checked_record(inputs[key], root=root)
        if (path != receipt_path.parent/name
                or file_sha256(path) != receipt['files'][name]['sha256']):
            raise ValueError('Source membership does not use the generated role outputs')
    return dict(config=record['config'],
        receipt=dict(path=receipt_path.relative_to(root).as_posix(), sha256=file_sha256(receipt_path)),
        availability_rebuilt_from_raw=False)


def bind_inputs(config, roster_directory, output, *, root=PROJECT_ROOT):
    """Bind regenerated membership after independently repeating its selection rules."""
    root = Path(root).resolve()
    config_path = project_path(config, root=root)
    cfg = json.loads(config_path.read_text(encoding='utf8'))
    source_settings = checked_record(cfg['source_settings'], root=root)
    recipe = json.loads(source_settings.read_text(encoding='utf8'))['families']['geometric_behavior_sources']
    directory = project_path(roster_directory, root=root)
    receipt_path = directory/'receipt.json'
    receipt = json.loads(receipt_path.read_text(encoding='utf8'))
    if (receipt.get('family') != 'geometric_behavior_sources' or receipt.get('mode') != 'generated'
            or receipt.get('complete') is not True or receipt.get('role_filter_after_sampling') is not True
            or receipt.get('historical_target_used_as_input') is not False
            or receipt.get('learned_features_read') is not False
            or receipt.get('selection_seed') != recipe['seed']):
        raise ValueError('A generated source-membership receipt is required')
    inputs = receipt['inputs']
    if set(inputs) != {'raw_catalog', 'parent_player_roles', 'player_roles'}:
        raise ValueError('Source membership must identify both role roots and raw catalog')
    if inputs != recipe['inputs']:
        raise ValueError('Source membership roots differ from the canonical selection settings')
    paths = {name: checked_record(record, root=root) for name, record in inputs.items()}
    for path in [directory, *paths.values()]:
        if any(path.is_relative_to(root/area) for area in ('_features/audits', '_scripts', '_logs')):
            raise ValueError('Training bindings cannot depend on private audit or script paths')
    tables = {name: pd.read_parquet(path) for name, path in paths.items()}
    for name in ('parent_player_roles', 'player_roles'):
        roles = tables[name]
        if roles.player_id.isna().any() or not roles.player_id.is_unique or roles.role.isna().any():
            raise ValueError('Source player roles must be unique and non-null')
    parent = geometric_behavior_sources(tables['raw_catalog'], tables['parent_player_roles'],
        seed=recipe['seed'], per_color=recipe['per_color'], minimum_games=recipe['minimum_games'])
    roles = tables['player_roles']
    expected = parent.loc[parent.player_id.isin(roles.loc[roles.role.eq('train'), 'player_id'])].reset_index(drop=True)
    roster = directory/'training_rows.parquet'
    if file_sha256(roster) != receipt['training_rows_sha256']:
        raise ValueError('Generated source roster SHA differs')
    actual = pd.read_parquet(roster)
    pd.testing.assert_frame_equal(actual, expected)
    if (len(parent), parent.player_id.nunique(), len(actual), actual.player_id.nunique()) != (
            receipt['parent_games'], receipt['parent_players'], receipt['games'], receipt['players']):
        raise ValueError('Generated source membership coverage differs')
    if cfg['feature_code'] != feature_code():
        raise ValueError('Behavior feature implementation differs from the pinned recipe')
    generation = role_generation(recipe, inputs, root=root)
    cfg.update(roster=dict(path=roster.relative_to(root).as_posix(), sha256=file_sha256(roster)),
        catalog=inputs['raw_catalog'], membership_provenance=dict(
            receipt=dict(path=receipt_path.relative_to(root).as_posix(), sha256=file_sha256(receipt_path)),
            parent_player_roles=inputs['parent_player_roles'], player_roles=inputs['player_roles'],
            role_assignment_rebuilt=generation is not None,
            role_generation=generation, acceptance_eligible=False))
    if output is None:
        return cfg
    target = project_path(output, root=root, must_exist=False)
    target.relative_to(root/'_features/recovery/rosters')
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open('x', encoding='utf8', newline='\n') as handle:
        json.dump(cfg, handle, indent=2)
        handle.write('\n')
    return dict(config=target.relative_to(root).as_posix(), sha256=file_sha256(target),
        games=len(actual), players=int(actual.player_id.nunique()), selection_recomputed=True,
        role_assignment_rebuilt=generation is not None, acceptance_eligible=False, gpu=False)


def plan(config='models/training/geometric_behavior_data.json', *, smoke_players=None,
         games_per_player=3, root=PROJECT_ROOT):
    root = Path(root).resolve()
    config = project_path(config, root=root)
    cfg = json.loads(config.read_text(encoding='utf8'))
    missing = [name for name in ('roster', 'catalog') if cfg[name] is None]
    report = dict(ready=not missing, missing_inputs=missing, smoke_only=smoke_players is not None,
        config_sha256=file_sha256(config), gpu=False, extraction_started=False,
        historical_feature_values_read=False, model_weights_read=False, primary_sqlite_written=False)
    if missing:
        return report
    source_settings = checked_record(cfg['source_settings'], root=root)
    settings = json.loads(source_settings.read_text(encoding='utf8'))
    paths = source_plan(settings['raw_sources'], root, RANKS)
    roster = pd.read_parquet(checked_record(cfg['roster'], root=root))
    catalog_path = checked_record(cfg['catalog'], root=root)
    catalog = pd.read_parquet(catalog_path).set_index('row_id')
    if not roster.row_id.is_unique or not roster.row_id.is_monotonic_increasing:
        raise ValueError('Behavior source roster must have unique source rows in ascending order')
    full_rows = len(roster)
    if smoke_players is not None:
        players = sorted(roster.player_id.unique())[:smoke_players]
        roster = pd.concat([roster.loc[roster.player_id.eq(p)].head(games_per_player) for p in players], ignore_index=True)
    rows = catalog.loc[roster.row_id].reset_index()
    for name in ('row_id', 'player_id', 'color', 'sgf_sha256', 'hd'):
        np.testing.assert_array_equal(roster[name], rows[name])
    if feature_code() != cfg['feature_code']:
        raise ValueError('Behavior feature implementation differs from the pinned recipe')
    width = 3 * behavior.PHASE_WIDTH
    report.update(full_roster_games=full_rows, games=len(rows), players=int(rows.player_id.nunique()),
        width=width, dtype='float32', feature_matrix_bytes=len(rows) * width * 4,
        planned_disk_peak_bytes=len(rows) * (width * 4 + 512) + 4 * 2**20,
        planned_memory_bytes=catalog_path.stat().st_size * 8 + len(rows) * 8192 + 32 * 2**20,
        feature_code=feature_code(), inputs=dict(roster=cfg['roster'], catalog=cfg['catalog'], source_settings=cfg['source_settings']),
        membership_provenance=cfg.get('membership_provenance'))
    return dict(report, _rows=rows, _paths=paths, _raw_sources=settings['raw_sources'])


def prepare(config='models/training/geometric_behavior_data.json', *, output,
            smoke_players=None, games_per_player=3, root=PROJECT_ROOT):
    root = Path(root).resolve()
    p = plan(config, smoke_players=smoke_players, games_per_player=games_per_player, root=root)
    if not p['ready']:
        raise FileNotFoundError('Missing behavior data inputs: ' + ', '.join(p['missing_inputs']))
    out = project_path(output, root=root, must_exist=False)
    if not (out.is_relative_to(root / '_features/inference') or out.is_relative_to(root / '_features/audits')):
        raise ValueError('Source aggregates belong under _features/inference or _features/audits')
    if out.exists():
        raise FileExistsError(out)
    report = {name: value for name, value in p.items() if not name.startswith('_')}
    report['capacity'] = require_capacity(root / '_features', p['planned_disk_peak_bytes'])
    started = time.monotonic()
    bound = bind_raw(p['_rows'], p['_paths'], root)
    report['raw_binding_seconds'] = time.monotonic() - started
    pending = out.with_name(out.name + '.pending')
    pending.mkdir(parents=True, exist_ok=False)
    values = np.lib.format.open_memmap(pending / 'values.npy', mode='w+', dtype=np.float32, shape=(len(bound), p['width']))
    started = time.monotonic()
    for i, row in enumerate(bound.itertuples()):
        values[i] = behavior.game_features(row.sgf_content, row.color)
    values.flush()
    values._mmap.close()
    report['extraction_seconds'] = time.monotonic() - started
    np.savez(pending / 'layout.npz', role=np.array('source_training'),
        labels=bound.player_id.to_numpy(dtype=str), training=np.arange(len(bound)))
    bound.drop(columns='sgf_content').to_parquet(pending / 'source_rows.parquet', index=False)
    files = {name: dict(path=name, sha256=file_sha256(pending / name), bytes=(pending / name).stat().st_size)
             for name in ('values.npy', 'layout.npz', 'source_rows.parquet')}
    report.update(schema='raw-sgf-source-aggregates.v1', complete=not p['smoke_only'],
        space=SPACE,data_origin='raw_sgf_project', raw_sources=p['_raw_sources'], files=files,
        source_config=dict(path=project_path(config,root=root).relative_to(root).as_posix(),sha256=p['config_sha256']),
        source_code_sha256=file_sha256(Path(__file__)), extraction_started=True,
        acceptance_eligible=False)
    (pending / 'manifest.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf8')
    fit = dict(source_manifest=dict(path=(out/'manifest.json').relative_to(root).as_posix(),
        sha256=file_sha256(pending/'manifest.json')),
        spaces={SPACE: dict(inputs={name: dict(path=(out / filename).relative_to(root).as_posix(),
        sha256=files[filename]['sha256']) for name, filename in [('values', 'values.npy'), ('layout', 'layout.npz')]})})
    (pending / 'fit_settings.json').write_text(json.dumps(fit, indent=2) + '\n', encoding='utf8')
    for path in pending.iterdir():
        with path.open('r+b') as handle:
            os.fsync(handle.fileno())
    pending.rename(out)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='models/training/geometric_behavior_data.json')
    parser.add_argument('--output')
    parser.add_argument('--smoke-players', type=int)
    parser.add_argument('--games-per-player', type=int, default=3)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--bind-roster-directory')
    parser.add_argument('--bound-config')
    args = parser.parse_args()
    if args.bind_roster_directory:
        if not args.bound_config or args.execute:
            parser.error('--bind-roster-directory requires --bound-config and cannot start extraction')
        print(json.dumps(bind_inputs(args.config, args.bind_roster_directory, args.bound_config), indent=2))
        return
    options = dict(smoke_players=args.smoke_players, games_per_player=args.games_per_player)
    result = prepare(args.config, output=args.output, **options) if args.execute else plan(args.config, **options)
    print(json.dumps({name: value for name, value in result.items() if not name.startswith('_')}, indent=2))


if __name__ == '__main__':
    main()
