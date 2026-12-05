"""Rebuild the ordered source-player role chain using raw catalog metadata."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from ... import PROJECT_ROOT
from ...features.index import file_sha256
from ...storage import require_capacity
from ...training.portability import checked_record, project_path
from . import source_roles, split_roles


def build(config='models/training/source_role_lineage.json', *, output=None,
          execute=False, root=PROJECT_ROOT):
    root = Path(root).resolve()
    config_path = project_path(config, root=root)
    cfg = json.loads(config_path.read_text(encoding='utf8'))
    required = {'raw_catalog', 'teacher_available_rows', 'validation_available_rows',
                'official_candidates'}
    if cfg['schema'] != 'source-player-role-lineage.v1' or set(cfg['inputs']) != required:
        raise ValueError('The complete raw metadata and availability contract is required')
    paths = {name: checked_record(record, root=root) for name, record in cfg['inputs'].items()}
    provenance_path = checked_record(cfg['provenance']['availability'], root=root)
    provenance = json.loads(provenance_path.read_text(encoding='utf8'))
    if (provenance['origin'] != 'historical_availability_metadata'
            or provenance['feature_values_included'] is not False
            or provenance['model_weights_included'] is not False
            or provenance['raw_reconstruction_of_availability'] is not False):
        raise ValueError('Historical availability metadata must retain its provenance boundary')
    for key, filename in [('teacher_available_rows', 'teacher_cached_row_ids.npy'),
                          ('validation_available_rows', 'validation_encoded_row_ids.npy')]:
        record = provenance['files'][filename]
        if any(record[field] != cfg['inputs'][key][field] for field in ('path', 'sha256')):
            raise ValueError('Availability provenance differs from the pinned row-ID inputs')
    if any(path.is_relative_to(root/area) for path in [*paths.values(), provenance_path]
           for area in ('_features/audits', '_scripts', '_logs')):
        raise ValueError('Role generation cannot depend on private audit or script paths')
    report = dict(config_sha256=file_sha256(config_path), inputs=cfg['inputs'],
        availability_provenance=cfg['provenance']['availability'],
        source_code_sha256={p.name: file_sha256(p) for p in
            (Path(__file__), Path(source_roles.__file__), Path(split_roles.__file__))},
        planned_disk_peak_bytes=8*2**20, historical_roles_used_as_input=False,
        historical_feature_values_read=False, model_weights_read=False,
        primary_sqlite_written=False, gpu=False, role_selection_rebuilt=False,
        availability_origin='versioned_historical_metadata', availability_rebuilt_from_raw=False,
        acceptance_eligible=False)
    if not execute:
        return dict(report, ready=True, execution_started=False)
    if output is None:
        raise ValueError('A new project-contained output directory is required')
    out = project_path(output, root=root, must_exist=False)
    out.relative_to(root/'_features/recovery/rosters')
    pending = out.with_name(out.name+'.pending')
    if out.exists() or pending.exists():
        raise FileExistsError(out if out.exists() else pending)
    require_capacity(root/'_features', report['planned_disk_peak_bytes'])
    catalog = pd.read_parquet(paths['raw_catalog'],
        columns=['row_id', 'player_id', 'rank', 'color', 'sgf_sha256', 'hd'])
    availability = []
    for name in ('teacher_available_rows', 'validation_available_rows'):
        ids = np.load(paths[name], allow_pickle=False)
        if (ids.ndim != 1 or ids.dtype.kind not in 'iu' or len(np.unique(ids)) != len(ids)
                or not np.isin(ids, catalog.row_id).all()):
            raise ValueError('Availability must contain unique valid raw source row IDs')
        availability.append(ids)
    available_rows = np.union1d(*availability)
    candidates = pd.read_csv(paths['official_candidates'], dtype=str)
    demands = source_roles.candidate_demands(candidates)
    matched = cfg['candidate_matched']
    if (len(demands) != matched['pool_size']
            or not demands.sum(axis=1).eq(matched['reference_games']).all()):
        raise ValueError('Official candidate identities and game counts differ from the recipe')
    if not matched['seeds'] or any(type(seed) is not int for seed in matched['seeds']):
        raise ValueError('Explicit candidate-matched selection seeds are required')
    roles = split_roles.player_roles(catalog, **cfg['initial'])
    frames = [('initial_roles', roles)]
    roles = source_roles.test_holdout_roles(catalog, roles, **cfg['test_holdout'])
    frames.append(('test_roles', roles))
    roles = source_roles.opening_holdout_roles(catalog, roles, **cfg['opening_holdout'])
    frames.append(('opening_roles', roles))
    roles = source_roles.cached_confirmation_roles(catalog, roles, available_rows,
                                                   **cfg['covered_confirmation'])
    frames.append(('covered_confirmation_roles', roles))
    roles, _ = source_roles.balanced_holdout_roles(catalog, roles, **cfg['balanced_holdouts'])
    frames.append(('balanced_roles', roles))
    for i, seed in enumerate(matched['seeds'], 1):
        roles, _ = source_roles.candidate_matched_roles(catalog, roles, demands,
            seed=seed, minimum_games=matched['minimum_games'])
        frames.append((f'candidate_matched_roles_{i:02}', roles))
    pending.mkdir(parents=True, exist_ok=False)
    files = {}
    for name, frame in frames:
        path = pending/f'{name}.parquet'
        frame.to_parquet(path, index=False)
        files[path.name] = dict(sha256=file_sha256(path), bytes=path.stat().st_size,
            players=len(frame), roles=frame.role.value_counts().to_dict())
    report.update(ready=True, execution_started=True, complete=True, files=files,
                  role_selection_rebuilt=True,
                  available_rows=len(available_rows), raw_metadata_rows=len(catalog))
    (pending/'receipt.json').write_bytes((json.dumps(report, indent=2)+'\n').encode('utf8'))
    for path in pending.iterdir():
        with path.open('r+b') as handle:
            os.fsync(handle.fileno())
    pending.rename(out)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='models/training/source_role_lineage.json')
    parser.add_argument('--output')
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    print(json.dumps(build(args.config, output=args.output, execute=args.execute), indent=2))


if __name__ == '__main__':
    main()
