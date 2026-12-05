"""Recreate source-player role transitions from raw metadata and official candidate profiles."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re

import numpy as np
import pandas as pd

from ... import PROJECT_ROOT
from ...features.index import file_sha256
from ...storage import require_capacity
from ...training.portability import checked_record, project_path

STRATA = [('B', 0), ('B', 1), ('W', 0), ('W', 1)]


def checked_catalog(catalog):
    columns = ['row_id', 'player_id', 'color', 'sgf_sha256', 'hd']
    if (catalog[columns].isna().any(axis=None) or not catalog.row_id.is_unique
            or not catalog.row_id.is_monotonic_increasing or not catalog.color.isin(['B', 'W']).all()
            or not np.issubdtype(catalog.row_id.dtype, np.integer) or catalog.row_id.lt(0).any()):
        raise ValueError('Invalid ordered raw source metadata')
    return catalog


def clean_catalog(catalog):
    return checked_catalog(catalog).loc[catalog.hd.le(1)].drop_duplicates('sgf_sha256', keep=False)


def checked_roles(roles):
    if roles[['player_id', 'role']].isna().any(axis=None) or not roles.player_id.is_unique:
        raise ValueError('Source player roles must be unique and non-null')
    return roles.copy()


def enough_colors(index, minimum_games):
    if minimum_games < 1:
        raise ValueError('Positive per-color source supply is required')
    counts = index.groupby(['player_id', 'color']).size().unstack(fill_value=0).reindex(columns=['B', 'W'], fill_value=0)
    return counts.index[counts.min(axis=1).ge(minimum_games)]


def test_holdout_roles(catalog, previous, *, seed, pool_size=400, minimum_black_games=120):
    index, roles = checked_catalog(catalog), checked_roles(previous)
    black = index.loc[index.color.eq('B')]
    per = black.groupby('player_id').agg(n=('row_id', 'size'), rank=('rank', 'first'))
    role = roles.set_index('player_id').role
    eligible = per.loc[per.n.ge(minimum_black_games) & role.reindex(per.index).eq('train')].sort_index()
    if pool_size < 1 or len(eligible) < pool_size:
        raise ValueError('Insufficient source players for the test holdout')
    rng, keep = np.random.default_rng(seed), []
    for _, group in eligible.groupby('rank'):
        ids = group.index.to_numpy()[rng.permutation(len(group))]
        keep.extend(ids[:int(round(len(group)*pool_size/len(eligible)))])
    keep = np.array(sorted(keep))
    if len(keep) > pool_size:
        keep = np.sort(keep[rng.permutation(len(keep))][:pool_size])
    elif len(keep) < pool_size:
        rest = np.setdiff1d(eligible.index.to_numpy(), keep)
        keep = np.sort(np.concatenate([keep, rest[rng.permutation(len(rest))][:pool_size-len(keep)]]))
    roles.loc[roles.player_id.isin(keep), 'role'] = 'test'
    return roles


def opening_holdout_roles(catalog, previous, *, seed, extra_players=200, minimum_games=10):
    index, roles = checked_catalog(catalog), checked_roles(previous)
    eligible = enough_colors(index, minimum_games)
    supply = sorted(set(eligible) & set(roles.loc[roles.role.eq('train'), 'player_id']))
    if extra_players < 1 or len(supply) < extra_players:
        raise ValueError('Insufficient source players for opening holdout additions')
    selected = np.random.default_rng(seed).choice(supply, extra_players, replace=False)
    roles.loc[roles.player_id.isin(selected), 'role'] = 'internal'
    return roles


def cached_confirmation_roles(catalog, previous, available_rows, *, seed, pool_size=600, minimum_games=10):
    index, roles = checked_catalog(catalog), checked_roles(previous)
    available_rows = np.asarray(available_rows)
    if (available_rows.ndim != 1 or available_rows.dtype.kind not in 'iu'
            or not np.isin(available_rows, index.row_id).all()):
        raise ValueError('Availability metadata must identify valid raw source row IDs')
    eligible = index.drop_duplicates('sgf_sha256', keep=False)
    eligible = eligible.loc[eligible.player_id.isin(roles.loc[roles.role.eq('train'), 'player_id'])]
    eligible = eligible.loc[eligible.row_id.isin(available_rows)].sort_values('row_id')
    supply = enough_colors(eligible, minimum_games).sort_values().to_numpy()
    if pool_size < 1 or len(supply) < pool_size:
        raise ValueError('Insufficient covered source players for confirmation')
    chosen = sorted(np.random.default_rng(seed).choice(supply, pool_size, replace=False))
    roles.loc[roles.player_id.isin(chosen), 'role'] = 'confirm'
    return roles


def balanced_holdout_roles(catalog, previous, *, seeds, pool_size=600, minimum_games=10):
    index = clean_catalog(catalog)
    roles = checked_roles(previous)
    eligible = set(enough_colors(index, minimum_games))
    selected = {}
    for role, seed in seeds:
        keep = sorted(eligible & set(roles.loc[roles.role.eq(role), 'player_id']))
        supply = sorted(eligible & set(roles.loc[roles.role.eq('train'), 'player_id']))
        need = pool_size-len(keep)
        if need < 0 or need > len(supply):
            raise ValueError('Raw source supply cannot fill the requested holdout quota')
        extra = np.random.default_rng(seed).choice(supply, need, replace=False)
        selected[role] = keep+list(extra)
        roles.loc[roles.player_id.isin(extra), 'role'] = role
    return roles, selected


def candidate_demands(candidates):
    if candidates[['player_id', 'color', 'sgf_content']].isna().any(axis=None) or not candidates.color.isin(['B', 'W']).all():
        raise ValueError('Official candidate identities, colors and SGFs are required')
    frame = candidates.copy()
    def handicap(sgf):
        match = re.search(r'HD\[(\d+)\]', sgf)
        if match is None or int(match.group(1)) not in (0, 1):
            raise ValueError('Official candidate needs an explicit HD0/1 tag')
        return int(match.group(1))
    frame['hd'] = frame.sgf_content.map(handicap)
    return frame.groupby(['player_id', 'color', 'hd']).size().unstack(['color', 'hd'], fill_value=0).reindex(columns=STRATA, fill_value=0)


def assign_candidate_profiles(counts, demands, rng):
    """Assign scarce official color/handicap profiles, advancing the caller's RNG."""
    if (demands.empty or not demands.index.is_unique or demands.index.hasnans or list(demands.columns) != STRATA
            or not np.issubdtype(demands.to_numpy().dtype, np.integer) or (demands.to_numpy() < 0).any()
            or not demands.sum(axis=1).gt(0).all()):
        raise ValueError('Invalid candidate color/handicap demand matrix')
    supply = counts.to_numpy()
    order = sorted(demands.index, key=lambda p: int(np.all(supply >= demands.loc[p].to_numpy(), axis=1).sum()))
    assigned, unused = {}, set(counts.index)
    for candidate in order:
        need = demands.loc[candidate].to_numpy()
        options = sorted(unused & set(counts.index[np.all(supply >= need, axis=1)]))
        if not options:
            raise ValueError('Raw source supply cannot match an official candidate profile')
        assigned[candidate] = str(rng.choice(options))
        unused.remove(assigned[candidate])
    return assigned


def candidate_matched_roles(catalog, previous, demands, *, seed, minimum_games=10):
    index = clean_catalog(catalog)
    roles = checked_roles(previous)
    roles.loc[roles.role.eq('confirm'), 'role'] = 'previous_confirm'
    eligible = index.loc[index.player_id.isin(roles.loc[roles.role.eq('train'), 'player_id'])]
    eligible = eligible.loc[eligible.player_id.isin(enough_colors(eligible, minimum_games))]
    counts = eligible.groupby(['player_id', 'color', 'hd']).size().unstack(['color', 'hd'], fill_value=0).reindex(columns=STRATA, fill_value=0)
    assigned = assign_candidate_profiles(counts,demands,np.random.default_rng(seed))
    roles.loc[roles.player_id.isin(assigned.values()), 'role'] = 'confirm'
    return roles, assigned


def build(config, *, output=None, execute=False, root=PROJECT_ROOT):
    root = Path(root).resolve()
    cfg_path = project_path(config, root=root)
    cfg = json.loads(cfg_path.read_text(encoding='utf8'))
    if not cfg['seeds'] or any(type(seed) is not int for seed in cfg['seeds']):
        raise ValueError('Explicit source role selection seeds are required')
    paths = {name: checked_record(record, root=root) for name, record in cfg['inputs'].items()}
    report = dict(config_sha256=file_sha256(cfg_path), inputs=cfg['inputs'], seeds=cfg['seeds'],
        raw_metadata_only=True, historical_feature_values_read=False, model_weights_read=False,
        primary_sqlite_written=False, upstream_roles_rebuilt=False, acceptance_eligible=False,
        source_code_sha256=file_sha256(Path(__file__)), planned_disk_peak_bytes=8*2**20, gpu=False)
    if not execute:
        return dict(report, ready=True, execution_started=False)
    if output is None:
        raise ValueError('A new output directory is required')
    out = project_path(output, root=root, must_exist=False)
    out.relative_to(root/'_features/recovery/rosters')
    if out.exists():
        raise FileExistsError(out)
    require_capacity(root/'_features', report['planned_disk_peak_bytes'])
    catalog = pd.read_parquet(paths['raw_catalog'], columns=['row_id', 'player_id', 'color', 'sgf_sha256', 'hd'])
    roles = pd.read_parquet(paths['previous_roles'])
    candidates = pd.read_csv(paths['official_candidates'], dtype=str)
    demands = candidate_demands(candidates)
    if len(demands) != cfg['pool_size'] or not demands.sum(axis=1).eq(cfg['reference_games']).all():
        raise ValueError('Official candidate roster/profile differs from the recipe')
    pending = out.with_name(out.name+'.pending')
    pending.mkdir(parents=True, exist_ok=False)
    files, counts = {}, []
    for i, seed in enumerate(cfg['seeds'], 1):
        roles, assigned = candidate_matched_roles(catalog, roles, demands, seed=seed, minimum_games=cfg['minimum_games'])
        name = f'roles_step_{i:02}.parquet'
        roles.to_parquet(pending/name, index=False)
        (pending/f'assignment_step_{i:02}.json').write_text(json.dumps(assigned, indent=2)+'\n', encoding='utf8')
        files[name] = dict(sha256=file_sha256(pending/name), bytes=(pending/name).stat().st_size)
        counts.append(roles.role.value_counts().to_dict())
    report.update(ready=True, execution_started=True, complete=True, players=len(roles), role_counts=counts, files=files)
    (pending/'receipt.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf8')
    for path in pending.iterdir():
        with path.open('r+b') as handle:
            os.fsync(handle.fileno())
    pending.rename(out)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='models/training/source_player_roles.json')
    parser.add_argument('--output')
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    print(json.dumps(build(args.config, output=args.output, execute=args.execute), indent=2))


if __name__ == '__main__':
    main()
