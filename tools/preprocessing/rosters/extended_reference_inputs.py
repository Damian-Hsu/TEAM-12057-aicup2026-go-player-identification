"""Extend the auxiliary source contract while preserving its full native role order."""
import argparse
import json
import os
from pathlib import Path
import uuid

import numpy as np
import pandas as pd

from ... import PROJECT_ROOT
from ...features.index import file_sha256
from ...storage import require_capacity
from ...training.portability import project_path
from .deep_source_inputs import source_path
from .reference_contract import FIELDS
from .shared_reference_inputs import generated_outputs


def extend_contract(existing,selection,games):
    if (not existing.key.is_unique or not existing.row_id.is_unique or not existing.raw_row_id.is_unique
            or not selection.row_id.is_unique or not games.row_id.is_unique
            or set(selection.row_id)!=set(games.row_id)):
        raise ValueError('Main reference source identities repeat or have incomplete coverage')
    if set(existing.player_id)&set(selection.player_id):raise ValueError('Main source additions overlap existing players')
    added=selection[['row_id','player_id','color','hd']].reset_index(drop=True).copy()
    aligned=games.set_index('row_id').reindex(added.row_id)
    for name in ('player_id','color'):
        if not np.array_equal(added[name],aligned[name]):raise ValueError('Main source owner or color differs')
    for name in ('key','n_moves','ply_sha256'):added[name]=aligned[name].to_numpy()
    added['raw_row_id']=added.row_id;added['source']='role_extension';added['hs_role']='gradient'
    if added.isna().any(axis=None) or not added.n_moves.gt(0).all():raise ValueError('Main source move metadata is incomplete')
    added=added.sort_values(['player_id','row_id']).reset_index(drop=True)
    added['game_slot']=added.groupby('player_id').cumcount()
    result=pd.concat([existing[FIELDS],added[FIELDS]],ignore_index=True)
    if not result.key.is_unique or not result.row_id.is_unique or not result.raw_row_id.is_unique:
        raise ValueError('Main reference contract identities repeat')
    return result


def populations(contract,minimum=15):
    if not contract.hs_role.isin(['gradient','early_stop_only']).all() or not contract.groupby('player_id').hs_role.nunique().eq(1).all():
        raise ValueError('Main reference roles are invalid or overlap')
    gradient=contract[contract.hs_role.eq('gradient')]
    counts=gradient.groupby('player_id').size();episode=set(counts[counts.ge(minimum)].index)
    return dict(gradient_players=len(counts),gradient_games=len(gradient),
        normalizer_positions=int(gradient.n_moves.sum()),episode_players=len(episode),
        episode_games=int(gradient.player_id.isin(episode).sum()),early_stop_games=int(contract.hs_role.eq('early_stop_only').sum()))


def build(*,config=None,output=None,execute=False,project_root=PROJECT_ROOT):
    root=Path(project_root).resolve()
    config=project_path(config or 'models/training/extended_reference_inputs.json',root=root)
    settings=json.loads(config.read_bytes())
    if settings['schema']!='extended-reference-inputs.v1' or settings['episode_minimum_games']!=15:
        raise ValueError('Unknown extended reference recipe')
    paths={k:source_path(v,root) for k,v in settings['inputs'].items()}
    generated_outputs(paths,'reference_receipt',dict(reference_contract='common_keys.parquet'),
                      'historical_contract_used_as_generation_input')
    generated_outputs(paths,'role_receipt',dict(role_selection='selection.parquet',role_games='games.parquet'),
                      'historical_selection_used_as_generation_input')
    contract=extend_contract(pd.read_parquet(paths['reference_contract']),pd.read_parquet(paths['role_selection']),pd.read_parquet(paths['role_games']))
    counts=populations(contract,settings['episode_minimum_games'])
    if (len(contract)!=238920 or counts['gradient_players']!=5930 or counts['gradient_games']!=237120
            or counts['episode_players']!=5406 or counts['episode_games']!=230672 or counts['early_stop_games']!=1800):
        raise ValueError('Main reference contract or episode counts differ from the pinned recipe')
    result=dict(mode='plan',config_sha256=file_sha256(config),inputs=settings['inputs'],games=len(contract),
        populations=counts,planned_disk_peak_bytes=32*2**20,
        source_order='Full auxiliary contract, including its early-stop rows, then player/raw-row ordered role additions',
        normalizer_scope='All gradient rows in native contract order, before episode eligibility filtering',
        worker_segments='Not inferred from historical archive location; one functional role source',
        historical_contract_used_as_generation_input=False,legacy_archive_locator_fields_generated=False,
        learned_features_read=False,historical_weights_read=False,sqlite_written=False,gpu=False,
        historical_run_source_revision='unknown',acceptance_eligible=False,source_code_sha256={Path(__file__).name:file_sha256(Path(__file__))})
    if not execute:return result
    if output is None:raise ValueError('A new recovery roster output directory is required')
    out=project_path(output,root=root,must_exist=False);out.relative_to(root/'_features/recovery/rosters')
    if out.exists():raise FileExistsError(out)
    capacity=require_capacity(root/'_features',result['planned_disk_peak_bytes'])
    pending=out.with_name(out.name+'.pending-'+uuid.uuid4().hex);pending.mkdir(parents=True,exist_ok=False)
    target=pending/'common_keys.parquet';contract.to_parquet(target,index=False)
    with target.open('r+b') as handle:os.fsync(handle.fileno())
    result.update(mode='generated',complete=True,capacity=capacity,positions=int(contract.n_moves.sum()),
        source_games=contract.source.value_counts().to_dict(),outputs={'common_keys.parquet':dict(sha256=file_sha256(target),bytes=target.stat().st_size)})
    with (pending/'receipt.json').open('xb') as handle:
        handle.write((json.dumps(result,indent=2)+'\n').encode());handle.flush();os.fsync(handle.fileno())
    if out.exists():raise FileExistsError(out)
    pending.rename(out)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config');parser.add_argument('--output');parser.add_argument('--execute',action='store_true')
    print(json.dumps(build(**vars(parser.parse_args())),indent=2))


if __name__=='__main__':main()
