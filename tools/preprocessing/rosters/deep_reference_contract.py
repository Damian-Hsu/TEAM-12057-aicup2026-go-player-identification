"""Generate reference-training membership and move identities from raw SGFs on CPU."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import uuid

import numpy as np
import pandas as pd

from ... import PROJECT_ROOT
from ...features.index import file_sha256
from ...features.katago import own_turns
from ...storage import require_capacity
from ...training.portability import project_path
from .deep_source_inputs import source_path
from .raw_catalog import source_plan
from .reference_contract import deep_contract
from .selection import RANKS
from .shared_reference_inputs import generated_outputs
from .source_sgfs import bind_raw


def build(*,config=None,output=None,execute=False,project_root=PROJECT_ROOT):
    root=Path(project_root).resolve()
    config=project_path(config or 'models/training/deep_reference_contract.json',root=root)
    settings=json.loads(config.read_bytes())
    if settings['schema']!='deep-reference-contract.v1' or settings['logical_row_offset']!=20_000_000:
        raise ValueError('Unknown reference contract recipe')
    paths={k:source_path(v,root) for k,v in settings['inputs'].items()}
    deep=generated_outputs(paths,'selection_receipt',dict(selection='selection.parquet'),
                           'historical_selection_used_as_generation_input')
    core=generated_outputs(paths,'common_receipt',dict(common='common_keys.parquet'),
                           'historical_common_keys_used_as_generation_input')
    if core['inputs']['raw_catalog']!=settings['inputs']['raw_catalog']:
        raise ValueError('Reference sources use different raw catalogs')
    parent=json.loads(paths['parent_settings'].read_bytes())
    raw_paths=source_plan(parent['raw_sources'],root,RANKS)
    selection=pd.read_parquet(paths['selection']);common=pd.read_parquet(paths['common'])
    early=common[common.hs_role.eq('early_stop_only')]
    ids=[*selection.row_id,*early.row_id]
    if len(ids)!=len(set(ids)):raise ValueError('Reference raw perspectives repeat')
    catalog=pd.read_parquet(paths['raw_catalog']).set_index('row_id',drop=False)
    raw=catalog.reindex(ids)
    if raw.isna().any(axis=None):raise ValueError('Reference source is absent from the raw catalog')
    for f in (selection,early):
        expected=catalog.reindex(f.row_id)
        for name in ('player_id','color','hd'):
            if not np.array_equal(f[name],expected[name]):raise ValueError('Reference raw metadata differs: '+name)
    result=dict(mode='plan',config_sha256=file_sha256(config),inputs=settings['inputs'],
        gradient_games=len(selection),early_stop_games=len(early),planned_disk_peak_bytes=32*2**20,
        logical_row_offset=settings['logical_row_offset'],raw_sgf_hash_scope='HD removed, no other edits',
        historical_contract_used_as_generation_input=False,legacy_archive_locator_fields_generated=False,
        learned_features_read=False,historical_weights_read=False,sqlite_written=False,gpu=False,
        historical_run_source_revision='unknown',acceptance_eligible=False,
        source_code_sha256={p.name:file_sha256(p) for p in (Path(__file__),Path(__file__).with_name('reference_contract.py'))})
    if not execute:return result
    if output is None:raise ValueError('A new recovery roster output directory is required')
    out=project_path(output,root=root,must_exist=False);out.relative_to(root/'_features/recovery/rosters')
    if out.exists():raise FileExistsError(out)
    capacity=require_capacity(root/'_features',result['planned_disk_peak_bytes'])
    bound=bind_raw(raw.reset_index(drop=True),raw_paths,root)
    turns=[np.asarray(own_turns(s,c),dtype='<i4') for s,c in zip(bound.sgf_content,bound.color,strict=True)]
    metrics=pd.DataFrame(dict(row_id=bound.row_id,n_moves=[len(t) for t in turns],
        ply_sha256=[hashlib.sha256(t.tobytes()).hexdigest() for t in turns]))
    contract=deep_contract(selection,common,metrics)
    if (len(contract)!=30946 or contract.player_id.nunique()!=1334
            or contract.hs_role.value_counts().to_dict()!=dict(gradient=29146,early_stop_only=1800)):
        raise ValueError('Reference role counts differ from the pinned source recipe')
    pending=out.with_name(out.name+'.pending-'+uuid.uuid4().hex);pending.mkdir(parents=True,exist_ok=False)
    target=pending/'common_keys.parquet';contract.to_parquet(target,index=False)
    with target.open('r+b') as handle:os.fsync(handle.fileno())
    result.update(mode='generated',complete=True,capacity=capacity,players=int(contract.player_id.nunique()),
        games=len(contract),positions=int(contract.n_moves.sum()),raw_sgf_perspectives_verified=len(contract),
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
