"""Rebuild per-move training labels and raw SGF packets from regenerated source roles."""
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
from .generate import checked_path
from .raw_catalog import source_plan
from .selection import RANKS, per_move_source_roles
from .source_sgfs import bind_raw


def build(*, config=None, output=None, execute=False, project_root=PROJECT_ROOT):
    root = Path(project_root).resolve()
    config = Path(config or root/'models/training/move_source_inputs.json').resolve()
    config.relative_to(root)
    settings = json.loads(config.read_bytes())
    if settings['schema'] != 'per-move-source-inputs.v1' or settings['seed'] != 20261410:
        raise ValueError('Unknown per-move source selection recipe')
    inputs = {k:checked_path(v,root) for k,v in settings['inputs'].items()}
    source = json.loads(inputs['membership_receipt'].read_bytes())
    lineage = json.loads(inputs['role_receipt'].read_bytes())
    if (source.get('complete') is not True or source.get('historical_target_used_as_input') is not False
            or source['training_rows_sha256'] != file_sha256(inputs['training_rows'])
            or lineage.get('complete') is not True or lineage.get('role_selection_rebuilt') is not True
            or lineage.get('historical_roles_used_as_input') is not False):
        raise ValueError('Source training membership or role generation is incomplete')
    if source['inputs']['raw_catalog'] != settings['inputs']['raw_catalog']:
        raise ValueError('Source membership uses a different raw catalog')
    for family in ('parent_player_roles','player_roles'):
        record = source['inputs'][family]
        path = checked_path(record,root)
        if (path.parent != inputs['role_receipt'].parent
                or lineage['files'][path.name]['sha256'] != record['sha256']):
            raise ValueError('Source membership roles differ from regenerated role ancestry')
    paths = source_plan(settings['raw_sources'],root,RANKS)
    result = dict(mode='plan',config_sha256=file_sha256(config),input_pins=settings['inputs'],
        raw_sources=settings['raw_sources'],seed=settings['seed'],players=settings['players'],
        games_per_player=settings['games_per_player'],planned_disk_peak_bytes=128*2**20,
        role_assignment_rebuilt=True,historical_availability_metadata_used=True,
        output_sgf_scope='raw v1.1 SGF with exactly one HD[n] removed; no other edits',
        historical_labels_or_sgfs_used_as_generation_inputs=False,learned_features_read=False,
        historical_weights_read=False,sqlite_written=False,gpu=False,acceptance_eligible=False,
        source_code_sha256={name:file_sha256(Path(__file__).with_name(name)) for name in
            ('move_source_inputs.py','selection.py','source_sgfs.py','raw_catalog.py')})
    if not execute:
        return result
    if output is None:
        raise ValueError('A new recovery roster output directory is required')
    out = Path(output).resolve()
    out.relative_to(root/'_features/recovery/rosters')
    if out.exists():
        raise FileExistsError(out)
    require_capacity(root/'_features',result['planned_disk_peak_bytes'])
    selected,labels,parts = per_move_source_roles(pd.read_parquet(inputs['training_rows']),
        players=settings['players'],games=settings['games_per_player'],seed=settings['seed'])
    catalog = pd.read_parquet(inputs['raw_catalog'])
    if not catalog.row_id.is_unique:
        raise ValueError('Raw catalog source row IDs repeat')
    bound = catalog.set_index('row_id').reindex(selected.row_id).reset_index()
    for name in ('row_id','player_id','color','hd','sgf_sha256'):
        if not np.array_equal(selected[name].to_numpy(),bound[name].to_numpy()):
            raise ValueError('Selected move-source metadata differs from raw catalog')
    bound['key'] = selected.key.to_numpy()
    bound = bind_raw(bound,paths,root)
    bound = bound.set_index('key')
    pending = out.with_name(out.name+'.pending-'+uuid.uuid4().hex)
    pending.mkdir(parents=True,exist_ok=False)
    tables = {'selection.parquet':selected,'labels.parquet':labels}
    for i,part in enumerate(parts):
        sgfs = bound.loc[part.key]
        games = pd.DataFrame(dict(key=part.key.to_numpy(),sgf_content=sgfs.sgf_content.to_numpy(),
                                  color=sgfs.color.to_numpy()))
        if not np.array_equal(games.color.to_numpy(),part.color.to_numpy()):
            raise ValueError('Raw source packet colors differ from selected roles')
        tables[f'part{i}/games_trainm_00.parquet'] = games
    for name,table in tables.items():
        path = pending/name
        path.parent.mkdir(parents=True,exist_ok=True)
        table.to_parquet(path,index=False)
        with path.open('r+b') as handle:
            os.fsync(handle.fileno())
    result.update(mode='generated',complete=True,games=len(selected),
        parts=[len(p) for p in parts],players=int(selected.player_id.nunique()),
        outputs={name:dict(sha256=file_sha256(pending/name),bytes=(pending/name).stat().st_size)
                 for name in tables})
    with (pending/'receipt.json').open('xb') as handle:
        handle.write((json.dumps(result,indent=2)+'\n').encode())
        handle.flush()
        os.fsync(handle.fileno())
    pending.rename(out)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--execute',action='store_true')
    print(json.dumps(build(**vars(parser.parse_args())),indent=2))


if __name__ == '__main__':
    main()
