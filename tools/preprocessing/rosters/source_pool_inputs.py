"""Regenerate the balanced internal validation pool from raw source identities."""
import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace
import uuid

import numpy as np
import pandas as pd

from ... import PROJECT_ROOT
from ...features.index import file_sha256
from ...storage import require_capacity
from .generate import checked_path
from .raw_catalog import source_plan
from .selection import RANKS, sequence_fingerprint
from .source_pools import color_pool
from .source_roles import balanced_holdout_roles, clean_catalog
from .source_sgfs import bind_raw


def read_template(candidates, questions):
    candidates = pd.read_csv(candidates,dtype=str,keep_default_na=False)
    raw = pd.read_csv(questions,dtype=str,keep_default_na=False)
    if (len(candidates)!=6000 or not candidates.groupby('player_id').size().eq(10).all()
            or candidates.player_id.nunique()!=600 or candidates.game_id.duplicated().any()
            or not candidates.color.isin(['B','W']).all() or candidates.sgf_content.eq('').any()
            or len(raw)!=400 or raw.question_id.duplicated().any()):
        raise ValueError('Official template candidate or query axes differ')
    rows = []
    for row in raw.to_dict('records'):
        n = int(row['num_games'])
        if n not in (1,2,3,5):
            raise ValueError('Official template query depth differs')
        sgfs = [row[f'sgf_{i}'] for i in range(1,n+1)]
        colors = [row[f'color_{i}'] for i in range(1,n+1)]
        if (any(not s for s in sgfs) or any(c not in ('B','W') for c in colors)
                or any(row[f'{kind}_{i}'] for kind in ('sgf','color') for i in range(n+1,21))):
            raise ValueError('Official template SGF/color padding differs')
        rows.append(dict(question_id=row['question_id'],num_games=n,sgfs=sgfs,colors=colors))
    q = pd.DataFrame(rows)
    if q.num_games.value_counts().to_dict() != {n:100 for n in (1,2,3,5)}:
        raise ValueError('Official template query depth counts differ')
    return SimpleNamespace(candidates=candidates,questions=q)


def build(*, config=None, output=None, execute=False, project_root=PROJECT_ROOT):
    root = Path(project_root).resolve()
    config = Path(config or root/'models/training/source_pool_inputs.json').resolve()
    config.relative_to(root)
    settings = json.loads(config.read_bytes())
    if settings['schema'] != 'balanced-source-pool-inputs.v1' or settings['seeds'] != [20261121,20261122]:
        raise ValueError('Unknown balanced source pool recipe')
    paths = {k:checked_path(v,root) for k,v in settings['inputs'].items()}
    receipt = json.loads(paths['role_receipt'].read_bytes())
    if receipt.get('complete') is not True or receipt.get('role_selection_rebuilt') is not True:
        raise ValueError('Source role lineage is incomplete')
    if receipt['inputs']['raw_catalog'] != settings['inputs']['raw_catalog']:
        raise ValueError('Role lineage used another raw source catalog')
    for name in ('previous_roles','balanced_roles'):
        p = paths[name]
        if p.parent != paths['role_receipt'].parent or receipt['files'][p.name]['sha256'] != file_sha256(p):
            raise ValueError('Source pool roles differ from their generation receipt')
    raw_paths = source_plan(settings['raw_sources'],root,RANKS)
    template = read_template(paths['candidate_template'],paths['query_template'])
    result = dict(mode='plan',config_sha256=file_sha256(config),inputs=settings['inputs'],
        raw_sources=settings['raw_sources'],selection_seeds=settings['seeds'],
        original_source_sha256=settings['original_source_sha256'],planned_disk_peak_bytes=64*2**20,
        role_assignment_rebuilt=True,historical_availability_metadata_used=True,
        historical_games_or_questions_used_as_generation_inputs=False,learned_features_read=False,
        historical_weights_read=False,sqlite_written=False,gpu=False,acceptance_eligible=False,
        source_code_sha256={p:file_sha256(Path(__file__).with_name(p)) for p in
            ('source_pool_inputs.py','source_pools.py','source_roles.py','selection.py','source_sgfs.py','raw_catalog.py')})
    if not execute:return result
    if output is None:raise ValueError('A new recovery roster output directory is required')
    out = Path(output).resolve()
    out.relative_to(root/'_features/recovery/rosters')
    if out.exists():raise FileExistsError(out)
    require_capacity(root/'_features',result['planned_disk_peak_bytes'])
    catalog = pd.read_parquet(paths['raw_catalog'])
    previous = pd.read_parquet(paths['previous_roles'])
    roles,selected = balanced_holdout_roles(catalog,previous,
        seeds=[('internal',settings['seeds'][0]),('confirm',settings['seeds'][1])])
    pd.testing.assert_frame_equal(roles,pd.read_parquet(paths['balanced_roles']))
    index = clean_catalog(catalog)
    black = template.candidates.groupby('player_id').color.apply(lambda c:int(c.eq('B').sum())).to_numpy()
    games,q,constrained = color_pool(index,selected['internal'],black,
                                    template.questions.colors.tolist(),seed=settings['seeds'][0])
    result.update(pool='internal',questions_with_restricted_target_availability=constrained)
    return bind_and_publish(catalog,raw_paths,games,q,result,out,root)


def bind_and_publish(catalog,raw_paths,games,q,result,out,root):
    """Bind selected raw identities and atomically publish source-pool metadata and SGFs."""
    raw = catalog.set_index('row_id').loc[games.row_id].reset_index()
    binding = games.copy()
    for name in ('player_id','color','sgf_sha256','hd','n_moves'):
        if not np.array_equal(raw[name].to_numpy(),games[name].to_numpy()):
            raise ValueError('Source pool identity differs from canonical raw catalog')
    for name in ('rank','game_id','source_file','source_row','sgf_sha256_v11'):
        binding[name] = raw[name].to_numpy()
    bound = bind_raw(binding,raw_paths,root)
    games['sgf_content'] = bound.sgf_content.to_numpy()
    if len({sequence_fingerprint(s) for s in games.sgf_content}) != len(games):
        raise ValueError('Source validation pool contains D4-equivalent games')
    pending = out.with_name(out.name+'.pending-'+uuid.uuid4().hex)
    pending.mkdir(parents=True,exist_ok=False)
    for name,frame in [('games.parquet',games),('questions.parquet',q)]:
        frame.to_parquet(pending/name,index=False)
        with (pending/name).open('r+b') as handle:os.fsync(handle.fileno())
    result.update(mode='generated',complete=True,players=int(games.player_id.nunique()),
        games=len(games),questions=len(q),query_players=int(q.player_id.nunique()),
        D4_duplicate_games=0,
        outputs={p.name:dict(sha256=file_sha256(p),bytes=p.stat().st_size) for p in pending.iterdir()})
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


if __name__=='__main__':main()
