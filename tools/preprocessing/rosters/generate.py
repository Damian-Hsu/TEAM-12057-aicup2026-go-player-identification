"""Rebuild source rosters from raw SGFs and versioned upstream root inputs."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import platform
import re
from pathlib import Path

import numpy as np
import pandas as pd

from ... import PROJECT_ROOT
from ...features.index import file_sha256
from .selection import balanced_candidates, balanced_source, deep_player_extension, extension_training_roles, match_signature, per_move_source_roles, geometric_behavior_sources


def code_receipt():
    return dict(source_code_sha256={p.name:file_sha256(p) for p in
        (Path(__file__),Path(__file__).with_name('selection.py'))},
        runtime=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__))


def checked_path(record, root):
    path = (root/record['path']).resolve()
    path.relative_to(root)
    if not path.is_file():
        raise FileNotFoundError(f"Missing roster root input: {record['path']}")
    if file_sha256(path)!=record['sha256']:
        raise ValueError('Roster source checksum differs: '+record['path'])
    return path


def read_json(path):
    return json.loads(path.read_text(encoding='utf8'))


def verify_protection_generation(recipe, root):
    generation = recipe.get('protection_generation')
    if generation is None:
        return
    inputs = recipe['inputs']
    cohorts = inputs['protected_cohorts']
    if len(cohorts) != 4 or set(generation) != {'known_source','panel_source','split'}:
        raise ValueError('Unexpected regenerated protection source families')
    consumers = dict(known_source=[cohorts[0],cohorts[1],inputs['heldout_cohort']],
                     panel_source=cohorts[2:],split=[inputs['heldout_split']])
    for family, record in generation.items():
        path = checked_path(record,root)
        receipt = read_json(path)
        if (receipt.get('complete') is not True or receipt.get('learned_features_read') is not False
                or receipt.get('sqlite_written') is not False or receipt.get('gpu') is not False):
            raise ValueError('Protection source generation receipt is incomplete or reads learned inputs')
        if family == 'known_source' and receipt.get('exclusion_selection_rebuilt') is not True:
            raise ValueError('Parent exclusion source selection was not rebuilt')
        for consumer in consumers[family]:
            target = checked_path(consumer,root)
            if (target.parent != path.parent
                    or receipt['outputs'].get(target.name,{}).get('sha256') != consumer['sha256']):
                raise ValueError('Protection source output does not match generation receipt')


def balanced_inputs(recipe, root):
    inputs = recipe['inputs']
    read = lambda record:read_json(checked_path(record,root))
    source = read(inputs['source_order'])['keys']
    cached = read(inputs['feature_availability'])['keys']
    protected, accounts = set(),set()
    for record in inputs['protected_layouts']:
        layout = read(record)
        references = {tuple(k) for games in layout['references'] for k in games}
        protected.update(references)
        protected.update(tuple(k) for row in layout['queries'] for k in row['games'])
        accounts.update(k[1] for k in references)
    for record in inputs['protected_cohorts']:
        protected.update(tuple(row['key']) for row in read(record))
    known = read(inputs['heldout_cohort'])
    with np.load(checked_path(inputs['heldout_split'],root),allow_pickle=False) as split:
        protected.update(tuple(known[int(i)]['key']) for i in split['val'])
    verify_protection_generation(recipe,root)
    return source,cached,protected,accounts


def signatures_from_raw(paths, wanted):
    csv.field_size_limit(1<<30)
    signatures = {}
    for path in paths:
        with path.open(encoding='utf-8-sig',newline='') as handle:
            for row in csv.DictReader(handle):
                key = row['rank'],row['player_id'],row['game_id'],row['color']
                if key not in wanted:
                    continue
                sgf = row['sgf_content']
                found = re.search(r'HD\[([0-9])\]',sgf)
                if found is None:
                    raise ValueError('Raw training SGF lacks historical handicap metadata')
                hd = int(found[1])
                if hd>1 or re.search(r';[BW]\[\]',sgf):
                    continue
                if sum(1 for _ in re.finditer(r';'+row['color']+r'\[[a-s]{2}\]',sgf))<4:
                    continue
                value = match_signature(sgf,hd)
                if value is not None:
                    signatures[key] = value
        print(path.name,'raw source signatures',len(signatures),flush=True)
    return signatures


def generate(config, *, family='balanced_player_source', output=None, execute=False,
             compare=None, project_root=PROJECT_ROOT):
    root = Path(project_root).resolve()
    config = Path(config).resolve()
    config.relative_to(root)
    settings = read_json(config)
    recipe = settings['families'][family]
    if recipe['implementation']=='geometric_behavior_sources':
        return generate_behavior_sources(recipe,root,output,execute)
    if recipe['implementation']=='per_move_sources':
        return generate_move_sources(recipe,root,output,execute)
    if recipe['implementation']=='deep_player_extension':
        result = generate_extension(recipe,root,output,execute,compare)
        return result
    if recipe['implementation']!='balanced_source':
        raise NotImplementedError('Source selection entry not yet implemented: '+family)
    source,cached,protected,accounts = balanced_inputs(recipe,root)
    raw = [checked_path(r,root) for r in settings['raw_sources']]
    _,wanted = balanced_candidates(source,cached,protected,accounts)
    result = dict(family=family,mode='plan',config_sha256=file_sha256(config),
        source_order_games=len(source),available_games=len(cached),required_signatures=len(wanted),
        raw_sources=len(raw),selection_seed=None,
        protection_selection_rebuilt=bool(recipe.get('protection_generation')),
        root_scope='Versioned upstream ordering/availability and protection roots; not the output roster',
        raw_root_order_rebuild_status=recipe['raw_root_order_rebuild_status'],
        historical_roster_used_as_selection_input=False,sqlite_written=False,gpu=False)
    result.update(code_receipt())
    if not execute:
        return result
    if output is None:
        raise ValueError('A new project-contained output directory is required')
    out = Path(output).resolve()
    out.relative_to(root)
    if out.exists():
        raise FileExistsError(out)
    signatures = signatures_from_raw(raw,wanted)
    selected = balanced_source(source,cached,protected,accounts,signatures,
        per_rank=recipe['players_per_rank'])
    payload = json.dumps(selected,indent=2).encode('utf8')
    result.update(mode='generated',players=len(selected),training_games=sum(len(r['train']) for r in selected),
        holdout_games=sum(len(r['validation']) for r in selected),
        roster_sha256=hashlib.sha256(payload).hexdigest())
    if compare is not None:
        reference = Path(compare).resolve()
        reference.relative_to(root)
        expected = reference.read_bytes()
        result.update(comparison_only_sha256=hashlib.sha256(expected).hexdigest(),
            same_ordered_roles=json.loads(payload)==json.loads(expected),same_bytes=payload==expected,
            same_bytes_ignoring_line_endings=payload.replace(b'\r\n',b'\n')==expected.replace(b'\r\n',b'\n'))
    out.mkdir(parents=True,exist_ok=False)
    temporary = out/'roster.pending'
    temporary.write_bytes(payload)
    temporary.replace(out/'roster.json')
    (out/'receipt.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    return result


def generate_extension(recipe,root,output,execute,compare):
    inputs = recipe['inputs']
    missing = [name for name,value in inputs.items() if value is None]
    result = dict(family='deep_player_extension',mode='plan',missing_inputs=missing,
        selection_seed=recipe['seed'],rng=recipe['rng'],
        historical_roster_used_as_selection_input=False,sqlite_written=False,gpu=False)
    result.update(code_receipt())
    if missing:
        result['status'] = 'blocked_missing_source_roots'
        if execute:
            raise FileNotFoundError('Missing source selection roots: '+', '.join(missing))
        return result
    source = checked_path(inputs['indexed_raw_games'],root)
    base = checked_path(inputs['base_keys'],root)
    protected = [checked_path(x,root) for x in inputs['protected_sgfs']]
    official = [checked_path(x,root) for x in inputs['official_sgfs']]
    result['status'] = 'inputs_verified'
    if not execute:
        return result
    if output is None:
        raise ValueError('A new project-contained output directory is required')
    out = Path(output).resolve()
    out.relative_to(root)
    if out.exists():
        raise FileExistsError(out)
    frame = pd.read_parquet(source)
    parent = pd.read_parquet(base)
    sgfs = lambda paths:(s for p in paths for s in pd.read_parquet(p,columns=['sgf_content']).sgf_content)
    selected = deep_player_extension(frame,parent,list(sgfs(protected)),sgfs(official),
        seed=recipe['seed'],extra=recipe['extra_per_player'])
    if 'class_id' not in parent:
        raise ValueError('Parent source keys require canonical class_id labels')
    roles = extension_training_roles(selected,parent[['player_id','class_id']])
    result.update(mode='generated',players=int(selected.player_id.nunique()),games=len(selected))
    if compare is not None:
        comparison = Path(compare).resolve()
        comparison.relative_to(root)
        reference = pd.read_parquet(comparison)
        if 'row_id' not in reference:
            raise ValueError('Raw-selection comparison requires source row_id, not a downstream key-only roster')
        result['same_ordered_row_ids'] = selected.row_id.tolist()==reference.row_id.tolist()
    out.mkdir(parents=True,exist_ok=False)
    selected.to_parquet(out/'roster.parquet',index=False)
    roles.to_parquet(out/'training_roles.parquet',index=False)
    result['roster_sha256'] = file_sha256(out/'roster.parquet')
    result['training_roles_sha256'] = file_sha256(out/'training_roles.parquet')
    (out/'receipt.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    return result


def generate_move_sources(recipe,root,output,execute):
    record = recipe['inputs']['training_rows']
    result = dict(family='move_identity_sources',mode='plan',selection_seed=recipe['seed'],
        source_scope='Explicit source training membership; its own availability reconstruction is separate',
        historical_target_used_as_input=False,learned_features_read=False,sqlite_written=False,gpu=False,
        **code_receipt())
    if record is None:
        result.update(status='blocked_missing_source_roots',missing_inputs=['training_rows'])
        if execute:
            raise FileNotFoundError('Missing move-source training_rows root')
        return result
    source = checked_path(record,root)
    result.update(status='inputs_verified',source=record)
    if not execute:
        return result
    if output is None:
        raise ValueError('A new project-contained output directory is required')
    out = Path(output).resolve()
    out.relative_to(root)
    if out.exists():
        raise FileExistsError(out)
    from ...storage import require_capacity
    needed = 16*source.stat().st_size+16*2**20
    require_capacity(root,needed,reserve_gib=12,margin_gib=.25)
    selected,labels,parts = per_move_source_roles(pd.read_parquet(source),
        seed=recipe['seed'],players=recipe['players'],games=recipe['games_per_player'])
    out.mkdir(parents=True,exist_ok=False)
    files = {'selection.parquet':selected,'labels.parquet':labels,
             'part0.parquet':parts[0],'part1.parquet':parts[1]}
    import os
    for name,frame in files.items():
        target = out/name
        pending = target.with_suffix('.pending.parquet')
        frame.to_parquet(pending,index=False)
        with pending.open('r+b') as handle:
            os.fsync(handle.fileno())
        pending.replace(target)
    result.update(mode='generated',players=int(selected.player_id.nunique()),games=len(selected),
        parts=[len(p) for p in parts],outputs_sha256={name:file_sha256(out/name) for name in files},complete=True)
    (out/'receipt.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    return result


def generate_behavior_sources(recipe,root,output,execute):
    missing = [name for name, record in recipe['inputs'].items() if record is None]
    result = dict(family='geometric_behavior_sources',mode='plan',selection_seed=recipe['seed'],
        missing_inputs=missing,ready=not missing,historical_target_used_as_input=False,
        learned_features_read=False,sqlite_written=False,gpu=False,**code_receipt())
    if missing:
        if execute:
            raise FileNotFoundError('Missing behavior source roots: '+', '.join(missing))
        return result
    inputs = {name:checked_path(record,root) for name,record in recipe['inputs'].items()}
    result['inputs'] = recipe['inputs']
    if not execute:
        return result
    out = Path(output).resolve()
    out.relative_to(root)
    if out.exists():
        raise FileExistsError(out)
    from ...storage import require_capacity
    require_capacity(root/'_features',16*2**20)
    parent = geometric_behavior_sources(pd.read_parquet(inputs['raw_catalog']),pd.read_parquet(inputs['parent_player_roles']),
        seed=recipe['seed'],per_color=recipe['per_color'],minimum_games=recipe['minimum_games'])
    roles = pd.read_parquet(inputs['player_roles'])
    selected = parent.loc[parent.player_id.isin(roles.loc[roles.role.eq('train'),'player_id'])].reset_index(drop=True)
    out.mkdir(parents=True,exist_ok=False)
    pending = out/'training_rows.pending.parquet'
    selected.to_parquet(pending,index=False)
    import os
    with pending.open('r+b') as handle:
        os.fsync(handle.fileno())
    target = out/'training_rows.parquet'
    pending.replace(target)
    result.update(mode='generated',complete=True,games=len(selected),players=int(selected.player_id.nunique()),
        parent_games=len(parent),parent_players=int(parent.player_id.nunique()),
        role_filter_after_sampling=True,
        training_rows_sha256=file_sha256(target))
    (out/'receipt.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=PROJECT_ROOT/'models/training/roster_generation.json')
    parser.add_argument('--family',default='balanced_player_source')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--execute',action='store_true')
    parser.add_argument('--compare',type=Path,help='Read after generation, for independent comparison only')
    args = parser.parse_args()
    print(json.dumps(generate(args.config,family=args.family,output=args.output,
        execute=args.execute,compare=args.compare),indent=2))
