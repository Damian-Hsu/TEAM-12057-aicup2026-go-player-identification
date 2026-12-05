"""Recreate the ordered residual CNN base from regenerated source rosters."""
import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np

from ... import PROJECT_ROOT
from ...features.index import file_sha256
from ...storage import require_capacity
from ...training.portability import checked_record, project_path
from . import residual_cnn, residual_expansion
from .generate import verify_protection_generation
from .raw_catalog import source_plan
from .raw_match_signatures import read_matches
from .selection import RANKS


CONFIG = 'models/training/standard_residual_roster.json'
SETTINGS = 'models/training/standard_residual_source_generation.json'
OUTPUT = '_features/recovery/rosters/standard_residual_generated_sources'


def _read(path):
    return json.loads(path.read_bytes())


def _encode(value):
    return (json.dumps(value, indent=2, ensure_ascii=False)+'\n').encode('utf8')


def base_keys(known, depth, split):
    selected = depth['selected_old_classes']
    train = np.sort(split['train']).reshape(-1,8)[selected].ravel()
    holdout = split['val'][np.isin(split['val']//10,selected)]
    requested = sorted(set(train) | set(holdout))
    return [known[i]['key'] for i in requested] + [row['key'] for row in depth['additional_games']]


def _receipt_output(receipt, name, root):
    path = receipt.parent/name
    return dict(path=path.relative_to(root).as_posix(),sha256=_read(receipt)['outputs'][name]['sha256'])


def _expansion(known, depth, sources, generation, raw_sources, root):
    config = _read(project_path(SETTINGS,root=root))
    prior = _read(checked_record(config['prior_replacement_exclusions'],root=root))
    if config['schema']!='residual-source-generation.v1' or prior['schema']!='residual-replacement-exclusion-keys.v1':
        raise ValueError('Unexpected residual replacement exclusion configuration')
    protected = prior['keys'] + [row['key'] for row in known]
    for family, files in (
        ('known_source',('two_stage_source.json','validation_transfer_source.json')),
        ('panel_source',('mixed_query_source.json','disjoint_mixed_query_source.json')),
    ):
        receipt = checked_record(generation[family],root=root)
        for name in files:
            rows = _read(checked_record(_receipt_output(receipt,name,root),root=root))
            protected.extend(row['key'] for row in rows)
    ordered = _read(checked_record(sources['source_order'],root=root))['keys']
    locator = set(map(tuple,_read(checked_record(sources['feature_availability'],root=root))['keys']))
    blocked, proposals = residual_expansion.candidates(ordered,known,depth,protected,locator)
    requested = blocked | {key for rows in proposals.values() for key in rows}
    signatures, missing, invalid = read_matches(source_plan(raw_sources,root,RANKS),requested)
    if missing or invalid:
        raise ValueError('Residual source selection requires valid SGF signatures for each requested game')
    return residual_expansion.select(depth['selected_old_classes'],blocked,proposals,signatures)


def build(*, execute=False, root=PROJECT_ROOT):
    from ...training.normalizer_workflow import prepare_sources

    root = Path(root).resolve()
    fit_config = prepare_sources(execute=execute,root=root)
    if isinstance(fit_config,dict):
        return dict(ready=False, source_binding=fit_config)
    fit_binding = _read(checked_record(_read(fit_config)['source_binding'],root=root))
    settings = _read(checked_record(fit_binding['source_inputs']['roster_generation'],root=root))
    family = settings['families']['balanced_player_source']
    generation = family.get('protection_generation')
    if not generation:
        raise ValueError('Residual base requires regenerated protection sources')
    verify_protection_generation(family,root)
    template = _read(project_path(CONFIG,root=root))
    expected = template['inputs']
    panel_receipt = checked_record(generation['panel_source'],root=root)
    depth_record = _receipt_output(panel_receipt,'training_depth_source.json',root)
    known_record = family['inputs']['heldout_cohort']
    if depth_record['sha256'] != expected['cohort']['sha256']:
        raise ValueError('Regenerated training-depth cohort differs')
    depth = _read(checked_record(depth_record,root=root))
    known = [{'key':row['key']} for row in _read(checked_record(known_record,root=root))]
    split_receipt = checked_record(generation['split'],root=root)
    split_record = _receipt_output(split_receipt,'split.npz',root)
    if split_record['sha256'] != expected['split']['sha256']:
        raise ValueError('Regenerated known-player split differs')
    with np.load(checked_record(split_record,root=root),allow_pickle=False) as data:
        split = {name:data[name] for name in ('train','val')}
    keys = base_keys(known,depth,split)
    additional = _expansion(known,depth,family['inputs'],generation,settings['raw_sources'],root)
    supplied = {'known':('initial_cohort.json',known), 'base_manifest':('base_roster.json',{'keys':keys}),
                'additional':('audited_additional_games.json',additional)}
    out = project_path(OUTPUT,root=root,must_exist=False)
    inputs = dict(expected,cohort=depth_record,split=split_record)
    payloads = {}
    for name,(filename,data) in supplied.items():
        payload = _encode(data); digest = hashlib.sha256(payload).hexdigest()
        if digest != expected[name]['sha256']:
            raise ValueError(f'Regenerated residual root disagrees with {name} SHA')
        payloads[filename] = payload
        inputs[name] = dict(path=(out/filename).relative_to(root).as_posix(),sha256=digest)
    layout = residual_cnn.layout_data(depth,known,split,keys,additional,**template['recipe'])
    schedule = io.BytesIO(); np.save(schedule,layout['schedule'],allow_pickle=False)
    schedule_sha = hashlib.sha256(schedule.getvalue()).hexdigest()
    if schedule_sha != template['expected_schedule_sha256']:
        raise ValueError('Residual schedule differs after regenerating the base')
    result = dict(ready=True,base_games=len(keys),games=len(layout['keys']), training_games=len(layout['training']),
        holdout_games=len(layout['holdout']),schedule_sha256=schedule_sha, inputs=inputs,
        source_code_sha256={name:file_sha256(Path(__file__).with_name(name)) for name in (
            'residual_source_roots.py','residual_expansion.py','residual_cnn.py','raw_match_signatures.py')},
        regenerated_inputs=['cohort','known','split','base_manifest','additional'], expansion_regenerated=True,
        expansion_candidates=len(additional),historical_expansion_used_as_input=False,
        historical_replacement_keys_used=True,neural_values_read=False, model_weights_read=False)
    if execute:
        require_capacity(root/'_features',8*2**20)
        if out.exists():
            raise FileExistsError(out)
        pending = out.with_suffix('.pending'); pending.mkdir(parents=True)
        payloads['roster_config.json'] = _encode(dict(template,inputs=inputs))
        payloads['receipt.json'] = _encode(result)
        for name,payload in payloads.items():
            (pending/name).write_bytes(payload)
        pending.rename(out)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute',action='store_true')
    args = parser.parse_args()
    print(json.dumps(build(execute=args.execute),indent=2))


if __name__=='__main__':
    main()
