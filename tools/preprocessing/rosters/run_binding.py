"""Bind verified source-generation receipts to a new, project-local run configuration."""
import argparse
import copy
import json
import os
from pathlib import Path
import uuid

from ... import PROJECT_ROOT
from ...features.index import file_sha256
from ...storage import require_capacity
from ...training.portability import project_path


def checked(record,root):
    path=project_path(record['path'],root=root)
    if any(x in path.relative_to(root).parts for x in ('audits','_scripts','_logs')):
        raise ValueError('Run bindings cannot depend on private audit or script paths')
    if file_sha256(path)!=record['sha256']:raise ValueError('Source contract checksum differs: '+record['path'])
    return path


def check_records(value,root):
    if isinstance(value,dict):
        if 'path' in value and 'sha256' in value:checked(value,root)
        for item in value.values():check_records(item,root)
    elif isinstance(value,list):
        for item in value:check_records(item,root)


def verify(family,receipt,contracts,root,allow_prior_code=False):
    spec=contracts['families'][family]
    producer=checked(spec['producer_config'],root)
    settings=json.loads(producer.read_bytes())
    r=json.loads(receipt.read_bytes())
    check_records(settings,root)
    check_records(r.get('raw_sources',[]),root)
    if (r.get('mode')!='generated' or r.get('complete') is not True
            or r.get('config_sha256')!=spec['producer_config']['sha256']
            or r.get('acceptance_eligible') is not False):
        raise ValueError('Source generation is incomplete or uses another recipe')
    for flag in ('learned_features_read','historical_weights_read','sqlite_written','gpu',spec['historical_input_flag']):
        if r.get(flag) is not False:raise ValueError('Source provenance flag is not false: '+flag)
    if family=='panel_protection':
        for key in ('raw_sources','source_order','known_source_receipt'):
            if r.get(key)!=settings[key]:raise ValueError('Panel source ancestry differs: '+key)
        if (r.get('unparseable_requested_matches')!=0
                or r.get('unresolved_historical_keys')!={'first':[],'second':[]}):
            raise ValueError('Panel source selection has unresolved games')
    elif family=='deep_extension':
        for key in ('inputs','protected_sources','official_sources','seed','extra_per_player'):
            if r.get(key)!=settings[key]:raise ValueError('Deep source ancestry differs: '+key)
        if (r.get('protected_frames')!=13 or r.get('source_selection_rebuilt') is not True
                or r.get('official_exact_and_d4_clean') is not True
                or r.get('full_raw_cache_written') is not False):
            raise ValueError('Deep source selection is incomplete or overlaps official data')
    else:raise ValueError('Unsupported source binding family')
    code=r.get('source_code_sha256',{})
    if set(code)!=set(spec['source_files']):raise ValueError('Source receipt does not identify the complete implementation')
    mismatches=[]
    for name,relative in spec['source_files'].items():
        path=project_path(relative,root=root)
        path.relative_to(root/'tools/preprocessing/rosters')
        if path.name!=name:raise ValueError('Source implementation name differs from its receipt')
        actual=file_sha256(path)
        if code[name]!=actual:mismatches.append(dict(file=relative,recorded_sha256=code[name],current_sha256=actual))
    if mismatches and not allow_prior_code:
        raise ValueError('Source receipt uses prior code; preserve it or explicitly request comparison-only binding')
    outputs=r.get('outputs',{})
    if set(outputs)!=set(spec['outputs']):raise ValueError('Unexpected or missing source data outputs')
    pinned={}
    for name,expected in spec['outputs'].items():
        p=project_path(name,root=root,base=receipt.parent)
        p.relative_to(receipt.parent)
        if (outputs[name]!=expected or p.stat().st_size!=expected['bytes']
                or file_sha256(p)!=expected['sha256']):
            raise ValueError('Source output data changed: '+name)
        pinned[name]=dict(path=p.relative_to(root).as_posix(),**expected)
    return dict(producer_config=spec['producer_config'],source_outputs=pinned,
        code_matches_current_tree=not mismatches,prior_code_explicitly_allowed=bool(allow_prior_code),
        code_mismatches=mismatches,acceptance_eligible=False)


def bind(*,family,receipt,output=None,template=None,contracts=None,execute=False,
         allow_prior_code=False,project_root=PROJECT_ROOT):
    root=Path(project_root).resolve()
    receipt=project_path(receipt,root=root)
    receipt.relative_to(root/'_features/recovery/rosters')
    contracts=project_path(contracts or 'models/training/source_generation_contracts.json',root=root)
    settings=json.loads(contracts.read_bytes())
    if settings['schema']!='source-generation-bindings.v1':raise ValueError('Unknown source binding contract')
    receipt_sha256=file_sha256(receipt)
    verified=verify(family,receipt,settings,root,allow_prior_code=allow_prior_code)
    if file_sha256(receipt)!=receipt_sha256:raise ValueError('Source receipt changed during verification')
    result=dict(schema='source-roster-run-binding.v1',family=family,
        contract=dict(path=contracts.relative_to(root).as_posix(),sha256=file_sha256(contracts)),
        generated_receipt=dict(path=receipt.relative_to(root).as_posix(),sha256=receipt_sha256),
        source_flags_and_data_verified=True,volatile_fields_not_used_as_data_targets=True,
        **verified)
    if family=='panel_protection':
        template=project_path(template or 'models/training/roster_generation.json',root=root)
        config=copy.deepcopy(json.loads(template.read_bytes()))
        recipe=config['families']['balanced_player_source']
        for record in recipe['inputs']['protected_cohorts'][2:]:
            name=Path(record['path']).name
            if name not in verified['source_outputs'] or record['sha256']!=verified['source_outputs'][name]['sha256']:
                raise ValueError('Balanced protection data differs from its source contract')
        recipe['inputs']['protected_cohorts'][2:]=[
            {k:v for k,v in verified['source_outputs'][Path(record['path']).name].items() if k!='bytes'}
            for record in recipe['inputs']['protected_cohorts'][2:]]
        recipe['protection_generation']['panel_source']=result['generated_receipt']
        result['template']=dict(path=template.relative_to(root).as_posix(),sha256=file_sha256(template))
        config['_run_binding']=result
        payload=config
    else:
        if template is not None:raise ValueError('Deep binding publishes its verified source manifest directly')
        payload=result
    if not execute:return dict(mode='plan',ready=True,binding=result)
    if output is None:raise ValueError('A new run configuration path is required')
    target=project_path(output,root=root,must_exist=False)
    target.relative_to(root/'_features/recovery/rosters')
    if target.exists():raise FileExistsError(target)
    require_capacity(root/'_features',2**20)
    target.parent.mkdir(parents=True,exist_ok=True)
    pending=target.with_name(target.name+'.pending-'+uuid.uuid4().hex)
    with pending.open('xb') as handle:
        handle.write((json.dumps(payload,indent=2)+'\n').encode());handle.flush();os.fsync(handle.fileno())
    if target.exists():raise FileExistsError(target)
    pending.rename(target)
    return dict(mode='bound',complete=True,output=target.relative_to(root).as_posix(),
                output_sha256=file_sha256(target),binding=result)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--family',choices=('panel_protection','deep_extension'),required=True)
    parser.add_argument('--receipt',required=True)
    parser.add_argument('--template')
    parser.add_argument('--contracts')
    parser.add_argument('--output')
    parser.add_argument('--execute',action='store_true')
    parser.add_argument('--allow-prior-code',action='store_true',help='Explicit comparison-only binding of preserved prior-code output')
    print(json.dumps(bind(**vars(parser.parse_args())),indent=2))


if __name__=='__main__':main()
