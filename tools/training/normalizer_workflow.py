"""Assemble source CNN normalization metadata before fitting fresh indexed features."""
import argparse
import copy
import json
import os
from functools import partial
from pathlib import Path

from filelock import FileLock

from .. import PROJECT_ROOT
from ..features.index import file_sha256
from ..preprocessing.rosters import (additional_roster,coverage_keys,clean_source_order,
    known_player,protected_sources,known_player_split,generate)
from ..preprocessing.rosters.raw_catalog import build_raw_catalog,source_plan
from ..preprocessing.rosters.coverage_additions import generated_additions
from ..preprocessing.rosters.selection import RANKS
from ..storage import require_capacity
from . import cnn_normalizer_inputs,cnn_normalizer_run
from .portability import checked_record,project_path

WORKSPACE='_features/recovery/rosters/normalizer_workflow'
EXISTING='_features/recovery/rosters/cnn_normalizer_sources/fit_config.json'


def _read(path):return json.loads(path.read_bytes())
def _record(path,root):
    path=path.resolve()
    return dict(path=path.relative_to(root).as_posix(),sha256=file_sha256(path))


def _config(folder,name,settings):
    path=(folder/'configs'/(name+'.json')).resolve();path.relative_to(folder.resolve())
    if path.exists():
        if _read(path)!=settings:raise ValueError('Existing source run configuration differs: '+name)
        return path
    path.parent.mkdir(parents=True,exist_ok=True)
    pending=path.with_suffix('.pending.json')
    with pending.open('x',encoding='utf8',newline='\n') as handle:
        json.dump(settings,handle,indent=2);handle.write('\n');handle.flush();os.fsync(handle.fileno())
    pending.rename(path)
    return path


def _step(folder,name,config,builder,*,root,expected=None,balanced=False,fields=None,scalar_code=None):
    out=(folder/name).resolve();out.relative_to(folder.resolve())
    if not out.exists():builder(out)
    report=_read(out/'receipt.json')
    if (report.get('mode')!='generated' or report.get('complete') is False
            or (not balanced and report.get('complete') is not True)
            or (config is not None and report.get('config_sha256')!=file_sha256(config))):
        raise ValueError('Source step is incomplete or uses different settings: '+name)
    for flag in ('learned_features_read','historical_weights_read','sqlite_written','gpu'):
        if flag in report and report[flag] is not False:
            raise ValueError('Source step consumed forbidden inputs: '+name)
    if any(report.get(key)!=value for key,value in (fields or {}).items()):
        raise ValueError('Source dependency receipt differs: '+name)
    code=report.get('source_code_sha256',{})
    if not code:raise ValueError('Source step lacks implementation evidence: '+name)
    if isinstance(code,str):
        if scalar_code is None:raise ValueError('Source step lacks its implementation name: '+name)
        code={scalar_code:code}
    for filename,digest in code.items():
        if Path(filename).name!=filename:raise ValueError('Source implementation reference is not local')
        relative='tools/features/katago.py' if filename=='feature_replay.py' else 'tools/preprocessing/rosters/'+filename
        if file_sha256(project_path(relative,root=root))!=digest:
            raise ValueError('Source implementation changed: '+name+'/'+filename)
    for filename,digest in (expected or {}).items():
        path=(out/filename).resolve();path.relative_to(out)
        if file_sha256(path)!=digest:raise ValueError('Regenerated source data differs: '+name+'/'+filename)
    return out,_record(out/'receipt.json',root)


def _reuse(config,root):
    path=project_path(config,root=root)
    settings=_read(path)
    if settings.get('source_binding') is None:raise ValueError('Existing normalization settings lack a source binding')
    cnn_normalizer_inputs.verify_binding(settings['source_binding'],root=root)
    return path


def prepare_sources(*,execute=False,root=PROJECT_ROOT):
    """Reuse a verified normalizer source binding or build its metadata-only dependency graph.

    root scopes all relative inputs/outputs. With execute=False return a verified
    existing fit-config Path, or a missing-binding plan with steps/resource estimates.
    With execute=True build absent roster/catalog/coverage/protection/source metadata
    under _features/recovery/rosters using a lock and atomic config writes, then
    verify the binding before returning its fit-config Path. No network forward or
    normalizer fit runs here. Invalid SHAs/source lineage or insufficient capacity
    fails; completed source nodes are reused instead of silently replacing them.
    """
    root=Path(root).resolve()
    for reference in (EXISTING,WORKSPACE+'/sources/fit_config.json'):
        path=project_path(reference,root=root,must_exist=False)
        if path.exists():return _reuse(reference,root)
    if not execute:
        return dict(ready=False,source_binding_missing=True,workspace=WORKSPACE,
            steps=['raw_catalog','source_supplements','source_coverage','clean_source_order',
                'known_sources','protected_panels','known_split','balanced_sources','normalizer_sources'],
            planned_disk_peak_bytes=768*2**20,planned_memory_bytes=4*2**30,gpu=False)
    folder=project_path(WORKSPACE,root=root,must_exist=False)
    folder.relative_to(root/'_features/recovery/rosters')
    folder.mkdir(parents=True,exist_ok=True)
    with FileLock(str(folder/'workflow.lock'),timeout=0):
        step=partial(_step,folder,root=root)
        completed=folder/'sources/fit_config.json'
        if completed.exists():return _reuse(completed.relative_to(root),root)
        require_capacity(root/'_features',768*2**20)
        source_cfg=_read(root/'models/training/cnn_normalizer_sources.json')
        roster_cfg=_read(checked_record(source_cfg['roster_generation'],root=root))
        known_cfg=_read(checked_record(source_cfg['known_generation'],root=root))
        source_plan(roster_cfg['raw_sources'],root,RANKS)
        catalog=project_path(source_cfg['raw_catalog']['path'],root=root,must_exist=False)
        if not catalog.exists():
            build_raw_catalog(roster_cfg['raw_sources'],output=catalog.parent,project_root=root,execute=True)
        checked_record(source_cfg['raw_catalog'],root=root)
        supplement_config=root/'models/training/additional_source_roster.json'
        supplements,_=step('source_supplements',supplement_config,
            lambda out:additional_roster.build(output=out.relative_to(root),execute=True,
                resume=out.with_name(out.name+'.pending').exists(),root=root))
        metadata=checked_record(_read(supplement_config)['metadata'],root=root)
        _,supplement_proof=generated_additions(supplements,evidence_manifest=metadata,raw_sources=roster_cfg['raw_sources'],root=root)
        original=roster_cfg['families']['balanced_player_source']
        coverage,_=step('source_coverage',None,lambda out:coverage_keys.build(
            evidence=metadata.parent,manifest_sha256=file_sha256(metadata),config=root/'models/training/roster_generation.json',
            output=out,additional_roster=supplements,execute=True,project_root=root),
            expected={'feature_availability.json':original['inputs']['feature_availability']['sha256']},
            fields=dict(evidence_manifest_sha256=file_sha256(metadata),evidence_path=metadata.parent.relative_to(root).as_posix(),
                raw_sources=roster_cfg['raw_sources'],additional_selection_rebuilt=True,raw_query_validation='passed',
                generated_additional_source=supplement_proof))
        availability=_record(coverage/'feature_availability.json',root)
        clean,_=step('clean_source_order',root/'models/training/roster_generation.json',
            lambda out:clean_source_order.build(output=out,coverage=coverage/'feature_availability.json',
                coverage_sha256=availability['sha256'],execute=True,project_root=root),
            expected={'source_order.json':original['inputs']['source_order']['sha256']},
            fields=dict(coverage_input=availability,coverage_membership_rebuilt=True,
                coverage_receipt=_record(coverage/'receipt.json',root)))
        order=_record(clean/'source_order.json',root)
        known_cfg['inputs']['source_order']=order
        known_config=_config(folder,'known_player_sources',known_cfg)
        known,known_receipt=step('known_sources',known_config,lambda out:known_player.build(
            config=known_config,output=out,execute=True,project_root=root),expected={
                Path(record['path']).name:record['sha256'] for record in
                [*original['inputs']['protected_cohorts'][:2],original['inputs']['heldout_cohort']]},
            fields=dict(exclusion_selection_rebuilt=True,historical_cohorts_used_as_generation_inputs=False,input_pins=known_cfg['inputs']))
        panel_cfg=_read(root/'models/training/protected_source_rosters.json')
        panel_cfg.update(source_order=order,known_source_receipt=known_receipt)
        panel_config=_config(folder,'protected_sources',panel_cfg)
        panels,panel_receipt=step('protected_panels',panel_config,lambda out:protected_sources.build(
            config=panel_config,output=out,execute=True,project_root=root),expected={
                Path(record['path']).name:record['sha256'] for record in original['inputs']['protected_cohorts'][2:]},
            fields=dict(source_order=order,known_source_receipt=known_receipt,unparseable_requested_matches=0,
                unresolved_historical_keys=dict(first=[],second=[])))
        split_cfg=_read(root/'models/training/known_player_split.json')
        split_cfg.update(source=_record(known/'known_player_source.json',root),source_receipt=known_receipt)
        split_config=_config(folder,'known_split',split_cfg)
        split,split_receipt=step('known_split',split_config,lambda out:known_player_split.build(
            config=split_config,output=out,execute=True,project_root=root),
            expected={'validation_split.npz':original['inputs']['heldout_split']['sha256']},
            fields=dict(source=split_cfg['source'],source_receipt=known_receipt,historical_split_used_as_generation_input=False),
            scalar_code='known_player_split.py')
        recipe=roster_cfg['families']['balanced_player_source']
        recipe['inputs'].update(source_order=order,feature_availability=availability,
            protected_cohorts=[_record(known/Path(r['path']).name,root) for r in original['inputs']['protected_cohorts'][:2]]+
                [_record(panels/Path(r['path']).name,root) for r in original['inputs']['protected_cohorts'][2:]],
            heldout_cohort=_record(known/'known_player_source.json',root),heldout_split=_record(split/'validation_split.npz',root))
        recipe['protection_generation']=dict(known_source=known_receipt,panel_source=panel_receipt,split=split_receipt)
        balanced_config=_config(folder,'roster_generation',roster_cfg)
        balanced,balanced_receipt=step('balanced_sources',balanced_config,lambda out:generate(
            balanced_config,output=out,execute=True,project_root=root),balanced=True,
            expected={'roster.json':source_cfg['balanced_roster']['sha256']},
            fields=dict(protection_selection_rebuilt=True,historical_roster_used_as_selection_input=False,
                players=2000,training_games=50000,holdout_games=4000))
        bound=copy.deepcopy(source_cfg)
        bound.update(roster_generation=_record(balanced_config,root),known_generation=_record(known_config,root),
            balanced_roster=_record(balanced/'roster.json',root),balanced_receipt=balanced_receipt['path'],
            known_roster=_record(known/'known_player_source.json',root),known_receipt=known_receipt['path'])
        source_config=_config(folder,'normalizer_sources',bound)
        cnn_normalizer_inputs.build(source_config.relative_to(root),output=(folder/'sources').relative_to(root),execute=True,root=root)
        return _reuse((folder/'sources/fit_config.json').relative_to(root),root)


def rebuild(names,*,root=PROJECT_ROOT):
    """Bind source metadata and rebuild the selected normalizers, returning their publication results."""
    names=set(names)
    if not names or not names<=set(cnn_normalizer_run.RECIPES):raise ValueError('Unknown source normalizer targets')
    config=prepare_sources(execute=True,root=root)
    return [cnn_normalizer_run.rebuild(name,'models/retrained/'+name,config.relative_to(root),root=root)
            for name in sorted(names)]


def main():
    """Inspect the normalizer source binding, or build missing metadata with --execute."""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute',action='store_true')
    args=parser.parse_args()
    result=prepare_sources(execute=args.execute)
    print(str(result) if isinstance(result,Path) else json.dumps(result,indent=2))


if __name__=='__main__':main()
