"""Bind the two original CNN normalization selectors to regenerated raw-SGF sources."""
import argparse
import ast
import hashlib
import inspect
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from .. import PROJECT_ROOT
from ..features import katago
from ..features.index import file_sha256
from ..preprocessing.rosters.generate import balanced_inputs
from ..preprocessing.rosters.known_player import build as known_player_plan
from ..preprocessing.rosters.known_player_split import split_indices
from ..preprocessing.rosters.raw_catalog import source_plan
from ..preprocessing.rosters.selection import balanced_parent_keys,RANKS
from ..preprocessing.rosters.source_sgfs import bind_raw,IDENTITY
from ..storage import require_capacity
from .portability import checked_record,project_path

CONFIG='models/training/cnn_normalizer_sources.json'


def code_scope_sha256(source,before_function):
    nodes=[]
    for node in ast.parse(source).body:
        if isinstance(node,ast.FunctionDef) and node.name==before_function:
            break
        nodes.append(node)
    else:
        raise ValueError('Source selection scope boundary is absent')
    return hashlib.sha256(ast.dump(ast.Module(body=nodes,type_ignores=[]),include_attributes=False).encode()).hexdigest()


def _receipt(reference,config_sha,compatibility,*,root):
    path=project_path(reference,root=root)
    path.relative_to(root/'_features/recovery/rosters')
    value=json.loads(path.read_text(encoding='utf8'))
    if value.get('mode')!='generated' or value.get('config_sha256')!=config_sha:
        raise ValueError('Source-generation receipt differs from the current selection settings')
    for flag in ('sqlite_written','gpu'):
        if value.get(flag) is not False:
            raise ValueError('Source selection must not use SQLite or GPU')
    scoped=[]
    for name,digest in value['source_code_sha256'].items():
        if Path(name).name!=name:
            raise ValueError('Source-generation implementation differs from its receipt')
        source=project_path('tools/preprocessing/rosters/'+name,root=root)
        actual=file_sha256(source)
        if actual!=digest:
            rule=compatibility.get(name,{})
            if (rule.get('recorded_sha256')!=digest or rule.get('current_sha256')!=actual
                    or code_scope_sha256(source.read_text(encoding='utf8'),rule['scope_before_function'])!=rule['ast_sha256']):
                raise ValueError('Source-generation implementation differs from its receipt')
            scoped.append(dict(file=name,**rule))
    return value,dict(path=path.relative_to(root).as_posix(),sha256=file_sha256(path),verified_code_scope=scoped)


def load_sources(config=CONFIG,*,root=PROJECT_ROOT):
    root=Path(root).resolve();config_path=project_path(config,root=root)
    cfg=json.loads(config_path.read_text(encoding='utf8'))
    if cfg['schema']!='cnn-normalizer-source-selection.v1':
        raise ValueError('Unknown normalization source-selection contract')
    names=('roster_generation','known_generation','raw_catalog','balanced_roster','known_roster')
    paths={name:checked_record(cfg[name],root=root) for name in names}
    if any(path.is_relative_to(root/area) for path in paths.values() for area in ('_features/audits','_scripts','_logs')):
        raise ValueError('Formal source bindings cannot depend on private diagnostic paths')
    settings=json.loads(paths['roster_generation'].read_bytes())
    known_settings=json.loads(paths['known_generation'].read_bytes())
    recipe=settings['families']['balanced_player_source']
    if cfg['raw_catalog']!=known_settings['inputs']['raw_catalog']:
        raise ValueError('Normalization source families use different raw catalog identities')
    balanced_inputs(recipe,root)
    known_player_plan(config=paths['known_generation'],execute=False,project_root=root)
    raw_paths=source_plan(settings['raw_sources'],root,RANKS)
    compatibility=cfg.get('source_code_compatibility',{})
    balanced,bp=_receipt(cfg['balanced_receipt'],cfg['roster_generation']['sha256'],compatibility,root=root)
    known,kp=_receipt(cfg['known_receipt'],cfg['known_generation']['sha256'],compatibility,root=root)
    if (balanced.get('historical_roster_used_as_selection_input') is not False
            or balanced.get('protection_selection_rebuilt') is not True
            or balanced['roster_sha256']!=cfg['balanced_roster']['sha256']):
        raise ValueError('Balanced source is not the regenerated protected cohort')
    if (known.get('complete') is not True or known.get('exclusion_selection_rebuilt') is not True
            or known.get('historical_cohorts_used_as_generation_inputs') is not False
            or known.get('learned_features_read') is not False
            or known['input_pins']!=known_settings['inputs']
            or known['outputs'][paths['known_roster'].name]['sha256']!=cfg['known_roster']['sha256']):
        raise ValueError('Known-player source generation is not bound to its raw metadata inputs')
    catalog=pd.read_parquet(paths['raw_catalog'])
    cohort=json.loads(paths['balanced_roster'].read_bytes())
    parent=balanced_parent_keys(cohort,catalog)
    human=parent.loc[parent.role.eq('train')].copy()
    rows=json.loads(paths['known_roster'].read_bytes())
    indices=split_indices(rows)['train']
    frame=pd.DataFrame([row['key'] for row in rows],columns=IDENTITY)
    frame['source_order']=np.arange(len(frame));frame['class_id']=frame.source_order//10
    standard=frame.iloc[indices].merge(catalog,on=IDENTITY,how='left',validate='one_to_one',sort=False)
    if (standard.row_id.isna().any() or not np.array_equal(standard.source_order,indices)):
        raise ValueError('Known-player raw identity join is incomplete or changes original order')
    for i,row in zip(indices,standard.itertuples(),strict=True):
        if rows[int(i)]['sha_v11']!=row.sgf_sha256_v11 or rows[int(i)]['sha_v10']!=row.sgf_sha256:
            raise ValueError('Known-player source hash scopes differ from raw data')
    selections={'human_normalizer':human,'standard_normalizer':standard}
    for name,frame in selections.items():
        if len(frame)!=(50000 if name=='human_normalizer' else 16000) or frame.player_id.nunique()!=2000:
            raise ValueError('Original normalizer source roles or class counts differ')
        if not frame.row_id.is_unique or frame[IDENTITY].isna().any(axis=None) or frame.hd.gt(1).any():
            raise ValueError('Ambiguous normalization source identity or unsupported handicap')
        frame['fit_order']=np.arange(len(frame))
        if 'source_file' not in frame:
            raw=catalog.set_index('row_id').loc[frame.row_id]
            frame['source_file']=raw.source_file.to_numpy();frame['source_row']=raw.source_row.to_numpy()
    report=dict(schema=cfg['schema'],config=dict(path=config_path.relative_to(root).as_posix(),sha256=file_sha256(config_path)),
        source_inputs={name:cfg[name] for name in names},generation_receipts=dict(balanced=bp,known=kp),
        raw_sources=settings['raw_sources'],games={name:len(frame) for name,frame in selections.items()},
        planned_disk_peak_bytes=24*2**20,source_selection_bound=True,complete=False,
        historical_features_read=False,historical_weights_read=False,sqlite_written=False,gpu=False,
        acceptance_eligible=False,source_code_sha256=file_sha256(Path(__file__)))
    return report,selections,catalog,raw_paths


def build(config=CONFIG,*,output=None,execute=False,root=PROJECT_ROOT):
    root=Path(root).resolve();report,selections,catalog,paths=load_sources(config,root=root)
    if not execute:
        return dict(report,ready=True,raw_sgfs_verified=False)
    out=project_path(output,root=root,must_exist=False);out.relative_to(root/'_features/recovery/rosters')
    pending=out.with_name(out.name+'.pending')
    if out.exists() or pending.exists():
        raise FileExistsError(out if out.exists() else pending)
    report['capacity']=require_capacity(root/'_features',report['planned_disk_peak_bytes'])
    wanted=np.unique(np.concatenate([frame.row_id for frame in selections.values()]))
    bound=bind_raw(catalog.set_index('row_id').loc[wanted].reset_index(),paths,root).set_index('row_id')
    files={}
    pending.mkdir(parents=True,exist_ok=False)
    for name,frame in selections.items():
        values=bound.loc[frame.row_id]
        turns=[np.asarray(katago.own_turns(sgf,str(color)),dtype='<i4') for sgf,color in zip(values.sgf_content,frame.color)]
        frame['n_positions']=[len(v) for v in turns]
        frame['turns_sha256']=[hashlib.sha256(v.tobytes()).hexdigest() for v in turns]
        if frame.n_positions.le(0).any():
            raise ValueError('A source-training game has no own turns')
        if name=='standard_normalizer' and int(frame.n_positions.sum())!=1775333:
            raise ValueError('Standard normalizer original source position count differs')
        path=pending/(name+'.parquet');frame.to_parquet(path,index=False)
        files[path.name]=dict(path=path.name,sha256=file_sha256(path),bytes=path.stat().st_size,
            games=len(frame),positions=int(frame.n_positions.sum()),players=int(frame.player_id.nunique()))
    report.update(ready=True,complete=True,raw_sgfs_verified=True,unique_raw_games_bound=len(bound),files=files,
        parse_moves_sha256=hashlib.sha256(inspect.getsource(katago.parse_moves).encode()).hexdigest())
    (pending/'manifest.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
    fit=json.loads((root/'models/training/cnn_normalizers.json').read_bytes())
    fit['source_binding']=dict(path=(out/'manifest.json').relative_to(root).as_posix(),sha256=file_sha256(pending/'manifest.json'))
    (pending/'fit_config.json').write_text(json.dumps(fit,indent=2)+'\n',encoding='utf8')
    for path in pending.iterdir():
        with path.open('r+b') as handle:
            os.fsync(handle.fileno())
    pending.rename(out)
    return report


def verify_binding(record,*,root=PROJECT_ROOT):
    root=Path(root).resolve();manifest=checked_record(record,root=root)
    manifest.relative_to(root/'_features/recovery/rosters')
    report=json.loads(manifest.read_bytes())
    if (report.get('complete') is not True or report.get('raw_sgfs_verified') is not True
            or report.get('source_selection_bound') is not True
            or any(report.get(flag) is not False for flag in ('historical_features_read','historical_weights_read','sqlite_written','gpu'))):
        raise ValueError('Normalization sources are not a verified raw-SGF binding')
    expected,selections,_,_=load_sources(report['config']['path'],root=root)
    if expected['config']!=report['config'] or expected['source_inputs']!=report['source_inputs']:
        raise ValueError('Normalization source settings differ')
    for name,selection in selections.items():
        path=checked_record(report['files'][name+'.parquet'],root=root,base=manifest.parent)
        actual=pd.read_parquet(path)
        pd.testing.assert_frame_equal(actual[list(selection)],selection.reset_index(drop=True))
    return dict(source_selection_bound=True,raw_sgfs_verified=True,source_binding=record,games=report['games'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default=CONFIG)
    parser.add_argument('--output',default='_features/recovery/rosters/cnn_normalizer_sources')
    parser.add_argument('--execute',action='store_true')
    print(json.dumps(build(**vars(parser.parse_args())),indent=2))


if __name__=='__main__':
    main()
