"""Resolve CNN game/class axes through the original source selectors and raw SGFs."""
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .. import PROJECT_ROOT
from ..features import katago
from ..features.index import file_sha256
from ..preprocessing.rosters import sequence_roster,residual_cnn,residual_source_roots
from ..preprocessing.rosters.selection import balanced_parent_keys
from ..preprocessing.rosters.source_sgfs import bind_raw,IDENTITY
from . import cnn_normalizer_inputs
from .portability import checked_record,project_path


def residual_source(binding,*,execute=False,root=PROJECT_ROOT):
    root=Path(root).resolve()
    workspace=project_path(residual_source_roots.OUTPUT,root=root,must_exist=False)
    if execute and not workspace.exists():residual_source_roots.build(execute=True,root=root)
    path=workspace/'roster_config.json';receipt=workspace/'receipt.json'
    pin=lambda p:dict(path=p.relative_to(root).as_posix(),sha256=file_sha256(p))
    source=dict(family='standard_residual_source',binding=binding,config=pin(path),generation_receipt=pin(receipt))
    _verify_residual_generation(source,json.loads(path.read_bytes()),root)
    return source


def _verify_residual_generation(source,config,root):
    receipt=json.loads(checked_record(source['generation_receipt'],root=root).read_bytes())
    canonical=json.loads(project_path(residual_source_roots.CONFIG,root=root).read_bytes())
    if (receipt['expansion_regenerated'] is not True or receipt['historical_expansion_used_as_input'] is not False
            or receipt['inputs']!=config['inputs'] or config['recipe']!=canonical['recipe']
            or receipt['schedule_sha256']!=canonical['expected_schedule_sha256']
            or set(config['inputs'])!=set(canonical['inputs'])
            or any(record['sha256']!=canonical['inputs'][name]['sha256'] for name,record in config['inputs'].items())
            or any(file_sha256(root/'tools/preprocessing/rosters'/name)!=digest
                   for name,digest in receipt['source_code_sha256'].items())):
        raise ValueError('Residual source requires the verified regenerated roster')


def load(source,*,root=PROJECT_ROOT,include_schedule=False):
    root=Path(root).resolve()
    binding=checked_record(source['binding'],root=root)
    cnn_normalizer_inputs.verify_binding(source['binding'],root=root)
    manifest=json.loads(binding.read_bytes())
    config=checked_record(manifest['config'],root=root)
    report,_,catalog,raw_paths=cnn_normalizer_inputs.load_sources(config.relative_to(root),root=root)
    cfg=json.loads(config.read_bytes());family=source['family'];partition=None
    proof=dict(family=family,normalizer_source_binding=source['binding'],
        raw_catalog=cfg['raw_catalog'],raw_sources=report['raw_sources'],
        historical_feature_values_read=False,historical_weights_read=False)
    if family=='balanced_player_source':
        cohort=json.loads(checked_record(cfg['balanced_roster'],root=root).read_bytes())
        rows=balanced_parent_keys(cohort,catalog).rename(columns={'class_id':'class_index'})
        rows['role']=rows.role.replace({'validation':'holdout'})
        proof.update(source_selection_rebuilt=True,versioned_membership_inputs=report['source_inputs'])
    elif family=='deep_player_extension':
        path=checked_record(source['config'],root=root)
        plan=sequence_roster.build(config=path.relative_to(root),project_root=root)
        if plan['inputs']['raw_catalog']!=cfg['raw_catalog'] or plan['raw_sources']!=report['raw_sources']:
            raise ValueError('CNN source families use different raw SGF catalog contracts')
        outputs=plan['source_generation_binding']['source_outputs']
        parent=pd.read_parquet(checked_record(outputs['parent_keys.parquet'],root=root))
        extra=pd.read_parquet(checked_record(outputs['selection.parquet'],root=root))
        rows=sequence_roster.training_rows(parent,extra,catalog)
        proof.update(source_selection_rebuilt=True,source_config=source['config'],
            source_generation_binding=plan['source_generation_binding'])
    elif family=='standard_residual_source':
        path=checked_record(source['config'],root=root);settings=json.loads(path.read_bytes())
        if (settings['schema']!='expanded-residual-source-roster.v1'
                or settings['recipe']!=dict(seed=10935,epochs=20,batch=40,replacement_slots=8)):
            raise ValueError('Residual source schedule differs from the original recipe')
        inputs={name:checked_record(record,root=root) for name,record in settings['inputs'].items()}
        read=lambda name:json.loads(inputs[name].read_bytes())
        with np.load(inputs['split'],allow_pickle=False) as archive:
            split={name:archive[name] for name in ('train','val')}
        data=residual_cnn.layout_data(read('cohort'),read('known'),split,read('base_manifest')['keys'],
            read('additional'),**settings['recipe'])
        encoded=io.BytesIO();np.save(encoded,data['schedule'],allow_pickle=False)
        if hashlib.sha256(encoded.getvalue()).hexdigest()!=settings['expected_schedule_sha256']:
            raise ValueError('Residual source schedule no longer matches its verified contract')
        rows=pd.DataFrame(data['keys'],columns=IDENTITY).merge(catalog,on=IDENTITY,how='left',validate='one_to_one',sort=False)
        rows['class_index']=data['labels'];rows['role']='train';rows.loc[data['holdout'],'role']='holdout'
        partition={name:data[name] for name in ('training','holdout')}
        regenerated='generation_receipt' in source
        if regenerated:_verify_residual_generation(source,settings,root)
        proof.update(source_selection_rebuilt=regenerated or settings['source_cohort_selection_rebuilt'],
            source_layout_and_schedule_rebuilt=True,source_config=source['config'],versioned_membership_inputs=settings['inputs'],
            schedule_npy_sha256=settings['expected_schedule_sha256'])
        if regenerated:proof['generation_receipt']=source['generation_receipt']
    else:raise ValueError('Unknown source CNN roster family: '+str(family))
    if not rows.row_id.is_unique or rows[IDENTITY].isna().any(axis=None) or rows.duplicated(IDENTITY).any():
        raise ValueError('CNN source identities are missing or ambiguous')
    rows=rows.reset_index(drop=True)
    raw=catalog.set_index('row_id').loc[rows.row_id]
    for name in ('source_file','source_row','sgf_sha256','sgf_sha256_v11'):
        rows[name]=raw[name].to_numpy()
    bound=bind_raw(rows,raw_paths,root)
    counts=[];turn_hashes=[]
    for text,color in zip(bound.sgf_content,rows.color,strict=True):
        turns=np.asarray(katago.own_turns(text,color),dtype='<i4')
        counts.append(len(turns));turn_hashes.append(hashlib.sha256(turns.tobytes()).hexdigest())
    rows['fit_order']=np.arange(len(rows),dtype=np.int64)
    rows['n_positions']=np.asarray(counts,np.int64);rows['turns_sha256']=turn_hashes
    training=rows.index[rows.role.eq('train')].to_numpy(np.int64)
    held=rows.index[rows.role.eq('holdout')].to_numpy(np.int64)
    if partition is not None:training,held=partition['training'],partition['holdout']
    if (not len(training) or not len(held) or not np.array_equal(np.sort(np.r_[training,held]),np.arange(len(rows)))
            or rows.n_positions.le(0).any()):
        raise ValueError('CNN source roles do not form a complete disjoint training/holdout axis')
    layout=dict(bounds=np.r_[0,np.cumsum(counts,dtype=np.int64)],labels=rows.class_index.to_numpy(np.int64),
        training=training,holdout=held,game_color=rows.color.to_numpy(str),
        game_keys=np.array([json.dumps(list(key)) for key in rows[IDENTITY].itertuples(index=False,name=None)]))
    if include_schedule and family=='standard_residual_source':layout['schedule']=data['schedule']
    proof.update(games=len(rows),positions=int(sum(counts)),raw_sgfs_verified=True,
        source_code_sha256={name:file_sha256(root/'tools'/name) for name in (
            'training/cnn_source_axes.py','preprocessing/rosters/selection.py',
            'preprocessing/rosters/sequence_roster.py','preprocessing/rosters/residual_cnn.py',
            'preprocessing/rosters/source_sgfs.py','features/katago.py')})
    return rows,layout,proof
