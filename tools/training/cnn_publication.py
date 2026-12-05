"""Publish completed source CNN training with verified holdout checkpoint selection."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil

from filelock import FileLock
import numpy as np

from .. import PROJECT_ROOT
from ..modeling.temporal_cnn import file_sha256
from ..storage import require_capacity
from .portability import checked_record,project_path

SCHEMA='frozen-cnn-publication.v1'
POLICY='verified_frozen_feature_library'
SUPPORTED={'temporal_balanced2000','temporal_residual1000','temporal_deep50'}
METADATA=('protocol.json','result.json','receipt.json','metrics.jsonl')


def _json(path):return json.loads(Path(path).read_bytes())
def _record(path,root):return dict(path=path.relative_to(root).as_posix(),sha256=file_sha256(path))


def _roster_record(name,root):
    if name=='temporal_deep50':
        _,_,bank_path=_settings(name,root)
        record=_json(bank_path)['roster'];checked_record(record,root=root)
        return record
    if name=='temporal_residual1000':
        _,cfg,bank_path=_settings(name,root)
        provenance=_json(bank_path)['source_membership_provenance']
        if provenance.get('source_cohort_selection_rebuilt') is not False:
            raise ValueError('Residual source membership provenance differs')
        checked_record(provenance['roster_generation'],root=root)
        record=provenance['generated_roster'];checked_record(record,root=root)
        return record
    entries=[r for r in _json(root/'models/training/catalog.json')['assets'] if r['name']==name]
    record=entries[0]['source_roster_pins']['temporal_balanced_source.json']
    checked_record(record,root=root)
    return record


def _verify_roster(name,bank,cfg,root):
    if name=='temporal_deep50':
        _verify_deep_roster(bank,cfg,root)
        return None
    if name=='temporal_residual1000':
        return _verify_residual_roster(name,bank,cfg,root)
    roster=_json(checked_record(_roster_record(name,root),root=root))
    if not isinstance(roster,list) or len(roster)!=cfg['model']['classes']:
        raise ValueError('Regenerated source roster class count differs')
    keys=[];labels=[];roles=[]
    for field,role in (('train','train'),('validation','holdout')):
        for label,player in enumerate(roster):
            for key in player[field]:
                if len(key)!=4 or key[:2]!=[player['rank'],player['player']]:
                    raise ValueError('Regenerated source roster owner differs')
                keys.append(key);labels.append(label);roles.append(role)
    actual=[json.loads(str(value)) for value in bank.game_keys]
    training=np.flatnonzero(np.asarray(roles)=='train');held=np.flatnonzero(np.asarray(roles)=='holdout')
    if (actual!=keys or len({tuple(k) for k in keys})!=len(keys)
            or not np.array_equal(bank.layout['labels'],labels)
            or not np.array_equal(bank.layout['training'],training)
            or not np.array_equal(bank.layout['holdout'],held)
            or not np.array_equal(bank.game_color,[k[3] for k in keys])):
        raise ValueError('Regenerated roster keys, classes or source role order differs from the indexed training bank')


def _verify_deep_roster(bank,cfg,root):
    import pandas as pd
    from ..preprocessing.rosters.sequence_roster import training_rows
    _,_,bank_path=_settings('temporal_deep50',root);spec=_json(bank_path)
    receipt=_json(checked_record(spec['roster_receipt'],root=root))
    inputs={key:checked_record(record,root=root) for key,record in receipt['inputs'].items()}
    binding=_json(inputs['source_binding'])
    if binding!=receipt['source_generation_binding'] or binding.get('source_flags_and_data_verified') is not True:
        raise ValueError('Deep source generation binding differs')
    source={key:checked_record(record,root=root) for key,record in binding['source_outputs'].items()}
    for record in receipt['raw_sources']:checked_record(record,root=root)
    expected=training_rows(pd.read_parquet(source['parent_keys.parquet']),
        pd.read_parquet(source['selection.parquet']),pd.read_parquet(inputs['raw_catalog']))
    roster=pd.read_parquet(checked_record(spec['roster'],root=root))
    fields=['row','role','class_index','rank','game_id','color','player_id','training_order']
    training=roster[roster.role.eq('train')].sort_values('training_order').row.to_numpy(np.int64)
    held=roster.loc[roster.role.eq('holdout'),'row'].to_numpy(np.int64)
    if (len(roster)!=len(expected) or any(not np.array_equal(roster[k],expected[k]) for k in fields)
            or not np.array_equal(roster.sgf_sha256,expected.sgf_sha256_v11)
            or roster.class_index.nunique()!=cfg['model']['classes']
            or not np.array_equal(bank.game_keys,roster.sgf_sha256)
            or not np.array_equal(bank.game_color,roster.color)
            or not np.array_equal(bank.layout['labels'],roster.class_index)
            or not np.array_equal(bank.layout['training'],training) or not np.array_equal(bank.layout['holdout'],held)
            or not np.array_equal(np.diff(bank.bounds),roster.turns.map(len))
            or any(not np.array_equal(a,b) for a,b in zip(bank.turns,roster.turns,strict=True))):
        raise ValueError('Regenerated Deep roster, source roles or turn axes differ')


def _verify_residual_roster(name,bank,cfg,root):
    import pandas as pd
    from ..preprocessing.rosters.residual_cnn import layout_data
    _,_,bank_path=_settings(name,root)
    provenance=_json(bank_path)['source_membership_provenance']
    generation=checked_record(provenance['roster_generation'],root=root);settings=_json(generation)
    entry=next(r for r in _json(root/'models/training/catalog.json')['assets'] if r['name']==name)
    if (entry['source_roster_generation']['config']!=generation.relative_to(root).as_posix()
            or settings.get('source_cohort_selection_rebuilt') is not False
            or settings['inputs']!=entry['source_roster_pins']):
        raise ValueError('Residual source membership generation inputs differ')
    paths={key:checked_record(record,root=root) for key,record in settings['inputs'].items()}
    with np.load(paths['split'],allow_pickle=False) as archive:
        split={key:archive[key] for key in ('train','val')}
    data=layout_data(_json(paths['cohort']),_json(paths['known']),split,
        _json(paths['base_manifest'])['keys'],_json(paths['additional']),**settings['recipe'])
    frame=pd.read_parquet(checked_record(_roster_record(name,root),root=root))
    keys=data['keys'];roles=np.full(len(keys),'train',dtype='<U7');roles[data['holdout']]='holdout'
    if (list(frame[['rank','player_id','game_id','color']].itertuples(index=False,name=None))!=[tuple(k) for k in keys]
            or not np.array_equal(frame.source_order,np.arange(len(keys)))
            or not np.array_equal(frame.class_index,data['labels']) or not np.array_equal(frame.role,roles)
            or len({tuple(k) for k in keys})!=len(keys) or len(set(data['labels']))!=cfg['model']['classes']
            or [json.loads(str(k)) for k in bank.game_keys]!=keys
            or any(not np.array_equal(bank.layout[k],data[k]) for k in ('labels','training','holdout'))
            or not np.array_equal(bank.game_color,[k[3] for k in keys])):
        raise ValueError('Regenerated residual roster keys, classes or source role order differs')
    return data['schedule']


def _settings(name,root):
    if name not in SUPPORTED:raise ValueError('Unassembled CNN publication family: '+name)
    catalog=_json(root/'models/training/catalog.json')
    entries=[r for r in catalog['assets'] if r['name']==name and r.get('family')=='source_cnn']
    if len(entries)!=1:raise ValueError('Missing unique source CNN catalog entry')
    path=project_path(entries[0]['config'],root=root);cfg=_json(path)
    t=cfg['training']
    human=name=='temporal_deep50'
    selection_ok=(t.get('checkpoint_selection')=={'mode':'terminal','step':t['total_steps']}
        if human else t.get('best_metric')=='Top1' and 'checkpoint_selection' not in t)
    if (cfg.get('model_id')!=name or cfg.get('enable_training') is not True
            or cfg.get('initialization')!={'mode':'fresh'} or cfg.get('feature_profile')!=('three_k' if human else 'standard')
            or not selection_ok or t['total_steps']!=entries[0]['steps']
            or t.get('stop_step',t['total_steps'])!=t['total_steps']
            or t['total_steps']%t['steps_per_epoch'] or t['cpu_threads']!=2
            or cfg.get('execution',{}).get('device')!='cuda'
            or cfg['execution'].get('precision')!='float32' or cfg['execution'].get('amp') is not False
            or any(cfg['execution'].get(k) is not False for k in ('matmul_allow_tf32','cudnn_allow_tf32','cudnn_benchmark'))):
        raise ValueError('CNN canonical initialization, selection or full schedule differs')
    bank=project_path(cfg['inputs']['frozen_bank_manifest'],root=root,base=path.parent)
    return path,cfg,bank


def _selection(cfg,documents):
    protocol,result,receipt,metrics=documents
    total=cfg['training']['total_steps'];interval=cfg['training']['steps_per_epoch']
    if (protocol.get('purpose')!='frozen-library' or protocol.get('stop_step')!=total
            or protocol.get('full_cosine_Tmax')!=total or protocol.get('AB_gradient_training') is not False
            or protocol.get('official_inputs') is not False
            or result.get('completed_steps')!=total or result.get('full_schedule_steps')!=total
            or result.get('selected_stop_step')!=total or result.get('selected_stop_reached') is not True
            or result.get('partial_smoke_only') is not False or result.get('sourceNNtraining') is not True
            or result.get('AB_inputs') is not False or result.get('official_inputs') is not False
            or receipt.get('completed_steps')!=total or receipt.get('full_schedule_steps')!=total
            or receipt.get('selected_stop_step')!=total or receipt.get('purpose')!='frozen-library'
            or receipt.get('passed') is not True or receipt.get('publication_pending') is not True
            or receipt.get('data_origin')!=POLICY or receipt.get('data_policy')!=POLICY
            or receipt.get('historical_feature_values_read') is not True
            or any(receipt.get(k) is not False for k in ('historical_checkpoints_loaded',
                'historical_statistics_loaded','fresh_sgf_extraction'))
            or receipt.get('input_pins')!=protocol.get('input_pins')):
        raise ValueError('A complete independent frozen-library training run is required')
    epochs=[r for r in metrics if 'heldout' in r]
    if [r['step'] for r in epochs]!=list(range(interval,total+1,interval)):
        raise ValueError('Complete, unique ordered epoch holdout metrics are required')
    expected={'latest.pt','best.pt'}|{f"checkpoint_{r['step']:06d}.pt" for r in epochs}
    if set(receipt.get('outputs',{}))!=expected:
        raise ValueError('Complete epoch checkpoint checksum inventory required')
    count=cfg['expected_roles']['holdout_games']
    for r in epochs:
        v=r['heldout']
        if (v.get('games')!=count or not math.isfinite(v.get('CE',float('nan')))
                or not math.isfinite(v.get('Top1',float('nan'))) or not 0<=v['Top1']<=1 or v['CE']<0):
            raise ValueError('Invalid source holdout metric or game count')
    if cfg['training'].get('checkpoint_selection')=={'mode':'terminal','step':total}:
        return dict(step=total,metric='terminal',value=None),epochs
    selected=max(epochs,key=lambda r:r['heldout']['Top1'])
    return dict(step=selected['step'],metric='Top1',value=selected['heldout']['Top1']),epochs


def _documents(folder):
    return [_json(folder/name) for name in METADATA[:3]]+[
        [json.loads(line) for line in (folder/'metrics.jsonl').read_text(encoding='utf8').splitlines() if line]]


def _recipe_metadata(config,bank,documents,root):
    protocol,_,receipt,_=documents
    if (protocol.get('config_sha256')!=file_sha256(config) or receipt.get('config_sha256')!=file_sha256(config)
            or receipt.get('source_manifest')!=bank.relative_to(root).as_posix()
            or receipt.get('normalizer_asset')!=('human_normalizer' if _json(config)['feature_profile']=='three_k' else 'standard_normalizer')):
        raise ValueError('Training recipe, source bank or normalizer family differs')


def preflight(name,run,*,root=PROJECT_ROOT):
    root=Path(root).resolve();config,cfg,bank=_settings(name,root)
    folder=project_path(run,root=root,must_exist=False);folder.relative_to(root/'models/retrained/frozen_library')
    if {'smoke','comparison'}&set(folder.relative_to(root).parts):raise ValueError('Smoke or comparison training cannot be published')
    missing=[n for n in (*METADATA,'latest.pt','best.pt',f"gpu_runtime_{cfg['training']['total_steps']:06d}.json") if not (folder/n).is_file()]
    if missing:return dict(ready=False,reason='training_incomplete',missing=missing,neural_values_read=False)
    documents=_documents(folder);selection,epochs=_selection(cfg,documents)
    protocol,result,receipt,_=documents
    _recipe_metadata(config,bank,documents,root)
    paths={n:folder/n for n in (*METADATA,'latest.pt','best.pt')}
    for epoch in epochs:paths[f"checkpoint_{epoch['step']:06d}.pt"]=folder/f"checkpoint_{epoch['step']:06d}.pt"
    if any(not p.is_file() for p in paths.values()):raise FileNotFoundError('A completed epoch checkpoint is missing')
    return dict(ready=True,name=name,run=folder.relative_to(root).as_posix(),selection=selection,
        config=_record(config,root),bank=_record(bank,root),epochs=len(epochs),neural_values_read=False)


def _bank(name,cfg,bank_path,protocol,receipt,root):
    from ..modeling.frozen_standard_source_bank import FrozenStandardSourceBank
    from ..modeling.frozen_human_source_bank import FrozenHumanSourceBank
    bank_class=FrozenHumanSourceBank if name=='temporal_deep50' else FrozenStandardSourceBank
    bank=bank_class(bank_path,cfg['feature_profile'],root=root)
    try:
        bank.audit();regenerated_schedule=_verify_roster(name,bank,cfg,root);pins=protocol['input_pins']
        if any(pins.get(k)!=v for k,v in bank.pins.items()):raise ValueError('Training source or rebuilt normalizer pins differ')
        if receipt['normalizer_record']!=bank.normalizer_record:raise ValueError('Training normalizer record differs')
        runtime=pins.get('runtime',{})
        required=set(bank.pins)|{'runtime','schedule_content_sha256','tools/training/cnn.py','tools/modeling/temporal_cnn.py'}
        schedule=cfg['inputs']['schedule']
        training=bank.layout['training'];batch=cfg['training']['batch_size']
        if schedule['mode']=='epoch_permutation':
            rng=np.random.default_rng(schedule['order_seed']);steps=len(training)//batch
            batches=np.stack([rng.permutation(training)[:steps*batch].reshape(steps,batch) for _ in range(schedule['epochs'])])
        elif schedule['mode']=='external':
            config=project_path(next(r for r in _json(root/'models/training/catalog.json')['assets'] if r['name']==name)['config'],root=root)
            path=checked_record(schedule,root=root,base=config.parent)
            reference=path.relative_to(root).as_posix();required.add(reference)
            if pins.get(reference)!=file_sha256(path):raise ValueError('Original schedule file pin differs')
            batches=np.load(path,allow_pickle=False)
            if (batches.ndim!=2 or batches.dtype.kind not in 'iu' or batches.shape[1]!=batch
                    or not np.isin(batches,training).all() or regenerated_schedule is None
                    or not np.array_equal(batches,regenerated_schedule)):
                raise ValueError('Regenerated residual schedule or training membership differs')
        else:raise ValueError('Unassembled CNN schedule verification')
        if (set(pins)!=required or runtime.get('device')!='cuda'
                or runtime.get('torch_threads')!=cfg['training']['cpu_threads']):
            raise ValueError('CNN runtime or complete input dependency inventory differs')
        if (list(batches.shape)!=protocol['original_schedule_shape'] or batches.size//batch!=cfg['training']['total_steps']
                or hashlib.sha256(batches.tobytes()).hexdigest()!=pins['schedule_content_sha256']):
            raise ValueError('Original ordered training schedule differs')
        for reference,sha in pins.items():
            if reference.startswith(('models/','tools/')):
                if file_sha256(project_path(reference,root=root))!=sha:raise ValueError('Pinned training implementation or parameter changed')
        return bank
    except BaseException:
        bank.close();raise


def _tensor_sha(model):
    import torch
    h=hashlib.sha256()
    for name,value in model.items():
        v=value.detach().cpu().contiguous()
        if v.dtype!=torch.float32 or not torch.isfinite(v).all():raise ValueError('Require finite FP32 source CNN parameters')
        h.update(json.dumps([name,str(v.dtype),list(v.shape)],separators=(',',':')).encode()+b'\n')
        h.update(v.numpy().tobytes())
    return h.hexdigest()


def _checkpoint(path,cfg,protocol,step):
    import torch
    state=torch.load(path,map_location='cpu',weights_only=True)
    if (state.get('steps')!=step or state.get('config_sha256')!=protocol['config_sha256']
            or state.get('input_pins')!=protocol['input_pins']
            or state['scheduler']['T_max']!=cfg['training']['total_steps']
            or state['scheduler']['last_epoch']!=step or not state.get('rng',{}).get('torch_cuda')):
        raise ValueError('Checkpoint schedule, CUDA RNG progress or provenance differs')
    optimizer=state.get('optimizer',{})
    if (not optimizer.get('state') or any(int(v['step'])!=step for v in optimizer['state'].values())
            or any(p['weight_decay']!=cfg['training']['weight_decay'] for p in optimizer['param_groups'])):
        raise ValueError('Checkpoint optimizer progress or recipe differs')
    return state


def publish(name,run,*,root=PROJECT_ROOT):
    root=Path(root).resolve();_settings(name,root)
    folder=project_path(run,root=root,must_exist=False);folder.relative_to(root/'models/retrained/frozen_library')
    if {'smoke','comparison'}&set(folder.relative_to(root).parts):raise ValueError('Smoke or comparison training cannot be published')
    out=root/'models/retrained/frozen_library/published_gpu'/name;pending=out.with_name(out.name+'.pending')
    from .registry import register
    if out.exists():
        audit(out/'source_manifest.json',root=root)
        return register(name,(out/'model.pt').relative_to(root),(out/'receipt.json').relative_to(root),root=root,data_policy=POLICY)
    plan=preflight(name,run,root=root)
    if not plan['ready']:raise RuntimeError('CNN publication requires completed training: '+', '.join(plan['missing']))
    if pending.exists():raise FileExistsError('Incomplete CNN publication preserved: '+str(pending))
    config,cfg,bank_path=_settings(name,root);folder=project_path(plan['run'],root=root)
    documents=_documents(folder);protocol,result,training_receipt,_=documents
    metadata_sha={n:file_sha256(folder/n) for n in METADATA}
    bank=_bank(name,cfg,bank_path,protocol,training_receipt,root)
    try:
        selection,epochs=_selection(cfg,documents);total=cfg['training']['total_steps']
        digests={n:file_sha256(folder/n) for n in training_receipt['outputs']}
        if digests!=training_receipt['outputs']:raise ValueError('Training checkpoint SHA differs')
        latest=_checkpoint(folder/'latest.pt',cfg,protocol,total)
        epoch=_checkpoint(folder/f"checkpoint_{selection['step']:06d}.pt",cfg,protocol,selection['step'])
        if selection['metric']=='terminal':
            chosen=latest
            if _tensor_sha(chosen['model'])!=_tensor_sha(epoch['model']):
                raise ValueError('Terminal checkpoint does not match the completed final model')
        else:
            chosen=_checkpoint(folder/'best.pt',cfg,protocol,selection['step'])
            if (latest['best']!=selection or chosen['best']!=selection
                    or _tensor_sha(chosen['model'])!=_tensor_sha(epoch['model'])):
                raise ValueError('Selected checkpoint does not match the first maximum holdout Top1')
        import torch
        from ..modeling.temporal_cnn import build_model,load_normalization
        from .cnn import evaluate
        original_threads=torch.get_num_threads()
        try:
            torch.set_num_threads(cfg['training']['cpu_threads'])
            torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
            with torch.random.fork_rng(devices=[torch.cuda.current_device()]):model=build_model(cfg['model']).cuda()
            model.load_state_dict(chosen['model'],strict=True)
            validation=evaluate(model,bank,load_normalization(bank.normalization_path,768,'cuda'),bank.layout['holdout'],
                bank.layout['labels'],cfg['training'].get('evaluation_batch_size',64),'cuda',cfg['training']['normalization_mask'])
        finally:torch.set_num_threads(original_threads)
        selected_metrics=next(r['heldout'] for r in epochs if r['step']==selection['step'])
        if (validation['Top1']!=selected_metrics['Top1'] or not math.isfinite(validation['CE'])):
            raise ValueError('Selected model holdout replay differs from training selection')
        verification=dict(selection=selection,epochs=epochs,selected_tensor_sha256=_tensor_sha(chosen['model']),
            holdout_replay=validation,training_checkpoint_sha256=digests,epoch_checkpoints_required_for_inference=False)
        require_capacity(root/'_features',sum(v.numel()*v.element_size() for v in chosen['model'].values())+8*2**20)
        if metadata_sha!={n:file_sha256(folder/n) for n in METADATA}:
            raise ValueError('Completed training metadata changed during validation')
        out.parent.mkdir(parents=True,exist_ok=True)
        with FileLock(str(out)+'.lock',timeout=0):
            if out.exists() or pending.exists():raise FileExistsError('CNN publication output already exists')
            pending.mkdir()
            with (pending/'model.pt').open('xb') as handle:
                torch.save(dict(model=chosen['model']),handle);handle.flush();os.fsync(handle.fileno())
            for filename in METADATA:
                with (folder/filename).open('rb') as src,(pending/('training_'+filename)).open('xb') as dest:
                    shutil.copyfileobj(src,dest);dest.flush();os.fsync(dest.fileno())
                if file_sha256(pending/('training_'+filename))!=metadata_sha[filename]:
                    raise ValueError('Training publication metadata copy differs')
            _write(pending/'selection.json',verification)
            gpu_runtime=_json(folder/f'gpu_runtime_{total:06d}.json')
            _verify_gpu_runtime(gpu_runtime,protocol,cfg)
            _write(pending/'gpu_runtime.json',gpu_runtime)
            files={p.name:dict(path=p.name,sha256=file_sha256(p)) for p in pending.iterdir() if p.name!='model.pt'}
            source=dict(schema=SCHEMA,asset_name=name,asset_family='source_cnn',data_origin=POLICY,data_policy=POLICY,
                config=plan['config'],bank=plan['bank'],regenerated_roster=_roster_record(name,root),
                files=files,model_tensor_sha256=verification['selected_tensor_sha256'],
                historical_feature_values_read=True,historical_checkpoints_loaded=False,historical_statistics_loaded=False,
                fresh_sgf_extraction=False,complete=True,training_device='cuda',source_code_sha256=file_sha256(root/'tools/training/cnn_publication.py'))
            _write(pending/'source_manifest.json',source)
            proof=dict(passed=True,complete=True,asset_name=name,asset_family='source_cnn',acceptance_eligible=True,
                data_origin=POLICY,data_policy=POLICY,historical_feature_values_read=True,
                historical_checkpoints_loaded=False,historical_statistics_loaded=False,fresh_sgf_extraction=False,
                source_selection_verified=True,full_input_provenance_bound=True,completed_steps=total,
                selected_checkpoint_step=selection['step'],source_manifest=(out/'source_manifest.json').relative_to(root).as_posix(),
                source_manifest_sha256=file_sha256(pending/'source_manifest.json'),output_sha256=file_sha256(pending/'model.pt'))
            _write(pending/'receipt.json',proof);pending.replace(out)
    finally:bank.close()
    return register(name,(out/'model.pt').relative_to(root),(out/'receipt.json').relative_to(root),root=root,data_policy=POLICY)


def _write(path,value):
    with path.open('x',encoding='utf8',newline='\n') as handle:
        json.dump(value,handle,indent=2);handle.write('\n');handle.flush();os.fsync(handle.fileno())


def _verify_gpu_runtime(runtime,protocol,cfg):
    if (runtime.get('device')!='cuda' or runtime.get('precision')!='float32' or runtime.get('autocast') is not False
            or runtime.get('matmul_allow_tf32') is not False or runtime.get('cudnn_allow_tf32') is not False
            or runtime.get('cudnn_benchmark') is not False or not runtime.get('gpu')
            or runtime.get('torch_threads')!=cfg['training']['cpu_threads']
            or runtime.get('completed_steps')!=cfg['training']['total_steps']
            or runtime.get('torch')!=protocol['input_pins']['runtime']['torch']):
        raise ValueError('Completed original-precision CUDA training runtime is required')


def audit(manifest,*,root=PROJECT_ROOT):
    root=Path(root).resolve();manifest=Path(manifest).resolve()
    manifest.relative_to(root/'models/retrained/frozen_library/published_gpu')
    source=_json(manifest);name=source.get('asset_name')
    if (source.get('schema')!=SCHEMA or source.get('complete') is not True or source.get('asset_family')!='source_cnn'
            or source.get('data_origin')!=POLICY or source.get('data_policy')!=POLICY or source.get('training_device')!='cuda'
            or source.get('historical_feature_values_read') is not True
            or any(source.get(k) is not False for k in ('historical_checkpoints_loaded','historical_statistics_loaded','fresh_sgf_extraction'))
            or source.get('source_code_sha256')!=file_sha256(root/'tools/training/cnn_publication.py')):
        raise ValueError('CNN publication provenance or verification implementation differs')
    config,cfg,bank_path=_settings(name,root)
    if checked_record(source['config'],root=root)!=config or checked_record(source['bank'],root=root)!=bank_path:
        raise ValueError('CNN publication inputs differ from the canonical recipe')
    if source.get('regenerated_roster')!=_roster_record(name,root):
        raise ValueError('CNN publication regenerated source roster differs')
    required={'training_'+n for n in METADATA}|{'selection.json','gpu_runtime.json'}
    if set(source['files'])!=required:raise ValueError('Complete CNN publication metadata required')
    files={n:checked_record(r,root=root,base=manifest.parent) for n,r in source['files'].items()}
    documents=[_json(files['training_'+n]) for n in METADATA[:3]]+[
        [json.loads(line) for line in files['training_metrics.jsonl'].read_text().splitlines() if line]]
    _recipe_metadata(config,bank_path,documents,root)
    _verify_gpu_runtime(_json(files['gpu_runtime.json']),documents[0],cfg)
    selection,epochs=_selection(cfg,documents);verification=_json(files['selection.json'])
    selected_metrics=next(r['heldout'] for r in epochs if r['step']==selection['step'])
    if (verification.get('selection')!=selection or verification.get('epochs')!=epochs
            or verification['holdout_replay']['Top1']!=selected_metrics['Top1']
            or verification['holdout_replay']['games']!=cfg['expected_roles']['holdout_games']
            or verification.get('selected_tensor_sha256')!=source['model_tensor_sha256']
            or verification.get('training_checkpoint_sha256')!=documents[2]['outputs']
            or not math.isfinite(verification['holdout_replay']['CE'])
            or verification.get('epoch_checkpoints_required_for_inference') is not False):
        raise ValueError('CNN checkpoint selection or validation provenance differs')
    bank=_bank(name,cfg,bank_path,documents[0],documents[2],root)
    try:
        import torch
        model=torch.load(manifest.parent/'model.pt',map_location='cpu',weights_only=True)['model']
        if _tensor_sha(model)!=source['model_tensor_sha256']:raise ValueError('Published model tensor digest differs')
    finally:bank.close()
    return dict(passed=True,data_origin=POLICY,asset_name=name,asset_family='source_cnn',
        model_path=(manifest.parent/'model.pt').relative_to(root).as_posix(),
        completed_steps=cfg['training']['total_steps'],selected_checkpoint_step=selection['step'],
        source_selection_verified=True,full_input_provenance_bound=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--name',required=True,choices=sorted(SUPPORTED))
    parser.add_argument('--run',required=True);parser.add_argument('--execute',action='store_true');a=parser.parse_args()
    print(publish(a.name,a.run) if a.execute else json.dumps(preflight(a.name,a.run),indent=2))


if __name__=='__main__':main()
