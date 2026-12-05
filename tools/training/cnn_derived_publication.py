"""Publish terminal derived CNN weights with rebuilt-parent and source validation."""
import argparse
import json
import math
import os
from pathlib import Path
import shutil

from filelock import FileLock
import torch

from .. import PROJECT_ROOT
from ..features.index import file_sha256
from ..modeling.temporal_cnn import build_model,load_normalization
from ..storage import require_capacity
from . import cnn,cnn_derived as derived,cnn_publication as base
from .portability import checked_record,project_path

SCHEMA='frozen-derived-cnn-publication.v1'
POLICY=derived.POLICY
CODE_REFERENCES=('tools/training/cnn_derived_publication.py','tools/training/cnn_publication.py',
    'tools/training/cnn_derived.py')


def _settings(name,root):
    catalog=json.loads((root/'models/training/catalog.json').read_bytes())
    entries=[r for r in catalog['assets'] if r['name']==name and r.get('family')=='source_cnn']
    if len(entries)!=1 or name not in derived.SUPPORTED:raise ValueError('Missing unique derived CNN catalog entry')
    path,cfg,bank=derived.settings(entries[0]['config'],root=root)
    if cfg['model_id']!=name or entries[0]['steps']!=cfg['training']['stop_step']:
        raise ValueError('Derived CNN family or terminal budget differs from the catalog')
    return path,cfg,bank


def _metadata(config,cfg,bank,documents,root):
    protocol,result,receipt,metrics=documents;t=cfg['training'];stop=t['stop_step'];total=t['total_steps']
    if (protocol.get('purpose')!='frozen-library-derived' or protocol.get('stop_step')!=stop
            or protocol.get('selected_stop_step')!=stop or protocol.get('full_cosine_Tmax')!=total
            or protocol.get('checkpoint_selection')!=t['checkpoint_selection']
            or protocol.get('config_sha256')!=file_sha256(config)
            or any(protocol.get(k) is not False for k in ('AB_gradient_training','official_inputs','data_features_copied'))
            or result.get('completed_steps')!=stop or result.get('full_schedule_steps')!=total
            or result.get('selected_stop_step')!=stop or result.get('selected_stop_reached') is not True
            or result.get('partial_smoke_only') is not False or result.get('sourceNNtraining') is not True
            or any(result.get(k) is not False for k in ('AB_inputs','official_inputs','features_copied'))
            or receipt.get('passed') is not True or receipt.get('complete') is not True
            or receipt.get('acceptance_eligible') is not False or receipt.get('publication_pending') is not True
            or receipt.get('purpose')!=protocol['purpose'] or receipt.get('data_policy')!=POLICY
            or receipt.get('data_origin')!=POLICY or receipt.get('completed_steps')!=stop
            or receipt.get('full_schedule_steps')!=total or receipt.get('selected_stop_step')!=stop
            or receipt.get('config_sha256')!=protocol['config_sha256']
            or receipt.get('input_pins')!=protocol.get('input_pins') or receipt.get('parent')!=protocol.get('parent')
            or receipt.get('newly_rebuilt_parent_weights_loaded') is not True
            or receipt.get('historical_feature_values_read') is not True or receipt.get('diagnostic_best_only') is not True
            or any(receipt.get(k) is not False for k in ('historical_checkpoints_loaded','historical_statistics_loaded','fresh_sgf_extraction'))
            or receipt.get('normalizer_asset')!='human_normalizer'
            or receipt.get('source_manifest')!=bank.relative_to(root).as_posix()
            or protocol.get('source_manifest')!=receipt['source_manifest']):
        raise ValueError('A complete terminal derived run with an independently rebuilt parent is required')
    epochs=[r for r in metrics if 'heldout' in r]
    if [r['step'] for r in epochs]!=list(range(t['steps_per_epoch'],stop+1,t['steps_per_epoch'])):
        raise ValueError('Complete ordered derived epoch metrics are required')
    for epoch in epochs:
        metric=epoch['heldout']
        if (metric.get('games')!=cfg['expected_roles']['holdout_games'] or not math.isfinite(metric.get('CE',float('nan')))
                or metric['CE']<0 or not math.isfinite(metric.get('Top1',float('nan'))) or not 0<=metric['Top1']<=1):
            raise ValueError('Invalid derived source holdout metrics')
    required={'latest.pt'}|{f"checkpoint_{r['step']:06d}.pt" for r in epochs}
    outputs=set(receipt.get('outputs',{}))
    if not required<=outputs or outputs-required-{'best.pt'}:
        raise ValueError('Complete derived terminal checkpoint inventory is required')
    return dict(step=stop,metric='terminal',value=None),epochs


def preflight(name,run,*,root=PROJECT_ROOT):
    root=Path(root).resolve();config,cfg,bank=_settings(name,root)
    folder=project_path(run,root=root,must_exist=False);folder.relative_to(root/'models/retrained/frozen_library')
    if {'smoke','comparison'}&set(folder.relative_to(root).parts):raise ValueError('Smoke and comparison runs cannot be published')
    missing=[n for n in (*base.METADATA,'latest.pt') if not (folder/n).is_file()]
    if missing:return dict(ready=False,reason='training_incomplete',missing=missing,neural_values_read=False)
    documents=base._documents(folder);selection,epochs=_metadata(config,cfg,bank,documents,root)
    for filename in documents[2]['outputs']:
        if not (folder/filename).is_file():raise FileNotFoundError('A derived checkpoint is missing: '+filename)
    return dict(ready=True,name=name,run=folder.relative_to(root).as_posix(),
        config=base._record(config,root),bank=base._record(bank,root),selection=selection,epochs=len(epochs),
        neural_values_read=False)


def _bank(cfg,path,protocol,receipt,root):
    parent=derived.parent_record(root=root)
    if parent is None or parent!=protocol['parent'] or parent!=receipt['parent']:
        raise ValueError('Derived rebuilt parent record differs')
    extra={**derived.parent_pins(parent),'tools/training/cnn_derived.py':file_sha256(root/'tools/training/cnn_derived.py')}
    pins=protocol['input_pins']
    if any(pins.get(k)!=v or file_sha256(project_path(k,root=root))!=v for k,v in extra.items()):
        raise ValueError('Derived parent or trainer input pins differ')
    runtime=pins.get('runtime',{})
    if (runtime.get('device')!='cuda' or runtime.get('precision')!='float32'
            or any(runtime.get(key) is not False for key in ('autocast','matmul_allow_tf32',
                'cudnn_allow_tf32','cudnn_benchmark','cudnn_deterministic'))
            or not all(runtime.get(key) for key in ('gpu','cuda','cudnn'))):
        raise ValueError('Derived publication requires original-precision CUDA training')
    bank_protocol=dict(protocol,input_pins={k:v for k,v in pins.items() if k not in extra})
    bank=base._bank('temporal_deep50',cfg,path,bank_protocol,receipt,root)
    try:
        parent_source=json.loads(checked_record(parent['source_manifest'],root=root).read_bytes())
        if checked_record(parent_source['bank'],root=root)!=path:raise ValueError('Derived parent source bank differs')
        return bank
    except BaseException:
        bank.close();raise


def publish(name,run,*,root=PROJECT_ROOT):
    root=Path(root).resolve();config,cfg,path=_settings(name,root)
    out=root/'models/retrained/frozen_library/published_gpu'/name;pending=out.with_name(out.name+'.pending')
    from .registry import register
    if out.exists():
        audit(out/'source_manifest.json',root=root)
        return register(name,(out/'model.pt').relative_to(root),(out/'receipt.json').relative_to(root),root=root,data_policy=POLICY)
    plan=preflight(name,run,root=root)
    if not plan['ready']:raise RuntimeError('Derived publication requires completed training: '+', '.join(plan['missing']))
    if pending.exists():raise FileExistsError('Incomplete derived publication preserved: '+str(pending))
    folder=project_path(plan['run'],root=root);documents=base._documents(folder)
    protocol,_,receipt,_=documents;metadata_sha={n:file_sha256(folder/n) for n in base.METADATA}
    selection,epochs=_metadata(config,cfg,path,documents,root);bank=_bank(cfg,path,protocol,receipt,root)
    try:
        outputs={n:file_sha256(folder/n) for n in receipt['outputs']}
        if outputs!=receipt['outputs']:raise ValueError('Derived checkpoint checksum differs')
        stop=cfg['training']['stop_step'];latest=base._checkpoint(folder/'latest.pt',cfg,protocol,stop)
        epoch=base._checkpoint(folder/f'checkpoint_{stop:06d}.pt',cfg,protocol,stop)
        tensor_sha=base._tensor_sha(latest['model'])
        if tensor_sha!=base._tensor_sha(epoch['model']):raise ValueError('Derived terminal checkpoint differs from latest')
        threads=torch.get_num_threads()
        try:
            torch.set_num_threads(cfg['training']['cpu_threads'])
            derived.configure_precision()
            if derived.runtime('cuda')!=protocol['input_pins']['runtime']:
                raise ValueError('Replay derived holdout on the recorded CUDA runtime')
            with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                model=build_model(cfg['model']).cuda()
            model.load_state_dict(latest['model'],strict=True)
            validation=cnn.evaluate(model,bank,load_normalization(bank.normalization_path,768,'cuda'),bank.layout['holdout'],
                bank.layout['labels'],cfg['training'].get('evaluation_batch_size',64),'cuda',cfg['training']['normalization_mask'])
        finally:torch.set_num_threads(threads)
        if validation['Top1']!=epochs[-1]['heldout']['Top1'] or not math.isfinite(validation['CE']):
            raise ValueError('Derived terminal source holdout replay differs')
        verification=dict(selection=selection,epochs=epochs,holdout_replay=validation,selected_tensor_sha256=tensor_sha,
            training_checkpoint_sha256=outputs,epoch_checkpoints_required_for_inference=False)
        require_capacity(root/'_features',sum(v.numel()*v.element_size() for v in latest['model'].values())+8*1024**2)
        if metadata_sha!={n:file_sha256(folder/n) for n in base.METADATA}:
            raise ValueError('Derived training metadata changed during publication')
        out.parent.mkdir(parents=True,exist_ok=True)
        with FileLock(str(out)+'.lock',timeout=0):
            if out.exists() or pending.exists():raise FileExistsError('Derived publication output already exists')
            pending.mkdir()
            with (pending/'model.pt').open('xb') as handle:
                torch.save(dict(model=latest['model']),handle);handle.flush();os.fsync(handle.fileno())
            for filename in base.METADATA:
                with (folder/filename).open('rb') as source,(pending/('training_'+filename)).open('xb') as target:
                    shutil.copyfileobj(source,target);target.flush();os.fsync(target.fileno())
                if file_sha256(pending/('training_'+filename))!=metadata_sha[filename]:raise ValueError('Derived metadata copy differs')
            base._write(pending/'selection.json',verification)
            source=dict(schema=SCHEMA,asset_name=cfg['model_id'],asset_family='source_cnn',complete=True,
                data_policy=POLICY,data_origin=POLICY,config=plan['config'],bank=plan['bank'],parent=protocol['parent'],
                files={p.name:dict(path=p.name,sha256=file_sha256(p)) for p in pending.iterdir() if p.name!='model.pt'},
                model_tensor_sha256=tensor_sha,verification_code_sha256={n:file_sha256(root/n) for n in CODE_REFERENCES},
                historical_feature_values_read=True,historical_checkpoints_loaded=False,historical_statistics_loaded=False,
                fresh_sgf_extraction=False,newly_rebuilt_parent_weights_loaded=True)
            base._write(pending/'source_manifest.json',source)
            proof=dict(passed=True,complete=True,acceptance_eligible=True,asset_name=cfg['model_id'],asset_family='source_cnn',
                data_policy=POLICY,data_origin=POLICY,historical_feature_values_read=True,historical_checkpoints_loaded=False,
                historical_statistics_loaded=False,fresh_sgf_extraction=False,newly_rebuilt_parent_weights_loaded=True,
                source_selection_verified=True,full_input_provenance_bound=True,completed_steps=stop,selected_checkpoint_step=stop,
                source_manifest=(out/'source_manifest.json').relative_to(root).as_posix(),
                source_manifest_sha256=file_sha256(pending/'source_manifest.json'),output_sha256=file_sha256(pending/'model.pt'))
            base._write(pending/'receipt.json',proof);pending.replace(out)
    finally:bank.close()
    return register(cfg['model_id'],(out/'model.pt').relative_to(root),(out/'receipt.json').relative_to(root),root=root,data_policy=POLICY)


def audit(manifest,*,root=PROJECT_ROOT):
    root=Path(root).resolve();manifest=Path(manifest).resolve();manifest.relative_to(root/'models/retrained/frozen_library/published_gpu')
    source=json.loads(manifest.read_bytes());name=source.get('asset_name');config,cfg,path=_settings(name,root)
    if (source.get('schema')!=SCHEMA or source.get('complete') is not True or source.get('asset_family')!='source_cnn'
            or source.get('data_policy')!=POLICY or source.get('data_origin')!=POLICY
            or source.get('historical_feature_values_read') is not True or source.get('newly_rebuilt_parent_weights_loaded') is not True
            or any(source.get(k) is not False for k in ('historical_checkpoints_loaded','historical_statistics_loaded','fresh_sgf_extraction'))
            or source.get('verification_code_sha256')!={n:file_sha256(root/n) for n in CODE_REFERENCES}
            or checked_record(source['config'],root=root)!=config or checked_record(source['bank'],root=root)!=path):
        raise ValueError('Derived publication recipe or verification provenance differs')
    if set(source['files'])!={'training_'+n for n in base.METADATA}|{'selection.json'}:
        raise ValueError('Complete derived publication metadata required')
    files={n:checked_record(record,root=root,base=manifest.parent) for n,record in source['files'].items()}
    documents=[json.loads(files['training_'+n].read_bytes()) for n in base.METADATA[:3]]+[
        [json.loads(line) for line in files['training_metrics.jsonl'].read_text().splitlines() if line]]
    selection,epochs=_metadata(config,cfg,path,documents,root);verification=json.loads(files['selection.json'].read_bytes())
    if (source.get('parent')!=documents[0]['parent'] or verification.get('selection')!=selection
            or verification.get('epochs')!=epochs or verification.get('selected_tensor_sha256')!=source['model_tensor_sha256']
            or verification.get('training_checkpoint_sha256')!=documents[2]['outputs']
            or verification.get('epoch_checkpoints_required_for_inference') is not False
            or verification['holdout_replay']['games']!=cfg['expected_roles']['holdout_games']
            or verification['holdout_replay']['Top1']!=epochs[-1]['heldout']['Top1']
            or not math.isfinite(verification['holdout_replay']['CE'])):
        raise ValueError('Derived terminal selection or parent provenance differs')
    bank=_bank(cfg,path,documents[0],documents[2],root)
    try:
        weights=torch.load(manifest.parent/'model.pt',map_location='cpu',weights_only=True)['model']
        if base._tensor_sha(weights)!=source['model_tensor_sha256']:raise ValueError('Derived published model differs')
    finally:bank.close()
    return dict(passed=True,data_origin=POLICY,asset_name=name,asset_family='source_cnn',
        model_path=(manifest.parent/'model.pt').relative_to(root).as_posix(),completed_steps=cfg['training']['stop_step'],
        selected_checkpoint_step=selection['step'],source_selection_verified=True,full_input_provenance_bound=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--name',required=True,choices=sorted(derived.SUPPORTED))
    parser.add_argument('--run',required=True);parser.add_argument('--execute',action='store_true');args=parser.parse_args()
    print(publish(args.name,args.run) if args.execute else json.dumps(preflight(args.name,args.run),indent=2))


if __name__=='__main__':main()
