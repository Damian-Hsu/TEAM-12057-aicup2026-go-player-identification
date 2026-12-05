"""Train derived HumanSL CNNs from an independently rebuilt terminal parent."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import time
import uuid

from filelock import FileLock
import numpy as np
import torch

from .. import PROJECT_ROOT
from ..features.index import file_sha256
from ..modeling.frozen_human_source_bank import FrozenHumanSourceBank
from ..modeling.temporal_cnn import build_model,load_checkpoint,load_normalization
from ..storage import require_capacity
from . import cnn
from .acceptance import validate_record
from .portability import checked_record,project_path

POLICY='verified_frozen_feature_library'
PARENT='temporal_deep50'
SUPPORTED={'temporal_cosine_a','temporal_cosine_b','temporal_tuned_a','temporal_tuned_b'}
CODE_REFERENCES=('tools/training/cnn_derived.py','tools/training/cnn.py','tools/modeling/temporal_cnn.py')


def settings(config,*,root=PROJECT_ROOT):
    root=Path(root).resolve();path=project_path(config,root=root)
    cfg=json.loads(path.read_bytes());t=cfg['training'];stop=t['stop_step']
    if (cfg.get('model_id') not in SUPPORTED or cfg.get('enable_training') is not True
            or cfg.get('feature_profile')!='three_k'
            or cfg.get('initialization')!={'mode':'rebuilt_asset','asset':PARENT}
            or cfg['inputs'].get('frozen_normalizer_asset')!='human_normalizer'
            or cfg['inputs']['schedule'].get('mode')!='epoch_permutation'
            or cfg['training'].get('checkpoint_selection')!={'mode':'terminal','step':stop}
            or t.get('cpu_threads')!=2 or t.get('bank_already_normalized') is not False
            or not 0<stop<=t['total_steps'] or stop%t['steps_per_epoch']
            or t['total_steps']!=t['steps_per_epoch']*t['epochs']):
        raise ValueError('An explicit derived CNN recipe, rebuilt parent and terminal stop are required')
    bank=project_path(cfg['inputs']['frozen_bank_manifest'],root=root,base=path.parent)
    return path,cfg,bank


def parent_record(*,root=PROJECT_ROOT):
    root=Path(root).resolve();registry=root/'models/retrained/assets.json'
    records=json.loads(registry.read_bytes()) if registry.exists() else {}
    if PARENT not in records:return None
    record=records[PARENT];proof=validate_record(PARENT,record,root=root,data_policy=POLICY)
    path=project_path(record['path'],root=root)
    if (proof.get('data_origin')!=POLICY or proof.get('asset_name')!=PARENT
            or proof.get('asset_family')!='source_cnn'
            or path!=root/'models/retrained/frozen_library/published_gpu'/PARENT/'model.pt'):
        raise ValueError('Derived CNNs require the newly published terminal Deep CNN model')
    parent_cfg=json.loads((root/'models/training'/f'{PARENT}.json').read_bytes())
    if proof['selected_checkpoint_step']!=parent_cfg['training']['stop_step']:
        raise ValueError('Derived CNN parent is not its complete terminal model')
    return dict(asset=PARENT,record=record,source_manifest=dict(path=proof['source_manifest'],
        sha256=proof['source_manifest_sha256']))


def preflight(config,*,root=PROJECT_ROOT):
    root=Path(root).resolve();path,cfg,bank=settings(config,root=root);parent=parent_record(root=root)
    return dict(ready=parent is not None,name=cfg['model_id'],data_policy=POLICY,
        reason=None if parent else 'missing_newly_rebuilt_terminal_parent',parent=parent,
        config=path.relative_to(root).as_posix(),bank=bank.relative_to(root).as_posix(),
        full_cosine_Tmax=cfg['training']['total_steps'],stop_step=cfg['training']['stop_step'],
        device='cuda',training_started=False)


def schedule(bank,cfg):
    spec=cfg['inputs']['schedule'];t=cfg['training'];training=bank.layout['training']
    rng=np.random.default_rng(spec['order_seed']);steps=len(training)//t['batch_size']
    batches=np.stack([rng.permutation(training)[:steps*t['batch_size']].reshape(steps,t['batch_size'])
        for _ in range(spec['epochs'])])
    encoded=io.BytesIO();np.save(encoded,batches,allow_pickle=False)
    if (steps!=t['steps_per_epoch'] or batches.size//t['batch_size']!=t['total_steps']
            or hashlib.sha256(encoded.getbuffer()).hexdigest()!=spec['expected_npy_sha256']):
        raise ValueError('Derived CNN generated schedule differs from its canonical physical row axis')
    return batches


def parent_pins(parent):
    record=parent['record'];source=parent['source_manifest']
    return {record['path']:record['sha256'],record['receipt']:record['receipt_sha256'],source['path']:source['sha256']}


def configure_precision():
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=False


def runtime(device):
    proof=dict(torch=str(torch.__version__),numpy=str(np.__version__),device=device,
        torch_threads=torch.get_num_threads(),torch_interop_threads=torch.get_num_interop_threads())
    if device=='cuda':
        proof.update(gpu=torch.cuda.get_device_name(),cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),
            precision='float32',autocast=False,matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
            cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,cudnn_benchmark=torch.backends.cudnn.benchmark,
            cudnn_deterministic=torch.backends.cudnn.deterministic)
    return proof


def _resume_metrics(out,step,model,optimizer,bank,norm,training,device):
    path=out/'metrics.jsonl';raw=path.read_bytes() if path.exists() else b''
    lines=raw.splitlines();records=[];damaged=False
    for i,line in enumerate(lines):
        try:record=json.loads(line)
        except json.JSONDecodeError:
            if i!=len(lines)-1:raise ValueError('Malformed metrics before the interrupted tail') from None
            damaged=True;break
        if record['step']<=step:records.append(record)
        else:damaged=True
    if damaged:
        tag=uuid.uuid4().hex;backup=out/('metrics.before_resume.'+tag+'.jsonl')
        with backup.open('xb') as handle:handle.write(raw);handle.flush();os.fsync(handle.fileno())
        pending=out/('metrics.pending.'+tag+'.jsonl')
        with pending.open('x',encoding='utf8') as handle:
            for record in records:handle.write(json.dumps(record)+'\n')
            handle.flush();os.fsync(handle.fileno())
        pending.replace(path)
    if step and step%training['steps_per_epoch']==0 and not any(r['step']==step and 'heldout' in r for r in records):
        with torch.random.fork_rng(devices=[torch.cuda.current_device()] if device=='cuda' else []):
            metric=cnn.evaluate(model,bank,norm,bank.layout['holdout'],bank.layout['labels'],
                training.get('evaluation_batch_size',64),device,training['normalization_mask'])
        record=dict(step=step,lr=optimizer.param_groups[0]['lr'],heldout=metric,recovered_from_checkpoint=True)
        with path.open('a',encoding='utf8') as handle:handle.write(json.dumps(record)+'\n');handle.flush();os.fsync(handle.fileno())


def run(config,out,*,max_steps=None,resume=None,root=PROJECT_ROOT,device='cuda'):
    root=Path(root).resolve()
    if device=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('Derived CNN training requires CUDA')
    if device not in {'cpu','cuda'}:
        raise ValueError('Unsupported derived CNN device')
    config,cfg,bank_path=settings(config,root=root);parent=parent_record(root=root)
    if parent is None:raise RuntimeError('Missing newly rebuilt terminal parent; complete and publish temporal_deep50 first')
    out=project_path(out,root=root,must_exist=False);out.relative_to(root/'models/retrained/frozen_library')
    if device=='cpu':
        out.relative_to(root/'models/retrained/frozen_library/smoke')
        if max_steps is None or not 0<max_steps<cfg['training']['stop_step']:
            raise ValueError('CPU controls must stop before the terminal checkpoint')
    if 'comparison' in out.relative_to(root).parts:raise ValueError('Derived rebuilds cannot write archive comparison outputs')
    if resume is None and out.exists():raise FileExistsError('Existing derived run preserved: '+str(out))
    finalizing=False
    if (out/'result.json').is_file():
        previous=json.loads((out/'result.json').read_bytes())
        if previous.get('selected_stop_reached') is True:
            try:receipt=json.loads((out/'receipt.json').read_bytes())
            except (FileNotFoundError,json.JSONDecodeError):receipt={}
            if receipt.get('passed') is True and receipt.get('complete') is True:
                raise FileExistsError('Completed derived run preserved: '+str(out))
            finalizing=True
    if resume is not None:
        resume=project_path(resume,root=root);resume.relative_to(out)
    source=json.loads(checked_record(parent['source_manifest'],root=root).read_bytes())
    if checked_record(source['bank'],root=root)!=bank_path:
        raise ValueError('Derived CNN source bank differs from its terminal parent')
    from .contracts import training_output
    training_output(out)
    out.parent.mkdir(parents=True,exist_ok=True)
    with FileLock(str(out)+'.train.lock',timeout=0),FrozenHumanSourceBank(bank_path,root=root) as bank:
        bank.audit();t=cfg['training'];batches=schedule(bank,cfg);shape=list(batches.shape)
        batches=batches.reshape(-1,t['batch_size']);stop=t['stop_step']
        if bank.normalizer_name!=cfg['inputs']['frozen_normalizer_asset']:
            raise ValueError('Derived normalizer family differs')
        if len(bank.layout['training'])!=cfg['expected_roles']['training_games'] or len(bank.layout['holdout'])!=cfg['expected_roles']['holdout_games']:
            raise ValueError('Derived source training and holdout counts differ')
        torch.set_num_threads(t['cpu_threads']);cnn.seed_all(t['seed'])
        configure_precision()
        model=build_model(cfg['model'])
        load_checkpoint(model,project_path(parent['record']['path'],root=root),parent['record']['sha256'])
        model_bytes=sum(v.numel()*v.element_size() for v in model.state_dict().values())
        require_capacity(root/'_features',(stop//t['steps_per_epoch']+3)*(3*model_bytes+4*1024**2)+64*1024**2)
        model=model.to(device)
        norm=load_normalization(bank.normalization_path,768,device)
        pins={**bank.pins,**parent_pins(parent),
            'schedule_content_sha256':hashlib.sha256(batches.tobytes()).hexdigest(),
            'runtime':runtime(device)}
        pins.update({name:file_sha256(root/name) for name in CODE_REFERENCES})
        optimizer=cnn.make_optimizer(model,t);scheduler=cnn.make_scheduler(optimizer,t)
        config_sha=file_sha256(config);step=0;best=None
        if resume is not None:
            state=cnn.restore(resume,model,optimizer,scheduler,config_sha,pins);step=state['steps'];best=state['best']
        if finalizing and step!=stop:raise ValueError('Final metadata recovery requires a terminal checkpoint')
        end=stop if max_steps is None else min(int(max_steps),stop)
        if step>end or step==end and resume is None:raise ValueError('Absolute stopping step precedes the restored step')
        out.mkdir(parents=True,exist_ok=resume is not None)
        if resume is not None:_resume_metrics(out,step,model,optimizer,bank,norm,t,device)
        if finalizing:
            tag=uuid.uuid4().hex
            for name in ('result.json','receipt.json'):
                path=out/name
                if path.exists():
                    with (out/(name+'.before_resume.'+tag)).open('xb') as handle:
                        handle.write(path.read_bytes());handle.flush();os.fsync(handle.fileno())
        protocol=dict(purpose='frozen-library-derived',config_sha256=config_sha,input_pins=pins,
            parent=parent,source_manifest=bank_path.relative_to(root).as_posix(),
            original_schedule_shape=shape,start_step=step,stop_step=end,full_cosine_Tmax=t['total_steps'],
            selected_stop_step=stop,checkpoint_selection=t['checkpoint_selection'],
            data_features_copied=False,AB_gradient_training=False,official_inputs=False)
        (out/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n',encoding='utf8')
        tick=time.monotonic()
        while step<end:
            rows=batches[step];x,mask=bank.batch(rows,norm,device,t['normalization_mask'])
            labels=torch.as_tensor(bank.layout['labels'][rows],dtype=torch.long,device=device)
            loss=cnn.update(model,optimizer,scheduler,x,mask,labels,t);step+=1
            record=dict(step=step,loss=loss,lr=optimizer.param_groups[0]['lr'])
            if step%t['steps_per_epoch']==0:
                metric=cnn.evaluate(model,bank,norm,bank.layout['holdout'],bank.layout['labels'],
                    t.get('evaluation_batch_size',64),device,t['normalization_mask'])
                record['heldout']=metric
                is_best=best is None or metric['CE']<best['value']
                if is_best:best=dict(step=step,metric='CE',value=metric['CE'])
                cnn.snapshot(out/f'checkpoint_{step:06d}.pt',model,optimizer,scheduler,step,config_sha,pins,best)
                if is_best:cnn.snapshot(out/'best.pt',model,optimizer,scheduler,step,config_sha,pins,best)
            if step%t.get('log_every',5)==0 or step%t['steps_per_epoch']==0 or step==end:
                print(json.dumps(record),flush=True)
                with (out/'metrics.jsonl').open('a',encoding='utf8') as handle:handle.write(json.dumps(record)+'\n')
        cnn.snapshot(out/'latest.pt',model,optimizer,scheduler,step,config_sha,pins,best)
        result=dict(completed_steps=step,full_schedule_steps=t['total_steps'],selected_stop_step=stop,
            selected_stop_reached=step==stop,partial_smoke_only=step<stop,sourceNNtraining=True,
            seconds=time.monotonic()-tick,AB_inputs=False,official_inputs=False,features_copied=False)
        (out/'result.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
        proof=dict(passed=True,complete=step==stop,acceptance_eligible=False,publication_pending=True,
            purpose=protocol['purpose'],data_policy=POLICY,data_origin=POLICY,config_sha256=config_sha,
            source_manifest=protocol['source_manifest'],input_pins=pins,parent=parent,
            historical_checkpoints_loaded=False,historical_statistics_loaded=False,historical_feature_values_read=True,
            fresh_sgf_extraction=False,newly_rebuilt_parent_weights_loaded=True,diagnostic_best_only=True,
            normalizer_asset=bank.normalizer_name,normalizer_record=bank.normalizer_record,
            completed_steps=step,full_schedule_steps=t['total_steps'],selected_stop_step=stop,
            outputs={p.name:file_sha256(p) for p in out.glob('*.pt')})
        (out/'receipt.json').write_text(json.dumps(proof,indent=2)+'\n',encoding='utf8')
        return result


def main(argv=None,*,device='cuda'):
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--config',required=True)
    parser.add_argument('--out');parser.add_argument('--execute',action='store_true')
    parser.add_argument('--max-steps',type=int);parser.add_argument('--resume');args=parser.parse_args(argv)
    if args.execute:
        if args.out is None:parser.error('--execute requires a new --out or an explicit --resume')
        print(json.dumps(run(args.config,args.out,max_steps=args.max_steps,resume=args.resume,device=device),indent=2))
    else:print(json.dumps(preflight(args.config),indent=2))


if __name__=='__main__':main()
