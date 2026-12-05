"""Train original paired2563K3K/3K9D CNN from local external manifests.

Fixed historical roster/roles and15epoch schedule. No search, network bridge,
automatic launch or feature copies. New weights are not the missing originals.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,json,sys,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from ..modeling.paired_cnn import Bank,Model,init_digest,MODEL_SEED,ORDER_SEED,file_sha256
from .paired_source_axes import ordered_schedule
TRAIN,HOLD,CLASSES,EPOCHS,BATCH=96229,4000,2000,15,40

def make_schedule(train):
    return ordered_schedule(train,seed=ORDER_SEED,epochs=EPOCHS,batch=BATCH)

def source_layout(path,bank,expected_sha256):
    if expected_sha256 and file_sha256(path)!=expected_sha256:raise ValueError('Historical source role/ID CSV SHA mismatch')
    t=pd.read_csv(path,dtype={'key':str,'role':str});required={'pair_row','key','old_class_index','role','color','move_offset','move_end'}
    if not required<=set(t) or len(t)!=TRAIN+HOLD or not t.key.is_unique:raise ValueError('Need exact100229source rows and explicit class/role axes')
    np.testing.assert_array_equal(t.pair_row,np.arange(TRAIN+HOLD));keys=t.key.tolist()
    if set(keys)!=set(bank.keys):raise ValueError('Source feature manifest games differ from the frozen source roster')
    labels=t.old_class_index.to_numpy(np.int64);train=np.flatnonzero(t.role.eq('train'));held=np.flatnonzero(t.role.isin(['diagnostic','validation']))
    np.testing.assert_array_equal(train,np.r_[np.arange(50000),np.arange(54000,100229)]);np.testing.assert_array_equal(held,np.arange(50000,54000));np.testing.assert_array_equal(labels[:54000],np.r_[np.repeat(np.arange(CLASSES),25),np.repeat(np.arange(CLASSES),2)])
    if labels.min()!=0 or labels.max()!=CLASSES-1:raise ValueError('Invalid source class IDs')
    for row in t.itertuples(index=False):
        x,ply,color=bank.raw[3].game(row.key)
        if len(x)!=row.move_end-row.move_offset or color!=row.color:raise ValueError('Frozen source game own-move/color mismatch')
        if 9 in bank.raw:
            x9,p9,c9=bank.raw[9].game(row.key)
            if c9!=color or not np.array_equal(p9,ply):raise ValueError('3K/9D source own-move axes disagree')
    for b in bank.raw.values():
        if any(x.dtype!=np.float16 for x,_,_ in b.arrays):raise ValueError('Historical source storage must beFP16, with FP32 CPU normalization')
    return keys,labels,train,held

def atomic_pt(path,data):
    t=path.with_suffix('.tmp.pt');torch.save(data,t);t.replace(path)

@torch.inference_mode()
def held_score(model,bank,keys,labels,held,arm,device):
    model.eval();n1=n5=0
    for start in range(0,len(held),64):
        ids=held[start:start+64];x,m=bank.batch([keys[i] for i in ids],arm,device);hit=model.head(model.features(x,m)).topk(5,dim=1).indices.cpu().numpy()==labels[ids,None];n1+=int(hit[:,0].sum());n5+=int(hit.any(1).sum())
    return dict(held_top1=n1/len(held),held_top5=n5/len(held))

def run(a):
    from .contracts import training_output,rebuilt_input
    training_output(a.output)
    if a.checkpoint:rebuilt_input(a.checkpoint)
    rebuilt_input(a.norm3)
    if a.norm9:rebuilt_input(a.norm9)
    cfg=json.loads(Path(a.config).read_text(encoding='utf-8-sig'))
    for k,v in dict(width=256,classes=CLASSES,epochs=EPOCHS,batch=BATCH,model_seed=MODEL_SEED,order_seed=ORDER_SEED).items():
        if cfg.get(k)!=v:raise ValueError('Original paired256 recipe fixed: '+k)
    if file_sha256(a.norm3)!=cfg['normalizer3_sha256'] or (a.arm=='3k9d' and (not a.norm9 or file_sha256(a.norm9)!=cfg['normalizer9_sha256'])):raise ValueError('Original source normalizers required')
    torch.set_num_threads(a.torch_threads);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.use_deterministic_algorithms(True)
    bank=Bank(a.features_3k,a.features_9d,a.norm3,a.norm9);keys,labels,train,held=source_layout(a.source_layout,bank,cfg['source_layout_sha256']);schedule=make_schedule(train);total_steps=EPOCHS*schedule.shape[1]
    out=Path(a.output).expanduser().resolve()
    if out.exists():raise FileExistsError('Use a new output directory')
    out.mkdir(parents=True);torch.manual_seed(MODEL_SEED);model=Model();initial=init_digest(model)
    if initial!=cfg['initial_state_fingerprint']:raise ValueError('Original constructor/RNG fingerprint mismatch')
    model.to(a.device);opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001);scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,total_steps,eta_min=.00015);start_step=0
    if a.checkpoint:
        cp=torch.load(a.checkpoint,map_location='cpu',weights_only=False)
        if cp['arm']!=a.arm or cp['source_layout_sha256']!=cfg['source_layout_sha256'] or cp['schedule_total_steps']!=total_steps:raise ValueError('Resume source/arm/LR schedule mismatch')
        model.load_state_dict(cp['model'],strict=True);opt.load_state_dict(cp['optimizer']);scheduler.load_state_dict(cp['scheduler']);torch.set_rng_state(cp['torch_rng'].cpu())
        if a.device.startswith('cuda') and cp.get('cuda_rng') is not None:torch.cuda.set_rng_state_all([x.cpu() for x in cp['cuda_rng']])
        start_step=cp['step']
    endpoint=a.stop_after_steps or total_steps
    if not start_step<endpoint<=total_steps:raise ValueError('Invalid absolute training step budget')
    np.save(out/'schedule.npy',schedule,allow_pickle=False)
    protocol=dict(recipe=cfg,arm=a.arm,features3k=bank.raw[3].input_manifests,features9d=bank.raw[9].input_manifests if a.arm=='3k9d' else None,source_layout_sha256=file_sha256(a.source_layout),schedule_sha256=file_sha256(out/'schedule.npy'),schedule_total_steps=total_steps,initial_fingerprint=initial,device=a.device,parent_snapshot_sha256=file_sha256(a.checkpoint) if a.checkpoint else None,new_retraining_not_missing_original_checkpoint=True,query_answers_read=False,feature_arrays_copied=False)
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf8');tick=time.monotonic();ce_sum=0.;epoch_count=0
    try:
      with (out/'metrics.jsonl').open('w',encoding='utf8') as log:
        for step in range(start_step+1,endpoint+1):
            epoch=(step-1)//schedule.shape[1];batch=(step-1)%schedule.shape[1];ids=schedule[epoch,batch];model.train();x,mask=bank.batch([keys[i] for i in ids],a.arm,a.device);opt.zero_grad(set_to_none=True);loss=F.cross_entropy(model.head(model.drop(model.features(x,mask))),torch.as_tensor(labels[ids],device=a.device));
            if not torch.isfinite(loss):raise ValueError('Nonfinite paired CE')
            loss.backward();opt.step();scheduler.step();ce_sum+=float(loss.detach());epoch_count+=1
            if step%50==0 or step==endpoint:
                row=dict(step=step,epoch=epoch+1,batch=batch+1,mean_ce=ce_sum/epoch_count,lr=opt.param_groups[0]['lr'],seconds=time.monotonic()-tick);log.write(json.dumps(row)+'\n');log.flush();print(json.dumps(row),flush=True)
            end_epoch=batch+1==schedule.shape[1]
            if end_epoch:
                info=held_score(model,bank,keys,labels,held,a.arm,a.device);log.write(json.dumps(dict(step=step,epoch=epoch+1,**info))+'\n');log.flush();ce_sum=0.;epoch_count=0
            if end_epoch or step%100==0 or step==endpoint:
                snapshot=dict(model=model.state_dict(),optimizer=opt.state_dict(),scheduler=scheduler.state_dict(),step=step,arm=a.arm,source_layout_sha256=cfg['source_layout_sha256'],schedule_total_steps=total_steps,torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if a.device.startswith('cuda') else None);atomic_pt(out/'last.pt',snapshot)
            if step==total_steps:atomic_pt(out/'epoch15.pt',{k:v.detach().cpu() for k,v in model.state_dict().items()})
      (out/'result.json').write_text(json.dumps(dict(completed=True,step=endpoint,epochs_completed=endpoint//schedule.shape[1],full_budget_finished=endpoint==total_steps,original_checkpoint_recovered=False,new_source_retraining=True),indent=2),encoding='utf8')
    finally:bank.close()

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',required=True);p.add_argument('--features-3k',required=True);p.add_argument('--features-9d');p.add_argument('--norm3',required=True);p.add_argument('--norm9');p.add_argument('--source-layout',required=True);p.add_argument('--arm',choices=('3k3k','3k9d'),required=True);p.add_argument('--output',required=True);p.add_argument('--device',default='cuda');p.add_argument('--checkpoint');p.add_argument('--stop-after-steps',type=int);p.add_argument('--torch-threads',type=int,default=2);run(p.parse_args())
if __name__=='__main__':main()
