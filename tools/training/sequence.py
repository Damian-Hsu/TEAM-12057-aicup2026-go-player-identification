"""Train a source sequence classifier from pinned features and newly fitted normalization."""
from pathlib import Path
import argparse,hashlib,json,random,time
import numpy as np
import torch
from .. import MODELS_DIR
from ..modeling.temporal_cnn import build_model,features,angular_loss,file_sha256
from ..storage import require_capacity,GIB

def run(config_path,output,*,device='cpu',max_steps=None,reserve_gib=40):
    cfg=json.loads(Path(config_path).read_text(encoding='utf8'));out=Path(output).resolve()
    if cfg.get('full_roster_verified'):raise ValueError('Use tools.training.cnn with a fully bound source bank and schedule for full training')
    if max_steps is None or not 0<max_steps<=10:raise ValueError('Sequence smoke requires an explicit 1..10 step limit')
    out.relative_to((MODELS_DIR/'retrained').resolve())
    if out.exists():raise FileExistsError('Preserve existing training output')
    require_capacity(out,int(.25*GIB),reserve_gib=reserve_gib)
    if cfg['initialization']!='fresh':raise ValueError('This entry requires fresh initialization')
    spec=cfg['inputs'];path=Path(spec['path'])
    if file_sha256(path)!=spec['sha256']:raise ValueError('Training input SHA changed')
    with np.load(path,allow_pickle=False) as saved:
        if str(saved['role'])!='source_training':raise ValueError('Source training roles required')
        x=np.array(saved['features'],np.float32);bounds=saved['bounds'];labels=saved['labels'];keys=saved['keys']
    if len(set(keys.tolist()))!=len(keys) or bounds[-1]!=len(x) or np.any(np.diff(bounds)<=0):raise ValueError('Invalid training game axes')
    if x.shape[1]!=cfg['model']['input_width'] or not np.isfinite(x).all():raise ValueError('Invalid source vectors')
    mu=x.mean(0,dtype=np.float64).astype(np.float32)
    sd=np.maximum(x.std(0,dtype=np.float64),1e-6).astype(np.float32)
    x=(x-mu)/sd
    seed=cfg['training']['seed'];random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if device.startswith('cuda'):torch.cuda.manual_seed_all(seed);torch.cuda.reset_peak_memory_stats()
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
    model=build_model(cfg['model']).to(device)
    initial={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    train=cfg['training'];opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=train['lr'],weight_decay=train['weight_decay'])
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,train['total_steps'],eta_min=train['eta_min'])
    stop=train['total_steps'] if max_steps is None else min(max_steps,train['total_steps'])
    if not cfg.get('full_roster_verified',False) and max_steps is None:raise ValueError('Full training requires verified full roster and schedule')
    rng=np.random.default_rng(train['order_seed']);batch=train['batch_size'];records=[]
    out.mkdir(parents=True);np.savez(out/'normalization.npz',mean=mu,std=sd)
    start=time.perf_counter()
    for step in range(stop):
        rows=rng.permutation(len(labels))[:batch]
        sizes=np.diff(bounds)[rows];width=int(sizes.max());values=np.zeros((len(rows),width,x.shape[1]),np.float32);mask=np.zeros((len(rows),width),bool)
        for i,g in enumerate(rows):values[i,:sizes[i]]=x[bounds[g]:bounds[g+1]];mask[i,:sizes[i]]=True
        tx=torch.from_numpy(values).transpose(1,2).to(device);tm=torch.from_numpy(mask[:,None,:]).to(device);y=torch.as_tensor(labels[rows],device=device,dtype=torch.long)
        model.train();opt.zero_grad(set_to_none=True);h=features(model,tx,tm)
        if train['apply_dropout']:h=model.drop(h)
        loss=angular_loss(model.logits(h),y,train['angular_margin'],model.cosine_scale)
        if not torch.isfinite(loss):raise FloatingPointError('Nonfinite training loss')
        loss.backward();opt.step();scheduler.step()
        if device.startswith('cuda'):torch.cuda.synchronize()
        records.append(dict(step=step+1,loss=float(loss.detach()),lr=opt.param_groups[0]['lr'],games=len(rows),positions=int(sizes.sum())))
        print(json.dumps(records[-1]),flush=True)
    seconds=time.perf_counter()-start
    changed=sum(not torch.equal(initial[k],v.detach().cpu()) for k,v in model.state_dict().items())
    if not changed:raise RuntimeError('Optimizer did not change model weights')
    state=dict(model={k:v.detach().cpu() for k,v in model.state_dict().items()},optimizer=opt.state_dict(),scheduler=scheduler.state_dict(),
        steps=stop,config_sha256=file_sha256(config_path),input_sha256=spec['sha256'],initialization='fresh',model_seed=seed,
        torch_rng=torch.get_rng_state(),numpy_rng=rng.bit_generator.state)
    torch.save(state,out/'latest.pt')
    receipt=dict(passed=True,purpose='training_smoke' if not cfg.get('full_roster_verified') else 'source_training',
        acceptance_eligible=bool(cfg.get('full_roster_verified')) and stop==train['total_steps'],
        historical_checkpoints_loaded=False,historical_statistics_loaded=False,official_games_used=False,
        changed_state_tensors=changed,completed_steps=stop,full_schedule_steps=train['total_steps'],
        input_sha256=spec['sha256'],model_sha256=file_sha256(out/'latest.pt'),seconds=seconds,
        seconds_per_step=seconds/stop,projected_full_model_training_hours=seconds/stop*train['total_steps']/3600,
        projection_scope='Same batch size; tiny subset and length distribution do not establish full training cost',
        peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated() if device.startswith('cuda') else 0,
        output_bytes=sum(p.stat().st_size for p in out.iterdir() if p.is_file()),metrics=records)
    (out/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf8')
    return receipt

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--device',default='cpu');p.add_argument('--max-steps',type=int);p.add_argument('--reserve-gib',type=float,default=40)
    a=p.parse_args();print(json.dumps(run(a.config,a.output,device=a.device,max_steps=a.max_steps,reserve_gib=a.reserve_gib)),flush=True)

if __name__=='__main__':main()
