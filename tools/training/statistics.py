"""Fit source normalization or disjoint-class LDA sufficient statistics in row blocks."""
from pathlib import Path
import argparse,hashlib,json
import numpy as np
from .contracts import training_output
from ..modeling.temporal_cnn import file_sha256

def fit(values,labels,rows,method='sufficient_statistics',block=4096):
    rows=np.asarray(rows,np.int64);labels=np.asarray(labels).astype(str)
    if len(set(rows))!=len(rows) or np.any(rows<0) or np.any(rows>=len(values)):raise ValueError('Invalid source fit roster')
    n=len(rows);d=values.shape[1];total=np.zeros(d);square=np.zeros(d)
    for lo in range(0,n,block):
        x=np.asarray(values[rows[lo:lo+block]],np.float64)
        if not np.isfinite(x).all():raise ValueError('Nonfinite source features')
        total+=x.sum(0);square+=(x*x).sum(0)
    mu=total/n;sd=np.sqrt(np.maximum(square/n-mu*mu,0))+1e-6
    if method=='normalization':return dict(mean=mu.astype(np.float32),std=sd.astype(np.float32))
    classes,inv=np.unique(labels[rows],return_inverse=True);counts=np.bincount(inv)
    if n<=len(classes):raise ValueError('Within-class covariance needs repeated source identities')
    sums=np.zeros((len(classes),d));sum_z=np.zeros(d)
    for lo in range(0,n,block):
        z=(np.asarray(values[rows[lo:lo+block]],np.float64)-mu)/sd
        np.add.at(sums,inv[lo:lo+len(z)],z);sum_z+=z.sum(0)
    means=sums/counts[:,None];within=np.zeros((d,d))
    for lo in range(0,n,block):
        z=(np.asarray(values[rows[lo:lo+block]],np.float64)-mu)/sd-means[inv[lo:lo+min(block,n-lo)]]
        within+=z.T@z
    centered=(means-sums.sum(0)/n)*np.sqrt(counts)[:,None]
    return dict(mu=mu,sd=sd,n=np.asarray(n),classes=np.asarray(len(classes)),sum_z=sum_z,
        within_numerator=within,between_numerator=centered.T@centered,
        source_player_sha256=np.asarray([hashlib.sha256(s.encode()).hexdigest() for s in classes]))

def run(config,output):
    cfg=json.loads(Path(config).read_text(encoding='utf8'));out=training_output(output,additional_gib=.25)
    if out.exists():raise FileExistsError('Preserve existing fitted statistics')
    for record in (cfg['features'],cfg['layout']):
        if file_sha256(record['path'])!=record['sha256']:raise ValueError('Source fit input SHA changed')
    values=np.load(cfg['features']['path'],mmap_mode='r',allow_pickle=False)
    with np.load(cfg['layout']['path'],allow_pickle=False) as layout:
        if str(layout['role'])!='source_training':raise ValueError('Source training layout required')
        labels=layout['labels'];rows=layout['training']
    result=fit(values,labels,rows,cfg['method']);out.mkdir(parents=True)
    target=out/'statistics.npz';np.savez(target,**result)
    receipt=dict(passed=True,acceptance_eligible=bool(cfg.get('full_roster_verified')),historical_checkpoints_loaded=False,
        historical_statistics_loaded=False,method=cfg['method'],fit_rows=len(rows),config_sha256=file_sha256(config),
        inputs=cfg,output_sha256=file_sha256(target))
    (out/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf8')
    return receipt

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',required=True);p.add_argument('--output',required=True)
    a=p.parse_args();print(json.dumps(run(a.config,a.output)))

if __name__=='__main__':main()
