"""Reference-only latent classification and frozen source-support correction."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import torch
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

from .. import FEATURES_DIR
from ..modeling.assets import asset
from ..modeling.latent_geometry import objective,design,pack_reference,fit_reference_geometry
from ..modeling import support_geometry as support
from ..modeling.residual_heads import rowz
from ..modeling.temporal_cnn import file_sha256
from .workspace import pool_directory
from .pools import load_pool
from .neural import _save_arrays


def score(pool,*,features_dir=FEATURES_DIR):
    with threadpool_limits(2):
        return _score(pool,features_dir=features_dir)


def _score(pool,*,features_dir=FEATURES_DIR):
    tick=time.monotonic();axes=load_pool(pool,features_dir).axes
    if axes['reference_rows'].shape!=(600,10):raise ValueError('Latent support requires 600 candidates with 10 references each')
    root=pool_directory(features_dir, pool)
    out=root/'latent_support';target=out/'scores.npz'
    source=root/'temporal_cosine_a_latent.npz';checkpoint=asset('temporal_cosine_a')
    corrector=asset('source_support_corrector')
    identity=dict(logits_sha256=file_sha256(source),checkpoint_sha256=file_sha256(checkpoint),
                  corrector_sha256=file_sha256(corrector),baseline_scores_sha256=file_sha256(root/'cnn_scores.npz'),
                  reference_blas_threads=2)
    if target.exists():
        with np.load(target,allow_pickle=False) as saved:
            for k in ('candidates','question_ids','num_games'):np.testing.assert_array_equal(saved[k],axes[k])
            for k,v in identity.items():
                if str(saved[k])!=v:raise ValueError('Stale latent/support output')
        return target
    with np.load(source,allow_pickle=False) as saved:
        for k in ('game_keys','game_color'):np.testing.assert_array_equal(saved[k],axes[k])
        if str(saved['checkpoint_sha256'])!=identity['checkpoint_sha256']:
            raise ValueError('Cosine logits and source head differ')
        values=saved['game_logits']
    if values.shape!=(len(axes['game_keys']),2000) or values.dtype!=np.float32:
        raise ValueError('Need complete FP32 cosine-head logits')
    refs=axes['reference_rows'];flat=np.concatenate([r[r>=0] for r in axes['question_game_rows']])
    if not np.array_equal(np.r_[refs.ravel(),flat],np.arange(len(values))):
        raise ValueError('Canonical reference-first order required')
    colors=axes['game_color'];rcol=colors[:6000].reshape(600,10);qcol=colors[6000:]
    saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
    state=saved.get('model',saved);w=state['head.weight'].numpy().astype(float)
    head=w/np.linalg.norm(w,axis=1,keepdims=True)
    left,singular,right=np.linalg.svd(head,full_matrices=False);inverse=(left/singular)@right
    unit=((values.astype(float)/32)@inverse).astype(np.float32)
    error=float(abs(32*(unit.astype(float)@head.T)-values).max())
    norm_error=float(abs(np.linalg.norm(unit.astype(float),axis=1)-1).max())
    if error>1e-4 or norm_error>1e-5:raise ValueError('Input does not match the frozen scale-32 cosine head')
    with np.load(corrector,allow_pickle=False) as saved:shared=dict(saved)
    np.testing.assert_array_equal(shared['feature_names'],np.asarray(support.FEATURES))
    mu,sd,projection,_=fit_reference_geometry(values[:6000].reshape(600,10,2000),rcol)
    # Preserve separate FP32 reference/query GEMMs used by percentile geometry.
    oldr=(((values[:6000].reshape(600,10,2000)-mu)/sd)@projection).astype(float)
    oldq=(((values[6000:]-mu)/sd)@projection).astype(float)
    raw=unit[:6000].astype(float).reshape(600,10,256);center=raw.reshape(6000,256).mean(0)
    oldx,_,_=pack_reference(oldr,rcol);newx,_,_=pack_reference(raw-center,rcol)
    scalar=float(np.sqrt(np.sum(oldx*oldx)/np.sum(newx*newx)))
    x,design_center,weights=pack_reference((raw-center)*scalar,rcol);d=x.shape[1]
    fit=minimize(objective,np.zeros(d*600+600),args=(x,np.repeat(np.arange(600),10),weights,600),
        method='L-BFGS-B',jac=True,options=dict(maxiter=300,ftol=1e-10,gtol=1e-6,maxls=30,maxcor=100))
    matrix=fit.x[:d*600].reshape(d,600);bias=fit.x[d*600:]
    query=design((unit[6000:].astype(float)-center)*scalar,qcol)-design_center
    games=query@matrix+bias;starts=np.r_[0,axes['num_games'].cumsum()[:-1]]
    full=rowz(np.stack([games[s:s+n].mean(0) for s,n in zip(starts,axes['num_games'])]))
    torch.set_num_threads(2)
    with np.load(root/'cnn_scores.npz',allow_pickle=False) as saved:
        for k in ('candidates','question_ids','num_games'):np.testing.assert_array_equal(saved[k],axes[k])
        baseline=saved['temporal_cosine_a']
    delta=np.empty((len(flat),600))
    for lo in range(0,len(flat),128):
        features=support.geometry(oldr,rcol,oldq[lo:lo+128],qcol[lo:lo+128])
        delta[lo:lo+len(features)]=support.correction(shared['theta'],
            np.clip((features.astype(float)-shared['feature_mean'])/shared['feature_std'],-8,8))
    correction=np.stack([delta[s:s+n].mean(0) for s,n in zip(starts,axes['num_games'])])
    corrected=rowz(baseline+correction)
    _save_arrays(out/'reference_fit.npz',head_weight=matrix,head_bias=bias,design_center=design_center,
        latent_reference_center=center,latent_energy_scalar=scalar,reference_mean=mu,
        reference_scale=sd,reference_projection=projection)
    _save_arrays(target,latent_full_width=full,support_corrected=corrected,cosine_reference=baseline,
        **{k:axes[k] for k in ('candidates','question_ids','num_games')},**{k:np.asarray(v) for k,v in identity.items()})
    receipt=dict(passed=True,pool=pool,reference_only_fit=True,source_network_updated=False,
        query_answers_read=False,historical_logits_used=False,max_logit_reconstruction_error=error,
        max_unit_norm_error=norm_error,CE_fit=dict(success=bool(fit.success),message=str(fit.message),
        iterations=int(fit.nit),objective=float(fit.fun),max_gradient=float(abs(fit.jac).max())),
        cosine_reference_source='cnn_scores.npz:temporal_cosine_a',seconds=time.monotonic()-tick,**identity)
    (out/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf8')
    return target


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pool',choices=('pub2','priv2'),required=True)
    parser.add_argument('--features-dir',type=Path,default=FEATURES_DIR)
    args=parser.parse_args();print(score(args.pool,features_dir=args.features_dir),flush=True)


if __name__=='__main__':main()
