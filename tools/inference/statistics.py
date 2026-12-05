"""Pool-local Bayesian factors, source rank priors, and masked quality descriptors."""
import numpy as np
import torch
from .. import FEATURES_DIR
from ..features.blocks import logp_fp16
from ..modeling.assets import asset
from ..modeling.bayes_factors import reference_fit_scores
from ..modeling.game_bayes import game_fit
from ..modeling.anchored_bayes import score as anchored_bayes_score
from ..modeling.rank_mixture import score_native_logits
from ..modeling.quality_pairs import game_bank,quality_pairs
from ..modeling.indexed_bank import IndexedRelationBank
from ..progress import track
from .workspace import pool_directory
from .pools import load_pool
from .neural import _save_arrays


def bayes_and_quality(pool, *, features_dir=FEATURES_DIR, archive_features=False):
    roles=load_pool(pool,features_dir);axes=roles.axes
    refs=axes['reference_rows'];queries=[r[r>=0] for r in axes['question_game_rows']]
    reader=IndexedRelationBank('humansl_3k',roles.views,features_dir,archive_pool=pool if archive_features else None)
    try:
        locations=reader.locations
        order=sorted(range(len(locations)),key=lambda i:(locations[i][0],locations[i][1]))
        n=len(roles.views);sums=np.zeros((3,n,384));mass=np.zeros((3,n));gram=np.zeros((3,384,384))
        game_sums=np.zeros((n,384));game_mass=np.zeros(n)
        anchored_sums=np.zeros((n,384));anchored_gram=np.zeros((384,384));lengths=np.zeros(n,np.int64)
        first=reader.get([roles.views[int(refs[0,0])]],['policy_centered384'])[0]
        anchor=first['policy_centered384'][0].astype(np.float64)
        refset=set(refs.ravel());logp=[None]*n;plies=[None]*n
        for i in track(order,desc=f'{pool} Bayesian game statistics',unit='game'):
            blocks=reader.get([roles.views[i]],['policy_centered384','scalars5','logp'])[0]
            v=blocks['policy_centered384'].astype(np.float64);t=blocks['turns'].astype(np.float64)
            lp=logp_fp16(blocks).astype(np.float64)
            if not np.isfinite(v).all() or not np.isfinite(lp).all() or np.any(lp>1e-3):
                raise ValueError('Invalid centered feature/log probability')
            # The historical native per-move interface stored logp in FP16.
            logp[i]=lp.astype(np.float16);plies[i]=t.astype(np.int32)
            anchored=v-anchor;anchored_sums[i]=anchored.sum(0);lengths[i]=len(v)
            if i in refset:anchored_gram+=anchored.T@anchored
            game_weight=np.exp(-t/150)
            game_sums[i]=game_weight@v;game_mass[i]=game_weight.sum()
            for j,w in enumerate((np.ones(len(v)),np.exp(-t/80),np.sqrt(np.clip(-lp,.05,8)))):
                weighted=v*w[:,None];sums[j,i]=weighted.sum(0);mass[j,i]=w.sum()
                if i in refset:gram[j]+=v.T@weighted
        scores={name:reference_fit_scores(sums[j],mass[j],gram[j],axes['game_color'],refs,queries)
                for j,name in enumerate(('uniform','ply80','sqrt_surprisal'))}
        root=pool_directory(features_dir, pool)
        _save_arrays(root/'bayes_factors.npz',**scores,**{k:axes[k] for k in ('candidates','question_ids','num_games')})
        anchored_score=anchored_bayes_score(anchored_sums,lengths,anchored_gram,refs,queries)
        _save_arrays(root/'anchored_bayes.npz',scores=anchored_score,
                     **{k:axes[k] for k in ('candidates','question_ids','num_games')})
        game_scores,_,collapse=game_fit(game_sums,game_mass,axes['game_color'],refs,queries)
        _save_arrays(root/'game_bayes.npz',scores=game_scores,rho1_pooled_error=np.asarray(collapse),
                     **{k:axes[k] for k in ('candidates','question_ids','num_games')})
        values,counts=game_bank(logp,plies)
        with (np.load(asset('source_game_quality_normalizer'),allow_pickle=False) as g,
              np.load(asset('source_pair_quality_normalizer'),allow_pickle=False) as p):
            features,observed=quality_pairs(values,counts,(axes['game_color']=='W').astype(np.int64),refs,queries,g,p)
        _save_arrays(root/'quality_pairs.npz',features=features,observed=observed,
                     **{k:axes[k] for k in ('candidates','question_ids','num_games')})
        return root/'bayes_factors.npz',root/'quality_pairs.npz'
    finally:
        reader.close()


def rank_prior(pool, *, features_dir=FEATURES_DIR, archive_features=False):
    roles=load_pool(pool,features_dir);axes=roles.axes
    root=pool_directory(features_dir, pool)
    state=torch.load(asset('temporal_deep50'),map_location='cpu',weights_only=True)
    state=state.get('model',state)
    source=root/('temporal_deep50_rank.npz' if archive_features else 'temporal_deep50.npz')
    with np.load(source,allow_pickle=False) as values:
        np.testing.assert_array_equal(values['game_keys'],axes['game_keys'])
        with (np.load(asset('source_color_covariance'),allow_pickle=False) as colour,
              np.load(asset('source_rank_covariances'),allow_pickle=False) as rank):
            scores,weights,labels=score_native_logits(values['game_logits'],state['head.weight'].double().numpy(),
                state['head.bias'].double().numpy(),axes['game_color'],axes,colour,rank)
    _save_arrays(root/'rank_density.npz',scores=scores,posterior_weights=weights,labels=np.asarray(labels),
                 **{k:axes[k] for k in ('candidates','question_ids','num_games')})
    return root/'rank_density.npz'
