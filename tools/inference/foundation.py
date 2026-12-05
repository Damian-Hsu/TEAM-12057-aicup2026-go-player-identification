"""Assemble the ordered foundation from independently generated official-pool evidence."""
import json
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from .. import FEATURES_DIR,MODELS_DIR
from ..modeling.assets import AssetSet,asset,manifest_path
from ..modeling.temporal_cnn import file_sha256
from ..modeling.ensemble import upstream,rowz
from ..modeling.foundation_heads import preanchor,capacity
from ..modeling.foundation import assemble
from ..modeling.middle_refinements import source_coefficients,combine
from ..modeling.move_matching import kc_gamebf7,colour_gate,shared128
from ..modeling.selected_producers import PoolRegistry
from .workspace import pool_directory
from .artifacts import publishing_directory,passed_receipt
from .neural import _save_arrays
from .pools import load_pool


def score(pool,*,features_dir=FEATURES_DIR,archive_features=False):
    """Assemble the ordered foundation from this run's aligned updated-pool evidence.

    Require pub2/priv2. All neural/statistical/move/GRU inputs must share candidate,
    question and depth axes; learned auxiliary pair features are FP32 (400,600,256).
    archive_features selects the independent native auxiliary channel for the heads
    while retaining the separately produced relation score channel where prescribed.

    Return foundation/scores.npz. Apply the configured preanchor, capacity and later
    operations in their original order, recording source identities and asset hashes.
    Also expose the exact move context scores for the final ensemble. A passed
    foundation is reused only with identical identities; missing evidence, query
    answer fields, nonfinite results or changed inputs raise validation errors.
    Source weights and the primary library are not modified.
    """
    if pool not in ('pub2','priv2'):raise ValueError('Foundation requires an updated official pool')
    root=pool_directory(features_dir, pool);axes=load_pool(pool,features_dir).axes
    shape=(len(axes['question_ids']),len(axes['candidates']));q=axes['num_games']
    identities={}
    def read(relative):
        path=root/relative;identities[relative]=file_sha256(path)
        with np.load(path,allow_pickle=False) as saved:
            if any(key in saved.files for key in ('truth','answers','query_labels')):raise ValueError('No query answers in foundation inputs')
            for key in ('candidates','question_ids','num_games'):np.testing.assert_array_equal(saved[key],axes[key])
            return dict(saved)
    cnn=read('cnn_scores.npz');aux=read('reference_moves.npz')
    evidence=read('evidence/scores.npz');rank=read('rank_density.npz')
    relation=read('relation_auxiliary/scores.npz')
    if str(relation['checkpoint_sha256'])!=file_sha256(asset('relation_auxiliary')):
        raise ValueError('Foundation requires auxiliary relation checkpoint')
    native=read('relation_auxiliary_native/scores.npz') if archive_features else relation
    if str(native['checkpoint_sha256'])!=file_sha256(asset('relation_auxiliary')):
        raise ValueError('Foundation native relation checkpoint differs')
    latent=read('latent_support/scores.npz');gru=read('conditional_choice/gru_scores.npz')
    weighted=read('bayes_factors.npz');anchored=read('anchored_bayes.npz')
    game=read('game_bayes.npz');quality=read('quality_pairs.npz')
    moves=read('selected/move_matching/dependencies.npz')
    np.testing.assert_array_equal(moves['processed_queries'],np.arange(len(q)))
    for name in ('main_context_scores','Q5'):
        if moves[name].shape!=shape or not np.isfinite(moves[name]).all():raise ValueError('Incomplete fresh move evidence')
    registry=PoolRegistry.read(root/'banks/pool_registry.json');bound,_=registry.canonical_axes()
    if 'shortlist' not in bound:raise ValueError('Need genuine same-pool source-enrolled shortlist')
    turns=np.array([bound['counts'][r[r>=0]].sum() for r in axes['question_game_rows']])
    pair_path=('relation_auxiliary_native' if archive_features else 'relation_auxiliary')+'/pair_features.npy'
    path=root/pair_path;identities[pair_path]=file_sha256(path)
    h=np.load(path,mmap_mode='r',allow_pickle=False)
    if h.shape!=(*shape,256) or h.dtype!=np.float32:raise ValueError('Invalid auxiliary pair features')
    path=root/'paired_same_profile.npz';identities['paired_same_profile.npz']=file_sha256(path)
    with np.load(path,allow_pickle=False) as saved:
        for key in ('game_keys','game_color'):np.testing.assert_array_equal(saved[key],axes[key])
        if str(saved['checkpoint_sha256'])!=file_sha256(asset('paired_same_profile')):
            raise ValueError('Foundation paired logits checkpoint differs')
        logits=saved['game_logits']
    identities['asset_manifest_sha256']=file_sha256(manifest_path())
    for name in ('root','preanchor_heads','preanchor_operations','capacity_heads','capacity_operations','later_operations'):
        identities['foundation_'+name]=file_sha256(MODELS_DIR/f'ensemble/foundation_{name}.json')
    signature=json.dumps(identities,sort_keys=True)
    out=root/'foundation';target=out/'scores.npz'
    if passed_receipt(out):
        with np.load(target,allow_pickle=False) as saved:
            if str(saved['input_identity'])!=signature:raise ValueError('Preserve foundation output with changed inputs')
            for key in ('candidates','question_ids','num_games'):np.testing.assert_array_equal(saved[key],axes[key])
    else:
        torch.set_num_threads(2);assets=AssetSet()
        with publishing_directory(out) as work,threadpool_limits(2):
            raw=native['scores'];bf=anchored['scores']
            heads,first,_,_=preanchor(h,raw,bf,q,turns,assets)
            del heads
            heads,second,_,_=capacity(h,raw,bf,q,turns,weighted,quality['features'],assets)
            del heads
            coefficients=source_coefficients(assets)
            x=kc_gamebf7(weighted['uniform'],game['scores'],moves['raw6'],moves['shortlist_mask'],bound['shortlist'])
            queries=[r[r>=0] for r in axes['question_game_rows']]
            clip=coefficients['clip']
            gate=np.clip(colour_gate(axes['game_color']=='B',axes['reference_rows'],queries),clip['minimum'],clip['maximum']).astype(np.float32).astype(float)
            later,ops=combine(raw,x,moves['rawmove_extra3'],moves['Q5'],gate,coefficients)
            shared,_=shared128(logits,axes['game_color'],queries)
            later[str(len(ops))]=-.05*rowz(shared)
            # The root baseline uses auxiliary relation scores and the original P1/K1 evidence.
            parents={k:cnn[k] for k in ('standard_temporal','temporal_cosine_a','temporal_cosine_b','temporal_deep50','temporal_tuned_a','temporal_tuned_b')}
            parents.update(evidence_ensemble=evidence['scores'],rank_density=rank['scores'],
                context_match=moves['main_context_scores'],reference_length_logz=moves['reference_length_logz'])
            delta=np.zeros(shape)
            for depth,weight,key in ((1,.425,'sqrt_surprisal'),(2,.375,'sqrt_surprisal'),(3,.225,'ply80')):
                delta[q==depth]=weight*rowz(weighted[key])[q==depth]
            baseline=upstream(parents,q,aux['auxiliary_evidence'],relation['scores'],delta)['base_ensemble']
            inputs=dict(baseline=baseline,standard_temporal=cnn['standard_temporal'],aux=aux['auxiliary_evidence'],
                evidence_ensemble=evidence['scores'],relation_auxiliary=relation['scores'],rank=rank['scores'],new=gru['scores'],
                angle_1=(latent['latent_full_width']+cnn['temporal_cosine_b'])/2,support_corrected=latent['support_corrected'])
            stages=assemble(inputs,q,first,second,later)
            if any(value.shape!=shape or not np.isfinite(value).all() for value in stages.values()):
                raise ValueError('Incomplete or nonfinite foundation result')
            _save_arrays(work/'scores.npz',**stages,query_target_moves=turns,input_identity=np.asarray(signature),
                **{k:axes[k] for k in ('candidates','question_ids','num_games')})
            receipt=dict(passed=True,pool=pool,inputs=identities,source_assets=assets.used,
                historical_pool_inputs_used=False,preanchor_operations=23,capacity_operations=9,middle_operations=7)
            (work/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf8')
    context=root/'context_match/scores.npz'
    if context.exists():
        with np.load(context,allow_pickle=False) as saved:
            for key in ('candidates','question_ids','num_games'):np.testing.assert_array_equal(saved[key],axes[key])
            np.testing.assert_array_equal(saved['scores'],moves['main_context_scores'])
            np.testing.assert_array_equal(saved['reference_length_logz'],moves['reference_length_logz'])
    else:
        _save_arrays(context,scores=moves['main_context_scores'],reference_length_logz=moves['reference_length_logz'],
            **{k:axes[k] for k in ('candidates','question_ids','num_games')})
    return target
