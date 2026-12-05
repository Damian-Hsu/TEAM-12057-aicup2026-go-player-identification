"""Collect strictly aligned fresh artifacts and preserve final constrained rankings."""
import json
import numpy as np
from .. import FEATURES_DIR,MODELS_DIR
from ..modeling.ensemble import combine_pool
from ..modeling.temporal_cnn import file_sha256
from .workspace import pool_directory
from .pools import load_pool
from .neural import _save_arrays


def score(pool,*,features_dir=FEATURES_DIR):
    """Combine one updated pool's current-run constituents into final scores and constrained Top-5.

    Require pub2/priv2 and final.json's independently computed constituent/counterterm
    mode. Every input archive must have identical candidate/question/depth axes and
    contain no query answers; the 32 selected signals remain explicitly named.
    Return final_scores.npz with scores (400,600), top5 (400,5), IDs and input identity.

    An existing result is returned only if its configuration and input hashes match.
    Otherwise write the result and adjacent receipt after combine_pool. Invalid pool,
    duplicate/missing constituents or stale identities fail. This adapter preserves
    the ensemble's constrained ranking instead of re-sorting its raw final scores.
    """
    axes=load_pool(pool,features_dir).axes
    if pool not in ('pub2','priv2'):raise ValueError('Updated ensemble requires an updated official pool')
    root=pool_directory(features_dir, pool);constituents={};identities={}
    config_path=MODELS_DIR/'ensemble/final.json'
    config=json.loads(config_path.read_text(encoding='utf8'))
    if config['bf_mode']!='constituent_scores' or config['counterterm_mode']!='recomputed':
        raise ValueError('This pipeline requires independently generated constituent scores')
    def load(relative,mapping):
        path=root/relative;identities[relative]=file_sha256(path)
        with np.load(path,allow_pickle=False) as saved:
            if any(k in saved.files for k in ('truth','answers','query_labels')):raise ValueError('No query answers in ensemble inputs')
            for key in ('candidates','question_ids','num_games'):np.testing.assert_array_equal(saved[key],axes[key])
            for output,key in mapping.items():
                if output in constituents:raise ValueError('Duplicate ensemble constituent: '+output)
                constituents[output]=saved[key]
    names=('standard_temporal','temporal_cosine_a','temporal_cosine_b','temporal_deep50','temporal_tuned_a','temporal_tuned_b')
    load('cnn_scores.npz',{k:k for k in names})
    load('reference_moves.npz',{k:k for k in ('reference_embedding','reference_move_match')})
    load('evidence/scores.npz',{'evidence_ensemble':'scores'})
    for name in ('main','auxiliary'):load(f'relation_{name}/scores.npz',{f'relation_{name}':'scores'})
    load('rank_density.npz',{'rank_density':'scores'})
    load('bayes_factors.npz',{'bf_sqrt_surprisal':'sqrt_surprisal','bf_ply80':'ply80'})
    load('context_match/scores.npz',{'context_match':'scores','reference_length_logz':'reference_length_logz'})
    load('foundation/scores.npz',{'refinement_foundation':'refinement_foundation','query_target_moves':'query_target_moves'})
    load('selected/scores.npz',{k:k for k in config['active32']})
    constituents['refinement_cosine_baseline']=constituents['temporal_cosine_a']
    constituents['refinement_reference_length_logz']=constituents['reference_length_logz']
    signature=json.dumps(dict(config_sha256=file_sha256(config_path),inputs=identities),sort_keys=True)
    target=root/'final_scores.npz'
    if target.exists():
        with np.load(target,allow_pickle=False) as saved:
            if str(saved['input_identity'])!=signature:raise ValueError('Preserve existing final output; source artifacts differ')
            for key in ('candidates','question_ids','num_games'):np.testing.assert_array_equal(saved[key],axes[key])
        return target
    result=combine_pool(constituents,axes,config)
    _save_arrays(target,scores=result['stages']['final_ensemble'],top5=result['top5'],input_identity=np.asarray(signature),
                 **{k:axes[k] for k in ('candidates','question_ids','num_games')})
    receipt=dict(passed=True,pool=pool,inputs=identities,config_sha256=file_sha256(config_path),
        historical_inputs_used=False,constrained_top5_preserved=True,**result['receipt'])
    target.with_suffix('.receipt.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf8')
    return target
