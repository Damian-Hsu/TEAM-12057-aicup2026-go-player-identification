"""Fresh handicap-aware teacher sequences to source projection and move matching."""
import json
import numpy as np
import torch
from .. import FEATURES_DIR
from ..modeling.assets import asset
from ..modeling.auxiliary import score_auxiliary
from ..modeling.indexed_bank import IndexedFeatureBank
from ..modeling.temporal_cnn import load_normalization,file_sha256
from .workspace import pool_directory
from .pools import load_pool
from .neural import _save_arrays


def score(pool,*,features_dir=FEATURES_DIR,device='cuda',archive_features=False):
    """Write reference-embedding, move-match and auxiliary-evidence question matrices.

    Read this pool's canonical teacher sequences, submitted readout/normalizer and
    the two standard CNN enrollment outputs. archive_features selects the verified
    historical teacher recipe. Return reference_moves.npz containing (Q, C) channels,
    the shortlist and explicit candidate/question/depth axes.

    Reuse requires matching axes and source identities. Otherwise materialize
    normalized teacher input and apply score_auxiliary on device, saving its receipt.
    No query answers, archived official score bank, new source training, or raw-SGF
    feature extraction is used; missing/stale inputs propagate validation errors.
    """
    roles=load_pool(pool,features_dir);axes=roles.axes
    root=pool_directory(features_dir, pool);target=root/'reference_moves.npz'
    readout=asset('reference_embedding');normalizer=asset('standard_normalizer')
    sources=[root/f'{name}_scores.npz' for name in ('temporal_balanced2000','temporal_residual1000')]
    identity=dict(readout_sha256=file_sha256(readout),normalizer_sha256=file_sha256(normalizer),
                  cnn_source_sha256=np.array([file_sha256(p) for p in sources]))
    with IndexedFeatureBank('katago_standard_hd',roles.views,features_dir,
                            archive_pool=pool if archive_features else None) as bank:
        source_keys = bank.sequence.archive_sources if archive_features else []
        identity['historical_feature_sources'] = np.asarray(source_keys, dtype=str)
        if target.exists():
            with np.load(target,allow_pickle=False) as saved:
                for key in ('candidates','question_ids','num_games'):np.testing.assert_array_equal(saved[key],axes[key])
                for key,value in identity.items():
                    if key == 'historical_feature_sources' and not archive_features and key not in saved:
                        continue
                    np.testing.assert_array_equal(saved[key],value)
            return target
        raw=[]
        for path in sources:
            with np.load(path,allow_pickle=False) as saved:
                for key in ('candidates','question_ids','num_games'):np.testing.assert_array_equal(saved[key],axes[key])
                raw.append(saved['raw_scores'])
        torch.set_num_threads(2)
        norm=tuple(t.numpy() for t in load_normalization(normalizer,bank.width))
        values=bank.materialize_fp32(norm);bounds=bank.bounds.copy()
    with np.load(readout,allow_pickle=False) as saved:parameters=dict(saved)
    result=score_auxiliary((values,bounds),axes,parameters,(raw[0]+raw[1])/2,device)
    receipt=result.pop('receipt')
    _save_arrays(target,reference_embedding=result['p1_normal'],reference_move_match=result['move_match_scores'],
        auxiliary_evidence=result['aux_historical_FP64'],reference_move_shortlist=result['shortlist'],
        **{k:axes[k] for k in ('candidates','question_ids','num_games')},**identity)
    receipt.update(passed=True,pool=pool,fresh_indexed_features=not archive_features,
                   historical_feature_sources=source_keys,historical_scores_used=False)
    target.with_suffix('.receipt.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf8')
    return target
