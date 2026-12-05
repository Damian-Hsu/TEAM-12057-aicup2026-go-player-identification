"""Selected correction producers, using only this run's own game representations."""
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from .. import FEATURES_DIR
from ..features.blocks import logp_fp16
from ..modeling.choice_statistics import build_blocks,score_gplda,score_lbfgs_ce
from ..modeling.indexed_bank import IndexedRelationBank
from .workspace import pool_directory
from .pools import load_pool
from .neural import _save_arrays


def choice_statistics(pool, *, features_dir=FEATURES_DIR, archive_features=False):
    roles=load_pool(pool,features_dir);axes=roles.axes
    if axes['reference_rows'].shape!=(600,10):raise ValueError('Choice refinements require a complete pool of 600 candidates with 10 references each')
    reader=IndexedRelationBank('humansl_3k',roles.views,features_dir,archive_pool=pool if archive_features else None)
    try:
        locations=reader.locations
        order=sorted(range(len(locations)),key=lambda i:(locations[i][0],locations[i][1]))
        def sequences():
            for i in order:
                x=reader.get([roles.views[i]])[0]
                raw=np.concatenate((x['board_mean384'],x['played384']),axis=1).astype(np.float64)
                # Selected historical per-move banks exposed FP16 logp even
                # though the reusable extractor preserves full FP32 scalars.
                lp=logp_fp16(x)
                yield i,x['policy_centered384'].astype(np.float64),raw,x['turns'].astype(np.int32),lp
        blocks=build_blocks(sequences(),len(roles.views))
    finally:
        reader.close()
    queries=[r[r>=0] for r in axes['question_game_rows']]
    torch.set_num_threads(6)
    with threadpool_limits(2,user_api='blas'):
        signals={
            'surprisal_stratified_choice_ce_q1':score_lbfgs_ce(blocks['B3_CenterSurpSplit'],queries,lams=(.02,))[.02][0],
            'phase_stratified_choice_gplda_q2':score_gplda(blocks['B2_CenterPhase4'],queries)[0],
            'choice_supervector_gplda_q3':score_gplda(blocks['SUPER_CenterRich'],queries)[0],
        }
    root=pool_directory(features_dir, pool)/'refinements'
    target=root/'choice_statistics.npz'
    _save_arrays(target,**signals,**{k:axes[k] for k in ('candidates','question_ids','num_games')})
    # Reuse the same unmodified per-game rich block for the early-fusion producer.
    temporary=root/'choice_rich.tmp'
    with temporary.open('wb') as handle:np.save(handle,blocks['SUPER_CenterRich'])
    temporary.replace(root/'choice_rich.npy')
    return target
