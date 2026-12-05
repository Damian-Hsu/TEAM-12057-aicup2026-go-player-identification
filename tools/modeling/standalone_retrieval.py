"""CPU retrieval head arithmetic, isolated from foundation and inference routing."""
from __future__ import annotations

import numpy as np
import torch
from torch.nn import functional as F


def aggregate_game(raw, turns):
    raw=np.asarray(raw,dtype=np.float64);turns=np.asarray(turns)
    if raw.shape!=(len(turns),768) or not len(turns) or np.any(np.diff(turns)<=0):
        raise ValueError('Need chronological complete own-turn raw768 features')
    bins=np.minimum(turns//40,9)
    sums=np.zeros((10,768),np.float64);counts=np.zeros(10,np.int64)
    np.add.at(sums,bins,raw);np.add.at(counts,bins,1)
    return aggregate_sums(sums,counts)


def aggregate_sums(sums,counts):
    """Finalize chronological FP64 sums of FP16 raw features without retaining moves."""
    sums=np.asarray(sums);counts=np.asarray(counts)
    if sums.shape!=(10,768) or sums.dtype!=np.float64 or counts.shape!=(10,) or np.any(counts<0) or counts.sum()<=0:
        raise ValueError('Invalid per-game bin accumulators')
    total=int(counts.sum())
    median=int(np.argmax(np.cumsum(counts)>=total/2))
    early=sums[:median+1].sum(0)/counts[:median+1].sum()
    late=sums[median+1:].sum(0)/max(int(counts[median+1:].sum()),1)
    return np.concatenate((early,late,sums.sum(0)/total)).astype(np.float32)


@torch.inference_mode()
def score_sets(features, game_ids, colors, candidate_games, question_games, checkpoint):
    """Return ID-bound CPU scores; the caller owns checkpoint provenance and eligibility."""
    features=np.asarray(features)
    ids=list(map(str,game_ids));colors=np.asarray(colors)
    if features.dtype!=np.float32 or features.shape!=(len(ids),2304):
        raise ValueError('Standalone retrieval requires FP32 EL_all followed by M_all')
    if len(set(ids))!=len(ids) or colors.shape!=(len(ids),) or not set(colors)<=set('BW'):
        raise ValueError('Invalid game IDs or colours')
    if tuple(checkpoint['systems'])!=('EL_all','M_all') or checkpoint.get('colour',False):
        raise ValueError('Wrong retrieval head architecture')
    state=checkpoint['best']
    if state['net.weight'].shape!=(256,2304):raise ValueError('Wrong retrieval projection width')
    if any(v.device.type!='cpu' for v in state.values()):raise ValueError('CPU checkpoint required')
    index={key:i for i,key in enumerate(ids)}
    candidates=list(candidate_games);questions=list(question_games)
    def rows(groups):
        answer=[]
        for keys in groups.values():
            if len(set(keys))!=len(keys) or not keys:raise ValueError('Repeated or empty game set')
            answer.append([index[str(key)] for key in keys])
        return answer
    refs=rows(candidate_games);queries=rows(question_games)
    if any(len(r)!=10 for r in refs) or any(len(r) not in (1,2,3,5) for r in queries):
        raise ValueError('Expected ten reference games per candidate and one, two, three or five games per query')
    if set(sum(refs,[]))&set(sum(queries,[])):raise ValueError('Reference/query role overlap')
    mu=np.asarray(checkpoint['mu']);sd=np.asarray(checkpoint['sd'])
    if mu.shape!=(2304,) or sd.shape!=(2304,) or np.any(sd<=0):raise ValueError('Invalid source normalization')
    x=torch.from_numpy(((features-mu)/sd).astype(np.float32))
    white=torch.from_numpy((colors=='W').astype(np.float32))
    e=F.normalize(F.linear(x-white[:,None]*state['shift'],state['net.weight'],state['net.bias']),dim=1)
    proto=F.normalize(torch.stack([e[r].mean(0) for r in refs]),dim=1)
    query=torch.stack([F.normalize(e[r].mean(0),dim=0) for r in queries])
    cosine=(query@proto.T).numpy().astype(np.float64)
    scores=((cosine-cosine.mean(1,keepdims=True))/cosine.std(1,keepdims=True).clip(1e-12)).astype(np.float32)
    if not np.isfinite(scores).all():raise ValueError('Nonfinite retrieval scores')
    return dict(scores=scores,shortlist=np.argsort(-scores,axis=1)[:,:100],
        candidates=np.asarray(candidates),question_ids=np.asarray(questions),
        num_games=np.asarray([len(r) for r in queries],dtype=np.int64))
