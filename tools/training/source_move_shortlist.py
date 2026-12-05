"""Produce the source move-matching shortlist with a newly trained retrieval head."""

from collections import defaultdict
from contextlib import closing
import hashlib
from pathlib import Path

from filelock import FileLock
import numpy as np
from threadpoolctl import threadpool_limits
import torch
from torch.nn import functional as F

from .. import PROJECT_ROOT
from ..features.extract import FeatureReader
from ..features.index import file_sha256
from ..modeling.bayesian_matching import allmoves_features
from ..storage import require_capacity
from .acceptance import validate_record
from .asset_registries import FROZEN_POLICY, candidate_records
from .portability import project_path
from .retrieval_stream import atomic_json
from .source_quality_workflow import EXTRACTOR
from .source_residual_bayes import source_panel

OUTPUT = Path('_features/recovery/source_move_shortlist')
ASSET = 'standalone_human_retrieval'


def prepare(*, root=PROJECT_ROOT):
    """Read the source panel in canonical order and publish its 100-candidate sets."""
    root = Path(root).resolve()
    record = candidate_records(FROZEN_POLICY,root=root)[ASSET]
    validate_record(ASSET,record,root=root,data_policy=FROZEN_POLICY)
    checkpoint = torch.load(project_path(record['path'],root=root),map_location='cpu',weights_only=False)
    source,rows,fields,candidates,refs,queries = source_panel(root)
    saved = root/OUTPUT
    require_capacity(root/'_features',8*2**20,reserve_gib=12,margin_gib=1)
    with FileLock(str(saved)+'.lock',timeout=0):
        if saved.exists():
            raise FileExistsError(saved)
        arrays = scores(root,rows,fields,candidates,refs,queries,checkpoint)
        pending = saved.with_suffix('.pending')
        pending.mkdir()
        target = pending/'shortlist.npz'
        np.savez(target,**arrays)
        atomic_json(pending/'receipt.json',dict(schema='source-move-shortlist.v1',source=source,
            retrieval=record,source_code_sha256=file_sha256(Path(__file__)),
            output_sha256=file_sha256(target),archived_scores_loaded=False))
        pending.rename(saved)
    return saved/'shortlist.npz'


def scores(root, rows, fields, candidates, refs, queries, checkpoint):
    """Pool all moves, adjust for color and retrieve candidates using ten reference games each."""
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[row['path']].append(i)
    sums = np.zeros((len(rows),10,768),np.float64)
    counts = np.zeros((len(rows),10),np.int64)
    with closing(FeatureReader(EXTRACTOR,root/'_features',read_only=True,mmap_stored=True)) as reader:
        for indices in groups.values():
            keys = [(rows[i]['game_id'],rows[i]['color']) for i in indices]
            for i, values in zip(indices,reader.get(keys,['board_mean384','played384']),strict=True):
                ply = np.asarray(values['turns'],dtype='<i4')
                if hashlib.sha256(ply.tobytes()).hexdigest()!=fields[i]['own_turns_sha256']:
                    raise ValueError('Source shortlist move order differs')
                bins = np.minimum(ply//40,9)
                raw = np.concatenate((values['board_mean384'],values['played384']),axis=1).astype(float)
                np.add.at(sums[i],bins,raw)
                np.add.at(counts[i],bins,1)
    summary = allmoves_features(sums,counts)
    features = np.concatenate([summary[name] for name in ('EL_all','M_all')],axis=1)
    return rank(features,rows,candidates,refs,queries,checkpoint)


@torch.inference_mode()
def rank(features, rows, candidates, refs, queries, checkpoint):
    """Score each source query against the mean of unit-normalized enrolled games."""
    with threadpool_limits(limits=2,user_api='blas'):
        torch.set_num_threads(2)
        x = torch.from_numpy((features-checkpoint['mu'])/checkpoint['sd'])
        white = torch.tensor([row['color']=='W' for row in rows],dtype=torch.float32)
        state = checkpoint['best']
        embedding = F.normalize(F.linear(x-white[:,None]*state['shift'],state['net.weight'],state['net.bias']),dim=1)
        prototypes = F.normalize(embedding[refs].mean(1),dim=1)
        query = torch.stack([F.normalize(embedding[group].mean(0),dim=0) for group in queries])
        cosine = (query@prototypes.T).numpy().astype(float)
    z = (cosine-cosine.mean(1,keepdims=True))/cosine.std(1,keepdims=True)
    depth = np.array([len(group) for group in queries])
    ids = np.asarray([f'{n}/{candidates[i%len(candidates)]}' for i,n in enumerate(depth)])
    return dict(scores=z,shortlist=np.argsort(-z,axis=1)[:,:100],candidates=candidates,question_ids=ids,depth=depth)


if __name__=='__main__':
    print(prepare())
