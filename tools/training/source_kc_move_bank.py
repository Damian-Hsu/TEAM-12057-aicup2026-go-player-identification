"""Prepare source-only whitened move-matching features for the submitted linear heads."""

import argparse
from collections import defaultdict
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path

from filelock import FileLock
import numpy as np
from threadpoolctl import threadpool_limits
import torch

from .. import PROJECT_ROOT
from ..features.extract import FeatureReader
from ..features.index import file_sha256
from ..progress import track
from ..storage import require_capacity
from .acceptance import validate_record
from .asset_registries import FROZEN_POLICY, candidate_records
from .portability import project_path
from .source_linear_heads import _auth_source as verify_bayes, prepare as prepare_bayes, source_rowz
from .source_move_shortlist import ASSET as RETRIEVAL, OUTPUT as SHORTLIST, prepare as prepare_shortlist
from .source_quality_workflow import EXTRACTOR, _write
from .source_residual_bayes import source_panel


OUTPUT = Path('_features/recovery/source_move_training')
SCHEMA = 'source-whitened-move-training.v1'
NORMALIZER = 'relation_auxiliary_normalizer'
PLY_EDGES = (0,20,50,100,150,220,10000)
CHANNELS = ('uniform_bayes', 'retrieval_mask', 'whitened_uniform', 'whitened_p120',
            'whitened_cohort05_p120', 'context_cohort03_p120')
RECIPE = dict(
    source_views=3750, reference_views=2500, candidates=250, queries=1000,
    depth_order=[1,2,3,5], shortlist_width=100, within_relative_floor=1e-5, between_floor=1e-6,
    context_weight=.08, probe_seed=2272, probe_per_bin=300, probe_ply_edges=list(PLY_EDGES),
    query_ply_decay=120, whitened_cohort_weight=.5, context_cohort_weight=.3,
    match_precision='float32', cuda_matmul_allow_tf32=False, channels=list(CHANNELS),
    original_source_sha256={
        'whitening':'66c75ead33e5cc058a8f78acfde86a92b7b961e51522a0f8dd644bbbc43f6b51',
        'matching':'6496b98cd33d1b8e5940d1fe3f3bd301fc72d0e9b926c52ddb2ada3e87b10c52',
        'reduction':'7b95ba3bdfe931ef533e6269f18ea52b6f0c2cfb8dd9871d6d8f2a1df4c57589',
    },
)


def move_streams(root, panel, normalizer, *, played=False):
    """Read primary-index own moves in source order and apply the relation context scale."""
    _,rows,fields,_,_,_ = panel
    offsets = np.r_[0,np.cumsum([row['n_rows'] for row in rows])]
    ply = np.empty(offsets[-1],np.int32)
    logp = np.empty(offsets[-1],np.float32)
    centered = np.empty((offsets[-1],384),np.float32)
    context = np.empty_like(centered)
    units = [centered,context]
    keys = ['policy_centered384','board_mean384','logp']
    if played:
        units.append(np.empty_like(centered))
        keys.append('played384')
    with np.load(normalizer,allow_pickle=False) as stats:
        mean = stats['mu'][:384].astype(float)
        sd = stats['sd'][:384].astype(float)
    groups = defaultdict(list)
    for i,row in enumerate(rows):
        groups[row['path']].append(i)
    with closing(FeatureReader(EXTRACTOR,root/'_features',read_only=True,mmap_stored=True)) as reader:
        for indices in groups.values():
            views = [(rows[i]['game_id'],rows[i]['color']) for i in indices]
            for i,values in zip(indices,reader.get(views,keys),strict=True):
                lo,hi = offsets[i:i+2]
                turns = values['turns'].astype('<i4',copy=False)
                if hashlib.sha256(turns.tobytes()).hexdigest()!=fields[i]['own_turns_sha256']:
                    raise ValueError('Whitened move source SGF ply order differs')
                centered[lo:hi],ply[lo:hi],logp[lo:hi] = values['policy_centered384'],turns,values['logp']
                z = (values['board_mean384'].astype(float)-mean)/sd
                z /= np.linalg.norm(z,axis=1,keepdims=True).clip(1e-12)
                context[lo:hi] = z
                if played:
                    units[2][lo:hi] = values['played384']
    return units,offsets,ply,logp


def whiten(values, offsets, refs, *, played=False):
    """Fit reference-only PLDA moments and transform the FP32 array in place."""
    size = values.shape[1]
    counts = np.diff(offsets)[refs].sum(1)
    total = np.zeros(size)
    for game in refs.ravel():
        total += values[offsets[game]:offsets[game+1]].sum(0,dtype=float)
    mean = (total/counts.sum()).astype(np.float32)
    values -= mean
    sums = np.zeros((len(refs),size))
    gram = np.zeros((size,size))
    with threadpool_limits(limits=2,user_api='blas'):
        for owner,games in enumerate(refs):
            for game in games:
                x = values[offsets[game]:offsets[game+1]].astype(float)
                sums[owner] += x.sum(0)
                gram += x.T@x
        within = (gram-(sums.T/counts)@sums)/(counts.sum()-len(refs))
        if played:
            within = .5*(within+within.T)
        between = np.cov((sums/counts[:,None]).T)-within*np.mean(1/counts)
        if played:
            between = .5*(between+between.T)
        eig, basis = np.linalg.eigh(within)
        scale = eig.clip(eig.max()*RECIPE['within_relative_floor'])**-.5
        white = (basis@np.diag(scale) if played else basis*scale)@basis.T
        eig,basis = np.linalg.eigh(white@between@white)
        eig = eig.clip(RECIPE['between_floor'])
        gain = np.sqrt(eig)/np.sqrt(1+eig) if played else np.sqrt(eig/(1+eig))
        transform = (gain[:,None]*(basis.T@white)).astype(np.float32)
        for first in range(0,len(values),8192):
            region = slice(first,first+8192)
            x = values[region]@transform.T
            x /= np.linalg.norm(x,axis=1,keepdims=True).clip(1e-8)
            values[region] = x
    return dict(mean=mean,within=within,between=between,transform=transform,reference_counts=counts)


def reference_indices(offsets, refs):
    """Expand each candidate's ten enrolled games to its own-move indices."""
    return [_indices(offsets,games) for games in refs]


def _indices(offsets, games):
    return np.concatenate([np.arange(offsets[i],offsets[i+1]) for i in games])


def _gather(units, indices, device):
    return [torch.from_numpy(unit[indices]).to(device) for unit in units]


def _match(query, reference):
    policy = query[0]@reference[0].T
    context = policy+.08*(query[1]@reference[1].T-1)
    if len(query)==2:
        matrices = (policy,context)
    else:
        played3 = query[2]@reference[2].T
        played9 = query[3]@reference[3].T
        matrices = (context+.4*played3,context+.25*played9,context+.15*played3+.15*played9)
    return torch.stack([matrix.max(1).values for matrix in matrices]).cpu().numpy()


def probe_indices(ply, ref_indices):
    """Draw reference moves with the original left-inclusive search and seed."""
    indices = np.concatenate(ref_indices)
    owners = np.repeat(np.arange(len(ref_indices)),[len(rows) for rows in ref_indices])
    bins = np.searchsorted(PLY_EDGES[1:],ply[indices])
    rng = np.random.default_rng(RECIPE['probe_seed'])
    picks = []
    for i in range(len(PLY_EDGES)-1):
        available = np.flatnonzero(bins==i)
        picks.append(rng.choice(available,size=min(RECIPE['probe_per_bin'],len(available)),replace=False))
    chosen = np.concatenate(picks)
    return indices[chosen],owners[chosen],bins[chosen]


@torch.inference_mode()
def cohort(units, ply, ref_indices, banks, device):
    """Estimate each candidate's reference-bin background without its own probes."""
    probe,owners,bins = probe_indices(ply,ref_indices)
    query = _gather(units,probe,device)
    shape = (len(banks),len(PLY_EDGES)-1)
    mean = np.empty((2,*shape))
    support = np.empty(shape,np.int64)
    for candidate,reference in enumerate(track(banks,desc='Reference move probes',unit='player')):
        match = _match(query,reference)
        for i in range(shape[1]):
            select = (owners!=candidate)&(bins==i)
            support[candidate,i] = select.sum()
            mean[:,candidate,i] = [values[select].astype(float).mean() for values in match]
    return mean,support


@torch.inference_mode()
def _nested_matches(units, offsets, queries, shortlist, banks, device):
    counts = np.diff(offsets)
    for owner in track(range(len(banks)),desc='Nested source move matching',unit='player'):
        questions = np.arange(len(queries)//len(banks))*len(banks)+owner
        largest = queries[questions[-1]]
        positions = _indices(offsets,largest)
        query = _gather(units,positions,device)
        union = np.unique(shortlist[questions])
        maxima = np.stack([_match(query,banks[c]) for c in union],axis=-1)
        for i in questions:
            np.testing.assert_array_equal(queries[i],largest[:len(queries[i])])
            count = counts[queries[i]].sum()
            columns = np.searchsorted(union,shortlist[i])
            yield i,positions[:count],maxima[:,:count,columns].astype(float)


def _embedding(x):
    return (x-x.mean())/(x.std()+1e-9)


def _query_weights(ply, logp, decay):
    return np.exp(-ply.astype(float)/decay)*np.sqrt(np.clip(-logp.astype(float),.05,8))


def whitened_channels(units, offsets, ply, logp, refs, queries, shortlist, *, device):
    """Reduce the retained per-move matching maxima directly to four dense columns."""
    indices = reference_indices(offsets,refs)
    banks = [_gather(units,ix,device) for ix in indices]
    background,support = cohort(units,ply,indices,banks,device)
    scores = np.zeros((len(queries),len(refs),4))
    for row,positions,values in _nested_matches(units,offsets,queries,shortlist,banks,device):
        bins = np.searchsorted(PLY_EDGES[1:],ply[positions])
        cols = shortlist[row]
        w = _query_weights(ply[positions],logp[positions],RECIPE['query_ply_decay'])
        uniform = np.ones(len(positions))
        a,b = values
        reduced = [uniform@a/uniform.sum(), w@a/w.sum(),
                   w@(a-RECIPE['whitened_cohort_weight']*background[0,cols].T[bins])/w.sum(),
                   w@(b-RECIPE['context_cohort_weight']*background[1,cols].T[bins])/w.sum()]
        scores[row,cols] = np.stack([_embedding(x) for x in reduced],axis=-1)
    return np.stack([source_rowz(values) for values in np.moveaxis(scores,-1,0)],axis=-1),support


def raw_contrasts(units, offsets, ply, logp, refs, queries, shortlist, *, device):
    """Reduce the three submitted raw 3K/9D shortlist contrasts with zero off-list."""
    banks = [_gather(units,ix,device) for ix in reference_indices(offsets,refs)]
    result = np.zeros((len(queries),len(refs),3))
    for row,positions,values in _nested_matches(units,offsets,queries,shortlist,banks,device):
        uniform = np.full(len(positions),1/len(positions))
        w80 = _query_weights(ply[positions],logp[positions],80)
        w120 = _query_weights(ply[positions],logp[positions],120)
        weights = (w80/w80.sum(),w120/w120.sum(),w80/w80.sum())
        contrasts = [_embedding(w@matrix)-_embedding(uniform@matrix) for w,matrix in zip(weights,values,strict=True)]
        result[row,shortlist[row]] = np.stack(contrasts,axis=-1)
    return result


def _bindings(root, panel, *, execute):
    records = candidate_records(FROZEN_POLICY,root=root)
    for asset in (RETRIEVAL,NORMALIZER):
        validate_record(asset,records[asset],root=root,data_policy=FROZEN_POLICY)
    norm = project_path(records[NORMALIZER]['path'],root=root)
    if execute and not (root/SHORTLIST).exists():
        prepare_shortlist(root=root)
    shortlist = project_path(SHORTLIST/'shortlist.npz',root=root)
    receipt_path = project_path(SHORTLIST/'receipt.json',root=root)
    shortlist_proof = json.loads(receipt_path.read_bytes())
    if shortlist_proof!=dict(schema='source-move-shortlist.v1', source=panel[0], retrieval=records[RETRIEVAL],
            source_code_sha256=file_sha256(root/'tools/training/source_move_shortlist.py'),
            output_sha256=file_sha256(shortlist),archived_scores_loaded=False):
        raise ValueError('Whitened move features require the current rebuilt source shortlist')
    bayes,bayes_proof = prepare_bayes(root=root) if execute else verify_bayes(root,panel[0])
    proof = dict(schema=SCHEMA,source=panel[0],recipe=RECIPE,context_normalizer=records[NORMALIZER],
                 shortlist_receipt_sha256=file_sha256(receipt_path),shortlist=shortlist_proof,bayes=bayes_proof,
                 source_code_sha256=file_sha256(root/'tools/training/source_kc_move_bank.py'))
    return norm,shortlist,bayes,proof


def _build(root, panel, norm, shortlist, bayes):
    _,_,_,candidates,refs,queries = panel
    units,offsets,ply,logp = move_streams(root,panel,norm)
    whiten(units[0],offsets,refs)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(.4,0)
    device = torch.device('cuda:0')
    with np.load(shortlist,allow_pickle=False) as retrieval, np.load(bayes,allow_pickle=False) as weighted:
        np.testing.assert_array_equal(retrieval['candidates'],candidates)
        np.testing.assert_array_equal(weighted['candidates'],candidates)
        np.testing.assert_array_equal(retrieval['depth'],weighted['depth'])
        top = retrieval['shortlist']
        with threadpool_limits(limits=2,user_api='blas'):
            matching,support = whitened_channels(units,offsets,ply,logp,refs,queries,top,device=device)
        mask = np.zeros((len(queries),len(refs)),bool)
        mask[np.arange(len(queries))[:,None],top] = True
        features6 = np.concatenate((weighted['uniform'][:,:,None],source_rowz(mask)[:,:,None],matching),axis=2).astype(np.float32)
        features7 = np.concatenate((features6,weighted['game'][:,:,None]),axis=2)
        arrays = dict(candidates=candidates,question_ids=retrieval['question_ids'],depth=retrieval['depth'],
                      features6=features6,features7=features7)
    return arrays,dict(device=torch.cuda.get_device_name(device),torch=str(torch.__version__),cuda=torch.version.cuda,
                       matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,precision='float32',
                       min_nonself_support=int(support.min()),reference_only_whitening=True,archived_scores_loaded=False)


def feature_inputs(*, root=PROJECT_ROOT, execute=False):
    """Build or verify the compact source move inputs published for the coefficient fits."""
    root = Path(root).resolve()
    panel = source_panel(root)
    norm,shortlist,bayes,proof = _bindings(root,panel,execute=execute)
    out = project_path(OUTPUT,root=root,must_exist=False)
    target = out/'inputs.npz'
    if execute and not out.exists():
        require_capacity(root/'_features',16*2**20,reserve_gib=12,margin_gib=1)
        with FileLock(str(out)+'.lock',timeout=0):
            if not out.exists():
                arrays,runtime = _build(root,panel,norm,shortlist,bayes)
                pending = out.with_suffix('.pending')
                pending.mkdir()
                with (pending/target.name).open('xb') as handle:
                    np.savez(handle,**arrays)
                    handle.flush()
                    os.fsync(handle.fileno())
                _write(pending/'receipt.json',dict(proof,runtime=runtime,output_sha256=file_sha256(pending/target.name)))
                pending.rename(out)
    receipt = json.loads((out/'receipt.json').read_bytes())
    if receipt!=dict(proof,runtime=receipt['runtime'],output_sha256=file_sha256(target)):
        raise ValueError('Published whitened move source binding differs')
    return target,receipt


def preflight(*, root=PROJECT_ROOT):
    """Report what the source move stage can reuse before allocating memory or CUDA."""
    root = Path(root).resolve()
    records = candidate_records(FROZEN_POLICY,root=root)
    missing = [name for name in (RETRIEVAL,NORMALIZER) if name not in records]
    return dict(missing=missing,ready=not missing,source_shortlist_exists=(root/SHORTLIST/'receipt.json').is_file(),
                inputs_exists=(root/OUTPUT/'receipt.json').is_file(),compact_output_budget_bytes=16*2**20,recipe=RECIPE)


def main():
    """Inspect the source-only move stage or publish its two compact training banks."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute',action='store_true')
    args = parser.parse_args()
    print(feature_inputs(execute=True)[0] if args.execute else json.dumps(preflight(),indent=2))


if __name__=='__main__':
    main()
