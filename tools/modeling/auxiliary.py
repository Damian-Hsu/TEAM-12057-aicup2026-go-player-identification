"""Standard reference-embedding projection (P1) and move matching (K1) on the standard-CNN shortlist.

The submitted ensemble uses P1's normalized per-move vectors for K1 matching.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from .temporal_cnn import ExternalFeatureBank,file_sha256,load_normalization
from .paths import resolve_path
from .reference_classifier import validate_roles


def summaries(packed,count):
    values,bounds=packed;result=np.empty((count,3*values.shape[1]),dtype=np.float32)
    for i in range(count):
        moves=values[bounds[i]:bounds[i+1]]
        if len(moves)<2:raise ValueError('P1 early/late halves need at least two target moves')
        half=len(moves)//2;result[i]=np.concatenate((moves[:half].mean(0),moves[half:].mean(0),moves.mean(0)))
    return result


@torch.inference_mode()
def encode_p1(packed,is_white,readout,device='cpu',games_per_batch=64):
    values,bounds=packed;count=len(is_white);is_white=np.asarray(is_white,dtype=bool)
    if values.dtype!=np.float32 or bounds.shape!=(count+1,) or bounds[0]!=0 or bounds[-1]!=len(values) or np.any(np.diff(bounds)<2):raise ValueError('P1 requires complete FP32 normalized game sequences, >=2 moves/game')
    mean,scale,shift,weight,bias=(readout[k] for k in ('mean','scale','color_shift','weight','bias'))
    if any(a.dtype!=np.float32 or not np.isfinite(a).all() for a in (mean,scale,shift,weight,bias)) or np.any(scale<=0):raise ValueError('Invalid frozen FP32 P1 readout')
    width=values.shape[1]
    if mean.shape!=(3*width,) or scale.shape!=mean.shape or shift.shape!=mean.shape or weight.shape[1]!=3*width or bias.shape!=(weight.shape[0],):raise ValueError('P1 readout and normal-teacher feature widths disagree')
    pooled=summaries(packed,count);raw=((pooled-is_white[:,None]*shift-mean)/scale)@weight.T+bias
    kernels=torch.from_numpy((weight/scale).T.reshape(3,width,-1).copy()).to(device)
    offsets=(bias-mean@(weight/scale).T,bias-(mean+shift)@(weight/scale).T)
    encoded=torch.empty((int(bounds[-1]),weight.shape[0]),dtype=torch.float16,device=device);reconstructed=np.empty_like(raw)
    for start in range(0,count,games_per_batch):
        end=min(start+games_per_batch,count);left,right=int(bounds[start]),int(bounds[end]);x=torch.from_numpy(np.asarray(values[left:right]).copy()).to(device);base=x@kernels[2];sizes=np.diff(bounds[start:end+1])
        first=np.concatenate([np.arange(n)<n//2 for n in sizes]);game_ids=np.repeat(np.arange(end-start),sizes)
        fractions=np.concatenate([np.repeat([n/(n//2),n/(n-n//2)],[n//2,n-n//2]) for n in sizes]).astype(np.float32)
        stages=torch.from_numpy(first).to(device)[:,None];offset=np.stack(offsets)[is_white[start:end].astype(int)]
        vectors=base+torch.where(stages,x@kernels[0],x@kernels[1])*(torch.from_numpy(fractions).to(device)[:,None])+torch.from_numpy(offset[game_ids]).to(device)
        sums=torch.zeros((end-start,weight.shape[0]),device=device);ends=torch.as_tensor(np.cumsum(sizes),device=device);running=torch.cat((sums[:1],vectors.cumsum(0)),dim=0)
        means=(running[ends]-running[ends-torch.as_tensor(sizes,device=device)])/torch.as_tensor(sizes,device=device)[:,None];reconstructed[start:end]=means.cpu().numpy();encoded[left:right]=F.normalize(vectors,dim=1).half()
    np.testing.assert_allclose(reconstructed,raw,atol=4e-4,rtol=2e-4)
    correlation=float(np.corrcoef(raw.ravel(),reconstructed.ravel())[0,1])
    return F.normalize(torch.from_numpy(raw).to(device),dim=1),encoded,correlation


@torch.inference_mode()
def nearest_roles(encoded,bounds,refs,queries,shortlists,reference_batch_size=20):
    """For every query move: max over all candidate reference moves, then mean."""
    device=encoded.device;candidates=len(refs);questions=len(queries)
    if encoded.dtype!=torch.float16:raise ValueError('Preserve original FP16 normalized move vectors/matmul')
    if shortlists.ndim!=2 or shortlists.shape[0]!=questions or shortlists.shape[1]!=min(100,candidates):raise ValueError('Expected the stable standard-CNN Top100 shortlist (all candidates if C<100)')
    if any(len(set(row))!=len(row) or np.any(row<0) or np.any(row>=candidates) for row in shortlists):raise ValueError('Invalid candidate shortlist')
    lists=[np.concatenate([np.arange(bounds[g],bounds[g+1]) for g in rows]) for rows in refs];sizes=np.asarray([len(v) for v in lists]);width=int(sizes.max());table=np.zeros((candidates,width),np.int64)
    for c,v in enumerate(lists):table[c,:len(v)]=v
    valid=torch.as_tensor(np.arange(width)[None,:]<sizes[:,None],device=device);table=torch.as_tensor(table,device=device);result=np.empty((questions,candidates),np.float32)
    for i,rows in enumerate(queries):
        indices=np.concatenate([np.arange(bounds[g],bounds[g+1]) for g in rows]);query=encoded[torch.as_tensor(indices,device=device)];parts=[]
        for lo in range(0,shortlists.shape[1],reference_batch_size):
            group=torch.as_tensor(shortlists[i,lo:lo+reference_batch_size],device=device);reference=encoded[table[group]];scores=reference@query.T;scores.masked_fill_(~valid[group,:,None],-torch.inf);parts.append(scores.amax(dim=1).float().mean(dim=1))
        ranked=torch.cat(parts).cpu().numpy();ranked=(ranked-ranked.mean())/max(float(ranked.std()),1e-6)
        result[i].fill(ranked.min()-1);result[i,shortlists[i]]=ranked
    return result


@torch.inference_mode()
def score_auxiliary(packed,axes,readout,standard_cnn_raw_scores,device='cpu'):
    candidates,qids,q,refs,queries,colors=validate_roles(axes,len(packed[1])-1)
    if standard_cnn_raw_scores.shape!=(len(q),len(candidates)) or not np.isfinite(standard_cnn_raw_scores).all():raise ValueError('Standard-CNN raw question scores do not match candidate/question axes')
    vectors,moves,correlation=encode_p1(packed,colors=='W',readout,device)
    proto=F.normalize(vectors[torch.as_tensor(refs,device=device)].mean(1),dim=1)
    Q=F.normalize(torch.stack([vectors[torch.as_tensor(r,device=device)].mean(0) for r in queries]),dim=1);p1=(Q@proto.T).cpu().numpy()
    shortlist=np.argsort(-standard_cnn_raw_scores,axis=1,kind='stable')[:,:min(100,len(candidates))].copy()
    k1=nearest_roles(moves,packed[1],refs,queries,shortlist)
    z=lambda x:(x-x.mean(1,keepdims=True))/x.std(1,keepdims=True).clip(min=1e-6)
    p64=p1.astype(float);aux_historical=.25*((p64-p64.mean(1,keepdims=True))/p64.std(1,keepdims=True).clip(min=1e-12))+.125*k1.astype(float)
    return dict(p1_normal=p1,move_match_scores=k1,aux_current_FP32=z(p1)*.25+k1*.125,aux_historical_FP64=aux_historical,shortlist=shortlist,candidates=candidates,question_ids=qids,num_games=q,
        receipt=dict(main_score_removed_vectors_retained=True,P1_reconstruction_correlation=correlation,move_dtype='FP16 normalized vectors and similarity product; per-move maxima converted toFP32 before query mean',shortlist_source='Stable argsort of the mean raw question scores from the two standard CNNs',direction='query-move max(reference moves), then mean(query moves)',backend=device,historical_GPU_archive_bit_identity_not_asserted=True,query_truth_accessed=False))


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--manifest',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--device',default='cpu');a=p.parse_args(argv);m=json.loads(a.manifest.read_text());directory=a.manifest.parent
    def path(spec):
        r=resolve_path(spec['path'],directory)
        if spec.get('sha256') and file_sha256(r)!=spec['sha256']:raise ValueError('Auxiliary external input hash mismatch')
        return r
    bank=ExternalFeatureBank(path(m['bank_manifest']),'standard');norm=None
    if not bank.already_normalized:
        if 'normalization' not in m:raise ValueError('Raw normal-teacher bank requires the original frozen FP32 normalization')
        norm=tuple(t.numpy() for t in load_normalization(path(m['normalization']),bank.width))
    values=bank.materialize_fp32(norm)
    with np.load(path(m['axes']),allow_pickle=False) as f:
        if any(k in f.files for k in ('truth','answers','query_labels')):raise ValueError('Do not embed query truth in role axes')
        axes={k:f[k] for k in f.files}
    with np.load(path(m['readout']),allow_pickle=False) as f:readout={k:f[k] for k in f.files}
    score_spec = m['standard_cnn_scores']
    with np.load(path(score_spec),allow_pickle=False) as f:
        for k in ('candidates','question_ids','num_games'):np.testing.assert_array_equal(f[k],axes[k])
        standard_cnn_raw_scores=f[score_spec.get('key','raw_scores')]
    result=score_auxiliary((values,bank.bounds),axes,readout,standard_cnn_raw_scores,a.device);receipt=result.pop('receipt');receipt.update(normalized_in_RAM_only=not bank.already_normalized,normalization_fitted_here=False,features_copied_to_disk=False);a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('xb') as f:np.savez(f,**result)
    a.output.with_suffix('.receipt.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8');print(json.dumps(receipt,indent=2))


if __name__=='__main__':main()
