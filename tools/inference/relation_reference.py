"""Literal balanced/fixed-batch relation inference for the submitted source channels."""
import argparse
import json
from contextlib import nullcontext
from pathlib import Path
import numpy as np
import torch

from .. import PROJECT_ROOT
from ..modeling.relation import load_model,load_normalizer,compare_pair_features
from ..modeling.temporal_cnn import file_sha256
from .neural import _save_arrays


@torch.inference_mode()
def infer(model,norm,raw,bounds,ply,axes,device,*,bf16=False,pairs=False):
    ids=np.arange(len(bounds)-1);colors=axes['game_color']=='W';encoded=[]
    parts=np.split(ids,np.arange(128,len(ids),128)) if pairs else np.array_split(ids,(len(ids)+127)//128)
    with torch.autocast('cuda',dtype=torch.bfloat16) if bf16 else nullcontext():
        for rows in parts:
            lengths=np.diff(bounds)[rows];width=int(lengths.max())
            mask=np.arange(width)[None,:]<lengths[:,None]
            data=np.zeros((len(rows),width,768),np.float16);turns=np.zeros(mask.shape,np.int64)
            for j,i in enumerate(rows):
                lo,hi=bounds[i:i+2];data[j,:hi-lo]=raw[lo:hi];turns[j,:hi-lo]=ply[lo:hi]
            valid=torch.from_numpy(mask).to(device)
            value=(torch.from_numpy(data).to(device).float()-norm[0])/norm[1]
            value.masked_fill_(~valid[...,None],0)
            encoded.append(model.compress_games(value,torch.from_numpy(turns).to(device),valid,
                torch.from_numpy(colors[rows].astype(np.int64)).to(device)))
        encoded=torch.cat(encoded)
        refs=torch.from_numpy(axes['reference_rows']).to(device)
        reference=torch.cat([model.encode_side(encoded,part,1) for part in refs.split(64)])
        scores=np.empty((len(axes['question_ids']),len(refs)),np.float32)
        hidden=np.empty((*scores.shape,256),np.float32) if pairs else None
        for depth in np.unique(axes['num_games']):
            rows=np.flatnonzero(axes['num_games']==depth)
            slots=torch.from_numpy(axes['question_game_rows'][rows,:int(depth)]).to(device)
            query=model.encode_side(encoded,slots,0)
            if pairs:
                score,h=compare_pair_features(model,query,reference);hidden[rows]=h.float().cpu().numpy()
            else:score=model.compare(query,reference)
            scores[rows]=score.float().cpu().numpy()
    return scores,hidden


def run(request_path):
    request_path=Path(request_path);spec=json.loads(request_path.read_bytes())
    native=spec['native'];device='cuda' if native else 'cpu'
    torch.set_num_threads(2 if native else 4)
    if native:
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        runtime=dict(torch=str(torch.__version__),cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),
            gpu=torch.cuda.get_device_name(),autocast='bf16',torch_threads=2)
    else:
        from .temporal_reference import runtime_info
        runtime=dict(runtime_info(),torch_threads=4)
    def checked(record):
        path=PROJECT_ROOT/record['path']
        if file_sha256(path)!=record['sha256']:raise ValueError('Relation source changed: '+record['path'])
        return path
    raw=np.load(checked(spec['raw']),mmap_mode='r',allow_pickle=False)
    bounds=np.load(checked(spec['bounds']),allow_pickle=False);ply=np.load(checked(spec['ply']),allow_pickle=False)
    with np.load(checked(spec['axes']),allow_pickle=False) as z:axes=dict(z)
    output=PROJECT_ROOT/spec['output'];output.mkdir(parents=True)
    reports={}
    for name,item in spec['models'].items():
        model,_=load_model(checked(item['checkpoint']),device,game_chunk=384,pair_chunk=1024)
        norm=load_normalizer(checked(item['normalizer']),device)
        scores,hidden=infer(model,norm,raw,bounds,ply,axes,device,bf16=native,pairs=native)
        dest=output/name;dest.mkdir()
        _save_arrays(dest/'scores.npz',scores=scores,checkpoint_sha256=np.asarray(item['checkpoint']['sha256']),
            historical_feature_sources=np.asarray(spec['historical_feature_sources']),
            relation_forward_contract=np.asarray('fixed128-cuda-bf16-native.v1' if native else 'balanced128-linux-cpu4-fp32.v1'),
            **{k:axes[k] for k in ('candidates','question_ids','num_games')})
        if hidden is not None:np.save(dest/'pair_features.npy',hidden,allow_pickle=False)
        reports[name]=dict(score_sha256=file_sha256(dest/'scores.npz'),questions=len(scores))
        print(json.dumps(dict(model=name,completed=True)),flush=True)
    receipt=dict(passed=True,input_identity=spec['input_identity'],models=reports,runtime=runtime,
        source_request_sha256=file_sha256(request_path),historical_scores_or_pair_features_loaded=False)
    (output/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf8')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--request',type=Path,required=True)
    run(parser.parse_args().request)
