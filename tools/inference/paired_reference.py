"""Original canonical batch64 paired inference in the pinned Linux CPU runtime."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch

from .. import PROJECT_ROOT
from ..modeling.paired_cnn import load_model,read_norm,pack_raw_batch
from ..modeling.temporal_cnn import file_sha256
from .temporal_reference import runtime_info
from .neural import _save_arrays


def run(request_path):
    request_path=Path(request_path);spec=json.loads(request_path.read_bytes())
    runtime=runtime_info();torch.set_num_threads(2);torch.set_num_interop_threads(1)
    def checked(record):
        path=PROJECT_ROOT/record['path']
        if file_sha256(path)!=record['sha256']:raise ValueError('Paired input changed: '+record['path'])
        return path
    raw={k:np.load(checked(v),mmap_mode='r',allow_pickle=False) for k,v in spec['raw'].items()}
    bounds=np.load(checked(spec['bounds']),allow_pickle=False)
    with np.load(checked(spec['axes']),allow_pickle=False) as z:axes=dict(z)
    norms={k:read_norm(checked(v)) for k,v in spec['normalizers'].items()}
    output=PROJECT_ROOT/spec['output'];output.mkdir(parents=True)
    reports={}
    with torch.inference_mode():
        for name,item in spec['models'].items():
            model=load_model(checked(item['checkpoint']),'cpu');parts=[]
            for start in range(0,len(bounds)-1,64):
                rows=range(start,min(start+64,len(bounds)-1))
                games=[raw['3'][bounds[i]:bounds[i+1]] for i in rows]
                nine=[raw['9'][bounds[i]:bounds[i+1]] for i in rows] if item['arm']=='3k9d' else None
                x,mask=pack_raw_batch(games,norms['3'],nine_d=nine,norm9=norms.get('9') if nine is not None else None)
                parts.append(model.head(model.features(torch.from_numpy(x),torch.from_numpy(mask))).numpy())
            target=output/(name+'.npz')
            _save_arrays(target,game_logits=np.concatenate(parts),game_keys=axes['game_keys'],game_color=axes['game_color'],
                checkpoint_sha256=np.asarray(item['checkpoint']['sha256']),
                historical_feature_sources=np.asarray(item['historical_feature_sources']),
                paired_forward_contract=np.asarray('linux-cpu-canonical-batch64.v1'))
            reports[name]=dict(games=len(bounds)-1,output_sha256=file_sha256(target))
            print(json.dumps(dict(model=name,completed=True)),flush=True)
    receipt=dict(passed=True,input_identity=spec['input_identity'],models=reports,runtime=runtime,
        torch_threads=2,torch_interop_threads=1,batch_size=64,device='cpu',
        historical_logits_or_scores_loaded=False,source_request_sha256=file_sha256(request_path))
    (output/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf8')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--request',type=Path,required=True)
    run(parser.parse_args().request)
