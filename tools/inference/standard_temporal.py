"""Preserve the submitted standard CNN's packed FP32 and logits-only execution."""
import json
import numpy as np
import torch
import torch.nn.functional as F

from ..modeling.temporal_cnn import file_sha256
from ..progress import track
from ..storage import require_capacity
from .artifacts import passed_receipt,publishing_directory


def features(model,x,mask):
    # Keep the original live intermediates while cuDNN benchmarks later convolutions.
    raw=x
    x=F.relu(model.l1(model.a(x).transpose(1,2))).transpose(1,2)*mask
    first=x
    x=F.relu(model.l2(model.b(x).transpose(1,2))).transpose(1,2)*mask
    x=(x+model.context(x))*mask
    count=mask.sum(dim=2).clamp_min(1)
    mean=x.sum(dim=2)/count
    length=mask[:,0].sum(dim=1).clamp_min(1)
    position=torch.arange(x.shape[-1],device=x.device)[None,:]
    phase=torch.div(model.phase_count*position,length[:,None],rounding_mode='floor')
    masks=(phase[:,None]==torch.arange(model.phase_count,device=x.device)[None,:,None])&mask.bool()
    scores=model.phase_attention(x)
    scores=scores.masked_fill(~masks,torch.finfo(x.dtype).min)
    weights=scores.softmax(dim=2)*masks
    phase_mean=x@weights.transpose(1,2)
    phase_vector=phase_mean.transpose(1,2).reshape(len(x),-1)
    embedding=mean+model.pool_adapter(phase_vector)
    return embedding


def prepare(bank,roles,normalization,normalizer,root):
    output=root/'standard_temporal_input'
    identity=json.dumps(dict(keys=roles.axes['game_keys'].tolist(),colors=roles.axes['game_color'].tolist(),
        sources=bank.sequence.archive_sources,normalization_sha256=file_sha256(normalizer)),sort_keys=True)
    if passed_receipt(output):
        if json.loads((output/'receipt.json').read_bytes())['input_identity']!=identity:
            raise ValueError('Packed standard CNN input differs')
    else:
        require_capacity(root,int(bank.bounds[-1])*bank.width*4+256*1024**2)
        mean,std=(x.numpy() for x in normalization)
        with publishing_directory(output) as work:
            work.mkdir(parents=True)
            store=np.lib.format.open_memmap(work/'features.npy',mode='w+',dtype=np.float32,
                                           shape=(int(bank.bounds[-1]),bank.width))
            for i in track(range(len(roles.views)),desc=f'{roles.name} standard FP32 input',unit='game'):
                store[bank.bounds[i]:bank.bounds[i+1]]=(bank.read_game(i)-mean)/std
            store.flush();del store
            np.save(work/'bounds.npy',bank.bounds,allow_pickle=False)
            (work/'receipt.json').write_text(json.dumps(dict(passed=True,input_identity=identity,
                views=len(roles.views),positions=int(bank.bounds[-1]),dtype='float32'),indent=2)+'\n',encoding='utf8')
    return np.load(output/'features.npy',mmap_mode='r',allow_pickle=False),np.load(output/'bounds.npy',allow_pickle=False)


@torch.inference_mode()
def infer(models,packed,roles,device):
    store,bounds=packed
    outputs={name:[] for name in models}
    for start in track(range(0,len(roles.views),64),desc=f'{roles.name} standard CNN inference',unit='batch'):
        rows=np.arange(start,min(start+64,len(roles.views)))
        lengths=bounds[rows+1]-bounds[rows]
        x=np.zeros((len(rows),store.shape[1],int(lengths.max())),dtype=np.float32)
        mask=np.arange(x.shape[-1])[None,:]<lengths[:,None]
        for j,i in enumerate(rows):x[j,:,:lengths[j]]=store[bounds[i]:bounds[i+1]].T
        x=torch.from_numpy(x).to(device);mask=torch.from_numpy(mask[:,None]).to(device)
        for name,model in models.items():
            model.eval()
            outputs[name].append(model.head(features(model,x,mask)).cpu().numpy())
    axes=dict(game_indices=np.arange(len(roles.views)),game_keys=roles.axes['game_keys'],game_color=roles.axes['game_color'])
    return {name:dict(**axes,game_logits=np.concatenate(values)) for name,values in outputs.items()}


if __name__=='__main__':
    import argparse
    from pathlib import Path
    from .. import MODELS_DIR
    from ..modeling.assets import use_manifest
    from .workspace import use_run_directory,pool_directory
    from .pools import load_pool
    from .neural import _submitted_standard_models
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pool',required=True,choices=('pub2','priv2'))
    parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--features-dir',type=Path,required=True)
    parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--names',nargs='+',required=True)
    args=parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    configs=json.loads((MODELS_DIR/'neural/encoders.json').read_bytes())
    configs={name:configs[name] for name in args.names}
    with use_manifest(args.manifest),use_run_directory(args.run_dir):
        roles=load_pool(args.pool,args.features_dir)
        _submitted_standard_models(configs,roles,args.pool,pool_directory(args.features_dir,args.pool),
                                   args.features_dir,args.device,isolated=True)
