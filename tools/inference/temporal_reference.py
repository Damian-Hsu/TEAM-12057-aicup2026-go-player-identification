"""Run the submitted temporal reference classifiers in their pinned CPU runtime."""
import argparse
import ctypes
import hashlib
import json
import os
import sys
import platform
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .. import PROJECT_ROOT
from ..modeling.reference_classifier import enroll_logits, normalize_question_scores
from ..modeling.temporal_cnn import build_model, features, file_sha256, load_checkpoint
from .neural import _save_arrays


def runtime_info():
    profile=PROJECT_ROOT/'models/neural/reference_runtime.json'
    expected=json.loads(profile.read_bytes())
    actual=dict(python=platform.python_version(),platform=sys.platform,torch=str(torch.__version__),
                numpy=str(np.__version__),cpu_capability=torch.backends.cpu.get_cpu_capability())
    if any(actual[k]!=expected[k] for k in actual):raise RuntimeError('CPU reference runtime differs from reference_runtime.json')
    build=torch.__config__.show()
    if hashlib.sha256(build.encode()).hexdigest()!=expected['torch_build_sha256']:
        raise RuntimeError('CPU Torch numerical build differs')
    site=Path(torch.__file__).parent.parent
    libraries={name:file_sha256(site/name) for name in expected['libraries']}
    if libraries!=expected['libraries']:raise RuntimeError('CPU numerical library SHA differs')
    dispatch=ctypes.CDLL(None).mkl_serv_intel_cpu_true
    dispatch.restype=ctypes.c_int
    if dispatch()!=1:raise RuntimeError('Original MKL dispatch is not active')
    actual.update(build=build,libraries=libraries,profile_sha256=file_sha256(profile),dispatch_active=True)
    return actual


def run(request_path):
    request_path=Path(request_path)
    spec=json.loads(request_path.read_text(encoding='utf8'))
    runtime=runtime_info()
    def checked(record):
        path=PROJECT_ROOT/record['path']
        if file_sha256(path)!=record['sha256']:raise ValueError('CPU input identity changed: '+record['path'])
        return path
    raw=np.load(checked(spec['features']),mmap_mode='r',allow_pickle=False)
    bounds=np.load(checked(spec['bounds']),allow_pickle=False)
    with np.load(checked(spec['axes']),allow_pickle=False) as z:axes=dict(z)
    with np.load(checked(spec['normalization']),allow_pickle=False) as z:
        norm=tuple(torch.from_numpy(z[k]) for k in ('mean','std'))
    out=PROJECT_ROOT/spec['output']
    out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    report=dict(request_sha256=file_sha256(request_path),models={},pool=spec['pool'],
                runtime=dict(runtime,torch_threads=2,
                             ld_preload=os.environ.get('LD_PRELOAD'),
                             blas_threads=2),historical_logits_or_scores_loaded=False)
    report['input_identity']=spec.get('input_identity')
    report['source_code_sha256']={p.name:file_sha256(p) for p in (
        Path(__file__),PROJECT_ROOT/'tools/modeling/temporal_cnn.py',PROJECT_ROOT/'tools/modeling/reference_classifier.py')}
    with threadpool_limits(2):
        for name,item in spec['models'].items():
            target=out/(name+'.npz')
            if target.exists():raise FileExistsError(target)
            model=build_model(item['model']);checkpoint=checked(item['checkpoint'])
            load_checkpoint(model,checkpoint);model.eval();hs=[];ys=[]
            with torch.inference_mode():
                for start in range(0,len(bounds)-1,64):
                    rows=np.arange(start,min(start+64,len(bounds)-1));lengths=np.diff(bounds)[rows]
                    values=np.zeros((len(rows),768,int(lengths.max())),np.float32)
                    for j,row in enumerate(rows):values[j,:,:lengths[j]]=raw[bounds[row]:bounds[row+1]].T
                    mask=torch.from_numpy((np.arange(values.shape[-1])[None,:]<lengths[:,None])[:,None])
                    x=(torch.from_numpy(values)-norm[0][None,:,None])/norm[1][None,:,None]
                    h=features(model,x.masked_fill(~mask,0),mask)
                    hs.append(h.numpy());ys.append(model.logits(h).numpy())
            logits=np.concatenate(ys)
            _save_arrays(target,game_indices=np.arange(len(logits)),game_keys=axes['game_keys'],
                game_color=axes['game_color'],game_embeddings=np.concatenate(hs),game_logits=logits,
                checkpoint_sha256=np.asarray(item['checkpoint']['sha256']),
                normalization_sha256=np.asarray(spec['normalization']['sha256']),
                historical_feature_sources=np.asarray(spec['historical_feature_sources']),
                cnn_forward_contract=np.asarray(json.dumps(item['forward_contract'],sort_keys=True)))
            if item.get('rank_only'):
                report['models'][name]=dict(logits_sha256=file_sha256(target),games=len(logits),rank_only=True)
                print(json.dumps(dict(model=name,completed=True)),flush=True)
                continue
            limit=item.get('reference_blas_threads',2)
            with threadpool_limits(limit,user_api='blas'):
                fit=enroll_logits(logits,axes)
            score=out/(name+'_scores.npz')
            _save_arrays(score,raw_scores=fit['raw_question_scores'],scores=normalize_question_scores(fit['raw_question_scores'],item['family']),
                source_logits_sha256=np.asarray(file_sha256(target)),
                **{k:axes[k] for k in ('candidates','question_ids','num_games')})
            _save_arrays(out/(name+'_reference_head.npz'),**fit['head'],candidates=axes['candidates'],
                reference_rows=fit['head_reference_rows'],reference_colors=fit['head_reference_colors'])
            fit['receipt'].update(reference_blas_threads=limit,cpu_runtime=dict(report['runtime'],blas_threads=limit),
                                  source_request_sha256=report['request_sha256'])
            score.with_suffix('.receipt.json').write_text(json.dumps(fit['receipt'],indent=2)+'\n',encoding='utf8')
            report['models'][name]=dict(logits_sha256=file_sha256(target),scores_sha256=file_sha256(score),games=len(logits))
            print(json.dumps(dict(model=name,completed=True)),flush=True)
    report['passed']=True
    (out/'cpu_reference.receipt.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
    (out/'receipt.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--request',type=Path)
    parser.add_argument('--preflight',action='store_true')
    args=parser.parse_args()
    if args.preflight:print(json.dumps(runtime_info(),indent=2),flush=True)
    else:run(args.request)
