"""Bridge primary feature shards to the original Linux CPU temporal readouts."""
import hashlib
import json
import os
from pathlib import Path
import subprocess

import numpy as np

from .. import PROJECT_ROOT,FEATURES_DIR
from ..modeling.assets import asset
from ..modeling.indexed_bank import IndexedFeatureBank
from ..modeling.temporal_cnn import file_sha256
from ..progress import track,meter
from ..storage import require_capacity
from .artifacts import passed_receipt,publishing_directory
from .workspace import pool_directory
from .neural import _save_arrays


def _record(path):
    return dict(path=Path(path).relative_to(PROJECT_ROOT).as_posix(),sha256=file_sha256(path))


def _command():
    runtime=FEATURES_DIR/'recovery/runtime'
    python=runtime/'linux_cpu/bin/python'
    if not (runtime/'linux_cpu/pyvenv.cfg').is_file():
        raise FileNotFoundError('Prepare the Linux CPU reference runtime described in README.md: '+str(python))
    root=('/mnt/'+PROJECT_ROOT.drive[0].lower()+'/'+('/'.join(PROJECT_ROOT.parts[1:]))) if os.name=='nt' else str(PROJECT_ROOT)
    posix=lambda p:root+'/'+Path(p).relative_to(PROJECT_ROOT).as_posix()
    prefix=['wsl.exe','--cd',root,'--exec'] if os.name=='nt' else []
    folder=runtime/'mkl_reference_dispatch';folder.mkdir(parents=True,exist_ok=True)
    library=folder/'libdispatch.so'
    source=Path(__file__).with_name('mkl_vendor_dispatch.s')
    pin=hashlib.sha256(source.read_bytes()).hexdigest()
    receipt=folder/'receipt.json'
    if receipt.exists():
        if json.loads(receipt.read_bytes())!=dict(source_sha256=pin,library_sha256=file_sha256(library)):
            raise ValueError('CPU dispatch runtime changed')
    else:
        subprocess.run(prefix+['as','--64','-o',posix(folder/'dispatch.o'),posix(source)],check=True,cwd=PROJECT_ROOT)
        subprocess.run(prefix+['ld','-shared','-o',posix(library),posix(folder/'dispatch.o')],check=True,cwd=PROJECT_ROOT)
        receipt.write_text(json.dumps(dict(source_sha256=pin,library_sha256=file_sha256(library)),indent=2)+'\n',encoding='utf8')
    env=['env','OPENBLAS_NUM_THREADS=2','OMP_NUM_THREADS=2','MKL_NUM_THREADS=2','LD_PRELOAD='+posix(library)]
    return prefix+env+[posix(python),'-u','-m','tools.inference.temporal_reference'],posix


def preflight():
    command,_=_command()
    result=subprocess.run(command+['--preflight'],cwd=PROJECT_ROOT,check=True,capture_output=True,text=True)
    info=json.loads(result.stdout)
    return {key:info[key] for key in ('python','torch','numpy','cpu_capability','profile_sha256','libraries','dispatch_active')}


def encode(pool,roles,configs,*,features_dir=FEATURES_DIR):
    models={name:c for name,c in configs.items() if c.get('submitted_inference',{}).get('device')=='cpu'}
    rank={name:c for name,c in configs.items() if 'rank_inference' in c}
    if not models and not rank:return {}
    root=pool_directory(features_dir,pool)
    with IndexedFeatureBank('humansl_3k',roles.views,features_dir,archive_pool=pool) as bank:
        sources=bank.sequence.archive_sources
        signature=json.dumps(dict(sources=sources,keys=roles.axes['game_keys'].tolist(),colors=roles.axes['game_color'].tolist()),sort_keys=True)
        inputs=root/'cpu_reference_input'
        if passed_receipt(inputs):
            if json.loads((inputs/'receipt.json').read_bytes())['input_identity']!=signature:
                raise ValueError('CPU reference feature cache differs')
        else:
            require_capacity(root,int(bank.bounds[-1])*768*2+512*1024**2)
            with publishing_directory(inputs) as work:
                work.mkdir(parents=True)
                raw=np.lib.format.open_memmap(work/'features.npy',mode='w+',dtype=np.float16,shape=(int(bank.bounds[-1]),768))
                for i in track(range(len(roles.views)),desc=f'{pool} CPU reference input',unit='game'):
                    raw[bank.bounds[i]:bank.bounds[i+1]]=bank.read_game(i)
                raw.flush();del raw
                np.save(work/'bounds.npy',bank.bounds,allow_pickle=False)
                keys=('game_keys','game_color','candidates','question_ids','num_games','reference_rows','question_game_rows')
                _save_arrays(work/'axes.npz',**{k:roles.axes[k] for k in keys})
                (work/'receipt.json').write_text(json.dumps(dict(passed=True,input_identity=signature),indent=2)+'\n',encoding='utf8')
    request=dict(pool=pool,features=_record(inputs/'features.npy'),bounds=_record(inputs/'bounds.npy'),
                 axes=_record(inputs/'axes.npz'),normalization=_record(asset('human_normalizer')),
                 runtime_profile=_record(PROJECT_ROOT/'models/neural/reference_runtime.json'),
                 historical_feature_sources=sources,models={})
    for name,cfg in models.items():
        request['models'][name]=dict(model=cfg['model'],checkpoint=_record(asset(cfg['checkpoint'])),
            family=cfg['family'],forward_contract=cfg['submitted_inference'],reference_blas_threads=cfg['reference_blas_threads'])
    for name,cfg in rank.items():
        if name in models:continue
        request['models'][name+'_rank']=dict(model=cfg['model'],checkpoint=_record(asset(cfg['checkpoint'])),
            family=cfg['family'],forward_contract=cfg['rank_inference'],rank_only=True)
    request['code']={p.name:file_sha256(p) for p in (Path(__file__),Path(__file__).with_name('temporal_reference.py'),
        PROJECT_ROOT/'tools/modeling/temporal_cnn.py',PROJECT_ROOT/'tools/modeling/reference_classifier.py')}
    request['input_identity']=hashlib.sha256(json.dumps(request,sort_keys=True).encode()).hexdigest()
    output=root/'cpu_reference'
    if passed_receipt(output):
        if json.loads((output/'receipt.json').read_bytes())['input_identity']!=request['input_identity']:
            raise ValueError('Preserve CPU readouts with changed inputs')
    else:
        command,posix=_command()
        with publishing_directory(output) as work:
            request['output']=work.relative_to(PROJECT_ROOT).as_posix()
            path=work.parent/'request.json'
            path.write_text(json.dumps(request,indent=2)+'\n',encoding='utf8')
            argv=command+['--request',posix(path)]
            with subprocess.Popen(argv,cwd=PROJECT_ROOT,stdout=subprocess.PIPE,text=True) as process, meter(
                    desc=f'{pool} original reference inference',unit='model',total=len(request['models'])) as bar:
                for line in process.stdout:
                    event=json.loads(line)
                    if bar is not None:bar.update()
                    else:print(pool+': completed '+event['model'],flush=True)
                if process.wait():raise subprocess.CalledProcessError(process.returncode,argv)
            path.rename(work/'request.json')
    outputs={}
    for name in request['models']:
        for source in output.glob(name+'*.npz'):
            dest=root/source.name
            if dest.exists():
                if file_sha256(dest)!=file_sha256(source):raise ValueError('Preserve existing CPU result: '+str(dest))
            else:os.link(source,dest)
        receipt=output/(name+'_scores.receipt.json')
        if receipt.exists() and not (root/receipt.name).exists():os.link(receipt,root/receipt.name)
        if name in models:outputs[name]=root/(name+'.npz')
    for name in rank:
        if name in models:
            source=root/(name+'.npz');target=root/(name+'_rank.npz')
            if target.exists():
                if file_sha256(source)!=file_sha256(target):raise ValueError('Native rank logits differ')
            else:os.link(source,target)
    return outputs


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preflight',action='store_true',required=True)
    parser.parse_args()
    print(json.dumps(preflight(),indent=2),flush=True)
