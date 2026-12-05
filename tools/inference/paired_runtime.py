"""Bind both original paired CPU branches to canonical primary feature sequences."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import numpy as np

from .. import PROJECT_ROOT,FEATURES_DIR
from ..modeling.assets import asset
from ..modeling.indexed_bank import IndexedPairedBank
from ..modeling.temporal_cnn import file_sha256
from ..progress import track,meter
from ..storage import require_capacity
from .artifacts import passed_receipt,publishing_directory
from .neural import _save_arrays
from .temporal_runtime import _command,_record
from .workspace import pool_directory


def encode(pool,roles,arms,*,features_dir=FEATURES_DIR):
    models={name:arm for name,arm in (('paired_same_profile','3k3k'),('paired_cross_profile','3k9d')) if arm in arms}
    root=pool_directory(features_dir,pool)
    norm3=asset('paired_3k_normalizer');norm9=asset('paired_9d_normalizer') if '3k9d' in arms else None
    bank=IndexedPairedBank(roles.views,norm3,norm9,features_dir,archive_pool=pool)
    try:
        sources={p:r.archive_sources for p,r in bank.raw.items()}
        identity=json.dumps(dict(sources=sources,keys=roles.axes['game_keys'].tolist(),colors=roles.axes['game_color'].tolist()),sort_keys=True)
        inputs=root/'cpu_paired_input'
        if passed_receipt(inputs):
            if json.loads((inputs/'receipt.json').read_bytes())['input_identity']!=identity:
                raise ValueError('Paired primary input cache differs')
        else:
            sizes=np.array([n for _,_,n in bank.raw[3].locations],np.int64);bounds=np.r_[0,sizes.cumsum()]
            shared=root/'cpu_reference_input'
            reuse=passed_receipt(shared)
            if reuse:
                contract=json.loads(json.loads((shared/'receipt.json').read_bytes())['input_identity'])
                if contract!=dict(sources=sources[3],keys=roles.axes['game_keys'].tolist(),colors=roles.axes['game_color'].tolist()):
                    raise ValueError('Shared CPU raw input has a different source')
                np.testing.assert_array_equal(np.load(shared/'bounds.npy'),bounds)
            require_capacity(root,int(bounds[-1])*768*2*(len(bank.raw)-int(reuse))+256*1024**2)
            with publishing_directory(inputs) as work:
                work.mkdir(parents=True)
                arrays={p:np.lib.format.open_memmap(work/f'features{p}.npy',mode='w+',dtype=np.float16,
                    shape=(int(bounds[-1]),768)) for p in bank.raw if not (reuse and p==3)}
                if reuse:arrays[3]=np.load(shared/'features.npy',mmap_mode='r')
                for i,key in track(enumerate(bank.keys),total=len(bank.keys),desc=f'{pool} paired CPU input',unit='game'):
                    a,turns,color=bank.raw[3].game(key)
                    if reuse:np.testing.assert_array_equal(arrays[3][bounds[i]:bounds[i+1]],a)
                    else:arrays[3][bounds[i]:bounds[i+1]]=a
                    if 9 in arrays:
                        b,other_turns,other_color=bank.raw[9].game(key)
                        if color!=other_color:raise ValueError('Paired profile colors differ')
                        np.testing.assert_array_equal(turns,other_turns)
                        arrays[9][bounds[i]:bounds[i+1]]=b
                for value in arrays.values():value.flush();value._mmap.close()
                if reuse:os.link(shared/'features.npy',work/'features3.npy')
                np.save(work/'bounds.npy',bounds,allow_pickle=False)
                _save_arrays(work/'axes.npz',game_keys=roles.axes['game_keys'],game_color=roles.axes['game_color'])
                (work/'receipt.json').write_text(json.dumps(dict(passed=True,input_identity=identity),indent=2)+'\n',encoding='utf8')
    finally:bank.close()
    spec=dict(pool=pool,raw={p:_record(inputs/f'features{p}.npy') for p in sources},bounds=_record(inputs/'bounds.npy'),
        axes=_record(inputs/'axes.npz'),normalizers={'3':_record(norm3)},models={},
        runtime_profile=_record(PROJECT_ROOT/'models/neural/reference_runtime.json'))
    if norm9 is not None:spec['normalizers']['9']=_record(norm9)
    for name,arm in models.items():
        profiles=(3,9) if arm=='3k9d' else (3,)
        spec['models'][name]=dict(arm=arm,checkpoint=_record(asset(name)),historical_feature_sources=json.dumps({p:{
            'source_indices':sources[p],'normalizer_sha256':file_sha256(norm3 if p==3 else norm9)} for p in profiles},sort_keys=True))
    spec['code']={p.name:file_sha256(p) for p in (Path(__file__),Path(__file__).with_name('paired_reference.py'),
        PROJECT_ROOT/'tools/modeling/paired_cnn.py',Path(__file__).with_name('temporal_reference.py'))}
    spec['input_identity']=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()
    output=root/'cpu_paired'
    if passed_receipt(output):
        if json.loads((output/'receipt.json').read_bytes())['input_identity']!=spec['input_identity']:
            raise ValueError('Preserve paired output with changed inputs')
    else:
        command,posix=_command();command[-1]='tools.inference.paired_reference'
        with publishing_directory(output) as work:
            spec['output']=work.relative_to(PROJECT_ROOT).as_posix();request=work.parent/'request.json'
            request.write_text(json.dumps(spec,indent=2)+'\n',encoding='utf8')
            argv=command+['--request',posix(request)]
            with subprocess.Popen(argv,cwd=PROJECT_ROOT,stdout=subprocess.PIPE,text=True) as process,meter(
                    desc=f'{pool} original paired inference',unit='model',total=len(models)) as bar:
                for line in process.stdout:
                    event=json.loads(line)
                    if bar is not None:bar.update()
                    else:print(pool+': completed '+event['model'],flush=True)
                if process.wait():raise subprocess.CalledProcessError(process.returncode,argv)
            request.rename(work/'request.json')
    outputs={}
    for name in models:
        source=output/(name+'.npz');target=root/source.name
        if target.exists():
            if file_sha256(source)!=file_sha256(target):raise ValueError('Preserve existing paired output: '+str(target))
        else:os.link(source,target)
        outputs[name]=target
    return outputs
