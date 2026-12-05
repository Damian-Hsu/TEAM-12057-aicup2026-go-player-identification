"""Keep the original CPU gallery and GPU native-pair relation channels separate."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from contextlib import closing
import numpy as np

from .. import FEATURES_DIR,PROJECT_ROOT
from ..modeling.assets import asset
from ..modeling.indexed_bank import IndexedRelationBank
from ..modeling.temporal_cnn import file_sha256
from ..progress import track,meter
from .artifacts import passed_receipt,publishing_directory
from .neural import _save_arrays
from .temporal_runtime import _record,_command
from .workspace import pool_directory


def encode(pool,roles,*,features_dir=FEATURES_DIR,native=False):
    root=pool_directory(features_dir,pool);raw=root/'cpu_paired_input'
    if not passed_receipt(raw):raise FileNotFoundError('Run the canonical paired input stage first: '+str(raw))
    paired_identity=json.loads((raw/'receipt.json').read_bytes())['input_identity']
    inputs=root/'relation_input'
    with closing(IndexedRelationBank('humansl_3k',roles.views,features_dir,archive_pool=pool)) as bank:
        sources=bank.archive_sources
        expected=json.dumps(dict(paired_input_identity=paired_identity,source_indices=sources),sort_keys=True)
        if passed_receipt(inputs):
            if json.loads((inputs/'receipt.json').read_bytes())['input_identity']!=expected:raise ValueError('Relation input provenance differs')
        else:
            bounds=np.load(raw/'bounds.npy',allow_pickle=False)
            with publishing_directory(inputs) as work:
                work.mkdir(parents=True);turns=np.empty(int(bounds[-1]),np.int32)
                for i,view in track(enumerate(roles.views),total=len(roles.views),desc=f'{pool} relation turn axes',unit='game'):
                    value=bank.get([view],['turns'])[0]['turns']
                    if len(value)!=bounds[i+1]-bounds[i]:raise ValueError('Relation raw/turn lengths differ')
                    turns[bounds[i]:bounds[i+1]]=value
                np.save(work/'turns.npy',turns,allow_pickle=False)
                _save_arrays(work/'axes.npz',**{k:roles.axes[k] for k in ('game_keys','game_color','reference_rows','question_game_rows','candidates','question_ids','num_games')})
                (work/'receipt.json').write_text(json.dumps(dict(passed=True,input_identity=expected),indent=2)+'\n',encoding='utf8')
    names={'relation_auxiliary_native':'relation_auxiliary'} if native else {n:n for n in ('relation_main','relation_auxiliary')}
    spec=dict(pool=pool,native=native,raw=_record(raw/'features3.npy'),bounds=_record(raw/'bounds.npy'),
        ply=_record(inputs/'turns.npy'),axes=_record(inputs/'axes.npz'),historical_feature_sources=sources,
        runtime_profile=_record(PROJECT_ROOT/'models/neural/reference_runtime.json'),models={})
    for name,source in names.items():spec['models'][name]=dict(checkpoint=_record(asset(source)),normalizer=_record(asset(source+'_normalizer')))
    spec['code']={p.name:file_sha256(p) for p in (Path(__file__),Path(__file__).with_name('relation_reference.py'),PROJECT_ROOT/'tools/modeling/relation.py')}
    spec['input_identity']=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()
    output=root/('native_relations' if native else 'cpu_relations')
    if passed_receipt(output):
        if json.loads((output/'receipt.json').read_bytes())['input_identity']!=spec['input_identity']:raise ValueError('Preserve changed relation outputs')
    else:
        command=[sys.executable,'-u','-m','tools.inference.relation_reference']
        posix=lambda p:str(p)
        if not native:
            command,posix=_command();command[-1]='tools.inference.relation_reference'
        with publishing_directory(output) as work:
            spec['output']=work.relative_to(PROJECT_ROOT).as_posix();request=work.parent/'request.json'
            request.write_text(json.dumps(spec,indent=2)+'\n',encoding='utf8')
            argv=command+['--request',posix(request)]
            with subprocess.Popen(argv,cwd=PROJECT_ROOT,stdout=subprocess.PIPE,text=True) as process,meter(
                    desc=f'{pool} original relation inference',unit='model',total=len(names)) as bar:
                for line in process.stdout:
                    event=json.loads(line)
                    if bar is not None:bar.update()
                    else:print(pool+': completed '+event['model'],flush=True)
                if process.wait():raise subprocess.CalledProcessError(process.returncode,argv)
            request.rename(work/'request.json')
    results={}
    for name in names:
        target=root/name;target.mkdir(exist_ok=True)
        for source in (output/name).iterdir():
            dest=target/source.name
            if dest.exists():
                if file_sha256(dest)!=file_sha256(source):raise ValueError('Preserve existing relation file: '+str(dest))
            else:os.link(source,dest)
        results[name]=target/'scores.npz'
    return results
