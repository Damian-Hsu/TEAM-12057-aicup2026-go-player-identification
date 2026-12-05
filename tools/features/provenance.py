"""Bind newly computed feature shards to raw SGFs, packets and frozen dependencies."""
import hashlib
import json
from pathlib import Path,PureWindowsPath
import re
import sys
import uuid

import numpy as np

from .. import PROJECT_ROOT
from ..preprocessing.official import load_sgfs
from .index import file_sha256
from .official_raw import check_scope

SCHEMA='raw-sgf-feature-extraction.v1'
TABLE='fresh_feature_shards'
CORE=('provenance.py','index.py','extract.py','dispatch.py','worker.py','packets.py','recipes.py','katago.py',
      'standard_official_jobs.py','human_official_jobs.py','official_raw.py')
CODE_REFERENCES=tuple('tools/features/'+name for name in CORE)+(
    'tools/__init__.py','tools/features/__init__.py','tools/preprocessing/official.py')


def canonical(value):
    return json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=True)


def packet_sha256(packet):
    """Fingerprint the arrays actually forwarded, independently of ZIP packaging."""
    packet.check()
    digest=hashlib.sha256(packet.encoder.encode())
    for name in ('x_bits','globals','indices','turns','offsets','game_id','color'):
        value=np.ascontiguousarray(getattr(packet,name))
        digest.update(canonical([name,value.dtype.str,list(value.shape)]).encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


def code_pins(root=PROJECT_ROOT):
    root=Path(root).resolve()
    paths=[root/reference for reference in CODE_REFERENCES]
    paths+=sorted((root/'tools/features/third_party').rglob('*.py'))
    return {p.relative_to(root).as_posix():file_sha256(p) for p in paths}


def model_contract(name,net):
    from .recipes import EXTRACTORS
    spec=EXTRACTORS[name]
    return dict(weights_sha256=file_sha256(spec.checkpoint()),config_sha256=spec.config_sha256,
        profile=spec.profile,forward_precision=net.precision)


def required_batch(spec):
    return spec.compile_batch or spec.repeat_last_batch or (32 if spec.network=='humansl' else None)


def require_forward_settings(spec, environment):
    if required_batch(spec) is not None and environment['batch_positions'] != required_batch(spec):
        raise ValueError('Fresh extraction forward batch differs from the required recipe')
    if spec.fixed_benchmark is not None and environment['cudnn_benchmark'] != int(spec.fixed_benchmark):
        raise ValueError('Fresh fixed-batch extraction used the wrong cuDNN benchmark setting')
    if spec.fixed_benchmark and environment.get('cudnn_enabled') is not True:
        raise ValueError('Fresh fixed-batch extraction requires cuDNN enabled')
    if spec.repeat_last_batch is not None and environment.get('physical_forward_batch_sizes') != [
            spec.repeat_last_batch for _ in environment['forward_batch_sizes']]:
        raise ValueError('Fresh extraction did not preserve the repeat-last padded batch shape')
    if spec.replay_positions is not None and environment.get('physical_forward_batch_sizes') != environment['forward_batch_sizes']:
        raise ValueError('Fresh official HumanSL extraction requires its unpadded batch tail')
    if spec.policy_benchmark is not None and (environment.get('tf32_matmul') is not False
                                               or environment.get('tf32_cudnn') is not False
                                               or environment.get('torch_threads') != 2):
        raise ValueError('Fresh official 9D policy extraction requires TF32 disabled and two Torch threads')


def forward_packet(net,packet,batch_positions,*,repeat_last=False):
    if batch_positions<1:
        raise ValueError('Forward batch size must be positive')
    values=[];sizes=[]
    for start in range(0,len(packet.indices),batch_positions):
        stop=min(start+batch_positions,len(packet.indices))
        size = stop-start
        arrays = (packet.spatial(start,stop),packet.globals[start:stop],packet.indices[start:stop])
        if repeat_last and size < batch_positions:
            pad = batch_positions-size
            arrays = tuple(np.concatenate((value, np.repeat(value[-1:], pad, axis=0))) for value in arrays)
        values.append(net.forward(*arrays)[:size])
        sizes.append(size)
    return np.concatenate(values),sizes


def forward_environment(batch_positions,sizes):
    import torch
    from . import katago
    return dict(katago.environment(),batch_positions=batch_positions,forward_batch_sizes=list(sizes),
        numpy=np.__version__,triton=getattr(sys.modules.get('triton'),'__version__',None),
        cudnn_enabled=bool(torch.backends.cudnn.enabled),
        tf32_matmul=bool(torch.backends.cuda.matmul.allow_tf32),tf32_cudnn=bool(torch.backends.cudnn.allow_tf32),
        deterministic_algorithms=bool(torch.are_deterministic_algorithms_enabled()),
        torch_threads=int(torch.get_num_threads()),float32_matmul_precision=torch.get_float32_matmul_precision())


def worker_evidence(packet,nets,outputs,environments,*,root=PROJECT_ROOT,loaded_code=None,loaded_contracts=None):
    """Capture the loaded extractor contracts and in-memory packet fingerprint."""
    contracts=loaded_contracts or {name:model_contract(name,net) for name,net in nets.items()}
    return dict(input_sha256=packet_sha256(packet),code_sha256=loaded_code or code_pins(root),
        extractors=contracts,outputs=outputs,environments=environments)


class RawSourceContext:
    """Snapshot one run's raw files once; receipts never promote existing shards."""
    def __init__(self,views,*,root=PROJECT_ROOT):
        self.root=Path(root).resolve();self.run_id=uuid.uuid4().hex
        self.code=code_pins(self.root)
        self.sgfs=load_sgfs(self.root,views)
        self.sources={};self.views={}
        for view in views:
            path=(self.root/view.source_file).resolve();relative=path.relative_to(self.root).as_posix()
            if any(path.is_relative_to(self.root/area) for area in ('_features/audits','_scripts','_logs')):
                raise ValueError('Fresh raw sources cannot be private diagnostic outputs')
            if relative not in self.sources:
                self.sources[relative]=dict(sha256=file_sha256(path),bytes=path.stat().st_size)
            text=self.sgfs[(view.source_file,view.source_row,view.source_col)]
            raw=hashlib.sha256(text.encode()).hexdigest()
            stripped=hashlib.sha256(re.sub(r'HD\[\d+\]','',text,count=1).encode()).hexdigest()
            if view.sgf_sha256 not in (raw,stripped):
                raise ValueError('Raw SGF differs from its registered hash scopes')
            record=dict(game_id=int(view.game_id),color=view.color,raw_sgf_sha256=raw,
                registered_sgf_sha256=view.sgf_sha256,source_file=relative,
                source_row=int(view.source_row),source_col=view.source_col)
            key=(int(view.game_id),view.color)
            if key in self.views and self.views[key]!=record:
                raise ValueError('One feature view has inconsistent raw identities')
            self.views[key]=record

    def receipt(self,name,packet,output_sha256,environment,worker,*,route,rows=None):
        from .recipes import EXTRACTORS
        spec=EXTRACTORS[name]
        check_scope((name,), route.dataset, route.pool, True)
        expected=dict(weights_sha256=file_sha256(spec.checkpoint()),config_sha256=spec.config_sha256,
            profile=spec.profile,forward_precision=spec.precision)
        inputs=packet_sha256(packet)
        if (worker.get('input_sha256')!=inputs or worker.get('code_sha256')!=self.code
                or worker.get('extractors',{}).get(name)!=expected or spec.encoder!=packet.encoder
                or worker.get('outputs',{}).get(name)!=output_sha256
                or worker.get('environments',{}).get(name)!=environment):
            raise ValueError('Worker evidence differs from the raw packet, extractor or code')
        if type(environment.get('batch_positions')) is not int or environment['batch_positions']<1:
            raise ValueError('Actual forward batch size is required for fresh provenance')
        require_forward_settings(spec, environment)
        checkpoint=spec.checkpoint().resolve();checkpoint.relative_to(self.root)
        views=[]
        for game,color,start,stop in zip(packet.game_id,packet.color,packet.offsets[:-1],packet.offsets[1:],strict=True):
            record=dict(self.views[(int(game),str(color))],row_start=int(start),n_rows=int(stop-start),
                turns_sha256=hashlib.sha256(np.asarray(packet.turns[start:stop],dtype='<i4').tobytes()).hexdigest())
            views.append(record)
        packet_views=views
        if rows is not None:
            selected={(row.game_id,row.color) for row in rows}
            views=[view for view in packet_views if (view['game_id'],view['color']) in selected]
        return dict(schema=SCHEMA,origin='raw_sgf_project',run_id=self.run_id,complete=True,
            historical_feature_values_read=False,historical_team_weights_read=False,
            replay_rebuilt_from_raw=True,input_sha256=inputs,output_sha256=output_sha256,
            extractor=dict(name=name,**expected,checkpoint=checkpoint.relative_to(self.root).as_posix(),
                encoder=spec.encoder,storage=spec.storage),route=dict(dataset=route.dataset,pool=route.pool),
            raw_sources={key:self.sources[key] for key in sorted({v['source_file'] for v in packet_views})},
            views=views,packet_views=packet_views,environment=environment,code_sha256=self.code,worker=worker)


def validate_for_commit(db,extractor_id,rows,output_sha256,receipt):
    if (receipt.get('schema')!=SCHEMA or receipt.get('origin')!='raw_sgf_project'
            or receipt.get('complete') is not True or receipt.get('replay_rebuilt_from_raw') is not True
            or receipt.get('historical_feature_values_read') is not False
            or receipt.get('historical_team_weights_read') is not False
            or receipt.get('output_sha256')!=output_sha256):
        raise ValueError('Missing completed raw-SGF extraction provenance')
    spec=receipt['extractor']
    witness=receipt['worker']
    expected={key:spec[key] for key in ('weights_sha256','config_sha256','profile','forward_precision')}
    if (witness.get('input_sha256')!=receipt['input_sha256']
            or witness.get('code_sha256')!=receipt['code_sha256']
            or witness.get('extractors',{}).get(spec['name'])!=expected
            or witness.get('outputs',{}).get(spec['name'])!=output_sha256
            or witness.get('environments',{}).get(spec['name'])!=receipt['environment']):
        raise ValueError('Persisted worker witness differs from its fresh extraction receipt')
    actual=db.execute('SELECT name,profile,weights_sha256,config_sha256 FROM extractors WHERE extractor_id=?',(extractor_id,)).fetchone()
    if actual is None or tuple(actual)!=(spec['name'],spec['profile'],spec['weights_sha256'],spec['config_sha256']):
        raise ValueError('Fresh receipt extractor differs from the primary index')
    for digest in [receipt['input_sha256'],receipt['output_sha256'],*receipt['code_sha256'].values()]:
        if not re.fullmatch('[0-9a-f]{64}',digest):
            raise ValueError('Invalid fresh extraction SHA')
    if not receipt['code_sha256'] or not receipt['raw_sources']:
        raise ValueError('Fresh extraction needs raw files and implementation pins')
    if (not re.fullmatch('[0-9a-f]{32}',receipt['run_id'])
            or not {'gpu','torch','cuda','cudnn','cudnn_benchmark','batch_positions'}<=set(receipt['environment'])):
        raise ValueError('Fresh extraction runtime or run identity is incomplete')
    batches=receipt['environment'].get('forward_batch_sizes',[])
    if (not batches or any(type(n) is not int or n<1 or n>receipt['environment']['batch_positions'] for n in batches)
            or sum(batches)!=sum(v['n_rows'] for v in receipt['packet_views'])):
        raise ValueError('Actual forward calls do not cover the packet')
    indexed={(v['game_id'],v['color']):v for v in receipt['views']}
    packet_views={(v['game_id'],v['color']):v for v in receipt['packet_views']}
    if len(indexed)!=len(receipt['views']) or len(packet_views)!=len(receipt['packet_views']):
        raise ValueError('Duplicate packet view identity')
    if len(rows)!=len(indexed) or any(packet_views.get(key)!=view for key,view in indexed.items()):
        raise ValueError('Fresh receipt must describe exactly the indexed subset of its packet')
    for view in packet_views.values():
        if (view['source_file'] not in receipt['raw_sources'] or view['n_rows']<1
                or any(not re.fullmatch('[0-9a-f]{64}',view[key]) for key in
                    ('raw_sgf_sha256','registered_sgf_sha256','turns_sha256'))):
            raise ValueError('Fresh receipt raw source or turn binding is incomplete')
    for row in rows:
        view=indexed.get((row.game_id,row.color))
        if view is None or (view['row_start'],view['n_rows'])!=(row.row_start,row.n_rows):
            raise ValueError('Fresh receipt feature intervals differ')
        raw=db.execute('SELECT sgf_sha256,source_file,source_row,source_col FROM games WHERE game_id=?',(row.game_id,)).fetchone()
        if (raw is None or raw[0]!=view['registered_sgf_sha256']
                or str(raw[1]).replace('\\','/')!=view['source_file']
                or tuple(raw[2:])!=(view['source_row'],view['source_col'])):
            raise ValueError('Fresh receipt raw identity differs from the primary index')
    route=receipt['route'];expected=(route['dataset'],route['pool'])
    for game,color in packet_views:
        scopes=set(db.execute('SELECT DISTINCT dataset,pool FROM memberships WHERE game_id=? AND color=?',(game,color)))
        official={value for value in scopes if value[0]=='official'}
        if expected not in scopes or len(official)>1:
            raise ValueError('Fresh packet crosses its declared source pool')


def store(db,shard_id,receipt):
    """Called only inside commit_shard's existing transaction."""
    db.execute(f'CREATE TABLE IF NOT EXISTS {TABLE} (shard_id INTEGER PRIMARY KEY REFERENCES shards(shard_id) ON DELETE CASCADE, receipt_json TEXT NOT NULL, receipt_sha256 TEXT NOT NULL)')
    text=canonical(receipt)
    db.execute(f'INSERT INTO {TABLE} VALUES (?,?,?)',(shard_id,text,hashlib.sha256(text.encode()).hexdigest()))


def read(db,shard_id):
    if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",(TABLE,)).fetchone() is None:
        raise ValueError('Shard has no fresh raw-SGF extraction provenance')
    row=db.execute(f'SELECT receipt_json,receipt_sha256 FROM {TABLE} WHERE shard_id=?',(shard_id,)).fetchone()
    if row is None or hashlib.sha256(row[0].encode()).hexdigest()!=row[1]:
        raise ValueError('Shard has no valid fresh raw-SGF extraction provenance')
    value=json.loads(row[0])
    if value.get('schema')!=SCHEMA or value.get('origin')!='raw_sgf_project':
        raise ValueError('Historical shards are not fresh extraction inputs')
    return value


def validate_files(receipt,*,root=PROJECT_ROOT,cache=None):
    """Verify portable dependencies once per reader snapshot, with mutation checks."""
    root=Path(root).resolve();cache={} if cache is None else cache
    records={**receipt['code_sha256'],**{k:v['sha256'] for k,v in receipt['raw_sources'].items()},
        receipt['extractor']['checkpoint']:receipt['extractor']['weights_sha256']}
    required=set(CODE_REFERENCES)
    if not required<=set(receipt['code_sha256']):
        raise ValueError('Fresh extraction implementation pins are incomplete')
    for reference,digest in records.items():
        if Path(reference).is_absolute() or PureWindowsPath(reference).drive:
            raise ValueError('Fresh provenance references must be project-relative')
        path=(root/reference).resolve();path.relative_to(root)
        stat=path.stat();fingerprint=(stat.st_size,stat.st_mtime_ns,digest)
        if cache.get(path)!=fingerprint:
            if file_sha256(path)!=digest:
                raise ValueError('Fresh extraction dependency SHA differs: '+reference)
            cache[path]=fingerprint
    return True


def validate_indexed(index,shard_id,features_dir,*,root=PROJECT_ROOT,cache=None):
    """The reader gate: metadata, bytes, axes, recipe and source all remain bound."""
    from .recipes import EXTRACTORS
    from .index import FeatureRows
    from .shard_arrays import read_arrays
    root=Path(root).resolve();features_dir=Path(features_dir).resolve();features_dir.relative_to(root)
    receipt=read(index.db,shard_id)
    stored=index.db.execute('SELECT extractor_id,path,sha256 FROM shards WHERE shard_id=?',(shard_id,)).fetchone()
    if stored is None:
        raise ValueError('Fresh extraction has no indexed shard')
    extractor_id,relative,digest=stored
    rows=[FeatureRows(*row) for row in index.db.execute(
        'SELECT game_id,color,row_start,n_rows FROM features WHERE shard_id=? ORDER BY row_start',(shard_id,))]
    validate_for_commit(index.db,extractor_id,rows,digest,receipt)
    spec=EXTRACTORS[receipt['extractor']['name']]
    check_scope((spec.name,), receipt['route']['dataset'], receipt['route']['pool'], True)
    if (spec.config_sha256!=receipt['extractor']['config_sha256']
            or spec.storage!=receipt['extractor']['storage'] or spec.encoder!=receipt['extractor']['encoder']
            or spec.precision!=receipt['extractor']['forward_precision']
            or spec.checkpoint().resolve()!=(root/receipt['extractor']['checkpoint']).resolve()):
        raise ValueError('Fresh extraction recipe differs from the current declared recipe')
    require_forward_settings(spec, receipt['environment'])
    validate_files(receipt,root=root,cache=cache)
    path=(features_dir/relative).resolve();path.relative_to(features_dir)
    if file_sha256(path)!=digest:
        raise ValueError('Fresh extraction shard SHA differs')
    arrays=read_arrays(path,mmap_stored=True)
    if not {'offsets','game_id','color','turns',*spec.storage}<=set(arrays):
        raise ValueError('Fresh extraction shard lacks its declared blocks or axes')
    offsets=arrays['offsets']
    if (len(offsets)!=len(receipt['packet_views'])+1 or offsets[0]!=0 or offsets[-1]!=len(arrays['turns'])
            or len(arrays['game_id'])!=len(receipt['packet_views']) or len(arrays['color'])!=len(receipt['packet_views'])):
        raise ValueError('Fresh extraction shard packet axes differ')
    for i,view in enumerate(receipt['packet_views']):
        start,stop=map(int,offsets[i:i+2])
        if ((int(arrays['game_id'][i]),str(arrays['color'][i]),start,stop-start)
                !=(view['game_id'],view['color'],view['row_start'],view['n_rows'])
                or hashlib.sha256(np.asarray(arrays['turns'][start:stop],dtype='<i4').tobytes()).hexdigest()!=view['turns_sha256']):
            raise ValueError('Fresh extraction shard view or turns differ')
    for name,dtype in spec.storage.items():
        width=5 if name=='scalars5' else 384
        if arrays[name].shape!=(len(arrays['turns']),width) or arrays[name].dtype!=np.dtype(dtype):
            raise ValueError('Fresh extraction block precision or dimensions differ')
    return receipt
