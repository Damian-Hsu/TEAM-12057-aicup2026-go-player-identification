"""Regenerate source embeddings on CUDA and publish fitted population priors."""
from contextlib import contextmanager
import json
import os
from pathlib import Path

from filelock import FileLock
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from .. import PROJECT_ROOT
from ..features.index import file_sha256
from ..modeling.frozen_human_source_bank import FrozenHumanSourceBank
from ..modeling.temporal_cnn import build_model, load_checkpoint, load_normalization
from ..storage import require_capacity
from .acceptance import validate_record
from .asset_registries import FROZEN_POLICY, read_records, registry_path
from .portability import checked_record, project_path
from .source_rank_covariances import fit, source_roles

ASSETS = ('source_color_covariance','source_rank_covariances')
SCHEMA = 'frozen-source-rank-priors.v1'
OUTPUT = Path('models/retrained/frozen_library/source_rank_priors')
PARENT = 'temporal_deep50'
CONFIG = 'models/training/temporal_deep50.json'
BANK = 'models/training/deep50_frozen_library.json'


def _parent(root):
    records = read_records(registry_path(FROZEN_POLICY,root=root))
    if PARENT not in records:
        raise LookupError('Publish the rebuilt Deep50 CUDA terminal model before fitting its source priors')
    record = records[PARENT]
    proof = validate_record(PARENT,record,root=root,data_policy=FROZEN_POLICY)
    if (proof['data_origin'] != FROZEN_POLICY or proof['selected_checkpoint_step'] != 36075
            or proof['completed_steps'] != 36075):
        raise ValueError('Source priors require the rebuilt Deep50 terminal checkpoint')
    return record


def axes(bank_path, root):
    spec = json.loads(bank_path.read_bytes())
    roster = checked_record(spec['roster'],root=root)
    frame = pd.read_parquet(roster).iloc[:54000]
    owner, rank, color = (frame[key].to_numpy() for key in ('class_index','rank','color'))
    role = frame.role.replace({'holdout':'validation'}).to_numpy()
    source_roles(owner,role,rank,color)
    if (not np.array_equal(frame.row,np.arange(54000)) or frame.turns.map(len).sum()!=5998616
            or not frame.groupby('class_index').player_id.nunique().eq(1).all()):
        raise ValueError('Source prior roster identity or move coverage differs')
    return (owner, role, rank, color), frame


@contextmanager
def sources(root):
    parent = _parent(root)
    path = project_path(BANK,root=root)
    roles,frame = axes(path,root)
    config = project_path(CONFIG,root=root)
    with FrozenHumanSourceBank(path,root=root) as bank:
        if (not np.array_equal(bank.layout['labels'][:54000],roles[0]) or int(bank.bounds[54000])!=5998616
                or not np.array_equal(bank.game_keys[:54000],frame.sgf_sha256)
                or not np.array_equal(bank.game_color[:54000],roles[3])):
            raise ValueError('Source Deep50 base roster and primary feature bank differ')
        pins = dict(parent=parent, bank=bank.audit()['input_pins'], config_sha256=file_sha256(config),
            implementation={p:file_sha256(project_path(p,root=root)) for p in (
                'tools/training/source_rank_workflow.py','tools/training/source_rank_covariances.py','tools/modeling/rank_mixture.py')})
        yield bank, roles, config, pins


def packed_batch(bank, rows, normalization, device):
    lengths = np.diff(bank.bounds)[rows]
    data = np.zeros((len(rows),768,int(lengths.max())), dtype=np.float16)
    for i, (row, bound) in enumerate(zip(rows,lengths,strict=True)):
        data[i,:,:bound] = bank.read_game(int(row)).T
    mask = torch.from_numpy((np.arange(data.shape[-1])[None,:]<lengths[:,None])[:,None]).to(device)
    batch = torch.from_numpy(data).to(device).float()
    mean,std = normalization
    return ((batch-mean[None,:,None])/std[None,:,None]).masked_fill(~mask,0),mask


@torch.inference_mode()
def _embed(bank, model, normalization):
    values = np.empty((54000,256), dtype=np.float32)
    for start in range(0,54000,64):
        rows = np.arange(start,min(start+64,54000))
        batch,mask = packed_batch(bank,rows,normalization,'cuda')
        values[rows] = model.encode(batch,mask).cpu().numpy()
        if start%2048==0:
            print(f'Source rank embeddings {rows[-1]+1}/54000',flush=True)
    return values


def _write(path, payload):
    with path.open('x', encoding='utf8', newline='\n') as handle:
        handle.write(json.dumps(payload, indent=2)+'\n');handle.flush();os.fsync(handle.fileno())


def rebuild(*, root=PROJECT_ROOT):
    from .registry import register
    root = Path(root).resolve()
    out = project_path(OUTPUT,root=root,must_exist=False)
    pending = out.with_suffix('.pending')
    if not out.exists():
        if PARENT not in read_records(registry_path(FROZEN_POLICY,root=root)):
            raise LookupError('Publish the rebuilt Deep50 CUDA terminal model before fitting its source priors')
        if not torch.cuda.is_available():
            raise RuntimeError('Source prior embeddings require the original CUDA FP32 route')
        out.parent.mkdir(parents=True,exist_ok=True)
        with FileLock(str(out)+'.lock',timeout=0):
            if out.exists() or pending.exists():
                raise FileExistsError(out if out.exists() else pending)
            require_capacity(root/'_features',64*2**20)
            with sources(root) as (bank,roles,config,pins):
                torch.set_num_threads(2)
                torch.backends.cuda.matmul.allow_tf32 = False
                torch.backends.cudnn.allow_tf32 = False
                torch.backends.cudnn.benchmark = False
                model = build_model(json.loads(config.read_bytes())['model']).cuda().eval()
                load_checkpoint(model,project_path(pins['parent']['path'],root=root),pins['parent']['sha256'])
                normalization = load_normalization(bank.normalization_path,768,'cuda')
                embeddings = _embed(bank,model,normalization)
                with threadpool_limits(limits=2,user_api='blas'):
                    fitted = fit(embeddings, *roles)
            pending.mkdir()
            outputs = {}
            for name,arrays in zip(ASSETS,fitted,strict=True):
                with (pending/(name+'.npz')).open('xb') as handle:
                    np.savez_compressed(handle,**arrays);handle.flush();os.fsync(handle.fileno())
                outputs[name] = dict(path=(out/(name+'.npz')).relative_to(root).as_posix(),sha256=file_sha256(pending/(name+'.npz')))
            manifest = pending/'source_manifest.json'
            runtime = dict(device='cuda',precision='float32',batch_size=64,blas_threads=2,gpu=torch.cuda.get_device_name(),
                torch=str(torch.__version__),cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version())
            _write(manifest,dict(schema=SCHEMA,data_origin=FROZEN_POLICY,pins=pins,outputs=outputs,runtime=runtime))
            for name,output in outputs.items():
                _write(pending/(name+'.receipt.json'),dict(asset_name=name,passed=True,complete=True,acceptance_eligible=True,
                    data_origin=FROZEN_POLICY,data_policy=FROZEN_POLICY,historical_feature_values_read=True,
                    historical_statistics_loaded=False,historical_checkpoints_loaded=False,fresh_sgf_extraction=False,
                    source_selection_verified=True,full_input_provenance_bound=True,output_sha256=output['sha256'],
                    source_manifest=(out/manifest.name).relative_to(root).as_posix(),source_manifest_sha256=file_sha256(manifest)))
            pending.rename(out)
    for name in ASSETS:
        register(name,OUTPUT/(name+'.npz'),OUTPUT/(name+'.receipt.json'),root=root,data_policy=FROZEN_POLICY)
    return out


def audit(manifest, *, root=PROJECT_ROOT):
    path = root/OUTPUT/'source_manifest.json'
    spec = json.loads(manifest.read_bytes())
    runtime = spec['runtime']
    if (manifest != path or spec['schema'] != SCHEMA or spec['data_origin'] != FROZEN_POLICY
            or (runtime['device'],runtime['precision'],runtime['batch_size'],runtime['blas_threads'])!=('cuda','float32',64,2)
            or set(spec['outputs']) != set(ASSETS)):
        raise ValueError('Source rank publication policy or CUDA recipe differs')
    with sources(root) as (_,_,_,pins):
        if spec['pins'] != pins:
            raise ValueError('Source rank statistics are not bound to the current rebuilt Deep50 and source bank')
    for name,record in spec['outputs'].items():
        if checked_record(record,root=root)!=path.parent/(name+'.npz'):
            raise ValueError('Source rank statistics path differs')
    return dict(passed=True,schema=SCHEMA,data_origin=FROZEN_POLICY,outputs=spec['outputs'])
