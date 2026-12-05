"""Rebuild and publish the two ordered conditional GRU source checkpoints."""
import argparse
import json
import os
from pathlib import Path

from filelock import FileLock
import numpy as np
import torch

from .. import PROJECT_ROOT
from ..features.index import file_sha256
from ..storage import require_capacity
from .asset_registries import FROZEN_POLICY
from .conditional_choice_inputs import source
from .conditional_choice_training import STEPS, SourceBank, model_config, normalizer, train_fold
from .portability import checked_record, project_path

ASSETS = ('conditional_choice_fold_0','conditional_choice_fold_1')
SCHEMA = 'frozen-conditional-gru-rebuild.v1'
OUTPUT = Path('models/retrained/frozen_library/published_gpu')


def _implementation(root):
    paths = ('training/conditional_choice_workflow.py','training/conditional_choice_training.py',
        'training/conditional_choice_inputs.py','inference/conditional_choice.py','modeling/conditional_choice.py')
    return {f'tools/{p}':file_sha256(project_path(f'tools/{p}',root=root)) for p in paths}


def _write(path, value):
    with path.open('x',encoding='utf8',newline='\n') as handle:
        handle.write(json.dumps(value,indent=2)+'\n');handle.flush();os.fsync(handle.fileno())


def _publish(out, name, checkpoint, pins, runtime, root):
    pending = out.with_suffix('.pending')
    pending.mkdir()
    weight = pending/'model.pt'
    with weight.open('xb') as handle:
        torch.save(checkpoint,handle);handle.flush();os.fsync(handle.fileno())
    model = dict(path=(out/weight.name).relative_to(root).as_posix(),sha256=file_sha256(weight))
    manifest = pending/'source_manifest.json'
    _write(manifest,dict(schema=SCHEMA,asset_name=name,data_origin=FROZEN_POLICY,fold=checkpoint['fold'],
        completed_steps=STEPS,source=pins,runtime=runtime,model=model,implementation=_implementation(root)))
    _write(pending/'receipt.json',dict(asset_name=name,passed=True,complete=True,acceptance_eligible=True,
        data_origin=FROZEN_POLICY,data_policy=FROZEN_POLICY,historical_feature_values_read=True,
        historical_checkpoints_loaded=False,historical_statistics_loaded=False,fresh_sgf_extraction=False,
        source_selection_verified=True,full_input_provenance_bound=True,completed_steps=STEPS,
        selected_checkpoint_step=STEPS,output_sha256=model['sha256'],
        source_manifest=(out/manifest.name).relative_to(root).as_posix(),source_manifest_sha256=file_sha256(manifest)))
    pending.rename(out)


def rebuild(targets=ASSETS, *, root=PROJECT_ROOT):
    from .registry import register
    root = Path(root).resolve()
    names = tuple(sorted(set(targets)))
    if not names or not set(names)<=set(ASSETS):
        raise ValueError('Select the original ordered conditional GRU folds')
    outputs = {name:project_path(OUTPUT/name,root=root,must_exist=False) for name in names}
    base = next(iter(outputs.values())).parent
    base.mkdir(parents=True,exist_ok=True)
    with FileLock(str(base/'conditional_choice.lock'),timeout=0):
        missing = [name for name,out in outputs.items() if not out.exists()]
        if missing:
            if not torch.cuda.is_available():
                raise RuntimeError('Conditional GRU requires the original CUDA FP32 route')
            if any(outputs[name].with_suffix('.pending').exists() for name in missing):
                raise FileExistsError('Existing partial conditional GRU publication preserved')
            require_capacity(root/'_features',64*2**20)
            raw,moves,ply,roles,pins = source(root=root,read_values=True)
            color,blocks,refs,queries,folds = roles
            device = 'cuda:0'
            torch.set_num_threads(2)
            torch.cuda.set_per_process_memory_fraction(.70,0)
            torch.backends.cuda.matmul.allow_tf32 = False
            bank = SourceBank(raw,moves,ply,color,device)
            for name in missing:
                fold = ASSETS.index(name)
                norm = normalizer(raw,moves,blocks[folds!=fold].ravel())
                torch.cuda.reset_peak_memory_stats(0)
                checkpoint = train_fold(bank,norm,refs,queries,folds,fold=fold)
                runtime = dict(device=device,precision='float32',gpu=torch.cuda.get_device_name(0),
                    torch=str(torch.__version__),cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),
                    matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,process_memory_fraction=.70,
                    peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(0))
                _publish(outputs[name],name,checkpoint,pins,runtime,root)
    for name in names:
        register(name,OUTPUT/name/'model.pt',OUTPUT/name/'receipt.json',root=root,data_policy=FROZEN_POLICY)


def audit(manifest, *, root=PROJECT_ROOT):
    spec = json.loads(manifest.read_bytes())
    name = spec['asset_name']
    out = root/OUTPUT/name
    runtime = spec['runtime']
    if (name not in ASSETS or manifest!=out/'source_manifest.json' or spec['schema']!=SCHEMA
            or spec['data_origin']!=FROZEN_POLICY or spec['fold']!=ASSETS.index(name)
            or spec['completed_steps']!=STEPS or spec['implementation']!=_implementation(root)
            or (runtime['device'],runtime['precision'],runtime['matmul_allow_tf32'],runtime['process_memory_fraction'])
            != ('cuda:0','float32',False,.70) or spec['source']!=source(root=root)):
        raise ValueError('Conditional GRU source publication, CUDA runtime or fold differs')
    model = checked_record(spec['model'],root=root)
    if model!=out/'model.pt':
        raise ValueError('Conditional GRU checkpoint lies outside its canonical publication')
    checkpoint = torch.load(model,map_location='cpu',weights_only=True)
    if (checkpoint['config']!=vars(model_config()) or checkpoint['sequence_mode']!='ordered'
            or checkpoint['fold']!=spec['fold'] or checkpoint['steps']!=STEPS):
        raise ValueError('Conditional GRU terminal state differs')
    for key in ('state_mean','state_sd','action_mean','action_sd'):
        values = checkpoint['normalizer'][key]
        if values.shape!=(384,) or values.dtype!=torch.float64 or not torch.isfinite(values).all():
            raise ValueError('Invalid conditional GRU newly fitted normalization')
    return dict(passed=True,schema=SCHEMA,data_origin=FROZEN_POLICY,asset_name=name,
        model_path=model.relative_to(root).as_posix(),completed_steps=STEPS)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--asset',action='append',choices=ASSETS)
    parser.add_argument('--execute',action='store_true')
    args=parser.parse_args()
    if args.execute:
        rebuild(args.asset or ASSETS)
    else:
        print(json.dumps(dict(source(),optimizer_steps_per_fold=STEPS,training_started=False),indent=2))


if __name__=='__main__':
    main()
