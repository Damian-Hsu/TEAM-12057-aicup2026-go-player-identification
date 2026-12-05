"""Opt into the mmap DataLoader in an isolated Deep50-family CUDA launch."""
import argparse
from contextlib import contextmanager
from functools import partial
import json
from pathlib import Path
import sys

from filelock import FileLock
import torch

from .. import PROJECT_ROOT
from ..features.index import file_sha256
from .deep50_dataloader import MmapHumanSourceBank
from .deep50_mmap import CACHE, SCHEMA, stage
from .portability import project_path

FORMAL_RUN = Path('models/retrained/frozen_library/gpu_dataloader/temporal_deep50')
RETIRED_RUN = Path('models/retrained/frozen_library/gpu/temporal_deep50')


@contextmanager
def _reader(config, start, stop, workers):
    # The active trainer's implementation and checkpoint-pinned files stay intact.
    from ..modeling import frozen_human_source_bank
    from . import cnn_derived
    original = frozen_human_source_bank.FrozenHumanSourceBank
    derived = cnn_derived.FrozenHumanSourceBank
    factory = partial(MmapHumanSourceBank,config=config,start=start,stop=stop,workers=workers)
    frozen_human_source_bank.FrozenHumanSourceBank = cnn_derived.FrozenHumanSourceBank = factory
    try:
        yield cnn_derived
    finally:
        frozen_human_source_bank.FrozenHumanSourceBank = original
        cnn_derived.FrozenHumanSourceBank = derived


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',required=True)
    parser.add_argument('--out',required=True)
    parser.add_argument('--resume')
    parser.add_argument('--max-steps',type=int)
    parser.add_argument('--workers',default=2,type=int,choices=(0,2,4))
    parser.add_argument('--execute',action='store_true')
    args = parser.parse_args(argv)
    config = project_path(args.config)
    settings = json.loads(config.read_bytes())
    asset = settings['model_id']
    from . import cnn_derived, cnn_gpu
    if asset not in cnn_derived.SUPPORTED|{'temporal_deep50'}:
        raise ValueError('Deep50 mmap supports only the original Deep50 source family')
    out = project_path(args.out,must_exist=False)
    out.relative_to(PROJECT_ROOT/'models/retrained/frozen_library')
    if asset=='temporal_deep50':
        if args.resume:
            raise ValueError('Deep50 starts from step 0; previous run and probe checkpoints are retired')
        if out==PROJECT_ROOT/RETIRED_RUN:
            raise ValueError('The previous Deep50 output directory is retired')
        if out==PROJECT_ROOT/FORMAL_RUN and (args.max_steps is not None
                or config!=PROJECT_ROOT/'models/training/temporal_deep50_gpu.json'):
            raise ValueError('The formal Deep50 run requires the complete canonical recipe')
    checkpoint = project_path(args.resume) if args.resume else None
    if checkpoint is not None and checkpoint.parent != out:
        raise ValueError('Continue the same output directory to preserve epoch and checkpoint history')
    if checkpoint is None and out.exists():
        raise FileExistsError(out)
    start = 0
    if checkpoint is not None:
        saved = torch.load(checkpoint,weights_only=True,map_location='cpu')
        if saved['config_sha256'] != file_sha256(config):
            raise ValueError('Original checkpoint configuration differs')
        start = saved['steps']
    stop = settings['training']['stop_step']
    if args.max_steps is not None:
        stop = min(stop,args.max_steps)
    if start>=stop:
        raise ValueError('Prefetch endpoint must exceed the saved step')
    receipt_path = project_path(Path(CACHE)/'receipt.json',must_exist=False)
    if args.execute and not torch.cuda.is_available():
        raise RuntimeError('Deep50 fast training requires an available CUDA device')
    if args.execute and not receipt_path.exists():
        stage(execute=True)
    source = json.loads(receipt_path.read_bytes())
    if source['schema']!=SCHEMA or source['bitwise_views']!=source['games']:
        raise ValueError('Complete primary-index FP16 mmap staging is required')
    if checkpoint is not None and any(saved['input_pins'].get(key)!=value for key,value in source['input_pins'].items()):
        raise ValueError('Staged Deep50 source pins differ from the checkpoint')
    if not args.execute:
        print(json.dumps(dict(asset=asset,start=start,stop=stop,workers=args.workers,training_started=False,
            staged_file_sha256=source['file_sha256'])))
        return
    with FileLock(str(out)+'.dataloader.lock',timeout=0), _reader(settings,start,stop,args.workers):
        forwarded = ['--config',args.config,'--out',args.out]
        if args.resume:
            forwarded += ['--resume',args.resume]
        if args.max_steps is not None:
            forwarded += ['--max-steps',str(args.max_steps)]
        if asset in cnn_derived.SUPPORTED:
            cnn_derived.main([*forwarded,'--execute'])
        else:
            original = sys.argv
            sys.argv = [original[0],*forwarded,'--purpose','frozen-library']
            try:
                cnn_gpu.main()
            finally:
                sys.argv = original


if __name__=='__main__':
    main()
