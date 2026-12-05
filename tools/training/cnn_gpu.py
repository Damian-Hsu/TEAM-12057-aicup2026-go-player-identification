"""Run the source CNN recipe on CUDA and record the actual training runtime."""
import argparse
import json
from pathlib import Path

import torch

from .cnn import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--max-steps', type=int)
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--purpose', choices=('acceptance', 'archive-control', 'frozen-library'), default='frozen-library')
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA training requested; no available GPU')
    torch.cuda.reset_peak_memory_stats()
    result = run(args.config, args.out, 'cuda', args.max_steps, args.resume, purpose=args.purpose)
    torch.cuda.synchronize()
    runtime = dict(device='cuda', gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
        cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
        matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32, cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
        cudnn_benchmark=torch.backends.cudnn.benchmark, torch_threads=torch.get_num_threads(),
        precision='float32', autocast=False, peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        peak_reserved_bytes=torch.cuda.max_memory_reserved(), completed_steps=result['completed_steps'])
    report = args.out / f"gpu_runtime_{result['completed_steps']:06d}.json"
    with report.open('x', encoding='utf8', newline='\n') as handle:
        handle.write(json.dumps(runtime, indent=2) + '\n')
    print(json.dumps(dict(result=result, runtime=runtime), indent=2))


if __name__ == '__main__':
    main()
