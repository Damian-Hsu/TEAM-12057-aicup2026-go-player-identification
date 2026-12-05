"""Complete and publish the canonical source CNN recipes sequentially on one GPU."""
import argparse
import json
import subprocess
import sys

import psutil
from filelock import FileLock

from .. import PROJECT_ROOT
from .deep50_fast_train import FORMAL_RUN
SUPPORTED = {'temporal_balanced2000', 'temporal_residual1000', 'temporal_deep50'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets', nargs='+', choices=sorted(SUPPORTED), required=True)
    parser.add_argument('--wait-pid', type=int)
    parser.add_argument('--wait-created', type=float)
    args = parser.parse_args()
    if len(set(args.assets)) != len(args.assets):
        parser.error('Each source CNN must occur once')
    if (args.wait_pid is None) != (args.wait_created is None):
        parser.error('Both process identity fields are required when waiting for an active run')
    lock = PROJECT_ROOT / '_features/recovery/training_workflow/cnn_gpu_sequence.lock'
    lock.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(lock), timeout=0):
        if args.wait_pid is not None:
            try:
                process = psutil.Process(args.wait_pid)
                if abs(process.create_time() - args.wait_created) > .01:
                    raise RuntimeError('The active GPU process identity changed')
                cmd = process.cmdline()
                deep = args.assets[0]=='temporal_deep50'
                expected = FORMAL_RUN.as_posix() if deep else 'models/retrained/frozen_library/gpu/' + args.assets[0]
                trainer = 'tools.training.deep50_fast_train' if deep else 'tools.training.cnn_gpu'
                if trainer not in cmd or expected not in cmd:
                    raise RuntimeError('The process is not the expected owned GPU run')
                print(json.dumps(dict(waiting_for_gpu_run=args.assets[0], pid=process.pid)), flush=True)
                while process.is_running():
                    try:
                        process.wait(timeout=5)
                    except psutil.TimeoutExpired:
                        continue
                    break
            except psutil.NoSuchProcess:
                pass
        for name in args.assets:
            print(json.dumps(dict(starting_or_publishing=name, device='cuda')), flush=True)
            subprocess.run([sys.executable, '-X', 'utf8', '-m', 'tools.training.cnn_workflow',
                '--asset', name, '--execute'], cwd=PROJECT_ROOT, check=True)


if __name__ == '__main__':
    main()
