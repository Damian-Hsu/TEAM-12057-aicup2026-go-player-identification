"""One progress bar for completed work in the interactive main process."""
from contextlib import contextmanager
from contextvars import ContextVar
from multiprocessing import current_process
import json
import os
import subprocess
import sys
import time


_active = ContextVar('progress_active', default=False)


def _enabled():
    interactive=sys.stderr.isatty() or 'ipykernel' in sys.modules
    return not _active.get() and current_process().name=='MainProcess' and interactive and not os.environ.get('GO_PLAYER_INFERENCE_WORKER')


@contextmanager
def meter(*, desc, unit, total):
    """Yield one throttled main-process tqdm bar, or None for workers, nested bars, and redirected output."""
    if not _enabled():
        yield None
        return
    from tqdm import tqdm
    token = _active.set(True)
    try:
        with tqdm(total=total,desc=desc,unit=unit,mininterval=1,file=sys.stderr) as bar:
            yield bar
    finally:
        _active.reset(token)


def track(items, *, desc, unit, total=None):
    """Yield items unchanged and advance the optional single progress bar after each item completes."""
    with meter(total=len(items) if total is None else total,desc=desc,unit=unit) as bar:
        for item in items:
            yield item
            if bar is not None:
                bar.update()


def run_training(argv, *, metrics, config, desc, **process_options):
    """Run a trainer subprocess and report completed optimizer steps from its metrics.

    ``argv`` and process_options are passed to subprocess; metrics/config are Paths
    to the JSONL progress file and training configuration, and desc labels the bar.
    Noninteractive execution uses subprocess.run(check=True). Interactive execution
    polls complete metrics lines at one-second intervals up to configured stop_step
    or total_steps. Child failures raise CalledProcessError. This wrapper writes no
    model state and does not change the trainer's batches, schedule or device.
    """
    if not _enabled():
        return subprocess.run(argv,check=True,**process_options)
    from tqdm import tqdm
    settings = json.loads(config.read_bytes())['training']
    steps = settings.get('stop_step',settings['total_steps'])
    with subprocess.Popen(argv,**process_options) as process, tqdm(total=steps,desc=desc,unit='step',
            mininterval=1,file=sys.stderr) as bar:
        offset = 0
        while True:
            running = process.poll() is None
            if metrics.is_file():
                with metrics.open('rb') as handle:
                    handle.seek(offset)
                    for line in handle:
                        if not line.endswith(b'\n'):
                            break
                        offset += len(line)
                        step = json.loads(line)['step']
                        bar.update(max(0,min(step,steps)-bar.n))
            if not running:
                break
            time.sleep(1)
        if process.returncode:
            raise subprocess.CalledProcessError(process.returncode,argv)
