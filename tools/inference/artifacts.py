"""Publish completed producer directories atomically and preserve interrupted work."""
from contextlib import contextmanager
import json
from pathlib import Path
import tempfile
import time
import uuid
import gc
from filelock import FileLock


def passed_receipt(directory):
    try:
        value=json.loads((Path(directory)/'receipt.json').read_text(encoding='utf8'))
        return isinstance(value,dict) and value.get('passed') is True
    except (FileNotFoundError,ValueError):
        return False


def publish_completed_directory(work,target):
    """Release unreachable NPZ handles before Windows renames a completed tree."""
    work,target=Path(work).resolve(),Path(target).resolve()
    work.relative_to(target.parent)
    if not passed_receipt(work):raise RuntimeError('Producer did not write a passed receipt')
    if target.exists():raise FileExistsError('Output appeared during producer execution')
    for attempt in range(5):
        gc.collect()
        try:
            work.rename(target)
            return
        except PermissionError:
            if attempt==4:raise
            time.sleep(.1*2**attempt)


@contextmanager
def publishing_directory(output):
    """Only a directory with a passed receipt becomes the canonical output."""
    output=Path(output)
    if output.is_symlink():raise ValueError('Output directory must not be a symlink')
    target=output.resolve();parent=target.parent
    parent.mkdir(parents=True,exist_ok=True)
    with FileLock(str(parent/(target.name+'.lock')),timeout=0):
        if target.exists():
            if not target.is_dir():raise FileExistsError('Output exists and is not a directory')
            if passed_receipt(target):raise FileExistsError('Preserve completed producer output: '+str(target))
            archive=(parent/(target.name+'.incomplete-'+time.strftime('%Y%m%d_%H%M%S')+'-'+uuid.uuid4().hex[:8])).resolve()
            target.relative_to(parent);archive.relative_to(parent)
            target.rename(archive)
            print('Preserved interrupted output:',archive,flush=True)
        pending=Path(tempfile.mkdtemp(prefix=target.name+'.pending-',dir=parent)).resolve()
        work=pending/'result'
        # Exceptions leave pending/result available for inspection; no recursive deletion.
        yield work
        if not passed_receipt(work):raise RuntimeError('Producer did not write a passed receipt')
        work.resolve().relative_to(parent);target.relative_to(parent)
        if target.exists():raise FileExistsError('Output appeared during producer execution')
        publish_completed_directory(work,target)
        pending.rmdir()
