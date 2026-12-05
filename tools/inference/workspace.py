"""Keep inference outputs separate from the shared feature index."""
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from .. import DATA_ROOT


_run_directory = ContextVar('inference_run_directory', default=None)
_data_root = ContextVar('inference_data_root', default=DATA_ROOT)


@contextmanager
def use_data_root(root):
    """Temporarily scope official/source data lookup to the supplied resolved project root."""
    token = _data_root.set(Path(root).resolve())
    try:
        yield
    finally:
        _data_root.reset(token)


def current_data_root():
    """Return the currently scoped data root."""
    return _data_root.get()


@contextmanager
def use_run_directory(directory):
    """Temporarily scope inference outputs to a run directory without moving library files."""
    token = _run_directory.set(Path(directory))
    try:
        yield
    finally:
        _run_directory.reset(token)


def pool_directory(features_dir, pool):
    """Return the active run's pool directory, or the legacy features_dir/inference/pool fallback."""
    directory = _run_directory.get()
    if directory is None:
        directory = Path(features_dir) / 'inference'
    return directory / pool
