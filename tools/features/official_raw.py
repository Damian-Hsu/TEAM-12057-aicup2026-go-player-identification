"""Isolate newly replayed updated-pool features in the primary index."""
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

RAW_NAMES = {
    'humansl_3k': 'humansl_3k_official_raw',
    'humansl_9d': 'humansl_9d_official_raw',
    'katago_standard_hd': 'katago_standard_hd_official_raw',
    'humansl_3k_policy_centered_fp32': 'humansl_3k_official_raw_policy_centered_fp32',
    'humansl_9d_policy_centered_fp32': 'humansl_9d_official_raw_policy_centered_fp32',
}
BASE_NAMES = {raw: base for base, raw in RAW_NAMES.items()}
_raw_root = ContextVar('updated_official_raw_root', default=None)


@contextmanager
def use_raw_official(enabled, project_root):
    token = _raw_root.set(Path(project_root).resolve() if enabled else None)
    try:
        yield
    finally:
        _raw_root.reset(token)


def reader_recipe(name):
    root = _raw_root.get()
    return RAW_NAMES.get(name, name) if root is not None else name, root


def check_scope(names, dataset, pools, record_fresh):
    if BASE_NAMES.keys().isdisjoint(names):
        return
    selected = {pools} if isinstance(pools, str) else set(pools or ())
    if not record_fresh or dataset != 'official' or not selected or selected - {'pub2', 'priv2'}:
        raise ValueError('Raw official recipes require fresh SGF extraction in Public2 or Private2')
