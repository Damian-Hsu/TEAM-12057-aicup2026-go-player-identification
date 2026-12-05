"""Resolve runtime paths from configuration."""
import os
from pathlib import Path


def project_root():
    return Path(__file__).resolve().parents[2]


def asset_root():
    return project_root()/'models'


def resolve_path(value, relative_to):
    p=Path(os.path.expandvars(value)).expanduser()
    return p.resolve() if p.is_absolute() else (Path(relative_to)/p).resolve()
