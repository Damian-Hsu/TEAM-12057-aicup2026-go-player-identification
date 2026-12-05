"""Locate the policy-specific registries while supporting existing rebuilds."""
import json
from pathlib import Path

from .. import PROJECT_ROOT

RAW_POLICY = 'raw_sgf_project'
FROZEN_POLICY = 'verified_frozen_feature_library'


def registry_path(data_policy, *, root=PROJECT_ROOT):
    directory = Path(root) / 'models/retrained'
    if data_policy == RAW_POLICY:
        return directory / 'assets_raw_sgf.json'
    if data_policy == FROZEN_POLICY:
        return directory / 'assets.json'
    raise ValueError('Unknown rebuild input policy')


def read_records(path):
    return json.loads(path.read_bytes()) if path.is_file() else {}


def raw_registry_for_read(*, root=PROJECT_ROOT):
    raw = registry_path(RAW_POLICY, root=root)
    return raw if raw.is_file() else registry_path(FROZEN_POLICY, root=root)


def candidate_records(data_policy, *, root=PROJECT_ROOT):
    if data_policy == RAW_POLICY:
        return read_records(raw_registry_for_read(root=root))
    shared = read_records(registry_path(data_policy, root=root))
    # An independently rebuilt raw asset is also admissible in this mode.
    return {**read_records(registry_path(RAW_POLICY, root=root)), **shared}
