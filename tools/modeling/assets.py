"""Resolve bundled parameter assets and verify their published hashes."""
import hashlib
from pathlib import Path
import json
from contextvars import ContextVar
from contextlib import contextmanager
from .. import PROJECT_ROOT, MODELS_DIR

_manifest=ContextVar('inference_asset_manifest',default=None)

@contextmanager
def use_manifest(path):
    """Temporarily select a parameter manifest in this context and restore the previous selection on exit."""
    token=_manifest.set(Path(path))
    try:yield
    finally:_manifest.reset(token)


def manifest_path():
    """Return the scoped manifest, or the bundled default/neural fallback manifest path."""
    selected = _manifest.get()
    if selected is not None:
        return selected
    default = MODELS_DIR/'assets.json'
    return default if default.exists() else MODELS_DIR/'neural/assets.json'


def require_official_manifest():
    """Require an explicitly scoped submitted/retrained manifest or raise ValueError."""
    selected = _manifest.get()
    if selected is not None:
        path = selected.resolve()
        if path==(MODELS_DIR/'assets.json').resolve() or path.is_relative_to((MODELS_DIR/'retrained').resolve()):
            return
    raise ValueError('Frozen official features require an explicitly selected submission or rebuilt manifest')


def _resolve_asset(name, verify):
    """Return the selected path and its manifest entry in a single lookup."""
    record = json.loads(manifest_path().read_bytes())[name]
    path = PROJECT_ROOT / record['path']
    if verify:
        with path.open('rb') as handle:
            digest = hashlib.file_digest(handle, 'sha256').hexdigest()
        if digest != record['sha256']:
            raise ValueError(f'Bundled parameter hash mismatch: {name}')
    return path, record


def asset(name, verify=True):
    """Resolve a functional parameter name through the selected manifest.

    ``name`` indexes the JSON manifest; ``verify=True`` streams its recorded SHA256
    before returning a Path based on PROJECT_ROOT. Missing names/files propagate
    KeyError/OSError; digest mismatch raises ValueError. No parameters are loaded or
    modified here. Setting verify=False skips only the digest computation.
    """
    path, _ = _resolve_asset(name, verify)
    return path


class AssetSet:
    """Load producer parameters while recording the functional names and hashes used.

    ``used`` maps each requested name to its project-relative path and SHA256.
    file returns a verified path; checkpoint loads a trusted bundled Torch object on
    CPU; normalizer copies an NPZ's named arrays into a dictionary. None trains or
    updates the loaded state, and load/identity errors propagate to the producer.
    """

    def __init__(self):
        """Start an empty parameter-usage record for one producer."""
        self.used={}

    def file(self,name):
        """Verify a functional asset, record its relative path and SHA256 in used, and return its Path."""
        path, record = _resolve_asset(name, verify=True)
        self.used[name]=dict(path=path.relative_to(PROJECT_ROOT).as_posix(),
                             sha256=record['sha256'])
        return path

    def checkpoint(self,name):
        """Load a verified trusted checkpoint onto CPU with the original serialized object structure."""
        import torch

        return torch.load(self.file(name),map_location='cpu',weights_only=False)

    def normalizer(self,name):
        """Load a verified non-pickle NPZ and return its named arrays as a dictionary."""
        import numpy as np

        with np.load(self.file(name),allow_pickle=False) as values:return dict(values)
