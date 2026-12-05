"""Resolve the shared coefficient source for both updated inference pools."""

import hashlib
import json

from .. import MODELS_DIR, PROJECT_ROOT


def coefficients_path(source):
    """Resolve the submitted or newly fitted statistical recipe."""
    path = MODELS_DIR / {
        'submitted': 'ensemble/statistical.json',
        'retrained': 'retrained/statistical_ensemble/statistical.json',
    }[source]
    if source == 'retrained' and not path.is_file():
        raise FileNotFoundError(f'{path}: enable FIT_STATISTICAL_ENSEMBLE in training_and_features.ipynb and run the fit first.')
    return path


def read_coefficients(source):
    """Read the recipe and record the SHA-256 of the exact bytes consumed."""
    path = coefficients_path(source)
    payload = path.read_bytes()
    record = dict(source=source, path=path.relative_to(PROJECT_ROOT).as_posix(),
                  sha256=hashlib.sha256(payload).hexdigest())
    return json.loads(payload), record
