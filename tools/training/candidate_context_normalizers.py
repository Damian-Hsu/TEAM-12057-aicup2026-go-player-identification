"""Fit the submitted candidate-context normalizers on the source panel."""
import argparse
import hashlib
import json
import os
from pathlib import Path

from filelock import FileLock
import numpy as np

from .. import PROJECT_ROOT
from ..features.index import file_sha256
from ..modeling.residual_heads import context_features
from ..storage import require_capacity
from .asset_registries import FROZEN_POLICY
from .source_residual_relation import OUTPUT as PAIRS, preflight as pair_preflight, rebuild as rebuild_pairs
from .strong_pair_residual import fit, inputs, row_z


OUTPUT = Path('models/retrained/frozen_library/candidate_context_normalizers')
SCHEMA = 'frozen-candidate-context-normalizers.v1'
ASSETS = {f'candidate_context_midrank::{filename}': filename
          for filename in ('source_normalizer.npz', 'source_context_normalizer.npz')}
FIELDS = ('HS50_z', 'BF1_z', 'HS50_gap_to_max', 'BF1_gap_to_max',
          'HS50_rank_fraction', 'BF1_rank_fraction', 'rank_difference', 'rank_disagreement')


def fit_context(axes, native):
    context = context_features(native, axes['b'], standardize=row_z)
    return dict(mean=context.mean((0, 1)), sd=context.std((0, 1)).clip(1e-6), fields=FIELDS,
                source_candidates=axes['candidates'], source_question_ids=axes['question_ids'])


def preflight(root=PROJECT_ROOT):
    report = pair_preflight(root)
    return dict(assets=list(ASSETS), missing=report['missing'], ready=report['ready'],
                pair_bank_exists=(root/PAIRS/'receipt.json').is_file(),
                source_views=3750, questions=1000, candidates=250)


def _code(root):
    files = ('tools/training/candidate_context_normalizers.py', 'tools/training/strong_pair_residual.py',
             'tools/modeling/residual_heads.py')
    return {file:hashlib.sha256((root/file).read_bytes().replace(b'\r\n', b'\n')).hexdigest()
            for file in files}


def audit_inputs(manifest, *, root=PROJECT_ROOT):
    root = Path(root).resolve()
    source = json.loads(manifest.read_bytes())
    sha, _, _, _ = inputs(root)
    if (manifest != root/OUTPUT/'source_manifest.json' or source['schema'] != SCHEMA
            or source['data_origin'] != FROZEN_POLICY or source['inputs'] != sha
            or source['code'] != _code(root) or set(source['outputs']) != set(ASSETS)):
        raise ValueError('Candidate context normalizer provenance differs')
    for asset, filename in ASSETS.items():
        path = root/OUTPUT/filename
        if source['outputs'][asset] != dict(path=(OUTPUT/filename).as_posix(), sha256=file_sha256(path)):
            raise ValueError('Candidate context normalizer fingerprint differs: '+asset)
    return dict(source, passed=True)


def rebuild(root=PROJECT_ROOT):
    from .registry import register

    root = Path(root).resolve()
    missing = preflight(root)['missing']
    if missing:
        raise FileNotFoundError('Candidate context first needs completed rebuilt assets: '+', '.join(missing))
    out = root/OUTPUT
    pending = out.with_suffix('.pending')
    out.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(out)+'.lock', timeout=0):
        if not out.exists():
            if pending.exists():
                raise FileExistsError(pending)
            if not (root/PAIRS).exists():
                rebuild_pairs(root)
            require_capacity(root/'_features', 2**20)
            sha, axes, native, hidden = inputs(root)
            pending.mkdir()
            np.savez(pending/'source_normalizer.npz', **fit(hidden, axes))
            np.savez(pending/'source_context_normalizer.npz', **fit_context(axes, native))
            outputs = {asset:dict(path=(OUTPUT/filename).as_posix(), sha256=file_sha256(pending/filename))
                       for asset,filename in ASSETS.items()}
            source = dict(schema=SCHEMA, data_origin=FROZEN_POLICY, inputs=sha, code=_code(root),
                          source_pairs=250000, outputs=outputs)
            manifest = pending/'source_manifest.json'
            manifest.write_text(json.dumps(source,indent=2)+'\n', encoding='utf8')
            for asset, filename in ASSETS.items():
                receipt = dict(asset_name=asset, passed=True, complete=True, acceptance_eligible=True,
                               data_origin=FROZEN_POLICY, data_policy=FROZEN_POLICY, source_selection_verified=True,
                               full_input_provenance_bound=True, historical_feature_values_read=True,
                               historical_checkpoints_loaded=False, historical_statistics_loaded=False,
                               fresh_sgf_extraction=False, source_manifest=(OUTPUT/manifest.name).as_posix(),
                               source_manifest_sha256=file_sha256(manifest), output_sha256=outputs[asset]['sha256'])
                (pending/(filename+'.receipt.json')).write_text(json.dumps(receipt,indent=2)+'\n', encoding='utf8')
            for path in pending.iterdir():
                with path.open('r+b') as handle:
                    os.fsync(handle.fileno())
            pending.rename(out)
        for asset, filename in ASSETS.items():
            register(asset, OUTPUT/filename, OUTPUT/(filename+'.receipt.json'), root=root, data_policy=FROZEN_POLICY)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    print(rebuild() if args.execute else json.dumps(preflight(), indent=2))


if __name__ == '__main__':
    main()
