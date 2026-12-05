"""Refit the original-format statistics over the ordered frozen training bank."""
import argparse
import hashlib
import json
import os
from pathlib import Path

from filelock import FileLock
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .. import PROJECT_ROOT
from ..features.index import file_sha256
from ..modeling.bayesian_matching import allmoves_features
from ..storage import require_capacity
from .asset_registries import FROZEN_POLICY
from .legacy_source_statistics import ROLE_ORDER, summarize
from .portability import checked_record, project_path


ASSETS = {
    'legacy_standard_early_late': 'EL_all',
    'legacy_standard_mean': 'M_all',
    'legacy_standard_sampled_distribution': 'MS',
}
CONFIG = 'models/training/legacy_standard_sources.json'
SCHEMA = 'frozen-legacy-source-statistics.v1'
WIDTH = {'EL_all': 1536, 'M_all': 768, 'MS': 1536}


class AllMovesBlock:
    def __init__(self, sums, counts, block):
        self.sums = sums
        self.counts = counts
        self.block = block
        self.shape = (len(counts), WIDTH[block])

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, rows):
        return allmoves_features(self.sums[rows], self.counts[rows])[self.block]


def _inputs(root, name):
    settings = json.loads((root / CONFIG).read_bytes())
    if settings['data_policy'] != FROZEN_POLICY:
        raise ValueError('Original-format source fitting requires the verified frozen library')
    bank = project_path(settings['directory'], root=root, must_exist=False)
    block = ASSETS[name]
    roles = settings['sampled' if block == 'MS' else 'allmoves']
    return settings, bank, block, roles


def preflight(name, *, root=PROJECT_ROOT):
    root = Path(root).resolve()
    settings, bank, block, roles = _inputs(root, name)
    records = [settings['index'], *(r for role in roles.values() for r in role.values() if isinstance(r, dict))]
    missing, wrong_size = [], []
    for record in records:
        path = project_path(record['path'], root=root, base=bank, must_exist=False)
        if not path.is_file():
            missing.append(record['path'])
        elif path.stat().st_size != record['bytes']:
            wrong_size.append(record['path'])
    return dict(asset=name, ready=not (missing or wrong_size), missing_files=missing, wrong_size_files=wrong_size, block=block,
                ordered_roles={k: roles[k]['games'] for k in ROLE_ORDER[block]},
                games=settings['games'], classes=settings['classes'], normalizer_role='train',
                feature_bytes=sum(r['bytes'] for r in records))


def _load(root, name):
    settings, bank, block, roles = _inputs(root, name)
    index = checked_record(settings['index'], root=root, base=bank)
    owners = pd.read_parquet(index, columns=['row_id', 'player_id']).set_index('row_id')['player_id']
    if not owners.index.is_unique:
        raise ValueError('Original-format teacher index has duplicate row IDs')
    parts = {}
    row_ids = []
    for role in ROLE_ORDER[block]:
        specs = roles[role]
        paths = {key: checked_record(value, root=root, base=bank)
                 for key, value in specs.items() if isinstance(value, dict)}
        rows = np.load(paths['rows'], allow_pickle=False)
        n = specs['games']
        if rows.shape != (n,) or rows.dtype != np.int64:
            raise ValueError('Original-format role axis differs: '+role)
        row_ids.append(rows)
        labels = owners.loc[rows]
        if labels.isna().any():
            raise ValueError('Missing historical player IDs: '+role)
        if block == 'MS':
            matrix = np.load(paths['values'], mmap_mode='r', allow_pickle=False)
            if matrix.shape != (n, WIDTH[block]) or matrix.dtype != np.float32:
                raise ValueError('Original sampled-move feature layout differs: '+role)
        else:
            manifest = json.loads(paths['manifest'].read_bytes())
            for key in ('rows', 'counts', 'sums'):
                if manifest['files'][paths[key].name] != specs[key]['sha256']:
                    raise ValueError('Original feature manifest differs: '+role)
            sums, counts = [np.load(paths[key], mmap_mode='r', allow_pickle=False) for key in ('sums', 'counts')]
            if (sums.shape != (n, 10, 768) or sums.dtype != np.float32
                    or counts.shape != (n, 10) or counts.dtype != np.int32
                    or np.any(counts < 0) or np.any(counts.sum(1) <= 0)):
                raise ValueError('Original all-moves feature layout differs: '+role)
            matrix = AllMovesBlock(sums, counts, block)
        parts[role] = (matrix, labels.to_numpy(str))
    if len(np.unique(np.concatenate(row_ids))) != settings['games']:
        raise ValueError('Missing or duplicate original-format source games')
    if len(np.unique(np.concatenate([labels for _, labels in parts.values()]))) != settings['classes']:
        raise ValueError('Original-format source player count differs')
    return parts


def _code(root):
    paths = ('tools/training/legacy_source_workflow.py', 'tools/training/legacy_source_statistics.py',
             'tools/modeling/bayesian_matching.py', 'tools/modeling/bayesian/lda.py')
    return {path: hashlib.sha256((root / path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for path in paths}


def _directory(root, name):
    return root / 'models/retrained/frozen_library' / name


def audit_inputs(manifest, *, root=PROJECT_ROOT):
    root = Path(root).resolve()
    manifest = Path(manifest).resolve()
    spec = json.loads(manifest.read_bytes())
    name = spec['asset_name']
    output = _directory(root, name) / 'statistics.npz'
    plan = preflight(name, root=root)
    if (manifest != output.with_name('source_manifest.json') or spec['schema'] != SCHEMA
            or spec['data_origin'] != FROZEN_POLICY or spec['input_plan'] != plan or not plan['ready']
            or spec['config_sha256'] != file_sha256(root / CONFIG) or spec['code'] != _code(root)
            or file_sha256(output) != spec['output_sha256']):
        raise ValueError('Original-format statistics provenance differs')
    _load(root, name)
    with np.load(output, allow_pickle=False) as values:
        if (int(values['n']) != plan['games'] or int(values['classes']) != plan['classes']
                or values['mu'].shape != (WIDTH[ASSETS[name]],) or np.any(values['sd'] <= 0)):
            raise ValueError('Original-format statistic dimensions or normalization differ')
    return dict(passed=True, data_origin=FROZEN_POLICY, asset_name=name,
                statistics_path=output.relative_to(root).as_posix())


def rebuild(name, *, root=PROJECT_ROOT):
    from .registry import register

    root = Path(root).resolve()
    out = _directory(root, name)
    plan = preflight(name, root=root)
    if not plan['ready']:
        raise ValueError('Stage pinned original-format feature files: '
                         + ', '.join(plan['missing_files'] + plan['wrong_size_files']))
    out.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(out)+'.lock', timeout=0):
        if not out.exists():
            pending = out.with_name(out.name+'.pending')
            if pending.exists():
                raise FileExistsError(pending)
            require_capacity(out, 2**20+16*WIDTH[ASSETS[name]]**2)
            config_sha = file_sha256(root/CONFIG)
            code = _code(root)
            parts = _load(root, name)
            with threadpool_limits(8, user_api='blas'):
                stats = summarize(ASSETS[name], parts)
            if file_sha256(root/CONFIG) != config_sha or _code(root) != code:
                raise ValueError('Original-format fitting code or settings changed during the run')
            pending.mkdir(exist_ok=False)
            target = pending / 'statistics.npz'
            with target.open('xb') as handle:
                np.savez(handle, **stats)
                handle.flush()
                os.fsync(handle.fileno())
            digest = file_sha256(target)
            manifest = pending / 'source_manifest.json'
            manifest.write_text(json.dumps(dict(schema=SCHEMA, data_origin=FROZEN_POLICY, asset_name=name,
                config_sha256=config_sha, code=code, input_plan=plan, output_sha256=digest,
                blas_threads=8), indent=2)+'\n', encoding='utf8')
            receipt = dict(passed=True, complete=True, asset_name=name, acceptance_eligible=True,
                data_origin=FROZEN_POLICY, data_policy=FROZEN_POLICY, fresh_sgf_extraction=False,
                historical_feature_values_read=True, historical_statistics_loaded=False,
                historical_checkpoints_loaded=False, full_input_provenance_bound=True,
                source_selection_verified=True, output_sha256=digest,
                source_manifest=(out/manifest.name).relative_to(root).as_posix(),
                source_manifest_sha256=file_sha256(manifest))
            (pending/'receipt.json').write_text(json.dumps(receipt, indent=2)+'\n', encoding='utf8')
            pending.rename(out)
        return register(name, (out/'statistics.npz').relative_to(root),
                        (out/'receipt.json').relative_to(root), root=root, data_policy=FROZEN_POLICY)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--asset', choices=tuple(ASSETS), required=True)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    print(rebuild(args.asset) if args.execute else json.dumps(preflight(args.asset), indent=2))


if __name__ == '__main__':
    main()
