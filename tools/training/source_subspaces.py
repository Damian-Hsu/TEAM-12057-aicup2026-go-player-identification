"""Fit source-only subspace statistics using the source training rows."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from .. import PROJECT_ROOT
from ..features.index import file_sha256
from ..modeling.bayesian import lda
from ..storage import require_capacity
from .portability import audit_bank, checked_record, comparison_output, project_path


class TrainingRows:
    def __init__(self, values, rows):
        self.values, self.rows = values, rows
        self.shape = (len(rows), values.shape[1])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, item):
        return self.values[self.rows[item]]


def summarize(values, labels):
    labels = np.asarray(labels).astype(str)
    mu, sd = lda.column_stats(values)
    n, ids = len(values), np.unique(labels)
    classes = len(ids)
    sw, sb = lda.scatter_parts([(values, labels)], mu, sd)
    total = np.zeros(values.shape[1])
    for start in range(0, n, lda.BLOCK):
        total += ((np.asarray(values[start:start + lda.BLOCK], np.float64) - mu) / sd).sum(0)
    return dict(schema_version=np.array('source-subspace-statistics.v1'), mu=mu, sd=sd,
        n=np.array(n, np.int64), classes=np.array(classes, np.int64), sum_z=total,
        within_numerator=sw * (n - classes), between_numerator=sb * n, source_player_ids=ids)


def preflight(config, space, *, root=PROJECT_ROOT):
    root = Path(root).resolve()
    path = project_path(config, root=root)
    settings = json.loads(path.read_text(encoding='utf8'))
    recipe = settings['spaces'][space]
    missing = [name for name, record in recipe['inputs'].items() if record is None]
    result = dict(space=space, ready=not missing, missing_inputs=missing,
        config_sha256=file_sha256(path), reduction_block=lda.BLOCK,
        fit_scope='Explicit source_training rows only; held-out rows excluded',
        normalization='FP64 column mean and population std + 1e-6',
        within_denominator='n-classes', between_denominator='n',
        acceptance_eligible=False, large_allocation_started=False)
    if missing:
        return result
    values_path = checked_record(recipe['inputs']['values'], root=root)
    layout_path = checked_record(recipe['inputs']['layout'], root=root)
    values = np.load(values_path, mmap_mode='r', allow_pickle=False)
    with np.load(layout_path, allow_pickle=False) as layout:
        if str(layout['role']) != 'source_training':
            raise ValueError('Source-training role layout is required')
        rows, labels = layout['training'], layout['labels']
    n, d, classes = len(rows), values.shape[1], len(np.unique(labels[rows]))
    if n <= classes or len(np.unique(rows)) != n or len(labels) != len(values):
        raise ValueError('Source statistics need unique training rows and repeated source identities')
    result.update(fit_rows=n, classes=classes, width=d,
        planned_disk_peak_bytes=16 * d * d + classes * 128 + 2**20,
        planned_memory_bytes=32 * d * d + 24 * lda.BLOCK * d + 8 * classes * d,
        input_sha256={name: record['sha256'] for name, record in recipe['inputs'].items()})
    return result


def run(config, space, output, *, synthetic_smoke=False, root=PROJECT_ROOT):
    root = Path(root).resolve()
    out = Path(output).resolve()
    out.relative_to(root / 'models/retrained')
    if out.exists():
        raise FileExistsError(out)
    source_proof={}
    if synthetic_smoke:
        rng = np.random.default_rng(20261125)
        labels = np.repeat([f'source_{i}' for i in range(6)], 8)
        values = rng.normal(size=(48, 9)).astype(np.float32)
        rows = np.flatnonzero(np.arange(48) % 8 < 6)
        values[np.arange(48) % 8 >= 6] += 100
        report = dict(space=space, ready=True, synthetic_smoke=True, seed=20261125,
            acceptance_eligible=False, planned_disk_peak_bytes=2**20, fit_rows=len(rows))
    else:
        report = preflight(config, space, root=root)
        if not report['ready']:
            raise FileNotFoundError('Missing source subspace inputs: ' + ', '.join(report['missing_inputs']))
        settings = json.loads(project_path(config, root=root).read_text(encoding='utf8'))
        inputs = settings['spaces'][space]['inputs']
        source_record=settings['spaces'][space].get('source_manifest') or settings.get('source_manifest')
        if source_record:
            source=checked_record(source_record,root=root)
            manifest=json.loads(source.read_text(encoding='utf8'))
            if manifest['space']!=space:
                raise ValueError('Source aggregate family differs from the fitted space')
            for name,filename in [('values','values.npy'),('layout','layout.npz')]:
                if checked_record(inputs[name],root=root)!=checked_record(manifest['files'][filename],root=root,base=source.parent):
                    raise ValueError('Fit inputs differ from the source aggregate manifest')
            source_proof=dict(source_manifest=source.relative_to(root).as_posix(),source_manifest_sha256=file_sha256(source),
                data_origin=manifest['data_origin'],source_audit_passed=False)
            if manifest['complete']:
                audit_bank(source,root=root)
                source_proof['source_audit_passed']=True
                membership=manifest.get('membership_provenance') or {}
                generation=membership.get('role_generation') or {}
                source_proof.update(membership_provenance=membership,
                    availability_rebuilt_from_raw=generation.get('availability_rebuilt_from_raw'))
                if source.is_relative_to(root/'_features/inference') and membership.get('role_assignment_rebuilt') is True:
                    from .geometric_behavior import bind_inputs
                    source_config=checked_record(manifest['source_config'],root=root)
                    cfg=json.loads(source_config.read_bytes())
                    roster=checked_record(cfg['roster'],root=root)
                    verified=bind_inputs(source_config.relative_to(root),roster.parent.relative_to(root),None,root=root)
                    if verified!=cfg or membership!=cfg['membership_provenance']:
                        raise ValueError('Source roster generation provenance differs from the fitted data')
                    source_proof['source_selection_verified']=True
        values = np.load(checked_record(inputs['values'], root=root), mmap_mode='r', allow_pickle=False)
        with np.load(checked_record(inputs['layout'], root=root), allow_pickle=False) as layout:
            rows, labels = layout['training'], layout['labels']
    report['capacity'] = require_capacity(root / '_features', report['planned_disk_peak_bytes'])
    statistics = summarize(TrainingRows(values, rows), labels[rows])
    out.mkdir(parents=True, exist_ok=False)
    pending = out / 'statistics.pending.npz'
    with pending.open('xb') as handle:
        np.savez(handle, **statistics)
        handle.flush()
        os.fsync(handle.fileno())
    pending.replace(out / 'statistics.npz')
    fully_bound=bool(source_proof.get('source_audit_passed') and source_proof.get('source_selection_verified'))
    eligible=bool(not synthetic_smoke and fully_bound and source_proof.get('data_origin')=='raw_sgf_project'
        and not comparison_output(out,root=root))
    report.update(passed=True, complete=True, historical_checkpoints_loaded=False,
        historical_statistics_loaded=False, output_sha256=file_sha256(out / 'statistics.npz'),
        source_code_sha256={p.name: file_sha256(p) for p in (Path(__file__), Path(lda.__file__))},
        full_input_provenance_bound=fully_bound, acceptance_eligible=eligible)
    report.update(source_proof)
    (out / 'receipt.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf8')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='models/training/source_subspaces.json')
    parser.add_argument('--space', default='source_subspace_geometric_behavior')
    parser.add_argument('--synthetic-smoke', action='store_true')
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    result = run(args.config, args.space, args.output, synthetic_smoke=args.synthetic_smoke) if args.execute else preflight(args.config, args.space)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
