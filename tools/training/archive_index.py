"""Stage metadata for an existing archive without copying or redirecting its banks."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sources', type=Path, required=True)
    parser.add_argument('--roster', type=Path, required=True)
    parser.add_argument('--worker-log', type=Path, required=True)
    parser.add_argument('--design-note', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    source = json.loads(args.sources.read_text(encoding='utf8'))
    layout_path = Path(source['layout']['path'])
    assert sha(layout_path) == source['layout']['sha256']
    layout = np.load(layout_path)
    roster = pd.read_parquet(args.roster)
    assert len(roster) == 100229
    np.testing.assert_array_equal(roster.class_index, layout['labels'])
    np.testing.assert_array_equal(
        roster[roster.role == 'train'].sort_values('training_order').row,
        layout['training'])
    np.testing.assert_array_equal(roster[roster.role != 'train'].row, layout['holdout'])
    np.testing.assert_array_equal(roster.turns.map(len), np.diff(layout['bounds']))
    segments = []
    for ordinal, (name, count) in enumerate((('base', 5998616), ('additional', 5154531))):
        record = source['banks'][ordinal]
        path = Path(record['path'])
        actual = sha(path)
        assert actual == record['sha256'], path
        array = np.load(path, mmap_mode='r')
        assert array.shape == (count, 768) and array.dtype == np.float16
        segments.append(dict(name=name, canonical_path=f'segments/{name}/features.npy',
            materialized=False, source_sha256=actual, bytes=path.stat().st_size,
            shape=list(array.shape), storage_precision='float16', order='C',
            hardware='unknown', shard_hardware_mapping='unknown'))
    jobs = []
    for line in args.worker_log.read_text(encoding='utf8').splitlines():
        try:
            jobs.extend(json.loads(line).get('results', []))
        except json.JSONDecodeError:
            continue
    assert jobs
    fields = ['batch', 'config_sha256', 'dtype', 'leo_clean_checkpoint_sha256',
              'precision', 'profile', 'state_sha256', 'worker_sha256']
    settings = {key: sorted({str(job.get(key, 'unknown')) for job in jobs}) for key in fields}
    evidence = dict(worker_log_sha256=sha(args.worker_log), observed_jobs=len(jobs),
        settings=settings, evidence_scope='Only the logged jobs; coverage of reused shards is unknown.',
        design_note_sha256=sha(args.design_note),
        additional_segment_hardware_evidence='Design notes describe laptop workers and Colab L4 workers; exact packed-row attribution is unknown.',
        additional_segment_forward_precision='BF16 described in design notes; complete per-shard receipts unknown',
        additional_segment_profile='inverse_rank_12 described in design notes; complete per-shard receipts unknown',
        additional_segment_checkpoint_sha256='unknown',
        additional_segment_batch_positions='unknown')
    args.out.mkdir(parents=True)
    roster = roster.copy()
    roster['segment'] = np.where(roster.row < 54000, 'base', 'additional')
    roster['segment_game'] = np.where(roster.row < 54000, roster.row, roster.row - 54000)
    roster['global_start'] = layout['bounds'][:-1]
    roster['global_stop'] = layout['bounds'][1:]
    offsets = np.where(roster.row < 54000, 0, 5998616)
    roster['segment_start'] = roster.global_start - offsets
    roster['segment_stop'] = roster.global_stop - offsets
    roster.to_parquet(args.out / 'game_index.parquet', index=False)
    shutil.copyfile(layout_path, args.out / 'layout.npz')
    (args.out / 'extraction_evidence.json').write_text(json.dumps(evidence, indent=2)+'\n', encoding='utf8', newline='\n')
    metadata = {p.name: dict(path=p.name, sha256=sha(p), bytes=p.stat().st_size)
                for p in args.out.iterdir() if p.is_file()}
    manifest = dict(schema_version=1, purpose='archive_comparison_only', acceptance_eligible=False,
        metadata_only=True, path_base='manifest directory', segments=segments, metadata=metadata,
        games=100229, classes=2000, training_games=96229, held_games=4000, positions=11153147,
        total_feature_bytes=sum(s['bytes'] for s in segments),
        roster=dict(base='Physical rows 0:50000 train, 50000:54000 held; 25 train and 2 held games per source class.',
            additional='Physical rows 54000:100229, all train, packed order retained.',
            training='layout.training contains global game indices in logical training order; game_index.training_order is its inverse; held=-1.',
            positions='Half-open start/stop offsets in rows of raw 768D arrays. turns lists retain per-game position order.',
            sgf_hash_scope='Inherited archive metadata; base raw SGF, additional hash transformation unresolved. Not certified raw-rebuild inputs.'),
        extraction_evidence='extraction_evidence.json',
        acceptance_inputs='Must be independently regenerated from project-contained raw SGF inputs. These archived features and their derivatives are excluded.',
        relocation='No bank copied, moved, linked, or redirected. Canonical segment paths are reserved names, not usable inputs.')
    (args.out / 'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n', encoding='utf8', newline='\n')
    print(json.dumps(dict(out=str(args.out), metadata_bytes=sum(p.stat().st_size for p in args.out.iterdir()), feature_bytes=manifest['total_feature_bytes'])))


if __name__ == '__main__':
    main()
