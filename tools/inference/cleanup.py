"""Release cheap input materializations only after complete CSV validation."""
import hashlib
import json
from pathlib import Path
import shutil

from .. import FEATURES_DIR


MATERIALIZATIONS=(
    'banks/three_k/features.npy','banks/three_k/centered.npy',
    'banks/nine_d/features.npy','banks/nine_d/centered.npy',
    'cpu_paired_input/features3.npy','cpu_paired_input/features9.npy',
    'cpu_reference_input/features.npy','standard_temporal_input/features.npy',
    'evidence/original_moves/features.npy',
)


def cleanup_materializations(run_directory, validation, *, features_dir=FEATURES_DIR):
    """Remove only known cheap inputs after full submission legality succeeds.

    Args:
        run_directory: One contained _features/inference/acceptance/run-* directory.
        validation: Completed report with passed=True and questions=1600.
        features_dir: Owning library root, used to restrict the deletion boundary.

    Returns:
        The per-file hash/byte journal with before/after free-space readings. Logical
        bytes include multiple hardlink names and need not equal reclaimed storage.

    Raises ValueError before cleanup for failed/incomplete validation, an invalid
    run root, or a redirected/unexpected allowlist path. File errors propagate.
    Writes a pending JSON journal before unlinking individual files, then publishes
    materialization_cleanup.json; an interrupted journal can be continued. Existing
    cleanup receipts are returned unchanged. Primary shards/index, parameters,
    logits, scores, learned embeddings, checkpoints, and all other paths are retained.
    """
    if not validation['passed'] or validation['questions']!=1600:
        raise ValueError('Retain all inputs until complete CSV legality validation passes')
    root=Path(run_directory).resolve()
    if root.parent!=(Path(features_dir)/'inference/acceptance').resolve() or not root.name.startswith('run-'):
        raise ValueError('Cleanup is restricted to one inference run')
    target=root/'materialization_cleanup.json'
    if target.exists():return json.loads(target.read_bytes())
    pending=target.with_suffix('.pending.json')
    if pending.exists():
        report=json.loads(pending.read_bytes())
    else:
        records=[];digests={}
        for pool in ('pub2','priv2'):
            for relative in MATERIALIZATIONS:
                path=root/pool/relative
                if not path.exists():continue
                if path.resolve()!=path or not path.is_relative_to(root):
                    raise ValueError('Materialized input must be a local regular file: '+str(path))
                stat=path.stat();identity=(stat.st_dev,stat.st_ino)
                if identity not in digests:
                    with path.open('rb') as handle:digests[identity]=hashlib.file_digest(handle,'sha256').hexdigest()
                records.append(dict(path=path.relative_to(root).as_posix(),bytes=stat.st_size,sha256=digests[identity]))
        report=dict(passed=False,validation_passed=True,questions=1600,files=records,
            logical_bytes=sum(row['bytes'] for row in records),disk_free_before=shutil.disk_usage(root).free,
            policy='known cheap input materializations after the final successful reader; preserve scores, learned embeddings, receipts and checkpoints')
        pending.write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
    allowed={f'{pool}/{relative}' for pool in ('pub2','priv2') for relative in MATERIALIZATIONS}
    for row in report['files']:
        path=root/row['path']
        if row['path'] not in allowed or path.resolve()!=path:
            raise ValueError('Unexpected cleanup journal path')
        if path.exists():path.unlink()
    report.update(passed=True,disk_free_after=shutil.disk_usage(root).free)
    pending.write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
    pending.replace(target)
    return report
