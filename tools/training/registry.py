"""Atomically register completed rebuilds."""
import json
import os
from pathlib import Path

from filelock import FileLock

from .. import PROJECT_ROOT
from ..modeling.temporal_cnn import file_sha256
from .acceptance import validate_record
from .portability import project_path
from .asset_registries import RAW_POLICY, FROZEN_POLICY, registry_path, read_records


def _existing_raw_records(root):
    """Carry forward raw rebuilds from the original shared registry."""
    records = {}
    for name, record in read_records(registry_path(FROZEN_POLICY, root=root)).items():
        path = project_path(record['receipt'], root=root)
        if file_sha256(path) != record['receipt_sha256']:
            raise ValueError('Existing rebuild receipt SHA mismatch: '+name)
        if json.loads(path.read_bytes()).get('data_origin') == RAW_POLICY:
            records[name] = record
    return records


def register(name, path, receipt, *, root=PROJECT_ROOT, data_policy='raw_sgf_project'):
    root=Path(root).resolve()
    catalog=json.loads((root/'models/training/catalog.json').read_text(encoding='utf8'))
    if name not in {item['name'] for item in catalog['assets']}:
        raise ValueError('Unknown functional asset: '+name)
    path=project_path(path,root=root);receipt=project_path(receipt,root=root)
    record=dict(path=path.relative_to(root).as_posix(),sha256=file_sha256(path),
        receipt=receipt.relative_to(root).as_posix(),receipt_sha256=file_sha256(receipt))
    validate_record(name,record,root=root,data_policy=data_policy)
    manifest=registry_path(data_policy,root=root)
    manifest.parent.mkdir(parents=True,exist_ok=True)
    with FileLock(str(manifest)+'.lock',timeout=0):
        raw_bootstrap=data_policy==RAW_POLICY and not manifest.exists()
        records=_existing_raw_records(root) if raw_bootstrap else read_records(manifest)
        if name in records:
            if records[name]!=record:
                raise FileExistsError('A different rebuilt asset is already registered: '+name)
            if not raw_bootstrap:
                return manifest
        records[name]=record
        pending=manifest.with_suffix('.pending.json')
        with pending.open('x',encoding='utf8',newline='\n') as handle:
            json.dump(records,handle,indent=2,sort_keys=True);handle.write('\n')
            handle.flush();os.fsync(handle.fileno())
        pending.replace(manifest)
    return manifest
