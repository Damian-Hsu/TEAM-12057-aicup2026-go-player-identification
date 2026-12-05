"""Rebuild and register source local-shape statistics and their vocabularies."""
import json
import os
from pathlib import Path
import shutil

from filelock import FileLock

from .. import PROJECT_ROOT
from ..features.index import file_sha256
from .behavior_workflow import rebuild as rebuild_sources
from . import local_shape_data,source_subspaces
from .registry import register


ASSETS={local_shape_data.SPACE,'local_shape3_vocabulary','local_shape5_vocabulary'}


def rebuild(*,root=PROJECT_ROOT):
    root=Path(root).resolve()
    rebuild_sources(root=root)
    lock=root/'_features/recovery/rosters/local_shape_workflow.lock'
    with FileLock(str(lock),timeout=0):
        data=root/'_features/inference/source_training/local_shapes'
        if not data.exists():
            local_shape_data.prepare('_features/recovery/rosters/geometric_behavior_full_delivery.json',
                output=data.relative_to(root),root=root)
        out=root/'models/retrained'/local_shape_data.SPACE
        if not out.exists():
            source_subspaces.run((data/'fit_settings.json').relative_to(root),local_shape_data.SPACE,out,root=root)
        manifest=register(local_shape_data.SPACE,(out/'statistics.npz').relative_to(root),
            (out/'receipt.json').relative_to(root),root=root)
        proof=json.loads((out/'receipt.json').read_text(encoding='utf8'))
        for size in (3,5):
            name=f'local_shape{size}_vocabulary'
            target=root/'models/retrained'/name
            if not target.exists():
                pending=target.with_name(target.name+'.pending')
                pending.mkdir(parents=True,exist_ok=False)
                shutil.copyfile(data/f'shape{size}_vocabulary.npy',pending/'vocabulary.npy')
                receipt=dict(proof,asset_name=name,output_sha256=file_sha256(pending/'vocabulary.npy'))
                (pending/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf8')
                for path in pending.iterdir():
                    with path.open('r+b') as handle:
                        os.fsync(handle.fileno())
                pending.rename(target)
            register(name,(target/'vocabulary.npy').relative_to(root),(target/'receipt.json').relative_to(root),root=root)
    return manifest
