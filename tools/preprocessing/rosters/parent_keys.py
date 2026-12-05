"""Rebuild balanced parent row IDs, class order and roles from generated source inputs."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import pandas as pd

from ... import PROJECT_ROOT
from ...features.index import file_sha256
from ...storage import require_capacity
from .generate import code_receipt
from .selection import balanced_parent_keys


def build(cohort, catalog, *, output=None, execute=False, project_root=PROJECT_ROOT):
    root = Path(project_root).resolve()
    cohort, catalog = Path(cohort).resolve(), Path(catalog).resolve()
    for path in (cohort,catalog):
        path.relative_to(root)
        if not path.is_file():
            raise FileNotFoundError(path)
    result = dict(mode='plan',inputs={path.relative_to(root).as_posix():file_sha256(path)
        for path in (cohort,catalog)},key_prefix='balanced_source',
        class_order='zero-based regenerated cohort order',
        game_order='all train in cohort order, then all validation in cohort order',
        scope='Parent raw row IDs, class labels and roles only; no original feature/cache bindings or matched-plies reconstruction',
        historical_target_used_as_input=False,learned_features_read=False,sqlite_written=False,gpu=False,
        planned_disk_peak_bytes=32*2**20,**code_receipt())
    result['source_code_sha256'][Path(__file__).name] = file_sha256(Path(__file__))
    if not execute:
        return result
    if output is None:
        raise ValueError('A new project-contained output directory is required')
    out = Path(output).resolve()
    out.relative_to(root)
    if out.exists():
        raise FileExistsError(out)
    require_capacity(root,result['planned_disk_peak_bytes'],reserve_gib=12,margin_gib=.25)
    roles = balanced_parent_keys(json.loads(cohort.read_text(encoding='utf8')),pd.read_parquet(catalog))
    out.mkdir(parents=True,exist_ok=False)
    target, pending = out/'parent_keys.parquet', out/'parent_keys.pending.parquet'
    roles.to_parquet(pending,index=False)
    with pending.open('r+b') as handle:
        os.fsync(handle.fileno())
    pending.replace(target)
    result.update(mode='generated',players=int(roles.player_id.nunique()),games=len(roles),
        roles={str(k):int(v) for k,v in roles.role.value_counts().items()},
        parent_keys_sha256=file_sha256(target),parent_keys_bytes=target.stat().st_size,complete=True)
    (out/'receipt.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cohort',type=Path,required=True)
    parser.add_argument('--catalog',type=Path,required=True)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--execute',action='store_true')
    args = parser.parse_args()
    print(json.dumps(build(args.cohort,args.catalog,output=args.output,execute=args.execute),indent=2))


if __name__ == '__main__':
    main()
