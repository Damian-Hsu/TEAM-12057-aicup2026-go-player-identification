"""Bind generated parent or fixed validation roles to checksum-verified raw SGFs."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from ... import PROJECT_ROOT
from ...features.index import file_sha256
from ...storage import require_capacity
from .generate import code_receipt
from .raw_catalog import normalize_v11_sgf, source_plan
from .selection import RANKS

IDENTITY = ['rank','player_id','game_id','color']


def source_rows(catalog, *, parent=None, pool=None, roster=None):
    if (parent is None) == (pool is None):
        raise ValueError('Select exactly one parent table or validation pool')
    if (not catalog.row_id.is_unique or catalog.duplicated(IDENTITY).any()
            or catalog[IDENTITY].isna().any(axis=None)):
        raise ValueError('Raw catalog identities are ambiguous')
    if parent is not None:
        rows = parent.copy()
        if (not rows.row_id.is_unique or not rows.source_order.is_unique
                or rows[IDENTITY].isna().any(axis=None)):
            raise ValueError('Parent roles contain repeated or incomplete identities')
        raw = catalog.set_index('row_id').reindex(rows.row_id)
        for name in [*IDENTITY,'sgf_sha256','sgf_sha256_v11','hd']:
            if not np.array_equal(rows[name].to_numpy(),raw[name].to_numpy()):
                raise ValueError('Parent metadata differs from generated raw catalog')
        for name in ('source_file','source_row'):
            rows[name] = raw[name].to_numpy()
        return rows.sort_values('source_order').reset_index(drop=True)
    if roster is None or roster.empty:
        raise ValueError('Validation role roster is required')
    rows = roster.copy()
    if not rows.pool.eq(pool).all() or not rows.role.isin(['reference','query']).all():
        raise ValueError('Validation pool or role differs')
    parts = rows.training_item.str.split(':',n=1,expand=True)
    if parts.shape[1] != 2:
        raise ValueError('Validation training item must include rank and game ID')
    rows['rank'],rows['game_id'] = parts[0],parts[1]
    rows['slot'] = rows.slot.astype(np.int64)
    if ((rows.slot < 0).any() or rows.duplicated(IDENTITY).any()
            or rows.duplicated(['role','set_id','slot']).any()):
        raise ValueError('Validation roles or game perspectives repeat')
    rows['source_order'] = np.arange(len(rows),dtype=np.int64)
    rows['key'] = ['validation:'+str(pool)+':'+str(r.role)+':'+str(r.set_id)+':'+str(r.slot)
                   for r in rows.itertuples()]
    rows = rows.merge(catalog,on=IDENTITY,how='left',validate='one_to_one')
    if rows[['row_id','source_file','source_row']].isna().any(axis=None):
        raise ValueError('Validation raw source identity is absent')
    return rows.sort_values('source_order').reset_index(drop=True)


def bind_raw(rows, paths, root):
    """Preserve role order and bind both SGF hash scopes before removing only HD."""
    root = Path(root).resolve()
    frame = rows.reset_index(drop=True).copy()
    needed = {}
    for i,row in enumerate(frame.itertuples()):
        source = (root/row.source_file).resolve()
        source.relative_to(root)
        needed.setdefault(source,{})[int(row.source_row)] = i
    allowed = set(paths)
    if set(needed)-allowed:
        raise ValueError('Raw source file is not checksum-pinned')
    values = [None]*len(frame)
    csv.field_size_limit(1<<30)
    for path,wanted in needed.items():
        with path.open(encoding='utf-8-sig',newline='') as handle:
            for source_row,raw in enumerate(csv.DictReader(handle)):
                if source_row not in wanted:
                    continue
                i = wanted[source_row]
                expected = frame.iloc[i]
                if any(str(raw[k]) != str(expected[k]) for k in IDENTITY):
                    raise ValueError('Raw CSV owner/game/color differs from source metadata')
                full = raw['sgf_content']
                stripped,handicap = normalize_v11_sgf(full)
                if (hashlib.sha256(full.encode()).hexdigest() != expected.sgf_sha256_v11
                        or hashlib.sha256(stripped.encode()).hexdigest() != expected.sgf_sha256
                        or handicap != expected.hd):
                    raise ValueError('Raw SGF hash scope or handicap differs')
                values[i] = stripped
        print(path.name,len(wanted),'role SGFs bound',flush=True)
    if any(s is None for s in values):
        raise ValueError('Raw source row is unavailable')
    frame['sgf_content'] = values
    return frame


def build(catalog, *, parent=None, pool=None, roster=None, config=None,
          output=None, execute=False, project_root=PROJECT_ROOT):
    root = Path(project_root).resolve()
    config = Path(config or root/'models/training/roster_generation.json').resolve()
    catalog = Path(catalog).resolve()
    roles = Path(parent).resolve() if parent is not None else Path(
        roster or root/'tools/validate/pools'/f'{pool}.csv').resolve()
    for path in (config,catalog,roles):
        path.relative_to(root)
        if not path.is_file():
            raise FileNotFoundError(path)
    settings = json.loads(config.read_text(encoding='utf8'))
    paths = source_plan(settings['raw_sources'],root,RANKS)
    index = pd.read_parquet(catalog)
    frame = source_rows(index,parent=pd.read_parquet(roles) if parent is not None else None,
        pool=pool,roster=pd.read_csv(roles,dtype=str) if parent is None else None)
    result = dict(mode='plan',rows=len(frame),scope='parent' if parent is not None else 'validation/'+str(pool),
        inputs={p.relative_to(root).as_posix():file_sha256(p) for p in (config,catalog,roles)},
        raw_sources=settings['raw_sources'],output_sgf_scope='raw v1.1 with exactly one HD[n] removed; no other edits',
        planned_disk_peak_bytes=len(frame)*4096+16*2**20,
        historical_sgfs_used_as_input=False,learned_features_read=False,sqlite_written=False,gpu=False,
        **code_receipt())
    result['source_code_sha256'][Path(__file__).name] = file_sha256(Path(__file__))
    result['source_code_sha256']['raw_catalog.py'] = file_sha256(Path(__file__).with_name('raw_catalog.py'))
    if not execute:
        return result
    if output is None:
        raise ValueError('A new project-contained output directory is required')
    out = Path(output).resolve()
    out.relative_to(root)
    if out.exists():
        raise FileExistsError(out)
    require_capacity(root,result['planned_disk_peak_bytes'],reserve_gib=12,margin_gib=.25)
    bound = bind_raw(frame,paths,root)
    out.mkdir(parents=True,exist_ok=False)
    target,pending = out/'games.parquet',out/'games.pending.parquet'
    bound.to_parquet(pending,index=False)
    with pending.open('r+b') as handle:
        os.fsync(handle.fileno())
    pending.replace(target)
    result.update(mode='generated',games_sha256=file_sha256(target),games_bytes=target.stat().st_size,
        ordered_sgf_sha256=hashlib.sha256(json.dumps(bound.sgf_sha256.tolist(),separators=(',',':')).encode()).hexdigest(),
        complete=True)
    (out/'receipt.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--catalog',type=Path,required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--parent',type=Path)
    group.add_argument('--pool',choices=('A','B'))
    parser.add_argument('--roster',type=Path)
    parser.add_argument('--config',type=Path)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--execute',action='store_true')
    args = parser.parse_args()
    print(json.dumps(build(args.catalog,parent=args.parent,pool=args.pool,roster=args.roster,
        config=args.config,output=args.output,execute=args.execute),indent=2))


if __name__ == '__main__':
    main()
