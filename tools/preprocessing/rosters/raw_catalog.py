"""Regenerate source row identities and handicap/hash metadata from raw training CSVs."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from ... import PROJECT_ROOT
from ...features.index import file_sha256
from ...storage import require_capacity
from .selection import RANKS

HD = re.compile(r'HD\[(\d+)\]')
FIELDS = ['row_id','player_id','rank','color','sgf_sha256','game_id','hd','sgf_sha256_v11']
SCHEMA = pa.schema([
    ('row_id',pa.int64()),('player_id',pa.string()),('rank',pa.string()),('color',pa.string()),
    ('sgf_sha256',pa.string()),('game_id',pa.string()),('hd',pa.int8()),
    ('sgf_sha256_v11',pa.string()),('n_moves',pa.int64()),('source_file',pa.string()),('source_row',pa.int64())])


def normalize_v11_sgf(sgf):
    found = list(HD.finditer(sgf))
    if len(found)!=1:
        raise ValueError('Raw v1.1 SGF must contain exactly one HD[n]')
    handicap = int(found[0][1])
    if not 0<=handicap<=127:
        raise ValueError('Handicap is outside the original int8 schema')
    return HD.sub('',sgf,count=1),handicap


def source_plan(records, root, rank_order):
    if len(records)!=len(rank_order):
        raise ValueError('Explicit source order must cover each configured rank once')
    paths = []
    for rank,record in zip(rank_order,records):
        path = (root/record['path']).resolve()
        path.relative_to(root)
        if path.name!=f'train_{rank}.csv':
            raise ValueError('Raw CSV order differs from the pinned rank order')
        if file_sha256(path)!=record['sha256']:
            raise ValueError('Raw training checksum differs: '+record['path'])
        paths.append(path)
    return paths


def build_raw_catalog(records, *, output=None, project_root=PROJECT_ROOT,
                      rank_order=RANKS, expected_rows=1000000, batch_rows=8192, execute=False):
    root = Path(project_root).resolve()
    if batch_rows<1 or expected_rows<1:
        raise ValueError('Expected rows and batch size must be positive')
    paths = source_plan(records,root,rank_order)
    needed = expected_rows*512+16*2**20
    result = dict(mode='plan',rank_order=list(rank_order),raw_sources=records,
        expected_rows=expected_rows,planned_disk_peak_bytes=needed,
        row_id_rule='rank_order, then original CSV row order; enumerate from zero',
        hash_scopes=dict(sgf_sha256='raw v1.1 SGF with exactly one HD[n] removed, no other edits',
            sgf_sha256_v11='unmodified raw v1.1 SGF bytes'),
        learned_features_read=False,historical_index_used_as_input=False,sqlite_written=False,gpu=False,
        source_code_sha256=file_sha256(Path(__file__)))
    if not execute:
        return result
    if output is None:
        raise ValueError('A new project-contained output directory is required')
    out = Path(output).resolve()
    out.relative_to(root)
    if out.exists():
        raise FileExistsError(out)
    require_capacity(root,needed,reserve_gib=12,margin_gib=.25)
    out.mkdir(parents=True,exist_ok=False)
    target,pending = out/'catalog.parquet',out/'catalog.pending.parquet'
    buffers = {name:[] for name in SCHEMA.names}
    hashes = {name:hashlib.sha256(b'[') for name in FIELDS}
    n=0;hashed_rows=0;counts={};hd_counts={}
    writer = pq.ParquetWriter(pending,SCHEMA)
    def flush():
        nonlocal hashed_rows
        if not buffers['row_id']:
            return
        writer.write_table(pa.Table.from_pydict(buffers,schema=SCHEMA))
        for name,digest in hashes.items():
            chunk=json.dumps(buffers[name],separators=(',',':')).encode()
            if hashed_rows:
                digest.update(b',')
            digest.update(chunk[1:-1])
        hashed_rows+=len(buffers['row_id'])
        for values in buffers.values():
            values.clear()
    try:
        csv.field_size_limit(1<<30)
        for rank,path in zip(rank_order,paths):
            count=0
            with path.open(encoding='utf-8-sig',newline='') as handle:
                for source_row,row in enumerate(csv.DictReader(handle)):
                    if row['rank']!=rank or row['color'] not in ('B','W'):
                        raise ValueError('Raw rank/color metadata differs from source file')
                    stripped,handicap=normalize_v11_sgf(row['sgf_content'])
                    record=dict(row_id=n,player_id=row['player_id'],rank=rank,color=row['color'],
                        sgf_sha256=hashlib.sha256(stripped.encode()).hexdigest(),game_id=row['game_id'],hd=handicap,
                        sgf_sha256_v11=hashlib.sha256(row['sgf_content'].encode()).hexdigest(),
                        n_moves=stripped.count(';B[')+stripped.count(';W['),
                        source_file=path.relative_to(root).as_posix(),source_row=source_row)
                    for name,values in buffers.items():
                        values.append(record[name])
                    n+=1;count+=1;hd_counts[handicap]=hd_counts.get(handicap,0)+1
                    if len(buffers['row_id'])>=batch_rows:
                        flush()
            counts[rank]=count
            print(path.name,count,'raw rows catalogued',flush=True)
        flush()
        if n!=expected_rows:
            raise ValueError(f'Raw source row count differs: {n}/{expected_rows}')
    except BaseException:
        writer.close()
        raise
    writer.close()
    with pending.open('r+b') as handle:
        os.fsync(handle.fileno())
    pending.replace(target)
    for digest in hashes.values():
        digest.update(b']')
    result.update(mode='generated',rows=n,rows_by_rank=counts,handicap_counts=hd_counts,
        ordered_columns_sha256={name:digest.hexdigest() for name,digest in hashes.items()},
        catalog_sha256=file_sha256(target),catalog_bytes=target.stat().st_size,
        complete=True)
    (out/'receipt.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=PROJECT_ROOT/'models/training/roster_generation.json')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--execute',action='store_true')
    args=parser.parse_args()
    config=args.config.resolve()
    config.relative_to(PROJECT_ROOT)
    settings=json.loads(config.read_text(encoding='utf8'))
    print(json.dumps(build_raw_catalog(settings['raw_sources'],output=args.output,execute=args.execute),indent=2))


if __name__=='__main__':
    main()
