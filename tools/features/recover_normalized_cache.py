"""Verify or recover comparison-only normalized caches from the primary feature library."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import uuid

import numpy as np

from .. import PROJECT_ROOT
from ..modeling.indexed_source_bank import IndexedSourceBank
from ..storage import require_capacity
from ..training.portability import checked_record,project_path
from .index import file_sha256


def load_spec(manifest,*,root=PROJECT_ROOT):
    root=Path(root).resolve();path=project_path(manifest,root=root)
    spec=json.loads(path.read_bytes())
    if (spec.get('schema')!='normalized-archive-recovery.v1' or spec.get('origin')!='historical_import'
            or spec.get('acceptance_eligible') is not False):
        raise ValueError('Comparison-only normalized archive recovery manifest required')
    files={k:checked_record(spec[k],root=root) for k in ('source_manifest','bounds','bank')}
    source=json.loads(files['source_manifest'].read_bytes());keys=[tuple(k) for k in source['keys']]
    bounds=np.load(files['bounds'],allow_pickle=False)
    payload=bytes.fromhex(spec['original_header_hex'])
    if len(payload)>65536:raise ValueError('Oversized original NPY header')
    stream=io.BytesIO(payload);version=np.lib.format.read_magic(stream)
    if version==(1,0):shape,fortran,dtype=np.lib.format.read_array_header_1_0(stream)
    elif version==(2,0):shape,fortran,dtype=np.lib.format.read_array_header_2_0(stream)
    else:raise ValueError('Unsupported original NPY header')
    if (stream.tell()!=len(payload) or fortran or dtype!=np.dtype('<f4') or len(shape)!=2 or shape[1]!=768
            or len(keys)!=spec['games'] or len(set(keys))!=len(keys)
            or any(len(k)!=4 or k[-1] not in ('B','W') for k in keys)
            or bounds.dtype.kind not in 'iu' or bounds.shape!=(len(keys)+1,) or bounds[0]!=0
            or np.any(np.diff(bounds)<=0) or bounds[-1]!=shape[0] or shape[0]!=spec['positions']
            or len(payload)+int(bounds[-1])*3072!=spec['expected_bytes']
            or len(spec['expected_sha256'])!=64):
        raise ValueError('Original header, keys, bounds or byte extent differs')
    bank_spec=json.loads(files['bank'].read_bytes())
    if source['normalization_sha256']!=bank_spec['normalization']['sha256']:
        raise ValueError('Original normalizer does not match the indexed bank')
    return spec,files,keys,bounds,payload


def stream_cache(bank,keys,bounds,header,sink=None):
    """Join source identities, check every game extent, and hash one FP32 game at a time."""
    lookup={tuple(json.loads(str(k))):i for i,k in enumerate(bank.game_keys)}
    if len(lookup)!=len(bank.game_keys) or any(k not in lookup for k in keys):
        raise LookupError('Missing or ambiguous source game in primary Reader')
    digest=hashlib.sha256();written=0
    def emit(value):
        nonlocal written
        digest.update(value);written+=len(value)
        if sink is not None:sink.write(value)
    emit(header)
    for j,key in enumerate(keys):
        i=lookup[key];raw=bank.read_raw_game(i)
        if raw.dtype!=np.float32 or raw.shape!=(int(bounds[j+1]-bounds[j]),768) or bank.game_color[i]!=key[-1]:
            raise ValueError('Recovered source dtype, color or offsets differ')
        values=(raw-bank.mean)/bank.std
        if not np.isfinite(values).all():raise ValueError('Nonfinite normalized cache')
        emit(np.ascontiguousarray(values,dtype='<f4').tobytes())
    return digest.hexdigest(),written


def publish(output,expected_sha256,expected_bytes,writer):
    """Publish only a checksum-verified complete stream; preserve incomplete output on failure."""
    output=Path(output)
    if output.exists():raise FileExistsError(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    pending=output.with_suffix(output.suffix+'.pending-'+uuid.uuid4().hex)
    with pending.open('xb') as handle:
        digest,size=writer(handle);handle.flush();os.fsync(handle.fileno())
    if digest!=expected_sha256 or size!=expected_bytes:
        raise ValueError('Recovered cache SHA or size differs; unpublished partial file retained')
    if output.exists():raise FileExistsError(output)
    pending.rename(output)
    return output


def run(manifest,*,output=None,execute=False,root=PROJECT_ROOT):
    root=Path(root).resolve();spec,files,keys,bounds,payload=load_spec(manifest,root=root)
    target=None
    if execute:
        if output is None:raise ValueError('Explicit new project-contained recovery output required')
        target=project_path(output,root=root,must_exist=False)
        target.relative_to(root/'_features/recovery')
        if target.suffix!='.npy':raise ValueError('Recovery output must be an NPY file')
        if target.exists():raise FileExistsError(target)
        require_capacity(root/'_features',spec['expected_bytes']+16*2**20)
    elif output is not None:raise ValueError('Output is only used with explicit --execute')
    index=root/'_features/index.sqlite';before=file_sha256(index)
    with IndexedSourceBank(files['bank'],root=root) as bank:
        writer=lambda sink:stream_cache(bank,keys,bounds,payload,sink)
        digest,size=writer(None)
        if digest!=spec['expected_sha256'] or size!=spec['expected_bytes']:
            raise ValueError('Cache rebuilt from the primary library differs from the original')
        if execute:
            require_capacity(root/'_features',spec['expected_bytes']+16*2**20)
            publish(target,digest,size,writer)
    after=file_sha256(index)
    if before!=after:raise ValueError('Primary index changed during recovery')
    return dict(passed=True,mode='recovered' if execute else 'verify_only',games=len(keys),positions=int(bounds[-1]),
        sha256=digest,bytes=size,original_vectors_required=False,output_written=bool(execute),
        output=target.relative_to(root).as_posix() if target else None,
        primary_sha256=before,primary_unchanged=True,acceptance_eligible=False,gpu=False,
        manifest_sha256=file_sha256(project_path(manifest,root=root)))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',required=True);parser.add_argument('--output');parser.add_argument('--execute',action='store_true')
    print(json.dumps(run(**vars(parser.parse_args())),indent=2))


if __name__=='__main__':main()
