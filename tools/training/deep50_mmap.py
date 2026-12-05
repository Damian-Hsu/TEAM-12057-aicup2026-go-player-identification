"""Stage a bounded-reader mmap of the immutable Deep50 primary library."""
import argparse
from collections import defaultdict
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import time

from filelock import FileLock
import numpy as np
import psutil

from .. import PROJECT_ROOT
from ..features.extract import FeatureReader
from ..features.index import file_sha256
from ..modeling.frozen_human_source_bank import FrozenHumanSourceBank
from ..storage import require_capacity
from .portability import project_path

BANK = 'models/training/deep50_frozen_library.json'
CACHE = '_features/recovery/deep50_mmap'
SCHEMA = 'deep50-primary-mmap.v1'


def _axis(bank):
    h = hashlib.sha256()
    for name in ('bounds','game_color','game_keys','labels','training','holdout'):
        values = bank.layout[name]
        h.update(values.dtype.str.encode());h.update(values.tobytes())
    return h.hexdigest()


def _digests(path, header):
    array,payload = hashlib.sha256(),hashlib.sha256()
    with path.open('rb') as handle:
        array.update(handle.read(header))
        for block in iter(lambda:handle.read(16*2**20),b''):
            array.update(block);payload.update(block)
    return array.hexdigest(),payload.hexdigest()


def open_cache(bank, path):
    """Verify bytes and primary pins, returning a single read-only mapping."""
    path = Path(path)
    path.resolve().relative_to(bank.root)
    report_path = project_path((path/'receipt.json').resolve().relative_to(bank.root),root=bank.root)
    values_path = project_path((path/'features.npy').resolve().relative_to(bank.root),root=bank.root)
    report = json.loads(report_path.read_bytes())
    if (report['schema']!=SCHEMA or report['input_pins']!=bank.pins or report['axis_sha256']!=_axis(bank)
            or report['bitwise_views']!=len(bank.rows)):
        raise ValueError('Deep50 mmap source pins or axes differ')
    values = np.load(values_path,mmap_mode='r',allow_pickle=False)
    if (values.shape!=(int(bank.bounds[-1]),768) or values.dtype!=np.float16
            or _digests(values_path,values.offset)!=(report['file_sha256'],report['raw_sha256'])):
        values._mmap.close()
        raise ValueError('Deep50 mmap checksum or dtype differs')
    return values


def stage(*, execute=False, root=PROJECT_ROOT):
    root = Path(root).resolve()
    out = project_path(CACHE,root=root,must_exist=False)
    pending = out.with_suffix('.pending')
    start = time.perf_counter()
    with FrozenHumanSourceBank(project_path(BANK,root=root),root=root) as bank:
        needed = int(bank.bounds[-1])*768*2+8*2**20
        report = dict(schema=SCHEMA,games=len(bank.rows),positions=int(bank.bounds[-1]),
            payload_bytes=int(bank.bounds[-1])*768*2,planned_peak_bytes=needed,
            input_pins=bank.pins,axis_sha256=_axis(bank),gpu_used=False)
        if not execute:
            return report
        with FileLock(str(out)+'.lock',timeout=0):
            if out.exists():
                values = open_cache(bank,out)
                values._mmap.close()
                return json.loads((out/'receipt.json').read_bytes())
            if pending.exists():
                raise FileExistsError(pending)
            report['capacity'] = require_capacity(root/'_features',needed)
            groups = defaultdict(list)
            for i,row in enumerate(bank.rows):
                groups[row[5]].append(i)
            pending.mkdir(parents=True)
            target = pending/'features.npy'
            array = np.lib.format.open_memmap(target,mode='w+',dtype=np.float16,shape=(report['positions'],768))
            header = array.offset
            readers = {}
            with ExitStack() as scope:
                scope.callback(array._mmap.close)
                for recipe in sorted({row[3] for row in bank.rows}):
                    reader = FeatureReader(recipe,root/'_features',read_only=True,cache_shards=1,mmap_stored=True)
                    scope.callback(reader.close)
                    readers[recipe] = reader
                checked = 0
                peak_rss = 0
                for path, indices in groups.items():
                    resolved, sha = bank.shards[path]
                    if file_sha256(resolved)!=sha:
                        raise ValueError('Deep50 source shard checksum changed')
                    reader = readers[bank.rows[indices[0]][3]]
                    views = [(bank.rows[i][1],bank.rows[i][2]) for i in indices]
                    blocks = reader.get(views,['board_mean384','played384'])
                    for i, block in zip(indices,blocks,strict=True):
                        lo,hi = bank.bounds[i:i+2]
                        if not np.array_equal(block['turns'],bank.turns[i]):
                            raise ValueError('Deep50 staged turns differ from regenerated SGF axis')
                        for field, half in (('board_mean384',slice(0,384)),('played384',slice(384,768))):
                            values = block[field]
                            if values.dtype!=np.float16 or values.shape!=(hi-lo,384):
                                raise ValueError('Deep50 stage requires the original native FP16 halves')
                            array[lo:hi,half] = values
                            if not np.array_equal(array[lo:hi,half].view(np.uint16),values.view(np.uint16)):
                                raise ValueError('Deep50 staged feature bytes differ')
                        checked += 1
                    peak_rss = max(peak_rss,psutil.Process().memory_info().rss)
                    if checked//10000 != (checked-len(indices))//10000:
                        print(f'Deep50 mmap: {checked}/{len(bank.rows)} views',flush=True)
                array.flush()
            written = time.perf_counter()
            file_sha,raw_sha = _digests(target,header)
            report.update(bitwise_views=checked, file_sha256=file_sha,raw_sha256=raw_sha,peak_rss_bytes=peak_rss,
                materialization_seconds=written-start,verification_seconds=time.perf_counter()-written,
                elapsed_seconds=time.perf_counter()-start,no_index_write=True)
            with (pending/'receipt.json').open('x',encoding='utf8',newline='\n') as handle:
                json.dump(report,handle,indent=2);handle.write('\n');handle.flush();os.fsync(handle.fileno())
            pending.rename(out)
            return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute',action='store_true')
    args = parser.parse_args()
    print(json.dumps(stage(execute=args.execute),indent=2))


if __name__ == '__main__':
    main()
