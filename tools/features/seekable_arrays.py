"""Read compressed NPZ row slices using bounded, disposable RAM inflate checkpoints."""
from collections import OrderedDict
from bisect import bisect_right
import math
from pathlib import Path
import struct
import threading
import zipfile
import zlib

import numpy as np

from .extract import FeatureReader

STATE_BUDGET=128*1024
INPUT_CHUNK=64*1024


class CheckpointPool:
    def __init__(self,budget_bytes=1024**3,interval_bytes=2*1024**2):
        if budget_bytes<2*STATE_BUDGET or interval_bytes<1:
            raise ValueError('Require capacity for at least two inflate checkpoints and a positive interval')
        self.budget=int(budget_bytes);self.interval=int(interval_bytes)
        self.entries=OrderedDict();self.charged_bytes=0;self.lock=threading.RLock()
        self.builds=0;self.hits=0;self.inflated_bytes=0

    def get(self,key,size,build):
        if key in self.entries:
            self.hits+=1;self.entries.move_to_end(key);return self.entries[key][0]
        spacing=max(self.interval,math.ceil(size/(self.budget//STATE_BUDGET)))
        charge=math.ceil(size/spacing)*STATE_BUDGET
        while self.charged_bytes+charge>self.budget:
            _,(_,old)=self.entries.popitem(last=False);self.charged_bytes-=old
        states=build(spacing)
        actual=len(states)*STATE_BUDGET
        if actual>charge:raise AssertionError('Inflate checkpoint reservation exceeded')
        self.entries[key]=(states,actual);self.charged_bytes+=actual;self.builds+=1
        return states

    def clear(self):
        with self.lock:self.entries.clear();self.charged_bytes=0


def _inflate(state,handle,end,count):
    chunks=[];remaining=count
    while remaining and not state.eof:
        data=state.unconsumed_tail or handle.read(min(INPUT_CHUNK,end-handle.tell()))
        output=state.decompress(data,remaining)
        if not output and not data and not state.eof:raise ValueError('Truncated compressed NPY stream')
        chunks.append(output);remaining-=len(output)
    return b''.join(chunks)


class DeflatedArray:
    def __init__(self,path,item,shape,dtype,header_bytes,pool):
        self.path=Path(path).resolve();self.item=item;self.shape=shape;self.dtype=dtype
        self.header_bytes=header_bytes;self.pool=pool
        stat=self.path.stat();self.version=(stat.st_size,stat.st_mtime_ns)
        with self.path.open('rb') as handle:
            handle.seek(item.header_offset);header=handle.read(30)
            if len(header)!=30:raise ValueError('Truncated NPZ local header')
            fields=struct.unpack('<4s5H3I2H',header)
            if fields[0]!=b'PK\x03\x04' or fields[2]&1 or fields[3]!=zipfile.ZIP_DEFLATED:
                raise ValueError('Invalid or encrypted deflated NPZ member')
            self.start=item.header_offset+30+fields[-2]+fields[-1]
        self.end=self.start+item.compress_size
        if self.end>stat.st_size:raise ValueError('Compressed NPZ member exceeds file bounds')
        self.key=(str(self.path),item.filename,self.version,item.CRC)

    def _unchanged(self):
        stat=self.path.stat()
        if (stat.st_size,stat.st_mtime_ns)!=self.version:raise ValueError('Source NPZ changed while reading')

    def _build(self,spacing):
        state=zlib.decompressobj(-15);cursor=0;crc=0;states=[(0,0,state.copy())]
        with self.path.open('rb') as handle:
            handle.seek(self.start)
            while cursor<self.item.file_size:
                output=_inflate(state,handle,self.end,min(spacing,self.item.file_size-cursor))
                if not output:raise ValueError('Compressed NPY shorter than its declared size')
                cursor+=len(output);crc=zlib.crc32(output,crc);self.pool.inflated_bytes+=len(output)
                if cursor<self.item.file_size:states.append((cursor,handle.tell()-self.start,state.copy()))
            if _inflate(state,handle,self.end,1) or not state.eof or state.unused_data or handle.tell()!=self.end:
                raise ValueError('Compressed NPY stream length differs')
        if crc!=self.item.CRC:raise ValueError('Compressed NPY CRC mismatch')
        self._unchanged();return states

    def __getitem__(self,rows):
        if not isinstance(rows,slice) or rows.step not in (None,1):
            raise TypeError('Compressed feature arrays support contiguous first-axis slices only')
        start,stop,_=rows.indices(self.shape[0]);stop=max(start,stop)
        stride=math.prod(self.shape[1:])*self.dtype.itemsize
        if start==stop:return np.empty((0,*self.shape[1:]),dtype=self.dtype)
        begin=self.header_bytes+start*stride;length=(stop-start)*stride
        if length>16*1024**2:raise MemoryError('Read compressed feature arrays in bounded game slices')
        with self.pool.lock:
            self._unchanged();states=self.pool.get(self.key,self.item.file_size,self._build)
            offset,position,state=states[bisect_right([r[0] for r in states],begin)-1]
            state=state.copy()
            with self.path.open('rb') as handle:
                handle.seek(self.start+position)
                skipped=_inflate(state,handle,self.end,begin-offset)
                data=_inflate(state,handle,self.end,length)
            self.pool.inflated_bytes+=len(skipped)+len(data);self._unchanged()
            if len(skipped)!=begin-offset or len(data)!=length:raise ValueError('Incomplete compressed feature slice')
        return np.frombuffer(data,dtype=self.dtype).reshape((stop-start,*self.shape[1:]))


def read_seekable_arrays(path,pool,*,threshold_bytes=1024**2):
    result={}
    with zipfile.ZipFile(path) as archive:
        entries=archive.infolist();names=[r.filename for r in entries]
        if len(set(names))!=len(names) or any(Path(n).name!=n or not n.endswith('.npy') for n in names):
            raise ValueError('Expected unique flat NPY entries')
        if all(r.compress_type==zipfile.ZIP_STORED for r in entries):
            from .shard_arrays import read_arrays
            return read_arrays(path,mmap_stored=True)
        for item in entries:
            if item.flag_bits&1 or item.compress_type!=zipfile.ZIP_DEFLATED:
                raise ValueError('Expected unencrypted deflated feature arrays')
            with archive.open(item) as handle:
                version=np.lib.format.read_magic(handle)
                if version==(1,0):shape,fortran,dtype=np.lib.format.read_array_header_1_0(handle)
                elif version==(2,0):shape,fortran,dtype=np.lib.format.read_array_header_2_0(handle)
                else:raise ValueError('Unsupported NPY header version')
                header_bytes=handle.tell()
            if dtype.hasobject or fortran:raise ValueError('Require non-object C-order feature arrays')
            if header_bytes+math.prod(shape)*dtype.itemsize!=item.file_size:
                raise ValueError('Compressed NPY layout differs from declared size')
            if shape and item.file_size>=threshold_bytes:
                result[item.filename[:-4]]=DeflatedArray(path,item,shape,dtype,header_bytes,pool)
            else:
                with archive.open(item) as handle:result[item.filename[:-4]]=np.lib.format.read_array(handle,allow_pickle=False)
    return result


class SeekableFeatureReader(FeatureReader):
    def __init__(self,*args,checkpoint_pool=None,**kwargs):
        self.checkpoint_pool=checkpoint_pool or CheckpointPool();self._own_pool=checkpoint_pool is None
        super().__init__(*args,**kwargs)

    def _shard(self,path):
        if path not in self._cache:
            if len(self._cache)>=self.cache_shards:self._cache.pop(next(iter(self._cache)))
            self._cache[path]=read_seekable_arrays(self.features_dir/path,self.checkpoint_pool)
        return self._cache[path]

    def close(self):
        super().close()
        if self._own_pool:self.checkpoint_pool.clear()
