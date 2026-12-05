"""Read bounded, SHA-verified rows from immutable historical NPY files over SSH."""
from __future__ import annotations

import io
import json
from pathlib import Path
import shlex
import subprocess

import numpy as np
import psutil

SERVER = r'''
import hashlib,json,os,pathlib,sys
roots=[pathlib.Path(p).resolve() for p in json.loads(sys.argv[1])]
inp,out=sys.stdin.buffer,sys.stdout.buffer
def send(value):out.write((json.dumps(value,separators=(',',':'))+'\n').encode());out.flush()
def stamp(f):
 s=os.fstat(f.fileno());return [s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns]
def digest(f):
 f.seek(0);h=hashlib.sha256()
 while True:
  b=f.read(8<<20)
  if not b:break
  h.update(b)
 return h.hexdigest()
for line in inp:
 request=json.loads(line);p=pathlib.Path(request['path']).resolve()
 if not any(p==r or r in p.parents for r in roots):
  send(dict(ok=False,error='Source is outside allowed archive roots'));continue
 with p.open('rb') as f:
  before=stamp(f);sha=digest(f);f.seek(0);header=f.read(128)
  ranges=request['ranges'];rows=request['rows']
  if before[2]!=128+rows*3072 or any(type(a)!=int or type(n)!=int or a<0 or n<1 or a+n>rows for a,n in ranges):
   send(dict(ok=False,error='Invalid source size or row ranges'));continue
  if sha!=request['sha256']:
   send(dict(ok=False,error='Source full SHA differs',sha256=sha));continue
  send(dict(ok=True,sha256=sha,header_hex=header.hex(),stamp=before))
  for start,count in ranges:
   f.seek(128+start*3072);remaining=count*3072
   while remaining:
    b=f.read(min(remaining,8<<20))
    if not b:raise SystemExit('Source truncated while reading rows')
    out.write(b);remaining-=len(b)
  out.flush();after_sha=digest(f);after=stamp(f)
  send(dict(ok=sha==after_sha and before==after,sha256=after_sha,stamp=after))
'''


def ranges(indices):
    starts=np.r_[0,np.flatnonzero(np.diff(indices)!=1)+1]
    stops=np.r_[starts[1:],len(indices)]
    return [[int(indices[a]),int(b-a)] for a,b in zip(starts,stops,strict=True)]


def exact(handle,n):
    data=bytearray(n);view=memoryview(data);offset=0
    while offset<n:
        part=handle.read(min(n-offset,8<<20))
        if not part:raise EOFError('Historical row transport ended early')
        view[offset:offset+len(part)]=part;offset+=len(part)
    return data


class RemoteRows:
    def __init__(self,plan,*,process_factory=None):
        self.plan=plan;self.cache={};self.receipts={};self.received_bytes=0;self.process=None
        self.positions={};cfg=plan['summary']['remote_transport'];self.config=cfg
        wanted={}
        for job in plan['summary']['jobs']:
            for i in job['row_indices']:
                refs=plan['_bound']['rows'].iloc[i].refs
                for fid in np.unique(refs[:,0]):
                    if plan['_bound']['files'][int(fid)].get('transport')=='ssh':
                        wanted.setdefault(int(fid),[]).append(refs[refs[:,0]==fid,1])
        self.positions={fid:np.unique(np.concatenate(parts)).astype(np.int64) for fid,parts in wanted.items()}
        needed=sum(len(p)*3072 for p in self.positions.values())
        if needed>cfg['max_memory_bytes']:raise MemoryError('Remote selected rows exceed the declared RAM budget')
        if psutil.virtual_memory().available<needed+cfg['reserve_memory_bytes']:
            raise MemoryError('Insufficient available RAM for bounded historical row intake')
        argv=cfg['ssh_argv']
        if not isinstance(argv,list) or not argv or Path(argv[0]).stem.lower()!='ssh':
            raise ValueError('Explicit OpenSSH argv required')
        command='python3 -u -c '+shlex.quote(SERVER)+' '+shlex.quote(json.dumps(cfg['allowed_roots']))
        self.process=(process_factory or subprocess.Popen)([*argv,command],stdin=subprocess.PIPE,stdout=subprocess.PIPE)

    def get(self,fid,positions):
        if fid not in self.cache:
            spec=self.plan['_bound']['files'][fid];indices=self.positions[fid]
            if psutil.virtual_memory().available<len(indices)*3072+self.config['reserve_memory_bytes']:
                raise MemoryError('Historical row intake reached its OS RAM reserve')
            request=dict(path=spec['remote_path'],sha256=spec['sha256'],rows=spec['rows'],ranges=ranges(indices))
            self.process.stdin.write((json.dumps(request,separators=(',',':'))+'\n').encode());self.process.stdin.flush()
            before=json.loads(self.process.stdout.readline())
            if not before.get('ok') or before.get('sha256')!=spec['sha256']:
                raise ValueError('Remote source SHA or source range verification failed: '+str(before))
            header=io.BytesIO(bytes.fromhex(before['header_hex']));version=np.lib.format.read_magic(header)
            if version!=(1,0):raise ValueError('Unsupported remote NPY header version')
            shape,fortran,dtype=np.lib.format.read_array_header_1_0(header)
            if shape!=(spec['rows'],768) or fortran or dtype!=np.dtype('<f4') or header.tell()!=128:
                raise ValueError('Remote source NPY header differs from indexed FP32 layout')
            data=exact(self.process.stdout,len(indices)*3072);after=json.loads(self.process.stdout.readline())
            if not after.get('ok') or after.get('sha256')!=spec['sha256'] or after['stamp']!=before['stamp']:
                raise ValueError('Remote source changed during row intake')
            self.cache[fid]=np.frombuffer(data,dtype='<f4').reshape(len(indices),768)
            self.receipts[fid]=dict(sha256=spec['sha256'],before=before['stamp'],after=after['stamp'],rows_received=len(indices))
            self.received_bytes+=len(data)
            if len(self.cache)%50==0:print('Remote raw sources verified',len(self.cache),'/',len(self.positions),flush=True)
        where=np.searchsorted(self.positions[fid],positions)
        if np.any(where>=len(self.positions[fid])) or not np.array_equal(self.positions[fid][where],positions):
            raise ValueError('Requested source rows were not planned')
        return self.cache[fid][where]

    def close(self):
        self.cache.clear()
        if self.process is not None:
            self.process.stdin.close()
            self.process.stdout.close()
            if self.process.poll() is None:self.process.terminate()
            self.process.wait()
