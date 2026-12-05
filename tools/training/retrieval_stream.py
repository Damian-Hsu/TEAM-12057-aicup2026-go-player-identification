"""Resumable SGF-to-HumanSL retrieval aggregates; per-move features never reach disk."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import sys
import time
import uuid

import numpy as np
import pandas as pd

from .. import PROJECT_ROOT
from ..features import katago
from ..features.index import file_sha256
from ..features.import_archive import without_root_hd
from ..modeling.standalone_retrieval import aggregate_sums
from ..storage import require_capacity
from .retrieval_inputs import local


def atomic_json(path, value):
    temporary=path.with_name(path.name+'.'+uuid.uuid4().hex+'.pending')
    with temporary.open('w',encoding='utf8') as f:
        json.dump(value,f,indent=2,ensure_ascii=False)
        f.flush();os.fsync(f.fileno())
    os.replace(temporary,path)


@contextmanager
def writer_lock(folder):
    """OS releases the lock after crashes; the small lock file is retained."""
    with (folder/'.writer.lock').open('a+b') as f:
        if f.tell()==0:f.write(b'\0');f.flush()
        f.seek(0)
        if os.name=='nt':
            import msvcrt
            acquire=lambda:msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
            release=lambda:msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
        else:
            import fcntl
            acquire=lambda:fcntl.flock(f.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
            release=lambda:fcntl.flock(f.fileno(),fcntl.LOCK_UN)
        try:acquire()
        except OSError as e:raise RuntimeError('Another aggregate writer owns this output') from e
        try:yield
        finally:f.seek(0);release()


def load_selection(binding_path, logical_rows=None):
    binding_path=local(binding_path)
    cfg=json.loads(binding_path.read_text(encoding='utf8'))
    for key in ('roster','bindings'):
        if file_sha256(local(cfg[key]['path']))!=cfg[key]['sha256']:
            raise ValueError(key+' SHA mismatch')
    roster=pd.read_parquet(local(cfg['roster']['path']))
    bound=pd.read_parquet(local(cfg['bindings']['path']))
    if not cfg['complete'] or cfg['missing_rows'] or len(roster)!=cfg['rows']:
        raise ValueError('Complete pinned roster binding required')
    if not np.array_equal(roster.logical_row,np.arange(len(roster))) or bound.logical_row.duplicated().any():
        raise ValueError('Invalid roster axis')
    frame=roster.merge(bound,on='logical_row',validate='one_to_one',how='left',sort=False)
    if len(frame)!=len(bound) or frame.source_file.isna().any():raise ValueError('Missing bindings')
    if not (frame.color.eq(frame.raw_color)&frame.player_id.eq(frame.raw_player_id)).all():
        raise ValueError('Label or color disagreement')
    if logical_rows is not None:
        rows=list(logical_rows)
        if not rows or rows!=sorted(set(rows)) or min(rows)<0 or max(rows)>=len(frame):
            raise ValueError('Smoke rows must be unique and in original logical order')
        frame=frame.iloc[rows].copy()
    return cfg,frame.reset_index(drop=True)


class RawSGFs:
    """Keep byte offsets, not copied SGFs; supports quoted CSV records spanning lines."""
    def __init__(self,cfg,frame):
        self.sources={};self.offsets={};self.handles={}
        csv.field_size_limit(1<<30)
        try:
            for relative,group in frame.groupby('source_file',sort=False):
                path=local(relative)
                pin=next(p for p in cfg['raw_sources'] if p['path']==relative)
                if file_sha256(path)!=pin['sha256']:raise ValueError('Raw CSV SHA changed: '+relative)
                wanted=set(map(int,group.source_row));offsets={}
                f=path.open('rb');self.handles[relative]=f
                reader=csv.DictReader(iter(lambda:f.readline().decode('utf8'),''))
                fields=reader.fieldnames
                i=0
                while wanted:
                    start=f.tell()
                    try:next(reader)
                    except StopIteration:break
                    if i in wanted:
                        offsets[i]=(start,f.tell()-start);wanted.remove(i)
                    i+=1
                if wanted:raise ValueError('Source rows missing: '+relative)
                self.sources[relative]=fields;self.offsets[relative]=offsets
        except BaseException:self.close();raise

    def read(self,row):
        f=self.handles[row.source_file];start,size=self.offsets[row.source_file][int(row.source_row)]
        f.seek(start)
        raw=next(csv.DictReader(io.StringIO(f.read(size).decode('utf8')),fieldnames=self.sources[row.source_file]))
        text=raw[row.source_col]
        if hashlib.sha256(text.encode()).hexdigest()!=row.raw_sgf_sha256:
            raise ValueError('Raw SGF SHA mismatch')
        compared=text if row.hash_scope=='raw' else without_root_hd(text) if row.hash_scope=='without_root_hd' else None
        if compared is None or hashlib.sha256(compared.encode()).hexdigest()!=row.sgf_sha256:
            raise ValueError('Roster SGF SHA mismatch')
        if (raw['player_id'],raw['color'],raw['game_id'],raw['rank'])!=(row.player_id,row.color,row.raw_game_id,row.rank):
            raise ValueError('Source identity mismatch')
        return text

    def close(self):
        for f in self.handles.values():f.close()
        self.handles.clear()


def aggregate_one(net,encoder,text,color,batch_positions):
    turns=katago.own_turns(text,color)
    encoded=encoder.encode(text,color,turns)
    np.testing.assert_array_equal(encoded.turns,turns)
    sums=np.zeros((10,768),np.float64);counts=np.zeros(10,np.int64)
    for lo in range(0,len(turns),batch_positions):
        hi=min(lo+batch_positions,len(turns))
        raw=net.forward(encoded.spatial[lo:hi],encoded.global_input[lo:hi],encoded.policy_index[lo:hi])[:,:768].astype(np.float16)
        if not np.isfinite(raw).all():raise ValueError('Nonfinite raw features')
        bins=np.minimum(np.asarray(turns[lo:hi])//40,9)
        np.add.at(sums,bins,raw.astype(np.float64));np.add.at(counts,bins,1)
    result=aggregate_sums(sums,counts).astype(np.float16)
    if result.shape!=(2304,) or not np.isfinite(result).all():raise ValueError('Invalid aggregate')
    return result,len(turns)


def contract(binding_path,frame,*,device,precision,batch_positions,games_per_shard,threads,full):
    import torch
    source=[Path(__file__),Path(katago.__file__),Path(sys.modules[aggregate_sums.__module__].__file__),
            Path(sys.modules[load_selection.__module__].__file__).with_name('retrieval_inputs.py')]
    source+=sorted((PROJECT_ROOT/'tools/features/third_party').rglob('*.py'))
    code={p.relative_to(PROJECT_ROOT).as_posix():file_sha256(local(p)) for p in source}
    checkpoint=local(katago.HUMANSL_CHECKPOINT)
    return dict(schema_version=1,functional_family='standalone_human_retrieval',
        binding=dict(path=local(binding_path).relative_to(PROJECT_ROOT).as_posix(),sha256=file_sha256(local(binding_path))),
        selected_logical_rows=list(map(int,frame.logical_row)),selection_scope='all' if full else 'fixed_smoke',
        checkpoint=dict(path=checkpoint.relative_to(PROJECT_ROOT).as_posix(),sha256=file_sha256(checkpoint),role='frozen_public_upstream_dependency'),
        profile='inverse_rank_12',replay=katago.REPLAY_RULES['chinese_replay'],symmetry='identity',
        device=device,forward_precision=precision,batch_positions=batch_positions,games_per_shard=games_per_shard,
        threads=threads,python=platform.python_version(),numpy=np.__version__,torch=torch.__version__,
        platform=platform.platform(),processor=platform.processor(),cuda_build=torch.version.cuda,
        cudnn_benchmark=False,tf32=False,code=code,
        aggregation='FP16 raw; FP64 chronological sums in min(ply//40,9); whole median bin early; empty late zero; FP32 EL_all then M_all; FP16 storage',
        archived_team_assets_allowed=False,historical_bf16_parity_certified=False)


def checked_state(out,expected,frame):
    state=json.loads((out/'state.json').read_text(encoding='utf8'))
    if state['contract']!=expected:raise ValueError('Resume contract differs; preserve this output and use a new directory')
    if file_sha256(out/'selection.parquet')!=state['selection_sha256']:raise ValueError('Selection metadata changed')
    cursor=0
    for shard in state['shards']:
        path=out/shard['path'];path.resolve().relative_to(out.resolve())
        if shard['start']!=cursor or file_sha256(path)!=shard['sha256']:raise ValueError('Committed shard integrity failed')
        stop=shard['stop']
        with np.load(path,allow_pickle=False) as z:
            if set(z.files)!={'inputs_fp16','logical_row','color','player_id'}:raise ValueError('Unexpected aggregate blocks')
            expected_rows=frame.iloc[cursor:stop]
            np.testing.assert_array_equal(z['logical_row'],expected_rows.logical_row)
            np.testing.assert_array_equal(z['color'],expected_rows.color.astype(str))
            np.testing.assert_array_equal(z['player_id'],expected_rows.player_id.astype(str))
            if z['inputs_fp16'].dtype!=np.float16 or z['inputs_fp16'].shape!=(stop-cursor,2304) or not np.isfinite(z['inputs_fp16']).all():
                raise ValueError('Invalid committed training inputs')
        cursor=stop
    if cursor!=state['next_index'] or cursor>len(frame):raise ValueError('Invalid committed prefix')
    if (out/'complete.json').exists():
        complete=json.loads((out/'complete.json').read_text(encoding='utf8'))
        if cursor!=len(frame) or complete['state_sha256']!=file_sha256(out/'state.json'):
            raise ValueError('Completion receipt mismatch')
    return state


def run(binding_path,out,*,logical_rows=None,full=False,execute=False,device='cpu',precision='fp32',
        batch_positions=2,games_per_shard=32,threads=2,max_new_shards=None):
    if full==(logical_rows is not None):raise ValueError('Choose explicit full roster or fixed smoke rows')
    if min(batch_positions,games_per_shard,threads)<1 or max_new_shards is not None and max_new_shards<0:
        raise ValueError('Invalid work limits')
    if precision not in ('fp32','bf16') or device not in ('cpu','cuda') or device=='cpu' and precision!='fp32':
        raise ValueError('CPU supports FP32 smoke; BF16 requires an explicitly selected CUDA device')
    if device=='cpu':os.environ['CUDA_VISIBLE_DEVICES']=''
    cfg,frame=load_selection(binding_path,logical_rows)
    out=local(out)
    expected=contract(binding_path,frame,device=device,precision=precision,batch_positions=batch_positions,
                      games_per_shard=games_per_shard,threads=threads,full=full)
    estimate=dict(rows=len(frame),positions=int(frame.own_positions.sum()),aggregate_payload_bytes=len(frame)*2304*2,
                  largest_pending_shard_bytes=min(len(frame),games_per_shard)*6000+65536,per_move_files_written=False)
    if not execute:return dict(plan=estimate,contract=expected,extraction_started=False)
    for relative in frame.source_file.unique():
        pin=next(p for p in cfg['raw_sources'] if p['path']==relative)
        if file_sha256(local(relative))!=pin['sha256']:raise ValueError('Raw CSV SHA changed: '+relative)
    require_capacity(out,estimate['largest_pending_shard_bytes']+2*1024**2,reserve_gib=12,margin_gib=.25)
    out.mkdir(parents=True,exist_ok=True)
    with writer_lock(out):
        if (out/'state.json').exists():state=checked_state(out,expected,frame)
        else:
            if (out/'complete.json').exists():raise RuntimeError('Completion receipt has no state')
            if (out/'selection.parquet').exists():
                if not pd.read_parquet(out/'selection.parquet').equals(frame):raise ValueError('Interrupted selection differs')
            else:
                temporary=out/('selection.'+uuid.uuid4().hex+'.pending')
                frame.to_parquet(temporary,index=False);os.replace(temporary,out/'selection.parquet')
            state=dict(contract=expected,selection_sha256=file_sha256(out/'selection.parquet'),next_index=0,shards=[],
                       positions=0,compute_seconds=0.,status='incomplete',estimate=estimate)
            atomic_json(out/'state.json',state)
        if (out/'complete.json').exists():return state
        if state['next_index']<len(frame) and max_new_shards!=0:
            import torch
            torch.set_num_threads(threads)
            torch.backends.cudnn.benchmark=False
            with_raw=RawSGFs(cfg,frame.iloc[state['next_index']:])
            try:
                init=time.perf_counter();net=katago.HumanSLNet('3k',device=device,precision=precision)
                if net.checkpoint.resolve()!=local(expected['checkpoint']['path']):raise ValueError('Wrong network dependency')
                encoder=katago.InputEncoder(net.config)
                initialization=time.perf_counter()-init;new=0
                while state['next_index']<len(frame) and (max_new_shards is None or new<max_new_shards):
                    require_capacity(out,estimate['largest_pending_shard_bytes'],reserve_gib=12,margin_gib=.25)
                    start=state['next_index'];stop=min(start+games_per_shard,len(frame));part=frame.iloc[start:stop]
                    begin=time.perf_counter();values=[];positions=0
                    for row in part.itertuples():
                        text=with_raw.read(row);value,n=aggregate_one(net,encoder,text,row.color,batch_positions)
                        if n!=row.own_positions:raise ValueError('Own-turn count changed')
                        values.append(value);positions+=n
                    name=f'aggregate_{start:07d}_{uuid.uuid4().hex}.npz';temporary=out/(name+'.pending')
                    with temporary.open('wb') as f:
                        np.savez(f,inputs_fp16=np.stack(values),logical_row=part.logical_row.to_numpy(np.int64),
                                 color=part.color.to_numpy(dtype=str),player_id=part.player_id.to_numpy(dtype=str))
                        f.flush();os.fsync(f.fileno())
                    with np.load(temporary,allow_pickle=False) as z:
                        if z['inputs_fp16'].tobytes()!=np.stack(values).tobytes():raise ValueError('Aggregate write/read mismatch')
                    dest=out/name;os.replace(temporary,dest)
                    seconds=time.perf_counter()-begin
                    state['shards'].append(dict(path=name,sha256=file_sha256(dest),bytes=dest.stat().st_size,
                        start=start,stop=stop,positions=positions,compute_seconds=seconds,network_initialization_seconds=initialization if new==0 else 0))
                    state.update(next_index=stop,positions=state['positions']+positions,compute_seconds=state['compute_seconds']+seconds)
                    atomic_json(out/'state.json',state);new+=1
                    print(f'Committed {stop}/{len(frame)} games; {state["positions"]} positions',flush=True)
                if device=='cpu' and torch.cuda.is_initialized():raise RuntimeError('Unexpected CUDA initialization')
            finally:with_raw.close()
        checked_state(out,expected,frame)
        if state['next_index']==len(frame):
            state['status']='complete';atomic_json(out/'state.json',state)
            atomic_json(out/'complete.json',dict(complete=True,scope=expected['selection_scope'],rows=len(frame),
                state_sha256=file_sha256(out/'state.json'),smoke_only=not full,acceptance_eligible=False,
                per_move_files_written=False,historical_bf16_parity_certified=False))
        return state


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--binding',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    g=p.add_mutually_exclusive_group(required=True);g.add_argument('--all',action='store_true');g.add_argument('--logical-rows')
    p.add_argument('--execute',action='store_true');p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--precision',choices=['fp32','bf16'],default='fp32');p.add_argument('--batch-positions',type=int,default=2)
    p.add_argument('--games-per-shard',type=int,default=32);p.add_argument('--threads',type=int,default=2)
    p.add_argument('--max-new-shards',type=int)
    a=p.parse_args();rows=None if a.logical_rows is None else list(map(int,a.logical_rows.split(',')))
    result=run(a.binding,a.out,logical_rows=rows,full=a.all,execute=a.execute,device=a.device,precision=a.precision,
        batch_positions=a.batch_positions,games_per_shard=a.games_per_shard,threads=a.threads,max_new_shards=a.max_new_shards)
    print(json.dumps({k:v for k,v in result.items() if k not in ('contract','shards')},indent=2))


if __name__=='__main__':main()
