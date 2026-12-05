"""Bind permitted SGFs and regenerate standalone human-retrieval training inputs."""
from __future__ import annotations
import argparse,csv,hashlib,json,os,time
from pathlib import Path
import numpy as np
import pandas as pd
from .. import PROJECT_ROOT
from ..features.index import file_sha256
from ..features.import_archive import without_root_hd
from ..features import katago
from ..modeling.standalone_retrieval import aggregate_game
from ..storage import require_capacity


def local(path):
    path=(PROJECT_ROOT/path).resolve();path.relative_to(PROJECT_ROOT)
    return path


def bind(roster_path,out):
    roster_path,out=local(roster_path),local(out)
    if out.exists():raise FileExistsError(out)
    roster=pd.read_parquet(roster_path)
    if not np.array_equal(roster.logical_row,np.arange(len(roster))):raise ValueError('Noncanonical roster order')
    wanted=set(roster.sgf_sha256);matches={};sources=[]
    csv.field_size_limit(1<<30)
    for source in sorted((PROJECT_ROOT/'_training').glob('train_*.csv')):
        source=local(source)
        with source.open(encoding='utf8',newline='') as f:
            for row_number,row in enumerate(csv.DictReader(f)):
                text=row['sgf_content'];raw=hashlib.sha256(text.encode()).hexdigest()
                old=hashlib.sha256(without_root_hd(text).encode()).hexdigest()
                scopes={raw:'raw'}
                if old!=raw:scopes[old]='without_root_hd'
                for sha,scope in scopes.items():
                    if sha not in wanted:continue
                    record=dict(source_file=source.relative_to(PROJECT_ROOT).as_posix(),source_row=row_number,
                        source_col='sgf_content',raw_sgf_sha256=raw,hash_scope=scope,
                        raw_game_id=row['game_id'],rank=row['rank'],raw_player_id=row['player_id'],raw_color=row['color'],
                        own_positions=len(katago.own_turns(text,row['color'])))
                    if sha in matches and matches[sha]!=record:raise ValueError('Ambiguous source SGF: '+sha)
                    matches[sha]=record
        sources.append(dict(path=source.relative_to(PROJECT_ROOT).as_posix(),sha256=file_sha256(source),bytes=source.stat().st_size))
        print(source.name,len(matches),'matched hashes',flush=True)
    bound=[];missing=[]
    for row in roster.itertuples():
        record=matches.get(row.sgf_sha256)
        if record is None:missing.append(int(row.logical_row));continue
        if row.player_id!=record['raw_player_id'] or row.color!=record['raw_color']:
            raise ValueError(f'Player/color differs at logical row {row.logical_row}')
        bound.append(dict(logical_row=int(row.logical_row),**record))
    out.mkdir(parents=True)
    frame=pd.DataFrame(bound);frame.to_parquet(out/'bindings.parquet',index=False)
    manifest=dict(functional_family='standalone_human_retrieval',roster=dict(path=roster_path.relative_to(PROJECT_ROOT).as_posix(),sha256=file_sha256(roster_path)),
        bindings=dict(path=(out/'bindings.parquet').relative_to(PROJECT_ROOT).as_posix(),sha256=file_sha256(out/'bindings.parquet')),
        raw_sources=sources,rows=len(roster),bound_rows=len(bound),missing_rows=missing,
        hash_scopes=frame.hash_scope.value_counts().to_dict() if len(frame) else {},
        complete=len(bound)==len(roster),features_generated=False,acceptance_eligible=False)
    (out/'binding_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf8')
    return manifest


def smoke(binding_path,out):
    """One complete real training game, CPU FP32 forward; never a full-precision acceptance run."""
    os.environ['CUDA_VISIBLE_DEVICES']=''
    import torch
    binding_path,out=local(binding_path),local(out)
    if out.exists():raise FileExistsError(out)
    cfg=json.loads(binding_path.read_text(encoding='utf8'))
    roster_path=local(cfg['roster']['path']);bind_path=local(cfg['bindings']['path'])
    if file_sha256(roster_path)!=cfg['roster']['sha256'] or file_sha256(bind_path)!=cfg['bindings']['sha256']:
        raise ValueError('Roster/binding integrity failed')
    roster=pd.read_parquet(roster_path);bound=pd.read_parquet(bind_path)
    selected=bound.merge(roster[['logical_row','episode_train_player','player_id','color']],on='logical_row',validate='one_to_one')
    selected=selected[selected.episode_train_player & (selected.own_positions>0)].sort_values(['own_positions','logical_row']).iloc[0]
    source=local(selected.source_file);pin=next(s for s in cfg['raw_sources'] if s['path']==selected.source_file)
    if file_sha256(source)!=pin['sha256']:raise ValueError('Raw source SHA changed')
    with source.open(encoding='utf8',newline='') as f:
        row=next(r for i,r in enumerate(csv.DictReader(f)) if i==selected.source_row)
    text=row['sgf_content']
    if hashlib.sha256(text.encode()).hexdigest()!=selected.raw_sgf_sha256:raise ValueError('Raw SGF changed')
    if row['player_id']!=selected.player_id or row['color']!=selected.color:raise ValueError('Training label changed')
    require_capacity(out,16*1024**2,reserve_gib=12,margin_gib=.25)
    torch.set_num_threads(2)
    dependency=local(katago.HUMANSL_CHECKPOINT)
    start=time.perf_counter();net=katago.HumanSLNet('3k',device='cpu',precision='fp32')
    if net.checkpoint.resolve()!=dependency:raise ValueError('Unexpected frozen extraction dependency')
    encoder=katago.InputEncoder(net.config)
    inputs=encoder.encode(text,selected.color,katago.own_turns(text,selected.color))
    stripped=encoder.encode(without_root_hd(text),selected.color,katago.own_turns(text,selected.color))
    for field in ('spatial','global_input','policy_index','turns'):
        np.testing.assert_array_equal(getattr(inputs,field),getattr(stripped,field))
    values=[]
    for lo in range(0,len(inputs.turns),2):
        values.append(net.forward(inputs.spatial[lo:lo+2],inputs.global_input[lo:lo+2],inputs.policy_index[lo:lo+2])[:,:768].astype(np.float16))
        print('CPU positions',min(lo+2,len(inputs.turns)),len(inputs.turns),flush=True)
    raw=np.concatenate(values)
    aggregate=aggregate_game(raw,np.asarray(inputs.turns))
    # The source trainer loads FP16 aggregate banks into an FP32 matrix.
    training=aggregate.astype(np.float16).astype(np.float32)
    assert training.shape==(2304,) and np.isfinite(training).all()
    assert not torch.cuda.is_initialized()
    out.mkdir(parents=True)
    np.savez(out/'training_input.npz',raw768=raw,turns=np.asarray(inputs.turns,np.int32),aggregate_fp32=aggregate,training_input=training)
    result=dict(functional_family='standalone_human_retrieval',complete_game=True,logical_row=int(selected.logical_row),
        raw_sgf_sha256=selected.raw_sgf_sha256,roster_sgf_sha256=roster.iloc[int(selected.logical_row)].sgf_sha256,
        hash_scope=selected.hash_scope,source_file=selected.source_file,source_row=int(selected.source_row),
        player_id=selected.player_id,color=selected.color,positions=len(inputs.turns),
        checkpoint=dict(path=net.checkpoint.relative_to(PROJECT_ROOT).as_posix(),sha256=file_sha256(net.checkpoint),role='frozen_public_upstream_dependency'),
        profile='inverse_rank_12',replay_rule=katago.REPLAY_RULES['chinese_replay'],
        root_hd_removal_inputs_identical=True,torch=torch.__version__,
        extractor_source_sha256=file_sha256(Path(katago.__file__)),
        forward_precision='fp32',raw_storage='float16',aggregate_storage='float16',training_input_dtype='float32',
        training_input_shape=[2304],gpu_used=False,archived_team_weights_or_features_read=False,
        seconds=time.perf_counter()-start,smoke_only=True,acceptance_eligible=False,
        limit='CPU FP32 forward verifies the rebuild path; historical BF16 GPU/runtime parity is not certified.',
        output_sha256=file_sha256(out/'training_input.npz'))
    (out/'receipt.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--roster',type=Path);g.add_argument('--cpu-smoke',type=Path,metavar='BINDING_MANIFEST')
    p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    print(json.dumps(bind(a.roster,a.out) if a.roster else smoke(a.cpu_smoke,a.out),indent=2),flush=True)


if __name__=='__main__':main()
