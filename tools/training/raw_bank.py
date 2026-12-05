"""Plan or rebuild pinned source sequence features from project-local raw SGFs."""
from pathlib import Path
import argparse,csv,hashlib,json,os
import numpy as np
import pandas as pd
from .. import PROJECT_ROOT
from ..features import katago
from ..features.recipes import EXTRACTORS
from ..modeling.temporal_cnn import file_sha256
from ..storage import require_capacity,GIB
from .portability import project_path,raw_config_preflight

def load_inputs(config,root=PROJECT_ROOT,limit_games=None):
    root=Path(root).resolve();raw_config_preflight(config,root=root)
    cfg=json.loads(project_path(config,root=root).read_text(encoding='utf8'))
    roster=pd.read_parquet(project_path(cfg['roster']['path'],root=root))
    if limit_games is not None:roster=roster.iloc[:limit_games].copy()
    if not np.array_equal(roster.row,np.arange(len(roster))):raise ValueError('Noncanonical source row order')
    if roster.duplicated(['rank','game_id','color']).any():raise ValueError('Duplicate source perspectives')
    want={(r.rank,r.game_id,r.color):i for i,r in enumerate(roster.itertuples())};sgfs=[None]*len(roster)
    csv.field_size_limit(1<<30)
    for record in cfg['raw_sources']:
        if all(text is not None for text in sgfs):break
        with project_path(record['path'],root=root).open(encoding='utf8',newline='') as f:
            for row in csv.DictReader(f):
                index=want.get((row['rank'],row['game_id'],row['color']))
                if index is None:continue
                item=roster.iloc[index];text=row['sgf_content']
                if row['player_id']!=item.player_id or hashlib.sha256(text.encode()).hexdigest()!=item.sgf_sha256:
                    raise ValueError(f'Raw SGF identity/hash differs: {row["rank"]}/{row["game_id"]}/{row["color"]}; player_match={row["player_id"]==item.player_id}; actual_sha={hashlib.sha256(text.encode()).hexdigest()}; expected_sha={item.sgf_sha256}')
                chosen=tuple(int(v) for v in item.turns)
                if tuple(sorted(set(chosen)))!=chosen or not set(chosen)<=set(katago.own_turns(text,item.color)):
                    raise ValueError('Pinned target turns are not valid chronological own moves')
                sgfs[index]=text
    if any(text is None for text in sgfs):raise ValueError('Pinned source games missing from project raw CSVs')
    return cfg,roster,sgfs

def plan(config,*,root=PROJECT_ROOT):
    cfg,roster,_=load_inputs(config,root);positions=int(sum(map(len,roster.turns)))
    required=positions*768*2+len(roster)*128+1024**2
    out=project_path(cfg['output'],root=root,must_exist=False)
    import shutil
    free=shutil.disk_usage(root).free
    return dict(passed=True,portable_inputs=True,raw_games_verified=len(roster),positions=positions,
        bank_bytes=positions*768*2,additional_peak_bytes=required,free_gib=free/GIB,
        minimum_free_gib=required/GIB+10,capacity_ready=free>=required+10*GIB,
        extraction_started=False,external_cache_required=False)

def build(config,*,device='cuda',root=PROJECT_ROOT,smoke_positions=None):
    root=Path(root).resolve();cfg,roster,sgfs=load_inputs(config,root,1 if smoke_positions is not None else None)
    expected=EXTRACTORS[cfg['extractor']['name']]
    if expected.config_sha256!=cfg['extractor']['config_sha256']:raise ValueError('Extractor config changed')
    if file_sha256(Path(katago.__file__))!=cfg['extractor']['code_sha256']:raise ValueError('Extractor source changed')
    if expected.checkpoint().resolve()!=project_path(cfg['extractor']['checkpoint']['path'],root=root):raise ValueError('Extractor dependency is outside project')
    if not device.startswith('cuda') and expected.precision!='fp32' and smoke_positions is None:
        raise ValueError('Full rebuild must preserve pinned forward precision')
    if smoke_positions is not None:
        roster=roster.iloc[:1].copy();roster.at[0,'turns']=np.asarray(roster.iloc[0].turns)[:smoke_positions];sgfs=sgfs[:1]
    counts=np.array([len(x) for x in roster.turns],np.int64);bounds=np.r_[0,counts.cumsum()]
    output=cfg['output']+('_smoke' if smoke_positions is not None else '')
    out=project_path(output,root=root,must_exist=False)
    needed=int(bounds[-1])*768*2+len(roster)*128+1024**2
    budget=require_capacity(out,needed)
    if float(budget['reserve_gib'])<8.0:
        require_capacity(out,needed,reserve_gib=8.0,margin_gib=float(budget['margin_gib']))
    if out.exists():raise FileExistsError('Preserve existing raw rebuild output')
    out.mkdir(parents=True)
    array=np.lib.format.open_memmap(out/'features.pending.npy',mode='w+',dtype=np.float16,shape=(int(bounds[-1]),768))
    lookup={(hashlib.sha256(s.encode()).hexdigest(),str(r.color)):tuple(map(int,r.turns)) for s,r in zip(sgfs,roster.itertuples())}
    selector=lambda text,color:lookup[(hashlib.sha256(text.encode()).hexdigest(),color)]
    import torch
    torch.set_num_threads(2)
    net=expected.build(device)
    for i,values,turns in katago.encode_games(net,list(zip(sgfs,roster.color.astype(str))),workers=1,batch_positions=cfg['batch_positions'],select_turns=selector,encoder=expected.encoder):
        np.testing.assert_array_equal(turns,roster.iloc[i].turns)
        array[bounds[i]:bounds[i+1]]=values[:,:768].astype(np.float16);array.flush()
        (out/'progress.json').write_text(json.dumps(dict(completed_games=i+1,games=len(roster)))+'\n')
    array.flush();array._mmap.close();(out/'features.pending.npy').rename(out/'features.npy')
    training=np.flatnonzero(roster.role.to_numpy()=='train');training=training[np.argsort(roster.iloc[training].training_order)]
    held=np.flatnonzero(roster.role.to_numpy()=='holdout')
    np.savez(out/'layout.npz',bounds=bounds,labels=roster.class_index.to_numpy(np.int64),training=training,holdout=held)
    relative=lambda p:Path(os.path.relpath(p,out)).as_posix()
    bank=dict(banks=[dict(path='features.npy',sha256=file_sha256(out/'features.npy'))],layout=dict(path='layout.npz',sha256=file_sha256(out/'layout.npz')),
        data_origin='raw_sgf_project',already_normalized=False,complete=smoke_positions is None,
        raw_rebuild_manifest=dict(path=relative(project_path(config,root=root)),sha256=file_sha256(project_path(config,root=root))),
        precision=net.precision,smoke_only=smoke_positions is not None)
    (out/'bank.json').write_text(json.dumps(bank,indent=2)+'\n',encoding='utf8')
    return bank

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',required=True);p.add_argument('--execute',action='store_true')
    p.add_argument('--device',default='cuda');p.add_argument('--smoke-positions',type=int)
    a=p.parse_args();print(json.dumps(build(a.config,device=a.device,smoke_positions=a.smoke_positions) if a.execute else plan(a.config)),flush=True)

if __name__=='__main__':main()
