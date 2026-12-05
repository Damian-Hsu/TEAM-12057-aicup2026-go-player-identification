"""H-S scratch relation scorer over all observed HumanSL moves.

The input cache and competition baselines are frozen. The model itself never
uses candidate order, opponent IDs, log-p, K1, or official features.
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


def rope(x: torch.Tensor, ply: torch.Tensor) -> torch.Tensor:
    """Apply rotary positions to (game, heads, moves, head_width)."""
    width = x.shape[-1]
    power = torch.arange(0, width, 2, device=x.device, dtype=torch.float32) / width
    angle = ply.float()[:, None, :, None] * torch.exp(-math.log(10000.) * power)
    u,v = x[...,::2],x[...,1::2]
    co,si = angle.cos().to(x.dtype),angle.sin().to(x.dtype)
    return torch.stack((u*co-v*si,v*co+u*si),dim=-1).flatten(-2)


class Feed(nn.Module):
    def __init__(self,d: int,dropout: float):
        super().__init__()
        self.norm=nn.LayerNorm(d)
        self.net=nn.Sequential(nn.Linear(d,d*4),nn.GELU(),nn.Dropout(dropout),nn.Linear(d*4,d),nn.Dropout(dropout))

    def forward(self,x):
        return x+self.net(self.norm(x))


class Attention(nn.Module):
    def __init__(self,d: int,heads: int,dropout: float):
        super().__init__()
        self.heads=heads
        self.dropout=dropout
        self.q,self.k,self.v,self.out=(nn.Linear(d,d) for _ in range(4))

    def split(self,x):
        return x.reshape(*x.shape[:2],self.heads,-1).transpose(1,2)

    def forward(self,q,kv,valid=None,ply=None):
        a,b,c=self.split(self.q(q)),self.split(self.k(kv)),self.split(self.v(kv))
        if ply is not None:
            a,b=rope(a,ply),rope(b,ply)
        mask=None if valid is None else valid[:,None,None,:]
        z=F.scaled_dot_product_attention(a,b,c,attn_mask=mask,dropout_p=self.dropout if self.training else 0.)
        return self.out(z.transpose(1,2).flatten(2))


class SelfBlock(nn.Module):
    def __init__(self,d,heads,dropout):
        super().__init__()
        self.attention=Attention(d,heads,dropout)
        self.norm=nn.LayerNorm(d)
        self.delta=nn.Dropout(dropout)
        self.ff=Feed(d,dropout)

    def forward(self,x,valid=None,ply=None):
        base=self.norm(x)
        return self.ff(x+self.delta(self.attention(base,base,valid,ply)))


class CrossBlock(nn.Module):
    def __init__(self,d,heads,dropout):
        super().__init__()
        self.norm=nn.LayerNorm(d)
        self.attention=Attention(d,heads,dropout)
        self.delta=nn.Dropout(dropout)
        self.ff=Feed(d,dropout)

    def forward(self,q,r):
        a,b=self.norm(q),self.norm(r)
        dq=self.attention(a,b)
        dr=self.attention(b,a)
        return self.ff(q+self.delta(dq)),self.ff(r+self.delta(dr))


class HS(nn.Module):
    """2 per-game + 1 side + 2 pair layers, with reusable 16-token game descriptors."""
    def __init__(self,d: int=128,heads: int=4,latents: int=16,dropout: float=.1,
                 game_chunk: int=16,pair_chunk: int=8):
        super().__init__()
        if d%(2*heads): raise ValueError("head width must be even for rotary positions")
        self.width,self.game_chunk,self.pair_chunk=d,game_chunk,pair_chunk
        self.project=nn.Linear(768,d)
        self.colour=nn.Embedding(2,d)
        self.role=nn.Embedding(2,d)
        self.intra=nn.ModuleList([SelfBlock(d,heads,dropout) for _ in range(2)])
        self.latent=nn.Parameter(torch.randn(latents,d)/math.sqrt(d))
        self.induce=Attention(d,heads,dropout)
        self.induce_norm=nn.LayerNorm(d)
        self.induce_feed=Feed(d,dropout)
        self.side=SelfBlock(d,heads,dropout)
        self.relation=nn.ModuleList([CrossBlock(d,heads,dropout) for _ in range(2)])
        self.readout_norm=nn.LayerNorm(2*d)
        self.readout=nn.Linear(2*d,1)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

    def compress_games(self,feats,ply,valid,colour):
        chunks=[]
        for a,b,c,colour_ in zip(*(x.split(self.game_chunk) for x in (feats,ply,valid,colour)),strict=True):
            h=self.project(a)+self.colour(colour_)[:,None]
            for layer in self.intra:
                h=layer(h,c,b)
            z=self.latent[None].expand(len(a),-1,-1)
            chunks.append(self.induce_feed(z+self.induce(z,self.induce_norm(h),c)))
        return torch.cat(chunks)

    def encode_side(self,descriptors,slots,role: int):
        v=descriptors[slots].flatten(1,2)
        # The role is constant within a side; there is no whole-game order embedding.
        return self.side(v+self.role.weight[role])

    def compare(self,query,ref,interact: bool=True):
        pairs=torch.cartesian_prod(torch.arange(len(query),device=query.device),
                                   torch.arange(len(ref),device=ref.device))
        logits=[]
        for idx in pairs.split(self.pair_chunk):
            i,j=idx.unbind(1)
            a,b=query[i],ref[j]
            if interact:
                for layer in self.relation:
                    a,b=layer(a,b)
            a,b=a.mean(1),b.mean(1)
            pair=torch.cat([a*b,(a-b).abs()],dim=-1)
            logits.append(self.readout(self.readout_norm(pair)).flatten())
        return torch.cat(logits).reshape(len(query),len(ref))

    def forward(self,feats,ply,valid,colour,query_slots,reference_slots,interact: bool=True):
        z=self.compress_games(feats,ply,valid,colour)
        return self.compare(self.encode_side(z,query_slots,0),self.encode_side(z,reference_slots,1),interact)


"""H-S side relation with a permutation-equivariant same-game attention bias."""


import torch
from torch import nn
from torch.nn import functional as F




class SameGameSide(SelfBlock):
    def __init__(self,d,heads,dropout):
        super().__init__(d,heads,dropout)
        self.game_bias=nn.Parameter(torch.zeros(2))

    def forward(self,x,latents_per_game: int):
        base=self.norm(x)
        a=self.attention
        q,k,v=a.split(a.q(base)),a.split(a.k(base)),a.split(a.v(base))
        group=torch.arange(x.shape[1],device=x.device)//latents_per_game
        relation=group[:,None].eq(group[None,:]).long()
        bias=self.game_bias[relation].to(q.dtype)
        z=F.scaled_dot_product_attention(q,k,v,attn_mask=bias,dropout_p=a.dropout if self.training else 0.)
        state=x+self.delta(a.out(z.transpose(1,2).flatten(2)))
        return self.ff(state)


class HSv2(HS):
    """Retain v1 input/output and add game membership to side attention only."""
    def __init__(self,d: int=128,heads: int=4,latents: int=16,dropout: float=.1,
                 game_chunk: int=16,pair_chunk: int=8):
        super().__init__(d,heads,latents,dropout,game_chunk,pair_chunk)
        old=self.side.state_dict()
        self.side=SameGameSide(d,heads,dropout)
        missing,unexpected=self.side.load_state_dict(old,strict=False)
        if list(missing)!=["game_bias"] or unexpected:
            raise ValueError("unexpected change to side architecture")

    def encode_side(self,descriptors,slots,role: int):
        v=descriptors[slots].flatten(1,2)
        return self.side(v+self.role.weight[role],descriptors.shape[1])


# Everything above preserves the archived model mathematics/state keys.
# Everything below is portable I/O/CLI code; no original workspace is imported.
import argparse
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import numpy as np


def file_sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()


def resolve_file(root,value):
    p=Path(value).expanduser()
    return p.resolve() if p.is_absolute() else (root/p).resolve()


class FeatureBank:
    """Read external own-move arrays without copying them into this package.

    Accepts the manifest produced by tools.features.extract (vectors/bounds/turns)
    or explicit paths under features/bounds/turns. A bank-list manifest with
    ``banks: [manifest paths]`` makes several local banks one keyed view.
    Source player/role metadata is supplied separately by the training config.
    """
    def __init__(self,manifest):
        self.manifest=Path(manifest).expanduser().resolve()
        self.spec=json.loads(self.manifest.read_text(encoding='utf-8-sig'))
        self.keys=[];self.records={};self.arrays=[];self.input_manifests=[]
        try:self._add(self.manifest,self.spec)
        except BaseException:
            self.close();raise

    def _add(self,path,spec):
        root=path.parent
        if 'banks' in spec:
            for item in spec['banks']:
                p=resolve_file(root,item);self._add(p,json.loads(p.read_text(encoding='utf-8-sig')))
            return
        xfile=resolve_file(root,spec.get('features','vectors.npy'))
        bfile=resolve_file(root,spec.get('bounds','bounds.npy'))
        tfile=resolve_file(root,spec.get('turns','turns.npy'))
        x=np.load(xfile,mmap_mode='r',allow_pickle=False)
        # Track each successfully opened mmap before any subsequent I/O/validation.
        bank=len(self.arrays);self.arrays.append((x,))
        bounds=np.load(bfile,allow_pickle=False);turns=np.load(tfile,mmap_mode='r',allow_pickle=False);self.arrays[bank]=(x,bounds,turns)
        keys=[str(k) for k in spec['game_keys']];colors=list(spec['game_colors'])
        if x.ndim!=2 or x.shape[1]!=768 or x.dtype not in (np.float16,np.float32):raise ValueError('Expected FP16/FP32 raw768 own-move bank')
        if bounds.dtype.kind not in 'iu' or turns.dtype.kind not in 'iu' or bounds.shape!=(len(keys)+1,) or len(keys)!=len(colors) or bounds[0]!=0 or bounds[-1]!=len(x) or np.any(np.diff(bounds)<=0) or len(turns)!=len(x):raise ValueError('Invalid bank axes')
        if spec.get('representation','raw')!='raw':raise ValueError('HS requires raw [boardmean384|played384], not policy-centered input')
        for i,(k,c) in enumerate(zip(keys,colors,strict=True)):
            if k in self.records or c not in ('B','W'):raise ValueError('Duplicate game key or invalid target color')
            self.records[k]=(bank,i,c);self.keys.append(k)
        self.input_manifests.append(dict(path=str(path),sha256=file_sha256(path),features=str(xfile),bounds=str(bfile),turns=str(tfile),teacher=spec.get('teacher'),profile=spec.get('profile'),representation=spec.get('representation')))

    def game(self,key):
        bank,i,color=self.records[str(key)];x,b,t=self.arrays[bank];a,z=map(int,b[i:i+2]);return x[a:z],t[a:z],color

    def close(self):
        """Release mmap handles explicitly, including on Windows."""
        for values in self.arrays:
            for value in values:
                handle=getattr(value,'_mmap',None)
                if handle is not None:handle.close()
        self.arrays.clear()

    def normalizer(self,keys):
        total=np.zeros(768,np.float64);squares=np.zeros(768,np.float64);n=0
        for key in keys:
            x=self.game(key)[0].astype(np.float64);total+=x.sum(0);squares+=(x*x).sum(0);n+=len(x)
        if not n:raise ValueError('No source-gradient moves for normalizer')
        mu=total/n;sd=np.maximum(squares/n-mu*mu,1e-10)**.5
        return mu.astype(np.float32),sd.astype(np.float32)

    def pack(self,reference_keys,query_keys,device,mu,sd):
        # Same query-first insertion order, normalization and zero padding as legacy packed().
        keys=list(dict.fromkeys(k for group in query_keys+reference_keys for k in group))
        if not keys:raise ValueError('Empty game request')
        rows=[self.game(k) for k in keys];lengths=np.array([len(x) for x,_,_ in rows]);width=int(lengths.max())
        pos=np.concatenate([i*width+np.arange(n) for i,n in enumerate(lengths)])
        flat=torch.from_numpy(np.concatenate([x for x,_,_ in rows])).to(device).float()
        at=torch.as_tensor(pos,device=device)
        feats=torch.zeros(len(keys)*width,768,device=device).index_copy_(0,at,(flat-mu)/sd)
        ply=torch.zeros(len(keys)*width,dtype=torch.long,device=device).index_copy_(0,at,torch.as_tensor(np.concatenate([t for _,t,_ in rows]),device=device,dtype=torch.long))
        valid=torch.zeros(len(keys)*width,dtype=torch.bool,device=device);valid[at]=True
        colors=torch.tensor([c=='W' for _,_,c in rows],device=device,dtype=torch.long);lookup={k:i for i,k in enumerate(keys)}
        def slots(groups):return torch.tensor([[lookup[k] for k in g] for g in groups],device=device,dtype=torch.long)
        return (feats.reshape(len(keys),width,768),ply.reshape(len(keys),width),valid.reshape(len(keys),width),colors,slots(query_keys),slots(reference_keys))


def load_normalizer(path,device='cpu'):
    with np.load(path,allow_pickle=False) as n:
        names=('mu','sd') if 'mu' in n else ('mean','std')
        a,b=(np.array(n[k],dtype=np.float32,copy=True) for k in names)
    if a.shape!=(768,) or b.shape!=(768,) or not np.isfinite(a).all() or not np.isfinite(b).all() or np.any(b<=0):raise ValueError('Invalid HS normalizer')
    return tuple(torch.from_numpy(x).to(device) for x in (a,b))


def validate_hs_bank(bank):
    """H-S consumes HumanSL3K raw768; FeatureBank itself also serves paired9D."""
    verified=True
    for rec in bank.input_manifests:
        teacher=rec.get('teacher');profile=rec.get('profile');representation=rec.get('representation')
        if teacher is not None and str(teacher).lower() not in ('humansl','humansl3k'):raise ValueError('H-S requires HumanSL teacher, not standard KataGo')
        if profile is not None and str(profile).lower() not in ('3k','12','rank12'):raise ValueError('H-S requires HumanSL3K profile;9D cannot substitute')
        if representation is not None and representation!='raw':raise ValueError('H-S requires raw boardmean|played768')
        verified &= teacher is not None and profile is not None and representation is not None
    return dict(declared_HumanSL3K_raw_profile_verified=bool(verified),legacy_undeclared_profile_present=not verified)


def autocast_context(device,precision):
    dev=torch.device(device)
    if precision=='bf16':
        if dev.type!='cuda':raise ValueError('Historical BF16 route requires CUDA; use fp32 on CPU')
        return torch.autocast('cuda',dtype=torch.bfloat16)
    if precision!='fp32':raise ValueError('Expected fp32 or bf16')
    return nullcontext()


def load_model(checkpoint,device='cpu',game_chunk=384,pair_chunk=1024,expected_sha256=None):
    if expected_sha256 and file_sha256(checkpoint)!=expected_sha256:raise ValueError('Checkpoint SHA mismatch')
    cp=torch.load(checkpoint,map_location='cpu',weights_only=False)
    state=cp.get('ema',cp.get('model',cp))
    if state['project.weight'].shape[1]!=768:raise ValueError('HumanSL input width must be 768')
    model=HSv2(d=state['project.weight'].shape[0],heads=4,latents=state['latent'].shape[0],game_chunk=game_chunk,pair_chunk=pair_chunk)
    model.load_state_dict(state,strict=True);model.to(device).eval().requires_grad_(False)
    return model,cp


@torch.inference_mode()
def encode_games(model,bank,keys,normalizer,device='cpu',precision='fp32',staging_chunk=128):
    mu,sd=normalizer;out=[]
    for start in range(0,len(keys),staging_chunk):
        part=keys[start:start+staging_chunk]
        args=bank.pack([],[[k] for k in part],device,mu,sd)
        with autocast_context(device,precision):out.append(model.compress_games(*args[:4]).float().cpu())
    return torch.cat(out).numpy()


@torch.inference_mode()
def score_groups(model,descriptors,game_keys,candidates,queries,device='cpu',precision='fp32',reference_chunk=64):
    """Return raw [query,candidate] scores; never read query truth or refit weights."""
    loc={str(k):i for i,k in enumerate(game_keys)}
    if len(loc)!=len(game_keys):raise ValueError('Descriptor keys not unique')
    refs=[c['reference_game_ids'] for c in candidates];qgroups=[q['game_ids'] for q in queries]
    if not refs or any(len(r)!=10 or len(set(r))!=10 for r in refs):raise ValueError('Expected ten distinct reference games per candidate')
    flatrefs=[k for r in refs for k in r]
    if len(flatrefs)!=len(set(flatrefs)):raise ValueError('Reference game appears under multiple candidates')
    if any(len(q) not in (1,2,3,5) or len(set(q))!=len(q) for q in qgroups):raise ValueError('Queries require1/2/3/5distinct games')
    if set(k for r in refs for k in r)&set(k for q in qgroups for k in q):raise ValueError('Reference/query game overlap')
    expected=(len(game_keys),model.latent.shape[0],model.width)
    if tuple(descriptors.shape)!=expected:raise ValueError('Descriptor axis/model shape mismatch')
    z=torch.tensor(np.asarray(descriptors),device=device,dtype=torch.float32)
    def slots(rows):return torch.tensor([[loc[str(k)] for k in r] for r in rows],device=device,dtype=torch.long)
    with autocast_context(device,precision):
        r=torch.cat([model.encode_side(z,slots(refs[a:a+reference_chunk]),1) for a in range(0,len(refs),reference_chunk)])
        result=np.empty((len(queries),len(candidates)),np.float32)
        for nq in (1,2,3,5):
            ix=[i for i,g in enumerate(qgroups) if len(g)==nq]
            if ix:
                q=model.encode_side(z,slots([qgroups[i] for i in ix]),0)
                result[ix]=model.compare(q,r).float().cpu().numpy()
    if not np.isfinite(result).all():raise ValueError('Nonfinite HS score')
    return result


@torch.inference_mode()
def compare_pair_features(model,query,reference):
    """The exact compare() forward, also exposing normalized256 pair features."""
    pairs=torch.cartesian_prod(torch.arange(len(query),device=query.device),torch.arange(len(reference),device=reference.device));raw=[];hidden=[]
    for idx in pairs.split(model.pair_chunk):
        i,j=idx.unbind(1);a,b=query[i],reference[j]
        for layer in model.relation:a,b=layer(a,b)
        a,b=a.mean(1),b.mean(1);h=model.readout_norm(torch.cat([a*b,(a-b).abs()],dim=-1));hidden.append(h.float());raw.append(model.readout(h).flatten().float())
    return torch.cat(raw).reshape(len(query),len(reference)),torch.cat(hidden).reshape(len(query),len(reference),256)


@torch.inference_mode()
def score_groups_with_pair_features(model,descriptors,game_keys,candidates,queries,device='cpu',precision='fp32',reference_chunk=64):
    loc={str(k):i for i,k in enumerate(game_keys)};z=torch.tensor(np.asarray(descriptors),device=device,dtype=torch.float32)
    def slots(rows):return torch.tensor([[loc[str(k)] for k in r] for r in rows],device=device,dtype=torch.long)
    refs=[c['reference_game_ids'] for c in candidates];qgroups=[q['game_ids'] for q in queries]
    if len(loc)!=len(game_keys) or descriptors.shape!=(len(game_keys),model.latent.shape[0],model.width):raise ValueError('Descriptor keys/model geometry mismatch')
    if not refs or any(len(r)!=10 or len(set(r))!=10 for r in refs) or any(len(q) not in (1,2,3,5) or len(set(q))!=len(q) for q in qgroups):raise ValueError('Expected ten distinct games per candidate and one, two, three or five distinct games per query')
    flatref=[str(k) for rr in refs for k in rr];flatq=[str(k) for qq in qgroups for k in qq]
    if len(flatref)!=len(set(flatref)) or set(flatref)&set(flatq):raise ValueError('Duplicate physical reference or reference/query overlap')
    scores=np.empty((len(queries),len(candidates)),np.float32);hidden=np.empty((*scores.shape,256),np.float32)
    with autocast_context(device,precision):
        r=torch.cat([model.encode_side(z,slots(refs[a:a+reference_chunk]),1) for a in range(0,len(refs),reference_chunk)])
        for nq in (1,2,3,5):
            ix=[i for i,g in enumerate(qgroups) if len(g)==nq]
            if ix:
                q=model.encode_side(z,slots([qgroups[i] for i in ix]),0);raw,h=compare_pair_features(model,q,r);scores[ix]=raw.cpu().numpy();hidden[ix]=h.cpu().numpy()
    return scores,hidden


def main(argv=None):
    p=argparse.ArgumentParser(description='Encode moves and compare queries with ten reference games per candidate using frozen relation weights')
    sub=p.add_subparsers(dest='command',required=True)
    for name in ('encode','score','pairs'):
        s=sub.add_parser(name);s.add_argument('--checkpoint',required=True);s.add_argument('--output',required=True)
        s.add_argument('--device',default='cpu');s.add_argument('--precision',choices=('fp32','bf16'),default='fp32')
        s.add_argument('--game-chunk',type=int,default=384);s.add_argument('--pair-chunk',type=int,default=1024);s.add_argument('--torch-threads',type=int,default=2);s.add_argument('--checkpoint-sha256')
    sub.choices['encode'].add_argument('--features',required=True);sub.choices['encode'].add_argument('--normalizer',required=True);sub.choices['encode'].add_argument('--staging-chunk',type=int,default=128)
    sub.choices['score'].add_argument('--descriptors',required=True);sub.choices['score'].add_argument('--pool',required=True)
    sub.choices['pairs'].add_argument('--descriptors',required=True);sub.choices['pairs'].add_argument('--pool',required=True)
    a=p.parse_args(argv);torch.set_num_threads(a.torch_threads);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
    out=Path(a.output).resolve()
    if out.exists():raise FileExistsError('Preserve existing output: '+str(out))
    model,_=load_model(a.checkpoint,a.device,a.game_chunk,a.pair_chunk,a.checkpoint_sha256)
    if a.command=='encode':
        bank=FeatureBank(a.features)
        try:
            contract=validate_hs_bank(bank);norm=load_normalizer(a.normalizer,a.device);d=encode_games(model,bank,bank.keys,norm,a.device,a.precision,a.staging_chunk)
            out.mkdir(parents=True);np.save(out/'descriptors.npy',d)
            (out/'manifest.json').write_text(json.dumps(dict(schema='s045-hs-game-descriptors-v1',game_keys=bank.keys,shape=list(d.shape),dtype=str(d.dtype),checkpoint_sha256=file_sha256(a.checkpoint),normalizer_sha256=file_sha256(a.normalizer),features=bank.input_manifests,profile_contract=contract,precision=a.precision,device=a.device,query_truth_used=False),indent=2),encoding='utf8')
        finally:bank.close()
    else:
        if a.command=='score' and out.suffix!='.npz':raise ValueError('Score output must end in .npz')
        path=Path(a.descriptors);meta=json.loads((path/'manifest.json').read_text());pool=json.loads(Path(a.pool).read_text(encoding='utf-8-sig'))
        if meta['checkpoint_sha256']!=file_sha256(a.checkpoint):raise ValueError('Descriptor/checkpoint identity mismatch')
        if a.command=='pairs':
            s,h=score_groups_with_pair_features(model,np.load(path/'descriptors.npy',mmap_mode='r'),meta['game_keys'],pool['candidates'],pool['queries'],a.device,a.precision);out.mkdir(parents=True);np.save(out/'h.npy',h);target=out/'scores.npz'
        else:s=score_groups(model,np.load(path/'descriptors.npy',mmap_mode='r'),meta['game_keys'],pool['candidates'],pool['queries'],a.device,a.precision);out.parent.mkdir(parents=True,exist_ok=True);target=out
        np.savez(target,raw_hs=s,candidates=np.array([c['candidate_id'] for c in pool['candidates']]),question_ids=np.array([q['question_id'] for q in pool['queries']]),num_games=np.array([len(q['game_ids']) for q in pool['queries']]),ordered_top5=np.argsort(-s,axis=1,kind='stable')[:,:5])
        if a.command=='pairs':(out/'pair_receipt.json').write_text(json.dumps(dict(checkpoint_sha256=file_sha256(a.checkpoint),h_shape=list(h.shape),raw_shape=list(s.shape),h_sha256=file_sha256(out/'h.npy'),raw_scores_sha256=file_sha256(target),descriptor_manifest_sha256=file_sha256(path/'manifest.json'),precision=a.precision,device=a.device,source='New pool descriptors and frozen model; no historical pair cache',internal_Full32_requires='HS50 EMA51000, not main r1'),indent=2),encoding='utf8')
    print(json.dumps(dict(passed=True,command=a.command,output=str(out))))


if __name__=='__main__':main()

