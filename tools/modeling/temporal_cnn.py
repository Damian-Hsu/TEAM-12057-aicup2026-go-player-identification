"""Portable historical two-layer CNNs, full own-move sequences and FP32 norm.

State names intentionally match the historical ``a/b/l1/l2/head/context``
checkpoints. No original-workspace import or data path is used.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .paths import resolve_path


def file_sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8<<20),b''):h.update(block)
    return h.hexdigest()


class HistoricalCNN(nn.Module):
    def __init__(self, dilation=1, dropout=.1):
        super().__init__()
        # Preserve initial RNG consumption of original Net before width replacement.
        self.a=nn.Conv1d(768,128,3,padding=1)
        self.b=nn.Conv1d(128,128,3,padding=dilation,dilation=dilation)
        self.l1=nn.LayerNorm(128);self.l2=nn.LayerNorm(128)
        self.head=nn.Linear(128,2000);self.drop=nn.Dropout(dropout)
        self.score_mode='affine';self.cosine_scale=32.

    def encode(self,x,mask):return features(self,x,mask)

    def logits(self,h):
        if self.score_mode=='affine':return self.head(h)
        if self.score_mode=='cosine':return self.cosine_scale*F.linear(F.normalize(h,dim=1),F.normalize(self.head.weight,dim=1))
        raise ValueError('Unsupported head score mode')

    def forward(self,x,mask):return self.logits(self.drop(self.encode(x,mask)))


def make_width_model(width,training_dropout=.1,second_dilation=1,residual_conv=False,phase_count=3,classes=1000):
    model=HistoricalCNN(1,training_dropout)
    model.a=nn.Conv1d(768,width,3,padding=1)
    model.b=nn.Conv1d(width,width,3,dilation=second_dilation,padding=second_dilation)
    model.l1=nn.LayerNorm(width);model.l2=nn.LayerNorm(width)
    model.head=nn.Linear(width,classes)
    model.pool_adapter=nn.Linear(phase_count*width,width,bias=False)
    model.phase_attention=nn.Conv1d(width,1,1,bias=False)
    model.use_phases=True;model.phase_count=phase_count
    nn.init.zeros_(model.pool_adapter.weight);nn.init.zeros_(model.phase_attention.weight)
    if residual_conv:
        model.context=nn.Sequential(nn.Conv1d(width,width,3,padding=1),nn.GELU(),nn.Conv1d(width,width,1,bias=False))
        nn.init.zeros_(model.context[-1].weight)
    return model


def make_phase_residual_model(classes=400,*,input_width=768,second_dilation=1,phase_pool_std=False,front_loaded_phases=False):
    model=make_width_model(256,residual_conv=True,classes=classes,second_dilation=second_dilation)
    model.phase_pool_use_std=phase_pool_std;model.front_loaded_phases=front_loaded_phases
    if input_width!=768:model.a=nn.Conv1d(input_width,256,3,padding=1)
    return model


def features(model,x,mask,*,return_phases=False,return_phase_std=False):
    if x.ndim!=3 or mask.shape!=(len(x),1,x.shape[2]):raise ValueError('Expected N,C,T and N,1,T mask')
    x=F.relu(model.l1(model.a(x).transpose(1,2))).transpose(1,2)*mask
    x=F.relu(model.l2(model.b(x).transpose(1,2))).transpose(1,2)*mask
    if hasattr(model,'context'):x=(x+model.context(x))*mask
    count=mask.sum(dim=2).clamp_min(1);mean=x.sum(dim=2)/count
    if not hasattr(model,'pool_adapter'):return mean
    if not getattr(model,'use_phases',False):raise ValueError('Only frozen phase-pooling architectures are supported')
    length=mask[:,0].sum(dim=1).clamp_min(1);position=torch.arange(x.shape[-1],device=x.device)[None,:]
    phase_count=model.phase_count
    if getattr(model,'front_loaded_phases',False):
        if phase_count!=3:raise ValueError('Front-loaded phase control requires3 phases')
        phase=(5*position>=length[:,None]).long()+(2*position>=length[:,None]).long()
    else:phase=torch.div(phase_count*position,length[:,None],rounding_mode='floor')
    masks=(phase[:,None]==torch.arange(phase_count,device=x.device)[None,:,None])&mask.bool()
    scores=model.phase_attention(x).masked_fill(~masks,torch.finfo(x.dtype).min)
    weights=scores.softmax(dim=2)*masks
    phase_mean=x@weights.transpose(1,2);phase_vector=phase_mean.transpose(1,2).reshape(len(x),-1)
    use_std=getattr(model,'phase_pool_use_std',False)
    if use_std or return_phase_std:
        second=x.square()@weights.transpose(1,2);variance=(second-phase_mean.square()).clamp_min(0)
        std=(variance+1e-6).sqrt()*masks.any(dim=2)[:,None];phase_std=std.transpose(1,2).reshape(len(x),-1)
    embedding=mean+model.pool_adapter(phase_std if use_std else phase_vector)
    if return_phases:return embedding,phase_mean.transpose(1,2)
    if return_phase_std:return embedding,phase_std
    return embedding


def build_model(config):
    family=config.get('family','phase_residual')
    if family=='phase_residual':
        model=make_phase_residual_model(classes=config['classes'],input_width=config.get('input_width',768),second_dilation=config.get('second_dilation',1),phase_pool_std=config.get('phase_pool_std',False),front_loaded_phases=config.get('front_loaded_phases',False))
    elif family=='width':
        model=make_width_model(config.get('width',256),config.get('dropout',.1),config.get('second_dilation',1),config.get('residual_conv',True),config.get('phase_count',3),config['classes'])
        if config.get('input_width',768)!=768:raise ValueError('Historical width constructor expects768 inputs')
    else:raise ValueError('Unknown CNN architecture family')
    model.drop.p=float(config.get('dropout',.1));model.score_mode=config.get('score_mode','affine');model.cosine_scale=float(config.get('cosine_scale',32.))
    if config.get('freeze_head_bias',False):model.head.bias.requires_grad_(False)
    return model


def load_checkpoint(model,path,expected_sha256=None):
    if expected_sha256 and file_sha256(path)!=expected_sha256:raise ValueError('Checkpoint hash mismatch')
    state=torch.load(path,map_location='cpu',weights_only=True)
    weights=state.get('model',state) if isinstance(state,dict) else state
    model.load_state_dict(weights,strict=True)
    return state


def angular_loss(scores,targets,margin=0.,scale=32.):
    if not margin:return F.cross_entropy(scores,targets)
    rows=torch.arange(len(targets),device=targets.device);cos=(scores[rows,targets]/scale).clamp(-1+1e-6,1-1e-6)
    phi=cos*math.cos(margin)-(1-cos.square()).clamp_min(1e-12).sqrt()*math.sin(margin)
    phi=torch.where(cos>math.cos(math.pi-margin),phi,cos-math.sin(math.pi-margin)*margin)
    modified=scores.clone();modified[rows,targets]=scale*phi
    return F.cross_entropy(modified,targets)


class ExternalFeatureBank:
    """Read external packed feature segments; never rewrite or truncate features.

    Manifest: banks[{path,sha256?}], layout:{path,sha256?}, already_normalized.
    layout NPZ has bounds[G+1], optional labels/training/holdout integer arrays.
    Bounds address the concatenation of bank rows in the listed bank order.
    """
    def __init__(self,manifest_path,profile=None):
        self.path=Path(manifest_path).expanduser().resolve()
        if self.path.is_dir():self.path=self.path/('pool_registry.json' if (self.path/'pool_registry.json').exists() else 'manifest.json')
        self.spec=json.loads(self.path.read_text(encoding='utf-8-sig'));self.pins={str(self.path):file_sha256(self.path)};self.game_segments=None;self.profile=profile;self.pool_id=self.spec.get('pool_id',self.spec.get('pool_name'))
        def pin(spec):
            p=resolve_path(spec['path'],self.path.parent)
            if spec.get('sha256'):
                actual=file_sha256(p)
                if actual!=spec['sha256']:raise ValueError('External feature/role hash mismatch')
                self.pins[str(p)]=actual
            return p
        if 'paths' in self.spec and 'inference_inputs_npz' in self.spec['paths']:
            self._prepared(profile)
        elif self.spec.get('schema')=='s045-own-move-features-v1' or ('banks' in self.spec and all(isinstance(x,str) for x in self.spec['banks'])):
            records=[]
            def read_manifest(path):
                path=Path(path)
                if path.is_dir():path=path/'manifest.json'
                spec=json.loads(path.read_text(encoding='utf-8-sig'));self.pins[str(path)]=file_sha256(path)
                if 'banks' in spec:
                    for child in spec['banks']:read_manifest(resolve_path(child,path.parent))
                    return
                if spec.get('schema')!='s045-own-move-features-v1' or spec.get('representation')!='raw' or not spec.get('all_own_moves'):raise ValueError('CNN needs complete raw boardmean|played768 extraction, not centered-only vectors')
                expected=('standard',None) if profile=='standard' else ('humansl','9d' if profile=='nine_d' else '3k') if profile else None
                if expected and (spec.get('teacher'),spec.get('profile'))!=expected:raise ValueError('Extraction teacher/profile differs from CNN recipe')
                vp=resolve_path(spec.get('features','vectors.npy'),path.parent);bp=resolve_path(spec.get('bounds','bounds.npy'),path.parent)
                values=np.load(vp,mmap_mode='r',allow_pickle=False);bounds=np.load(bp,allow_pickle=False);keys=np.asarray(spec['game_keys'],str);colors=np.asarray(spec['game_colors'],str)
                if bounds.shape!=(len(keys)+1,) or bounds[0]!=0 or bounds[-1]!=len(values) or np.any(np.diff(bounds)<=0):raise ValueError('Extraction bounds/key mismatch')
                records.append((values,bounds,keys,colors));self.pins[str(bp)]=file_sha256(bp)
            read_manifest(self.path)
            self.banks=[r[0] for r in records];counts=np.concatenate([np.diff(r[1]) for r in records]);self.layout=dict(bounds=np.r_[0,counts.cumsum()],game_keys=np.concatenate([r[2] for r in records]),game_color=np.concatenate([r[3] for r in records]));self.already_normalized=False
        else:
            self.banks=[np.load(pin(item),mmap_mode='r',allow_pickle=False) for item in self.spec['banks']]
            with np.load(pin(self.spec['layout']),allow_pickle=False) as f:self.layout={k:f[k] for k in f.files}
            self.already_normalized=bool(self.spec.get('already_normalized',False))
        if not self.banks or any(b.ndim!=2 or b.dtype not in (np.float16,np.float32) for b in self.banks):raise ValueError('Expected FP16/FP32 two-dimensional feature banks')
        self.width=self.banks[0].shape[1]
        if any(b.shape[1]!=self.width for b in self.banks):raise ValueError('Feature widths disagree')
        self.starts=np.r_[0,np.cumsum([len(b) for b in self.banks])];self.bounds=self.layout['bounds']
        if self.bounds.dtype.kind not in 'iu' or self.bounds[0]!=0 or self.bounds[-1]!=self.starts[-1] or np.any(np.diff(self.bounds)<=0):raise ValueError('Invalid chronological packed game bounds')
        self.game_keys=self.layout.get('game_keys',self.layout.get('keys'));self.game_color=self.layout.get('game_color',self.layout.get('game_colors'))
        if self.game_keys is not None:
            self.game_keys=np.asarray(self.game_keys,str)
            if self.game_keys.shape!=(len(self.bounds)-1,) or len(set(self.game_keys))!=len(self.game_keys):raise ValueError('Invalid or duplicate source game keys')
        if self.game_color is not None:
            self.game_color=np.asarray(self.game_color,str)
            if self.game_color.shape!=(len(self.bounds)-1,) or not np.isin(self.game_color,['B','W']).all():raise ValueError('Invalid source target-player colors')

    def _prepared(self,profile):
        import pandas as pd
        if profile not in ('standard','three_k','nine_d'):raise ValueError('prepare-pool metadata requires explicit standard/three_k/nine_d CNN profile')
        paths=self.spec['paths'];directory=self.path.parent
        key='standard_bound_axes_parquet' if profile=='standard' else 'bound_axes_parquet'
        if profile=='nine_d':bound=resolve_path(paths['f9d_pool_dir'],directory)/'bound_axes.parquet'
        else:
            if key not in paths:raise ValueError('Prepared pool lacks requested CNN teacher')
            bound=resolve_path(paths[key],directory)
        axes=resolve_path(paths['inference_inputs_npz'],directory);views=resolve_path(paths['array_views_json'],directory)
        with np.load(axes,allow_pickle=False) as f:self.layout={k:f[k] for k in f.files}
        table=pd.read_parquet(bound);np.testing.assert_array_equal(table.index.to_numpy(str),self.layout['game_keys']);np.testing.assert_array_equal(table.color.to_numpy(str),self.layout['game_color'])
        data=json.loads(views.read_text(encoding='utf-8'))['views'];mapping={str(resolve_path(k,views.parent)).casefold():v.get('fields',v) for k,v in data.items()};bank_by_path={};self.banks=[];segments=[]
        for row in table.itertuples():
            fields=mapping[str(Path(row.shard).resolve()).casefold()];field=fields['feats']
            if 'npy' not in field or any(k in field for k in ('rows','columns','column')):raise ValueError('CNN prepared input needs exact full raw768 NPY view')
            p=resolve_path(field['npy'],views.parent)
            if p not in bank_by_path:bank_by_path[p]=len(self.banks);self.banks.append(np.load(p,mmap_mode='r',allow_pickle=False))
            segments.append((bank_by_path[p],int(row.start),int(row.stop)))
        self.game_segments=np.asarray(segments,np.int64);counts=self.game_segments[:,2]-self.game_segments[:,1];self.layout['bounds']=np.r_[0,counts.cumsum()];self.already_normalized=False
        for i,bank in enumerate(self.banks):
            ranges=self.game_segments[self.game_segments[:,0]==i,1:];ranges=ranges[np.argsort(ranges[:,0])]
            if not len(ranges) or ranges[0,0]!=0 or ranges[-1,1]!=len(bank) or not np.array_equal(ranges[:-1,1],ranges[1:,0]):raise ValueError('Prepared raw feature intervals do not exactly cover their bank')
        for p in (bound,axes,views):self.pins[str(p)]=file_sha256(p)

    def read_game(self,index):
        if self.game_segments is not None:
            bank,lo,hi=map(int,self.game_segments[index]);return self.banks[bank][lo:hi]
        lo,hi=map(int,self.bounds[index:index+2]);parts=[]
        for k,bank in enumerate(self.banks):
            left=max(lo,int(self.starts[k]));right=min(hi,int(self.starts[k+1]))
            if right>left:parts.append(bank[left-self.starts[k]:right-self.starts[k]])
        return parts[0] if len(parts)==1 else np.concatenate(parts)

    def materialize_fp32(self,normalization=None):
        if self.game_segments is None and len(self.banks)==1 and self.banks[0].dtype==np.float32 and self.already_normalized:return self.banks[0]
        values=np.empty((int(self.bounds[-1]),self.width),np.float32)
        for g in range(len(self.bounds)-1):
            x=np.asarray(self.read_game(g),dtype=np.float32)
            if normalization is not None:x=(x-normalization[0])/normalization[1]
            values[self.bounds[g]:self.bounds[g+1]]=x
        return values

    def close(self):
        for bank in self.banks:
            handle=getattr(bank,'_mmap',None)
            if handle is not None:handle.close()

    def __enter__(self):return self
    def __exit__(self,*args):self.close()

    def batch(self,rows,normalization,device='cpu',mask_mode='masked_fill'):
        rows=np.asarray(rows,dtype=np.int64)
        if rows.ndim!=1 or not len(rows) or np.any(rows<0) or np.any(rows>=len(self.bounds)-1):raise ValueError('Invalid game row indices')
        sizes=np.diff(self.bounds)[rows];x=np.zeros((len(rows),self.width,int(sizes.max())),np.float32)
        for j,g in enumerate(rows):
            part=self.read_game(int(g))
            if len(part)!=sizes[j]:raise AssertionError('Incomplete feature segment read')
            x[j,:,:sizes[j]]=part.T
        mask=torch.from_numpy(np.arange(x.shape[-1])[None,None,:]<sizes[:,None,None]).to(device)
        value=torch.from_numpy(x).to(device)
        if not torch.isfinite(value).all():raise ValueError('Nonfinite feature input')
        if not self.already_normalized:
            mean,std=normalization;value=(value-mean[None,:,None])/std[None,:,None]
            if mask_mode=='masked_fill':value=value.masked_fill(~mask,0)
            elif mask_mode=='multiply':value=value*mask
            else:raise ValueError('Unknown historical normalization mask operation')
        return value,mask


def load_normalization(path,width,device='cpu',expected_sha256=None):
    if expected_sha256 and file_sha256(path)!=expected_sha256:raise ValueError('Normalizer hash mismatch')
    with np.load(path,allow_pickle=False) as f:mean=f['mean'];std=f['std']
    if mean.shape!=(width,) or std.shape!=(width,) or mean.dtype!=np.float32 or std.dtype!=np.float32 or not np.isfinite(mean).all() or not np.isfinite(std).all() or np.any(std<=0):raise ValueError('Require finite FP32 mean/std with positive scales')
    return torch.from_numpy(mean).to(device),torch.from_numpy(std).to(device)


@torch.inference_mode()
def infer_games(model,bank,normalization,rows=None,batch_size=64,device='cpu',mask_mode='masked_fill'):
    model=model.to(device).eval();rows=np.arange(len(bank.bounds)-1) if rows is None else np.asarray(rows)
    embeddings=[];logits=[]
    for start in range(0,len(rows),batch_size):
        x,mask=bank.batch(rows[start:start+batch_size],normalization,device,mask_mode);h=features(model,x,mask)
        embeddings.append(h.cpu().numpy());logits.append(model.logits(h).cpu().numpy())
    result=dict(game_indices=rows,game_embeddings=np.concatenate(embeddings),game_logits=np.concatenate(logits))
    if bank.game_keys is not None:result['game_keys']=bank.game_keys[rows]
    if bank.game_color is not None:result['game_color']=bank.game_color[rows]
    return result


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',type=Path,required=True);p.add_argument('--bank-manifest',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--normalization',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--device',default='cpu');p.add_argument('--batch-size',type=int,default=64);p.add_argument('--feature-profile',choices=('standard','three_k','nine_d'))
    a=p.parse_args(argv);cfg=json.loads(a.config.read_text());torch.set_num_threads(cfg.get('training',{}).get('cpu_threads',2));torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
    model=build_model(cfg['model']);load_checkpoint(model,a.checkpoint,cfg.get('checkpoint_sha256'))
    with ExternalFeatureBank(a.bank_manifest,a.feature_profile or cfg.get('feature_profile')) as bank:
        normalization=load_normalization(a.normalization,bank.width,a.device,cfg.get('normalization_sha256'))
        if bank.game_keys is None:raise ValueError('cnn-score requires source game_keys to bind logits to reference/rank axes')
        result=infer_games(model,bank,normalization,batch_size=a.batch_size,device=a.device,mask_mode=cfg.get('normalization_mask','masked_fill'));result.update(checkpoint_sha256=np.asarray(file_sha256(a.checkpoint)),normalization_sha256=np.asarray(file_sha256(a.normalization)),feature_manifest_sha256=np.asarray(file_sha256(bank.path)),normalization_mask=np.asarray(cfg.get('normalization_mask','masked_fill')));a.output.parent.mkdir(parents=True,exist_ok=True)
        with a.output.open('xb') as f:np.savez(f,**result)
        print(json.dumps(dict(games=len(result['game_indices']),feature_width=bank.width,sequence_truncation=False,query_labels_used=False,output=str(a.output))))


if __name__=='__main__':main()
