"""Portable paired3K3K/3K9D original256 CNN; exact historical constructor RNG order."""
from __future__ import annotations
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .relation import FeatureBank,file_sha256
from .pool_contracts import load_pool
W=256
CLASSES=2000
MODEL_SEED=20261531
ORDER_SEED=20261532
HISTORICAL_ARCHITECTURE_SHA256="43c07f42b5573ab47f6d4468e6457c8247fed2be2ee53446947e5cefc149457c"
class Model(nn.Module):

    def __init__(self, classes=CLASSES):
        super().__init__()
        self.a = nn.Conv1d(768, 128, 3, padding=1)
        self.b = nn.Conv1d(128, 128, 3, padding=1)
        self.l1 = nn.LayerNorm(128)
        self.l2 = nn.LayerNorm(128)
        self.head = nn.Linear(128, 2000)
        self.drop = nn.Dropout(0.1)
        self.a = nn.Conv1d(768, W, 3, padding=1)
        self.b = nn.Conv1d(W, W, 3, padding=1)
        self.l1 = nn.LayerNorm(W)
        self.l2 = nn.LayerNorm(W)
        self.head = nn.Linear(W, classes)
        self.pool_adapter = nn.Linear(3 * W, W, bias=False)
        self.phase_attention = nn.Conv1d(W, 1, 1, bias=False)
        nn.init.zeros_(self.pool_adapter.weight)
        nn.init.zeros_(self.phase_attention.weight)
        self.context = nn.Sequential(nn.Conv1d(W, W, 3, padding=1), nn.GELU(), nn.Conv1d(W, W, 1, bias=False))
        nn.init.zeros_(self.context[-1].weight)
        self.a = nn.Conv1d(1536, W, 3, padding=1)

    def features(self, x, mask):
        x = F.relu(self.l1(self.a(x).transpose(1, 2))).transpose(1, 2) * mask
        x = F.relu(self.l2(self.b(x).transpose(1, 2))).transpose(1, 2) * mask
        x = (x + self.context(x)) * mask
        length = mask[:, 0].sum(dim=1).clamp_min(1)
        whole = x.sum(dim=2) / mask.sum(dim=2).clamp_min(1)
        pos = torch.arange(x.shape[-1], device=x.device)[None, :]
        phase = torch.div(3 * pos, length[:, None], rounding_mode='floor')
        m = (phase[:, None] == torch.arange(3, device=x.device)[None, :, None]) & mask.bool()
        scores = self.phase_attention(x).masked_fill(~m, torch.finfo(x.dtype).min)
        w = scores.softmax(dim=2) * m
        return whole + self.pool_adapter((x @ w.transpose(1, 2)).transpose(1, 2).reshape(len(x), 3 * W))


def init_digest(model):
    return hashlib.sha256(b''.join(t.detach().cpu().numpy().tobytes() for t in model.state_dict().values())).hexdigest()


def read_norm(path):
    with np.load(path,allow_pickle=False) as z:m,s=(np.array(z[k],copy=True) for k in ('mean','std'))
    if m.dtype!=np.float32 or s.dtype!=np.float32 or m.shape!=(768,) or s.shape!=(768,) or not np.isfinite(m).all() or not np.isfinite(s).all() or np.any(s<=0):raise ValueError('Expected source FP32 mean/std768')
    return m,s


def pack_raw_batch(three_k, norm3, *, nine_d=None, norm9=None):
    """Apply the training source FP32 transform before zero padding."""
    if (nine_d is None) != (norm9 is None):
        raise ValueError("Cross-profile packing requires raw 9D games and a 9D normalizer")
    lengths = np.array([len(game) for game in three_k])
    power = int(lengths.max())
    batch = np.zeros((len(three_k), 1536, power), dtype=np.float32)
    for i, raw in enumerate(three_k):
        normalized = raw.astype(np.float32)
        normalized -= norm3[0]
        normalized /= norm3[1]
        batch[i, :768, :lengths[i]] = normalized.T
        if nine_d is None:
            batch[i, 768:, :lengths[i]] = normalized.T
    if nine_d is not None:
        for i, (raw, length) in enumerate(zip(nine_d, lengths, strict=True)):
            if len(raw) != length:
                raise ValueError("3K and 9D own-move counts differ")
            normalized = raw.astype(np.float32)
            normalized -= norm9[0]
            normalized /= norm9[1]
            batch[i, 768:, :length] = normalized.T
    mask = (np.arange(power)[None, :] < lengths[:, None])[:, None, :]
    return batch, mask


class Bank:
    """Keyed manifest adapter with the original in-place FP32 normalization."""
    def __init__(self,features_3k,features_9d,norm3,norm9=None):
        self.raw={}
        self.norm={3:read_norm(norm3)}
        if norm9 is not None:self.norm[9]=read_norm(norm9)
        if features_9d is not None and norm9 is None:raise ValueError('9D bank requires its source normalizer')
        try:
            self.raw[3]=FeatureBank(features_3k)
            if features_9d is not None:self.raw[9]=FeatureBank(features_9d)
            self._validate()
        except BaseException:
            self.close();raise

    def _validate(self):
        self.identity={}
        for profile,bank in self.raw.items():
            self.identity[profile]={}
            for record in bank.input_manifests:
                spec=json.loads(Path(record['path']).read_text(encoding='utf-8-sig'))
                if spec.get('teacher')!='humansl' or spec.get('profile')!=('3k' if profile==3 else '9d'):raise ValueError('Paired source teacher/profile mismatch')
                if 'sgf_sha256' in spec:self.identity[profile].update(zip(spec['game_keys'],spec['sgf_sha256'],strict=True))
            if profile not in self.norm:raise ValueError('Missing profile normalizer')
        if 9 in self.raw and set(self.raw[3].keys)!=set(self.raw[9].keys):raise ValueError('3K/9D game IDs differ')
        self.keys=self.raw[3].keys

    def batch(self,keys,arm,device='cpu'):
        if arm not in ('3k3k','3k9d'):raise ValueError('Expected original3k3k or3k9d arm')
        if arm=='3k9d' and 9 not in self.raw:raise ValueError('3k9d arm requires9D bank')
        rows = [self.raw[3].game(str(key)) for key in keys]
        three_k = [value for value, _, _ in rows]
        nine_d = None
        if arm == '3k9d':
            nine_d = []
            for key, (_, ply, color) in zip(keys, rows, strict=True):
                value, other_ply, other_color = self.raw[9].game(str(key))
                if other_color != color or not np.array_equal(other_ply, ply):
                    raise ValueError('3K/9D target-color/own-ply mismatch')
                nine_d.append(value)
        x, mask = pack_raw_batch(three_k, self.norm[3], nine_d=nine_d,
                                 norm9=self.norm.get(9) if nine_d is not None else None)
        return torch.from_numpy(x).to(device), torch.from_numpy(mask).to(device)

    def close(self):
        for bank in self.raw.values():bank.close()
        self.raw.clear()


def load_model(checkpoint,device='cpu',expected_sha256=None):
    if expected_sha256 and file_sha256(checkpoint)!=expected_sha256:raise ValueError('Paired checkpoint SHA mismatch')
    cp=torch.load(checkpoint,map_location='cpu',weights_only=True);state=cp.get('model',cp)
    if state['a.weight'].shape!=(256,1536,3) or state['head.weight'].shape!=(2000,256):raise ValueError('Require original paired256/2000class checkpoint;512 is a different experiment')
    m=Model();m.load_state_dict(state,strict=True);m.to(device).eval().requires_grad_(False);return m


@torch.inference_mode()
def predict_game_logits(model,bank,keys,arm,device='cpu',batch_size=64):
    out=[]
    for start in range(0,len(keys),batch_size):
        x,mask=bank.batch(keys[start:start+batch_size],arm,device);out.append(model.head(model.features(x,mask)).float().cpu().numpy())
    return np.concatenate(out)


def main(argv=None):
    p=argparse.ArgumentParser(description='Original paired256 CNN raw2000class game-logit inference; no candidate-head fit')
    p.add_argument('--features-3k',required=True);p.add_argument('--features-9d');p.add_argument('--pool',required=True);p.add_argument('--norm3',required=True);p.add_argument('--norm9');p.add_argument('--arm',choices=('3k3k','3k9d'),required=True);p.add_argument('--checkpoint',required=True);p.add_argument('--checkpoint-sha256');p.add_argument('--output-dir',required=True);p.add_argument('--device',default='cpu');p.add_argument('--expected-candidates',type=int,default=600);p.add_argument('--batch-size',type=int,default=64);p.add_argument('--torch-threads',type=int,default=2);a=p.parse_args(argv)
    import pandas as pd
    torch.set_num_threads(a.torch_threads);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
    pool=load_pool(a.pool,a.expected_candidates);keys=[k for c in pool['candidates'] for k in c['reference_game_ids']]+[k for q in pool['queries'] for k in q['game_ids']]
    if len(keys)!=len(set(keys)) or set(keys)!={g['game_id'] for g in pool['games']}:raise ValueError('Canonical paired inference requires every physical game exactly once')
    bank=Bank(a.features_3k,a.features_9d,a.norm3,a.norm9);model=load_model(a.checkpoint,a.device,a.checkpoint_sha256);out=Path(a.output_dir).expanduser().resolve();out.mkdir(parents=True,exist_ok=True);target=out/(a.arm+'_game_logits.npy')
    if target.exists():raise FileExistsError('Preserve existing logits: '+str(target))
    try:
        if set(bank.keys)!=set(keys):raise ValueError('Feature bank games differ from inference pool')
        for g in pool['games']:
            if bank.raw[3].game(g['game_id'])[2]!=g['color']:raise ValueError('Pool feature target-color mismatch')
            for profile in ((3,) if a.arm=='3k3k' else (3,9)):
                if bank.identity[profile].get(g['game_id'])!=g['_sha256']:raise ValueError('Feature manifest SGF identity missing/mismatch')
        colors=np.array([bank.raw[3].game(k)[2] for k in keys]);index=out/'game_index.csv'
        if index.is_file():
            old=pd.read_csv(index,dtype={'key':str,'color':str});np.testing.assert_array_equal(old.key.to_numpy(str),np.array(keys));np.testing.assert_array_equal(old.color.to_numpy(str),colors)
        else:pd.DataFrame(dict(ordered_game_index=np.arange(len(keys)),key=keys,color=colors)).to_csv(index,index=False)
        logits=predict_game_logits(model,bank,keys,a.arm,a.device,a.batch_size);np.save(target,logits)
        receipt=dict(passed=True,arm=a.arm,width=256,input_width=1536,classes=2000,shape=list(logits.shape),dtype=str(logits.dtype),checkpoint_sha256=file_sha256(a.checkpoint),normalizer3_sha256=file_sha256(a.norm3),normalizer9_sha256=file_sha256(a.norm9) if a.arm=='3k9d' else None,logits_sha256=file_sha256(target),canonical_reference_first=True,raw_old_class_logits=True,no_R10_fit=True,query_truth_used=False,TF32=False,autocast=False,device=a.device,batch_size=a.batch_size)
        (out/(a.arm+'_inference_receipt.json')).write_text(json.dumps(receipt,indent=2),encoding='utf8');print(json.dumps(receipt,indent=2))
    finally:bank.close()


if __name__=='__main__':main()
