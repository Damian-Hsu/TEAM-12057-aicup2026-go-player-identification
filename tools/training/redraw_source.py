"""Build source-only pair features for the original balanced and opposite redraws."""

from collections import defaultdict
from contextlib import closing
import hashlib
import json

import numpy as np
from threadpoolctl import threadpool_limits
import torch

from ..features.extract import FeatureReader
from ..modeling.anchored_bayes import score
from ..modeling.relation import HSv2, compare_pair_features, load_normalizer
from .color_gate import VIEWS, reference_redraws
from .source_quality_workflow import EXTRACTOR
from .source_residual_relation import DEPENDENCIES, packed_moves


ARMS = ('balanced', 'opposite')
DEPTHS = (1,2,3)


def draw_plan(panel):
    """Return resampled references in candidate order, keeping the original set for five-game queries."""
    _, rows, fields, candidates, refs, queries = panel
    owners = [field['player_id'] for field in fields]
    black = np.array([row['color']=='B' for row in rows])
    return {depth:{name:array for name,array in zip(VIEWS,draws,strict=True) if name in ARMS}
            for depth,draws in reference_redraws(candidates,owners,black,refs,queries) if depth in DEPTHS}


def indices_sha256(plan):
    """Fingerprint each ordered redraw independently of machine-native endianness."""
    return {f'{name}/Q{depth}':hashlib.sha256(np.asarray(refs,dtype='<i8').tobytes()).hexdigest()
            for depth,draws in plan.items() for name,refs in draws.items()}


def fit_bayes(root, panel, plan):
    """Recompute reference-only anchored BF1 for each changed depth from the same 3K moves."""
    _, rows, fields, candidates, refs, queries = panel
    groups = defaultdict(list)
    for i,row in enumerate(rows):
        groups[row['path']].append(i)
    lengths = np.array([row['n_rows'] for row in rows])
    sums = np.empty((len(rows),384),np.float64)
    selected = {(depth,arm):np.isin(np.arange(len(rows)),draws[arm]) for depth,draws in plan.items() for arm in ARMS}
    gram = {key:np.zeros((384,384),np.float64) for key in selected}
    first = rows[refs[0,0]]
    with threadpool_limits(limits=4, user_api='blas'), closing(FeatureReader(
            EXTRACTOR,root/'_features',read_only=True,mmap_stored=True)) as reader:
        anchor = reader.get([(first['game_id'],first['color'])],['policy_centered384'])[0]['policy_centered384'][0].astype(np.float64)
        for indices in groups.values():
            keys = [(rows[i]['game_id'],rows[i]['color']) for i in indices]
            parts = []
            blocks = reader.get(keys,['policy_centered384'])
            for i,block in zip(indices,blocks,strict=True):
                turns = block['turns']
                centered = block['policy_centered384']
                if (centered.dtype!=np.float16 or turns.dtype!=np.dtype('<i4')
                        or hashlib.sha256(turns.tobytes()).hexdigest()!=fields[i]['own_turns_sha256']):
                    raise ValueError('Redraw BF1 requires the exact indexed FP16 policy and SGF own-turn order')
                values = centered.astype(np.float64)-anchor
                sums[i] = values.sum(0)
                parts.append(values)
            for key,mask in selected.items():
                used = [values for i,values in zip(indices,parts,strict=True) if mask[i]]
                if used:
                    block = np.concatenate(used)
                    gram[key] += block.T@block
        n = len(candidates)
        return {arm:np.concatenate([
            score(sums,lengths,gram[depth,arm],plan[depth][arm],queries[n*i:n*(i+1)])
            for i,depth in enumerate(DEPTHS)
        ]) for arm in ARMS}


@torch.inference_mode()
def encode_panel(root, panel, records, *, device='cuda:0'):
    """Encode the same 3,750 source games once in 30 batches of 125 and retain FP32 descriptors."""
    _,rows,fields,_,_,_ = panel
    model_path,norm_file = [root/records[name]['path'] for name in DEPENDENCIES]
    config = json.loads((root/'models/training/relation_auxiliary.json').read_bytes())
    model = HSv2(**config['model'])
    model.load_state_dict(torch.load(model_path,map_location='cpu',weights_only=True)['ema'],strict=True)
    model = model.to(device).eval().requires_grad_(False)
    mu, sd = load_normalizer(norm_file,device)
    descriptors = []
    with closing(FeatureReader(EXTRACTOR,root/'_features',read_only=True,mmap_stored=True)) as reader:
        with torch.autocast('cuda',dtype=torch.bfloat16):
            for part in np.split(np.arange(len(rows)),30):
                features,turns,valid,colours = [torch.from_numpy(x).to(device) for x in packed_moves(reader,rows,fields,part)]
                normalized = ((features.float()-mu)/sd).masked_fill_(~valid[...,None],0)
                descriptors.append(model.compress_games(normalized,turns,valid,colours))
    return model, torch.cat(descriptors).float()


@torch.inference_mode()
def changed_pairs(model, descriptors, queries, plan, arm, original_raw, original_hidden):
    """Evaluate a changed arm in RAM and use the original newly generated pairs for Q5."""
    raw = np.empty(original_raw.shape,np.float32)
    hidden = np.empty(original_hidden.shape,np.float32)
    device = descriptors.device
    with torch.autocast('cuda',dtype=torch.bfloat16):
        for i,depth in enumerate(DEPTHS):
            area = slice(i*250,(i+1)*250)
            refs = torch.as_tensor(plan[depth][arm],device=device)
            reference = torch.cat([model.encode_side(descriptors,chunk,1) for chunk in refs.split(64)])
            slots = torch.as_tensor(np.stack(queries[area]),device=device)
            query = model.encode_side(descriptors,slots,0)
            scores,features = compare_pair_features(model,query,reference)
            raw[area],hidden[area] = scores.cpu().numpy(),features.cpu().numpy()
    raw[750:],hidden[750:] = original_raw[750:],original_hidden[750:]
    return raw,hidden
