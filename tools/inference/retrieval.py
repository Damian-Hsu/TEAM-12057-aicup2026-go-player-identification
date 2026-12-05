"""Produce the original independent HumanSL retrieval scores from the pool bank."""
import json

import numpy as np
import torch

from ..modeling.assets import asset
from ..modeling.standalone_retrieval import aggregate_game, score_sets
from ..modeling.temporal_cnn import file_sha256
from ..progress import track
from .neural import _save_arrays


def score(root, axes):
    bank = root/'banks/three_k'
    keys = axes['game_keys']
    if json.loads((bank/'manifest.json').read_bytes())['game_keys'] != keys.tolist():
        raise ValueError('The independent retrieval bank has a different game axis')
    checkpoint = asset('standalone_human_retrieval')
    inputs = [bank/f'{name}.npy' for name in ('features', 'turns', 'bounds')]
    identity = json.dumps({path.name:file_sha256(path) for path in [*inputs,checkpoint]},sort_keys=True)
    target = root/'standalone_human_retrieval.npz'
    if target.exists():
        with np.load(target,allow_pickle=False) as saved:
            for field in ('candidates','question_ids','num_games'):
                np.testing.assert_array_equal(saved[field],axes[field])
            if str(saved['input_identity']) != identity:
                raise ValueError('Independent retrieval input changed')
        return target

    raw,turns,bounds = (np.load(path,mmap_mode='r',allow_pickle=False) for path in inputs)
    features = np.empty((len(keys),2304),np.float32)
    for i in track(range(len(keys)),desc=f'{root.name} retrieval aggregation',unit='game'):
        lo,hi = bounds[i:i+2]
        features[i] = aggregate_game(raw[lo:hi],turns[lo:hi])
    references = {str(key):keys[rows].tolist() for key,rows in zip(axes['candidates'],axes['reference_rows'],strict=True)}
    questions = {str(key):keys[rows[rows>=0]].tolist() for key,rows in zip(axes['question_ids'],axes['question_game_rows'],strict=True)}
    checkpoint_state = torch.load(checkpoint,map_location='cpu',weights_only=False)
    threads = torch.get_num_threads()
    torch.set_num_threads(10)
    try:
        result = score_sets(features,keys,axes['game_color'],references,questions,checkpoint_state)
    finally:
        torch.set_num_threads(threads)
    _save_arrays(target,**result,input_identity=np.asarray(identity))
    return target
