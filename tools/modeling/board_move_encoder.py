"""Frozen source-statistical matching mathematics."""
import argparse, json
from pathlib import Path
import numpy as np
import torch
from .bayesian import move_encoder
from .temporal_cnn import file_sha256

@torch.inference_mode()
def encode_games(checkpoint, sgfs, colors, expected_sha256, block=2048):
    if file_sha256(checkpoint) != expected_sha256:
        raise ValueError('Original move-encoder SHA mismatch')
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    state = state.get('model', state)
    model = move_encoder.MoveEncoder(len(state['classes']), 128, 6).to(memory_format=torch.channels_last)
    model.load_state_dict(state)
    model.eval()
    out = np.zeros((len(sgfs), move_encoder.WIDTH), np.float32)
    for i, (sgf, color) in enumerate(zip(sgfs, colors)):
        stones, meta = move_encoder.replay(move_encoder.encode_moves(sgf), str(color) == 'W')
        total = torch.zeros(move_encoder.WIDTH)
        white = torch.full((len(stones),), str(color) == 'W')
        for a in range(0, len(stones), block):
            s, m = (torch.from_numpy(stones[a:a + block]), torch.from_numpy(meta[a:a + block]))
            x = move_encoder.unpack(s, m, white[a:a + block]).contiguous(memory_format=torch.channels_last)
            total += model.moves(x, m[:, 0].long()).sum(0)
        out[i] = torch.nn.functional.normalize(total / max(len(stones), 1), dim=0).numpy()
    return out.astype(np.float16)
