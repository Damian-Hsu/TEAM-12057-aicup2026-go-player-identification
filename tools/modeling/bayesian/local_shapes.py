"""Frozen source-statistical matching mathematics."""
from __future__ import annotations
from functools import lru_cache
import importlib
import re
import sys
import numpy as np
import torch
from . import teacher
BUCKETS = 65537
WIDTH = 3 * BUCKETS

@lru_cache(maxsize=1)
def replay_tables():
    source = str(teacher.SOURCE_DIR.resolve())
    if source not in sys.path:
        sys.path.insert(0, source)
    board_type = importlib.import_module('katago.game.board').Board
    b = board_type(19)
    offsets = [(x, y) for y in range(-2, 3) for x in range(-2, 3)]
    locs = []
    for move in range(361):
        x, y = (move % 19, move // 19)
        locs.append([b.loc(x + dx, y + dy) if 0 <= x + dx < 19 and 0 <= y + dy < 19 else b.loc(-1, 0) for dx, dy in offsets])
    return (board_type, np.array(locs))

def patches(sgf: str, color: str):
    if color not in ('B', 'W'):
        raise ValueError('target color must be B or W')
    if re.search('(?<![A-Z])(?:AB|AW)\\[', sgf):
        raise ValueError('setup stones require explicit support')
    board_type, locations = replay_tables()
    board = board_type(19)
    own = 1 if color == 'B' else 2
    mapping = np.array([0, 1, 2, 3], np.uint8) if own == 1 else np.array([0, 2, 1, 3], np.uint8)
    values, phases, passes = ([], [], [])
    for turn, (played, move) in enumerate(teacher.parse_moves(sgf)):
        if played == color:
            values.append(np.zeros(25, np.uint8) if move == 361 else mapping[board.board[locations[move]]])
            phases.append(0 if turn < 60 else 1 if turn < 140 else 2)
            passes.append(move == 361)
        pla = 1 if played == 'B' else 2
        board.play(pla, board_type.PASS_LOC if move == 361 else board.loc(move % 19, move // 19))
    return (np.array(values, np.uint8).reshape(-1, 5, 5), np.array(phases, np.int32), np.array(passes, bool))

def canonical_codes(x: np.ndarray) -> np.ndarray:
    powers = np.left_shift(np.uint64(1), 2 * np.arange(x.shape[1] ** 2, dtype=np.uint64))
    variants = []
    for flip in (x, x[:, :, ::-1]):
        for k in range(4):
            z = np.rot90(flip, k, axes=(1, 2)).reshape(len(x), -1).astype(np.uint64)
            variants.append((z * powers).sum(1, dtype=np.uint64))
    return np.min(variants, axis=0)

def game_tokens(sgf: str, color: str) -> tuple[np.ndarray, np.ndarray]:
    x, phase, passes = patches(sgf, color)
    return patch_tokens(x, phase, passes)

def patch_tokens(x: np.ndarray, phase: np.ndarray, passes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if not len(x):
        return (np.empty(0, np.int32), np.empty(0, np.int32))
    results = []
    for patch in (x[:, 1:4, 1:4], x):
        code = canonical_codes(patch)
        hashed = np.full(len(code), 2166136261, dtype=np.uint32)
        for shift in range(0, 64, 8):
            hashed = (hashed ^ (code >> np.uint64(shift) & np.uint64(255)).astype(np.uint32)) * np.uint32(16777619)
        bucket = (hashed & np.uint32(65535)).astype(np.int32)
        bucket[passes] = 65536
        results.append(bucket + phase * BUCKETS)
    return tuple(results)

def cosine_scores(tokens: list[np.ndarray], candidate_indices: np.ndarray, query_indices: list[np.ndarray], candidate_count: int=600) -> np.ndarray:
    frequency = np.zeros(WIDTH, np.int64)
    counts = [np.unique(t, return_counts=True) for t in tokens]
    for ix in candidate_indices:
        frequency[counts[ix][0]] += 1
    idf = 1 + np.log((1 + len(candidate_indices)) / (1 + frequency))

    def weighted(ix):
        cols, tf = counts[ix]
        values = np.sqrt(tf) * idf[cols]
        return (cols, (values / max(np.linalg.norm(values), 1e-12)).astype(np.float32))
    candidate = np.zeros((candidate_count, WIDTH), np.float32)
    n = len(candidate_indices) // candidate_count
    if n * candidate_count != len(candidate_indices):
        raise ValueError('candidate game counts are not equal')
    for j, ix in enumerate(candidate_indices):
        cols, values = weighted(ix)
        candidate[j // n, cols] += values
    candidate /= np.maximum(np.linalg.norm(candidate, axis=1, keepdims=True), 1e-12)
    rr, cc, vv = ([], [], [])
    for j, group in enumerate(query_indices):
        dense = np.zeros(WIDTH, np.float32)
        for ix in group:
            cols, values = weighted(ix)
            dense[cols] += values
        cols = np.flatnonzero(dense)
        values = dense[cols] / max(np.linalg.norm(dense[cols]), 1e-12)
        rr.extend([j] * len(cols))
        cc.extend(cols)
        vv.extend(values)
    indices = torch.tensor(np.array([rr, cc]), dtype=torch.int64)
    query = torch.sparse_coo_tensor(indices, torch.tensor(np.array(vv), dtype=torch.float32), (len(query_indices), WIDTH), check_invariants=True).coalesce()
    return torch.sparse.mm(query, torch.from_numpy(candidate.T.copy())).numpy().astype(np.float64)
