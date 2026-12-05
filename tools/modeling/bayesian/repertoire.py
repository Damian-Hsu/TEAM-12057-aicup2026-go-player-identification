"""Frozen source-statistical matching mathematics."""
from __future__ import annotations
from collections import defaultdict
from collections.abc import Sequence
import numpy as np
from . import method, teacher
Pattern = tuple[str, tuple[int, ...]]
FUSION_WEIGHT = 1.2

def combined_scores(candidates: Sequence[Sequence[tuple[str, str]]], queries: Sequence[Sequence[tuple[str, str]]]) -> np.ndarray:

    def scale(x):
        return method.add_opening(np.zeros_like(x), x, 1.0)

    def extract(groups, fn):
        return [[fn(sgf, color) for sgf, color in games] for games in groups]
    own = method.opening_scores(extract(candidates, own_opening), extract(queries, own_opening))
    corner = pattern_scores(extract(candidates, corner_patterns), extract(queries, corner_patterns))
    return scale(scale(own) + scale(corner))

def own_opening(sgf: str, color: str) -> tuple[int, ...]:
    moves = [m for c, m in teacher.parse_moves(sgf)[:method.OPENING_MOVES] if c == color]
    variants = []
    for transform in method._SYM:
        seq = []
        for move in moves:
            if move == 361:
                seq.append(move)
            else:
                x, y = transform(move % 19, move // 19)
                seq.append(y * 19 + x)
        variants.append(tuple(seq))
    return min(variants)

def corner_patterns(sgf: str, color: str) -> set[Pattern]:
    corners: dict[tuple[bool, bool], list[tuple[int, int, bool]]] = defaultdict(list)
    for c, move in teacher.parse_moves(sgf)[:60]:
        if move == 361:
            continue
        x, y = (move % 19, move // 19)
        if x == 9 or y == 9:
            continue
        corners[x > 9, y > 9].append((min(x, 18 - x), min(y, 18 - y), c == color))
    keys: set[Pattern] = set()
    for moves in corners.values():
        for kind, lengths, use_context in (('corner_own', (2, 3, 4, 5, 6, 8), False), ('corner_context', (4, 6, 8, 10, 12, 16), True)):
            part = moves if use_context else [move for move in moves if move[2]]
            for length in lengths:
                prefix = part[:length]
                if len(prefix) < length or sum((own for _, _, own in prefix)) < 2:
                    continue
                a = tuple((int(own) * 81 + x * 9 + y for x, y, own in prefix))
                b = tuple((int(own) * 81 + y * 9 + x for x, y, own in prefix))
                keys.add((kind, min(a, b)))
    return keys

def pattern_scores(candidates: Sequence[Sequence[set[Pattern]]], queries: Sequence[Sequence[set[Pattern]]]) -> np.ndarray:
    have: dict[Pattern, set[int]] = defaultdict(set)
    for i, games in enumerate(candidates):
        for keys in games:
            for key in keys:
                have[key].add(i)
    weighted = {key: (sorted(ids), np.log(len(candidates) / (1 + len(ids)))) for key, ids in have.items()}
    out = np.zeros((len(queries), len(candidates)))
    for i, games in enumerate(queries):
        for keys in games:
            for key in sorted(keys):
                if key in weighted:
                    cols, weight = weighted[key]
                    out[i, cols] += weight
        out[i] /= len(games)
    return out
ORIENTATION_ALPHA = 1.0
ORIENTATION_WEIGHT = 1.0

def orientation_class(sgf: str, color: str) -> int:
    moves = [m for c, m in teacher.parse_moves(sgf)[:method.OPENING_MOVES] if c == color]
    best, pick = (None, 0)
    for k, transform in enumerate(method._SYM):
        seq = []
        for move in moves:
            if move == 361:
                seq.append(move)
            else:
                x, y = transform(move % 19, move // 19)
                seq.append(y * 19 + x)
        if best is None or tuple(seq) < best:
            best, pick = (tuple(seq), k)
    return pick

def orientation_scores(candidates: Sequence[Sequence[tuple[str, str]]], queries: Sequence[Sequence[tuple[str, str]]], alpha: float=ORIENTATION_ALPHA) -> np.ndarray:
    counts = np.zeros((len(candidates), 2, 8))
    for i, games in enumerate(candidates):
        for sgf, color in games:
            counts[i, int(color == 'W'), orientation_class(sgf, color)] += 1
    background = counts.sum(0) + 0.001
    background /= background.sum(1, keepdims=True)
    total = counts.sum(2, keepdims=True)
    ratio = np.where(total > 0, np.log((counts + alpha * background) / (total + alpha)) - np.log(background), 0.0)
    out = np.zeros((len(queries), len(candidates)))
    for i, games in enumerate(queries):
        for sgf, color in games:
            out[i] += ratio[:, int(color == 'W'), orientation_class(sgf, color)]
    return method.zscore(out)
