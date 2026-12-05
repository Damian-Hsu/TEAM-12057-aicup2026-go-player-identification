"""Frozen source-statistical matching mathematics."""
from __future__ import annotations
import numpy as np
from . import teacher
DISTANCE_EDGES = np.array([1, 2, 3, 4, 6, 9, 13, 19, 27])
PHASE_WIDTH = 117

def game_features(sgf: str, color: str) -> np.ndarray:
    if color not in ('B', 'W'):
        raise ValueError('target color must be B or W')
    history = {'B': [], 'W': []}
    hist = np.zeros((3, PHASE_WIDTH), np.float64)
    totals = np.zeros(3)
    for turn, (played, move) in enumerate(teacher.parse_moves(sgf)):
        phase = 0 if turn < 60 else 1 if turn < 140 else 2
        if played == color:
            totals[phase] += 1
            if move == 361:
                hist[phase, -2] += 1
            else:
                x, y = (move % 19, move // 19)
                a, b = sorted((min(x, 18 - x), min(y, 18 - y)))
                hist[phase, a] += 1
                hist[phase, 10 + b * (b + 1) // 2 + a] += 1
                own, opp = (history[color], history['W' if color == 'B' else 'B'])
                parts = [own[-1:], opp[-1:], own[-4:], opp[-4:], own[-1:]]
                for j, previous in enumerate(parts):
                    if not previous:
                        continue
                    ds = [max(abs(x - px), abs(y - py)) if j == 4 else abs(x - px) + abs(y - py) for px, py in previous]
                    bucket = int(np.searchsorted(DISTANCE_EDGES, min(ds), side='right'))
                    hist[phase, 65 + 10 * j + bucket] += 1
        if move != 361:
            history[played].append((move % 19, move // 19))
            history[played] = history[played][-4:]
    hist[:, :-1] = np.sqrt(hist[:, :-1] / np.maximum(totals[:, None], 1))
    hist[:, -1] = np.log1p(totals)
    return hist.ravel().astype(np.float32)
