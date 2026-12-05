"""Frozen source-statistical matching mathematics."""
from __future__ import annotations
import numpy as np
import torch
from torch import nn
PASS = 361
NONE = 362
WHITE_OFFSET = 400
PLANES = 10
WIDTH = 256
RECORD = 46 + 46

def encode_moves(sgf: str) -> np.ndarray:
    from . import teacher
    return np.array([m + (WHITE_OFFSET if c == 'W' else 0) for c, m in teacher.parse_moves(sgf)], np.int16)

def replay(moves: np.ndarray, white: bool) -> tuple[np.ndarray, np.ndarray]:
    from . import local_shapes
    board_type, _ = local_shapes.replay_tables()
    board = board_type(19)
    points = np.array([board.loc(i % 19, i // 19) for i in range(361)])
    own, opp = (2, 1) if white else (1, 2)
    stones, meta, history = ([], [], [NONE] * 4)
    for turn, value in enumerate(moves.tolist()):
        mover_white, move = (value >= WHITE_OFFSET, value % WHITE_OFFSET)
        if mover_white == white:
            cells = board.board[points]
            stones.append(np.concatenate([np.packbits(cells == own), np.packbits(cells == opp)]))
            meta.append([move, turn, *history])
        board.play(2 if mover_white else 1, board_type.PASS_LOC if move == PASS else board.loc(move % 19, move // 19))
        history = [move, *history[:3]]
    if not stones:
        return (np.zeros((0, RECORD), np.uint8), np.zeros((0, 6), np.int16))
    return (np.stack(stones), np.array(meta, np.int16))

def unpack(stones: torch.Tensor, meta: torch.Tensor, white: torch.Tensor) -> torch.Tensor:
    n = len(stones)
    shifts = torch.arange(7, -1, -1, device=stones.device, dtype=torch.uint8)
    bits = (stones.view(n, 2, 46, 1) >> shifts & 1).reshape(n, 2, 368)[:, :, :361]
    x = torch.zeros((n, PLANES, 361), device=stones.device)
    x[:, 0:2] = bits
    history = meta[:, 2:6].long()
    on_board = history < PASS
    rows = torch.arange(n, device=stones.device)[:, None].expand(-1, 4)[on_board]
    planes = torch.arange(2, 6, device=stones.device)[None, :].expand(n, -1)[on_board]
    x[rows, planes, history[on_board]] = 1
    x[:, 6] = white[:, None].float()
    x[:, 7] = meta[:, 1:2].float() / 400
    x[:, 8] = 1
    x[:, 9] = 1 - x[:, 0] - x[:, 1]
    return x.view(n, PLANES, 19, 19)

class Block(nn.Module):

    def __init__(self, channels: int):
        super().__init__()
        self.a = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.b = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.na, self.nb = (nn.BatchNorm2d(channels), nn.BatchNorm2d(channels))

    def forward(self, x):
        y = torch.relu(self.na(self.a(x)))
        return torch.relu(x + self.nb(self.b(y)))

class MoveEncoder(nn.Module):

    def __init__(self, players: int, channels: int=128, blocks: int=6, scale: float=16.0):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(PLANES, channels, 3, padding=1, bias=False), nn.BatchNorm2d(channels), nn.ReLU())
        self.trunk = nn.Sequential(*[Block(channels) for _ in range(blocks)])
        self.head = nn.Linear(2 * channels, WIDTH)
        self.classes = nn.Parameter(torch.randn(players, WIDTH) * 0.05)
        self.scale = scale

    def moves(self, x: torch.Tensor, move: torch.Tensor) -> torch.Tensor:
        f = self.trunk(self.stem(x)).flatten(2)
        played = move < PASS
        at = f.gather(2, move.clamp_max(360)[:, None, None].expand(-1, f.shape[1], 1))[:, :, 0]
        return self.head(torch.cat([at * played[:, None], f.mean(2)], 1).float())

    def logits(self, games: torch.Tensor) -> torch.Tensor:
        return self.scale * nn.functional.normalize(games, dim=1) @ nn.functional.normalize(self.classes, dim=1).T
