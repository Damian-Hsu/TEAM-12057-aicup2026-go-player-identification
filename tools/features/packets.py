"""Network-input packets: the CPU half of extraction, shared by every network.

Board replay is the slow part of extraction, and three extractors (Human SL 3k, Human
SL 9d, standard network) read exactly the same inputs. A packet holds the replayed
inputs of a group of game views once; any GPU worker can then run any of those
networks on it. Packets are compressed .npz files (~43 bytes per position; the spatial
planes are mostly zeros):

    x_bits   uint8  (N, 993)  22x19x19 spatial planes, np.packbits (big-endian bits)
    globals  float32 (N, 19)
    indices  int64  (N,)      move actually played (0..360, 361 = pass)
    turns    int32  (N,)      move number in the game
    offsets  int64  (G+1,)    rows of view g are offsets[g]:offsets[g+1]
    game_id  int64  (G,)      index game_id
    color    <U1    (G,)      target colour
    encoder  <U32   ()        board replay used (see katago.ENCODERS)
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path

import numpy as np

from . import katago

SPATIAL = 22 * 19 * 19
PACKED_WIDTH = (SPATIAL + 7) // 8


@dataclass
class Packet:
    x_bits: np.ndarray
    globals: np.ndarray
    indices: np.ndarray
    turns: np.ndarray
    offsets: np.ndarray
    game_id: np.ndarray
    color: np.ndarray
    encoder: str

    def spatial(self, start: int, stop: int) -> np.ndarray:
        bits = np.unpackbits(self.x_bits[start:stop], axis=1, count=SPATIAL)
        return bits.reshape(-1, 22, 19, 19).astype(np.float32)

    def save(self, path: Path) -> str:
        """Write atomically; return the file's SHA-256."""
        tmp = path.with_name(path.name + ".tmp")
        with tmp.open("wb") as handle:
            np.savez_compressed(handle, x_bits=self.x_bits, globals=self.globals, indices=self.indices, turns=self.turns,
                     offsets=self.offsets, game_id=self.game_id, color=self.color, encoder=np.array(self.encoder))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
        with path.open("rb") as handle:
            return hashlib.file_digest(handle, "sha256").hexdigest()

    @classmethod
    def load(cls, path: Path) -> Packet:
        with np.load(path, allow_pickle=False) as data:
            packet = cls(**{k: data[k] for k in ("x_bits", "globals", "indices", "turns", "offsets", "game_id", "color")},
                         encoder=str(data["encoder"]))
        packet.check()
        return packet

    def check(self) -> None:
        n, g = len(self.indices), len(self.game_id)
        if (self.x_bits.shape != (n, PACKED_WIDTH) or self.x_bits.dtype != np.uint8
                or self.globals.shape != (n, 19) or self.turns.shape != (n,)
                or self.offsets.shape != (g + 1,) or self.offsets[0] != 0 or self.offsets[-1] != n
                or np.any(np.diff(self.offsets) <= 0) or len(self.color) != g
                or self.encoder not in katago.ENCODERS):
            raise ValueError("malformed packet")


# ---- building packets (runs in CPU worker processes) ----------------------
_encoders: dict = {}


def _encoder(name: str, config: dict):
    if name not in _encoders:
        _encoders[name] = katago.ENCODERS[name](config)
    return _encoders[name]


_stored: dict = {}


def _stored_rows(path: str, start: int, n: int):
    """Rows of a saved replay shard; keeps the last few shards open in this process."""
    if path not in _stored:
        if len(_stored) > 4:
            _stored.pop(next(iter(_stored)))
        with np.load(path, allow_pickle=False) as data:
            _stored[path] = {k: data[k] for k in ("x_bits", "globals", "indices", "turns")}
    d = _stored[path]
    return d["x_bits"][start:start + n], d["globals"][start:start + n], d["indices"][start:start + n], d["turns"][start:start + n]


def build(jobs: list[tuple], encoder: str, turns_rule: str, config: dict) -> Packet:
    """Make the packet for a group of games.

    jobs = [(game_id, colour, sgf, stored), ...]; stored is None (replay the SGF) or
    (shard path, row_start, n_rows) of a replay saved earlier, which is reused as is.
    """
    bits, globals_, indices, turns, offsets = [], [], [], [], [0]
    for _, color, sgf, stored in jobs:
        if stored is not None:
            b, g, i, t = _stored_rows(*stored)
            bits.append(b); globals_.append(g); indices.append(i); turns.append(t)
            offsets.append(offsets[-1] + len(t))
            continue
        enc = _encoder(encoder, config)
        if encoder == "handicap_aware":
            inputs = enc.encode(sgf, color)
        else:
            chosen = katago.sample_turns(sgf, color) if turns_rule == "sample16" else katago.own_turns(sgf, color)
            inputs = enc.encode(sgf, color, chosen)
        bits.append(np.packbits(inputs.spatial.reshape(len(inputs.turns), -1).astype(np.uint8), axis=1))
        globals_.append(inputs.global_input.astype(np.float32))
        indices.append(inputs.policy_index)
        turns.append(np.asarray(inputs.turns, np.int32))
        offsets.append(offsets[-1] + len(inputs.turns))
    return Packet(np.concatenate(bits), np.concatenate(globals_), np.concatenate(indices), np.concatenate(turns),
                  np.asarray(offsets, np.int64), np.asarray([j[0] for j in jobs], np.int64),
                  np.asarray([j[1] for j in jobs]), encoder)
