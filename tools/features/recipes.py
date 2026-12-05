"""Extraction recipes: which network, profile, precision, board replay and storage.

Kept separate from the extraction driver so GPU workers can import it without the
feature index or the dataset readers.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
import hashlib
import json
from pathlib import Path

import numpy as np

from . import katago
from .standard_official_jobs import CNN_GAMES_PER_SHARD, GAMES_PER_SHARD
from .official_raw import RAW_NAMES
from .human_official_jobs import MAX_POSITIONS, PARTITIONS

UPDATED_STANDARD_COMPILED = "katago_standard_updated_compiled"
OFFICIAL_STANDARD_CNN = RAW_NAMES['katago_standard_hd']
OFFICIAL_HUMAN_POLICY_9D = RAW_NAMES['humansl_9d_policy_centered_fp32']


@dataclass(frozen=True)
class Extractor:
    name: str
    network: str                 # standard / humansl
    profile: str                 # rank profile for Human SL; "none" for the standard network
    precision: str               # forward precision on CUDA
    storage: dict = field(default_factory=dict)  # block -> stored dtype; blocks not listed are not stored
    turns: str = "all"           # all own moves, or "sample16": 16 own moves seeded by the SGF hash
    encoder: str = "chinese_replay"  # board replay: chinese_replay or handicap_aware (see katago.py)
    policy_expectation_precision: str = 'forward'
    compile_batch: int | None = None
    compile_benchmark: bool = False
    replay_games: int | None = None
    repeat_last_batch: int | None = None
    replay_positions: int | None = None
    policy_benchmark: bool | None = None

    @property
    def fixed_benchmark(self) -> bool | None:
        if self.policy_benchmark is not None:
            return self.policy_benchmark
        if self.repeat_last_batch is not None:
            return True
        return self.compile_benchmark if self.compile_batch is not None else None

    @property
    def config_sha256(self) -> str:
        text = json.dumps({"network": self.network, "profile": self.profile, "precision": self.precision,
                           "storage": self.storage, "turns": self.turns, "symmetry": "identity",
                           **({"encoder": self.encoder} if self.encoder != "chinese_replay" else {}),
                           **({'policy_expectation_precision':self.policy_expectation_precision}
                              if self.policy_expectation_precision!='forward' else {}),
                           **({"compile_batch": self.compile_batch, "memory_format": "channels_last",
                               "cudnn_benchmark": self.compile_benchmark} if self.compile_batch is not None else {}),
                           **({"batch_positions": self.repeat_last_batch, "tail_padding": "repeat_last",
                               "cudnn_benchmark": self.fixed_benchmark} if self.repeat_last_batch is not None else {}),
                           **({"replay_games": self.replay_games} if self.replay_games is not None else {}),
                           **({"replay_positions": self.replay_positions, "replay_partitions": PARTITIONS,
                               "tail_padding": "none"} if self.replay_positions is not None else {}),
                           **({"cudnn_benchmark": self.policy_benchmark, "torch_threads": 2}
                               if self.policy_benchmark is not None else {})}, sort_keys=True)
        return hashlib.sha256(text.encode()).hexdigest()

    def checkpoint(self) -> Path:
        return katago.HUMANSL_CHECKPOINT if self.network == "humansl" else katago.STANDARD_CHECKPOINT

    def build(self, device: str):
        precision = self.precision if device.startswith("cuda") else "fp32"
        if self.network == "humansl":
            return katago.HumanSLNet(self.profile, device=device, precision=precision,
                                    policy_expectation_precision=self.policy_expectation_precision)
        if self.compile_batch is not None and not device.startswith("cuda"):
            raise ValueError("This extraction profile requires CUDA with torch.compile")
        return katago.KataGoNet(device=device, precision=precision, compile_batch=self.compile_batch)


# Precision follows the programs that produced the features the models were trained on.
# TF32 is always off. cuDNN autotuning (benchmark) is a speed option of the GPU worker and
# not part of a recipe: it only changes which convolution algorithm runs.
# Human SL runs in bf16 and keeps trunk vectors in fp16. The full policy is computed (it gives
# the scalars and the policy-centred vector) but not stored: no model reads it, and it would
# take ~40% of the space.
_HUMAN_STORAGE = {"board_mean384": "float16", "played384": "float16", "scalars5": "float32",
                  "policy_centered384": "float16"}
_STANDARD_STORAGE = {"board_mean384": "float32", "played384": "float32"}
EXTRACTORS = {
    "humansl_3k": Extractor("humansl_3k", "humansl", "3k", "bf16", _HUMAN_STORAGE),
    "humansl_9d": Extractor("humansl_9d", "humansl", "9d", "bf16", _HUMAN_STORAGE),
    # Original policy residual formula explicitly disables autocast for its expectation.
    # Separate immutable blocks preserve the already extracted raw sequences.
    "humansl_3k_policy_centered_fp32": Extractor("humansl_3k_policy_centered_fp32", "humansl", "3k", "bf16",
        {'policy_centered384':'float16'},policy_expectation_precision='fp32'),
    "humansl_9d_policy_centered_fp32": Extractor("humansl_9d_policy_centered_fp32", "humansl", "9d", "bf16",
        {'policy_centered384':'float16'},policy_expectation_precision='fp32'),
    # Standard network with plain replay for LDA/PLDA and Teacher statistics.
    # Both use BF16 forward and FP32 storage.
    "katago_standard": Extractor("katago_standard", "standard", "none", "bf16", _STANDARD_STORAGE),
    "katago_standard_compiled": Extractor("katago_standard_compiled", "standard", "none", "bf16",
                                         _STANDARD_STORAGE, compile_batch=2048),
    UPDATED_STANDARD_COMPILED: Extractor(UPDATED_STANDARD_COMPILED, "standard", "none", "bf16",
                                         _STANDARD_STORAGE, compile_batch=2048, compile_benchmark=True,
                                         replay_games=GAMES_PER_SHARD),
    "katago_standard_sample16": Extractor("katago_standard_sample16", "standard", "none", "bf16",
                                          _STANDARD_STORAGE, turns="sample16"),
    # Standard network with the handicap-aware replay, fp32 end to end (TF32 off): the input of
    # the standard-network identity CNNs and the P1/K1 readouts.
    "katago_standard_hd": Extractor("katago_standard_hd", "standard", "none", "fp32",
                                    _STANDARD_STORAGE, encoder="handicap_aware"),
}
EXTRACTORS.update({name: replace(EXTRACTORS[base], name=name, replay_positions=MAX_POSITIONS)
                   for base, name in RAW_NAMES.items() if EXTRACTORS[base].network == 'humansl'})
EXTRACTORS[OFFICIAL_HUMAN_POLICY_9D] = replace(EXTRACTORS[OFFICIAL_HUMAN_POLICY_9D],
    storage={'policy_centered384': 'float16', 'scalars5': 'float32'}, policy_benchmark=False)
EXTRACTORS[OFFICIAL_STANDARD_CNN] = replace(EXTRACTORS['katago_standard_hd'], name=OFFICIAL_STANDARD_CNN,
                                           repeat_last_batch=32, replay_games=CNN_GAMES_PER_SHARD)


def split_blocks(spec: Extractor, blocks: dict, values: np.ndarray) -> dict:
    """Cut a network's (n, width) output into its stored blocks, in their stored dtypes."""
    out, col = {}, 0
    for block, width in blocks.items():
        if block in spec.storage:
            out[block] = values[:, col:col + width].astype(spec.storage[block])
        col += width
    return out


def replay_name(encoder: str, turns: str) -> str:
    """Index name under which a board replay (the network inputs) is kept for reuse."""
    return f"replay_{encoder}_{turns}"


REPLAY_BLOCKS = ("x_bits", "globals", "indices")  # with "turns"; see packets.py
