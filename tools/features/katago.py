"""KataGo networks as frozen per-move feature extractors.

Two published b18c384 networks are used, both with their own KataGo Python code
(third_party/katago, KataGo licence):
  * the standard KataGo network kata1-b18c384nbt-s9131461376-d4087399203;
  * the KataGo Human SL network b18c384nbt-humanv0, conditioned on a rank profile.

For every move of the target player the board is replayed from the SGF up to
the position *before* that move (opponent moves only provide history), the
network is run once, and the following are read from its final trunk layer
(384 channels on the 19x19 grid):
  board_mean384       trunk averaged over the board
  played384           trunk at the point actually played (pass -> board mean)
  scalars5            log p(actual move), policy entropy, max policy probability,
                      win probability, score lead           (Human SL only)
  policy_centered384  played384 minus the policy-weighted average trunk   (Human SL only)
  policy_logp362      full log policy, 361 points + pass                  (Human SL only)

Two board replays are provided. `chinese_replay` ignores the SGF handicap and uses
Chinese rules with simple ko over every move. `handicap_aware` follows the HD
property (Japanese rules, komi 6.5 or 0.5, handicap stones) and stops at the end of
the normal phase. In both, a pass that would end the phase uses KataGo's
conservative-root inputs. No symmetry augmentation.
"""
from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
import datetime
import hashlib
import importlib
import re
import sys
import types

import numpy as np

from .. import MODELS_DIR
from pathlib import Path

SOURCE_DIR = Path(__file__).resolve().parent / "third_party"
STANDARD_CHECKPOINT = MODELS_DIR / "extractors" / "katago_b18c384_teacher.ckpt"
HUMANSL_CHECKPOINT = MODELS_DIR / "extractors" / "katago_humansl_b18c384_v0.ckpt"
CHECKPOINT_SHA256 = {
    STANDARD_CHECKPOINT.name: "a25d2048f4995f4006dfb5a46d47e99dd0b13f9ef82fcfc43e7c6dcd6f6e29c5",
    HUMANSL_CHECKPOINT.name: "f5fcac3335d032e14aa2a0a7afaaf13b819d4ea97b2f1f38c596387122a54a58",
}
# KataGo's inverse rank: 1 = 9d ... 9 = 1d, 10 = 1k ... 29 = 20k.
HUMAN_PROFILES = {"9d": 1, "3k": 12}

MOVE_PATTERN = re.compile(r";([BW])\[([a-s]{2})?\]")
SAMPLE_SEED = 20261025
PASS = 361


# ---------------------------------------------------------------- SGF ----
def parse_moves(sgf: str) -> list[tuple[str, int]]:
    """(colour, policy index) per move; SGF 'aa' is index 0, pass is 361."""
    moves = []
    for color, xy in MOVE_PATTERN.findall(sgf):
        moves.append((color, PASS if not xy else (ord(xy[1]) - 97) * 19 + ord(xy[0]) - 97))
    return moves


def own_turns(sgf: str, color: str) -> tuple[int, ...]:
    """Indices of every move made by `color`."""
    return tuple(i for i, (c, _) in enumerate(parse_moves(sgf)) if c == color)


def sample_turns(sgf: str, color: str, count: int = 16) -> tuple[int, ...]:
    """Up to `count` of `color`'s moves, seeded by the SGF hash (same game -> same turns)."""
    eligible = own_turns(sgf, color)
    seed = SAMPLE_SEED + int(hashlib.sha256(sgf.encode("utf-8")).hexdigest()[:12], 16)
    picked = np.random.default_rng(seed).choice(eligible, size=min(count, len(eligible)), replace=False)
    return tuple(sorted(int(v) for v in picked))


# ------------------------------------------------------- KataGo import ----
# katago/train/modelconfigs.py builds ~850k config dicts at import (~850 MB per process).
# Replay-only worker processes need only its first 74 lines.
_MODELCONFIGS_HEAD_LINES = 74
_LIGHT_FLAG = "_light_modelconfigs"


def _import_katago(light: bool = False):
    source = str(SOURCE_DIR)
    if source not in sys.path:
        sys.path.insert(0, source)
    if light and "katago.train.modelconfigs" not in sys.modules:
        path = SOURCE_DIR / "katago" / "train" / "modelconfigs.py"
        module = types.ModuleType("katago.train.modelconfigs")
        module.__file__ = str(path)
        head = "".join(path.read_text().splitlines(keepends=True)[:_MODELCONFIGS_HEAD_LINES])
        exec(compile(head, str(path), "exec"), module.__dict__)
        setattr(module, _LIGHT_FLAG, True)
        importlib.import_module("katago.train")
        sys.modules["katago.train.modelconfigs"] = module
    return (importlib.import_module("katago.game.board").Board,
            importlib.import_module("katago.game.gamestate").GameState,
            importlib.import_module("katago.game.features").Features)


def _conservative_pass_inputs(spatial: np.ndarray, global_input: np.ndarray):
    """KataGo nninputs V7 conservative root: hide move history, two ladder planes, end flag."""
    spatial, global_input = spatial.copy(), global_input.copy()
    spatial[:, 9:14] = 0.0
    spatial[:, 15] = spatial[:, 14]
    spatial[:, 16] = spatial[:, 14]
    global_input[:, :5] = 0.0
    global_input[:, 14] = 0.0
    return spatial, global_input


# ------------------------------------------------------------ replay -----
@dataclass(frozen=True)
class GameInputs:
    spatial: np.ndarray        # (n, 22, 19, 19)
    global_input: np.ndarray   # (n, 19)
    policy_index: np.ndarray   # (n,) move actually played
    turns: tuple[int, ...]


class InputEncoder:
    """CPU board replay. Loads no weights, so it is cheap in worker processes."""

    def __init__(self, config: dict, light: bool = True) -> None:
        self.board_type, self.state_type, feature_type = _import_katago(light=light)
        self.features = feature_type(config, 19)
        if self.features.bin_input_shape != [22, 19, 19] or self.features.global_input_shape != [19]:
            raise ValueError("unexpected KataGo input shapes")

    def encode(self, sgf: str, color: str, turns: Sequence[int]) -> GameInputs:
        moves = parse_moves(sgf)
        targets = set(turns)
        if not targets or max(targets) >= len(moves) or any(moves[t][0] != color for t in targets):
            raise ValueError("target turns out of range or of the other colour")
        board = self.board_type
        state = self.state_type(19, self.state_type.RULES_CHINESE)
        passes: set = set()
        previous_pass = False
        spatial, global_input, index = [], [], []
        for turn, (c, move) in enumerate(moves):
            if turn > max(targets):
                break
            pla = board.BLACK if c == "B" else board.WHITE
            state.board.pla = pla
            state.rules["passWouldEndPhase"] = previous_pass or (pla, state.board.pos_zobrist()) in passes
            if turn in targets:
                x, g = state.get_input_features(self.features)
                if state.rules["passWouldEndPhase"]:
                    x, g = _conservative_pass_inputs(x, g)
                spatial.append(x[0])
                global_input.append(g[0])
                index.append(move)
            is_pass = move == PASS
            if is_pass:
                passes.add((pla, state.board.pos_zobrist()))
            previous_pass = is_pass
            state.play(pla, board.PASS_LOC if is_pass else state.board.loc(move % 19, move // 19))
        return GameInputs(np.stack(spatial), np.stack(global_input), np.array(index, np.int64), tuple(sorted(targets)))


# Handicap stones placed before the first move, by HD value.
HANDICAP_SETUP = ((), (), ("pd", "dp"), ("pd", "dp", "dd"), ("pd", "dp", "dd", "pp"),
                  ("pd", "dp", "dd", "pp", "jj"), ("pd", "dp", "dd", "pp", "dj", "pj"),
                  ("pd", "dp", "dd", "pp", "dj", "pj", "jj"), ("pd", "dp", "dd", "pp", "dj", "pj", "jd", "jp"),
                  ("pd", "dp", "dd", "pp", "dj", "pj", "jd", "jp", "jj"))
_HD = re.compile(r"HD\[([0-9])\]")


class HandicapAwareEncoder(InputEncoder):
    """Board replay that uses the SGF handicap: Japanese rules, komi 6.5 (HD 0) or 0.5
    (HD >= 1), and HD >= 2 handicap stones with White moving first. In HD >= 2 files the
    recorded move colours are swapped; `color` is the target player's actual colour.

    Replay stops after the pass that ends the normal phase; only target moves inside the
    normal phase are encoded. turns=None means all of them.
    """

    def _moves(self, sgf: str) -> tuple[int, list[tuple[str, int]]]:
        found = _HD.search(sgf)
        if not found:
            raise ValueError("SGF has no HD property")
        hd = int(found[1])
        flip = {"B": "W", "W": "B"}
        moves = [(flip[c] if hd >= 2 else c, idx) for c, idx in parse_moves(sgf)]
        expected = "W" if hd >= 2 else "B"
        for c, _ in moves:
            if c != expected:
                raise ValueError("moves do not alternate from the expected first player")
            expected = flip[c]
        return hd, moves

    def _positions(self, sgf: str):
        hd, moves = self._moves(sgf)
        board = self.board_type
        state = self.state_type(19, self.state_type.RULES_JAPANESE)
        state.rules["whiteKomi"] = 6.5 if hd == 0 else 0.5
        for xy in HANDICAP_SETUP[hd]:
            state.board.set_stone(board.BLACK, state.board.loc(ord(xy[0]) - 97, ord(xy[1]) - 97))
        state.board.pla = board.WHITE if hd >= 2 else board.BLACK
        state.boards = [state.board.copy()]
        previous_pass, passes = False, set()
        for turn, (c, move) in enumerate(moves):
            pla = board.BLACK if c == "B" else board.WHITE
            ending = previous_pass or (pla, state.board.pos_zobrist()) in passes
            state.rules["passWouldEndPhase"] = ending
            loc = board.PASS_LOC if move == PASS else state.board.loc(move % 19, move // 19)
            if not state.board.would_be_legal(pla, loc) or (move != PASS and state.board.would_be_suicide(pla, loc)):
                raise ValueError(f"illegal move at turn {turn}")
            yield turn, c, move, state, ending
            if move == PASS:
                passes.add((pla, state.board.pos_zobrist()))
            previous_pass = move == PASS
            state.play(pla, loc)
            if move == PASS and ending:
                break

    def encode(self, sgf: str, color: str, turns: Sequence[int] | None = None) -> GameInputs:
        wanted = None if turns is None else set(turns)
        spatial, global_input, index, used = [], [], [], []
        for turn, c, move, state, ending in self._positions(sgf):
            if c == color and (wanted is None or turn in wanted):
                x, g = state.get_input_features(self.features)
                if ending:
                    x, g = _conservative_pass_inputs(x, g)
                spatial.append(x[0])
                global_input.append(g[0])
                index.append(move)
                used.append(turn)
        if not used or (wanted is not None and set(used) != wanted):
            raise ValueError("target turns missing or outside the normal phase")
        return GameInputs(np.stack(spatial), np.stack(global_input), np.array(index, np.int64), tuple(used))


# ---------------------------------------------------------- networks -----
def _check_checkpoint(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"{path} missing; the extractor weights ship in models/extractors/")
    with path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    if digest != CHECKPOINT_SHA256[path.name]:
        raise ValueError(f"{path.name}: SHA-256 {digest} does not match the frozen weights")


def _policy_centered(hidden, logits, spatial, move, precision='fp32'):
    """Played trunk minus its expectation under the legal-move policy."""
    import torch
    if precision == 'fp32' and torch.is_autocast_enabled(hidden.device.type):
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            return _policy_centered(hidden, logits, spatial, move, precision='fp32')
    board = hidden.float().flatten(2)
    average = board.mean(dim=2)
    points = spatial[:, 0].bool() & ~spatial[:, 1].bool() & ~spatial[:, 2].bool() & ~spatial[:, 6].bool()
    eligible = torch.cat([points.flatten(1), torch.ones_like(move[:, None], dtype=torch.bool)], dim=1)
    probabilities = torch.softmax(logits.float().masked_fill(~eligible, -torch.inf), dim=1)
    expectation = torch.bmm(board, probabilities[:, :-1, None]).squeeze(2) + average * probabilities[:, -1, None]
    actions = board[torch.arange(len(move), device=move.device), :, move.clamp(max=360)]
    actions = torch.where((move == PASS)[:, None], average, actions)
    return actions - expectation


class KataGoNet:
    """Standard network: returns (n, 768) = [board_mean384 | played384]."""
    checkpoint = STANDARD_CHECKPOINT
    blocks = {"board_mean384": 384, "played384": 384}

    def __init__(self, device: str = "cuda", precision: str = "fp32", *, compile_batch: int | None = None) -> None:
        import torch
        _import_katago()
        if getattr(sys.modules.get("katago.train.modelconfigs"), _LIGHT_FLAG, False):
            raise RuntimeError("create the network before any replay worker loads KataGo in this process")
        _check_checkpoint(self.checkpoint)
        loader = importlib.import_module("katago.train.load_model").load_model
        self.extra_type = importlib.import_module("katago.train.model_pytorch").ExtraOutputs
        _, self.model, _ = loader(str(self.checkpoint), True, torch.device("cpu"), 19)
        cfg = self.model.config
        if cfg["version"] != 14 or cfg["trunk_num_channels"] != 384 or len(cfg["block_kind"]) != 18:
            raise ValueError(f"{self.checkpoint.name} is not a b18c384 network")
        if precision not in ("fp32", "bf16") or (precision == "bf16" and not device.startswith("cuda")):
            raise ValueError("precision must be fp32, or bf16 on CUDA")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.config, self.device, self.precision = cfg, device, precision
        self.model.eval().requires_grad_(False).to(device)
        self.compile_batch = compile_batch
        if compile_batch is not None:
            if compile_batch < 1 or not device.startswith("cuda"):
                raise ValueError("Fixed compiled batches require a positive size and CUDA")
            self.model = self.model.to(memory_format=torch.channels_last)
            self.model = torch.compile(self.model)

    @property
    def width(self) -> int:
        return sum(self.blocks.values())

    def forward(self, spatial, global_input, policy_index) -> np.ndarray:
        batch = self.compile_batch
        if batch is None:
            return self._forward(spatial, global_input, policy_index)
        outputs = []
        for start in range(0, len(spatial), batch):
            size = min(len(spatial) - start, batch)
            def padded(values):
                chunk = values[start:start+size]
                if size == batch:
                    return chunk
                return np.concatenate((chunk, np.repeat(chunk[-1:], batch - size, axis=0)))
            outputs.append(self._forward(padded(spatial), padded(global_input), padded(policy_index))[:size])
        return np.concatenate(outputs)

    def _forward(self, spatial, global_input, policy_index) -> np.ndarray:
        import torch
        extra = self.extra_type(["trunkfinal"])
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.precision == "bf16"):
            self.model(torch.as_tensor(spatial, device=self.device), torch.as_tensor(global_input, device=self.device),
                       extra_outputs=extra)
            hidden = extra.returned["trunkfinal"].float()
            mean = hidden.mean(dim=(2, 3))
            idx = torch.as_tensor(policy_index, device=self.device)
            played = hidden.flatten(2)[torch.arange(len(idx), device=self.device), :, idx.clamp(max=360)]
            played = torch.where((idx == PASS)[:, None], mean, played)
            out = torch.cat((mean, played), dim=1).float().cpu().numpy()
        if not np.isfinite(out).all():
            raise ValueError("non-finite features")
        return out


class HumanSLNet(KataGoNet):
    """Human SL network at one rank profile: board_mean, played, scalars, policy_centered, policy_logp."""
    checkpoint = HUMANSL_CHECKPOINT
    blocks = {"board_mean384": 384, "played384": 384, "scalars5": 5, "policy_centered384": 384, "policy_logp362": 362}

    def __init__(self, profile: str, device: str = "cuda", precision: str = "fp32",
                 policy_expectation_precision: str = 'forward') -> None:
        import torch
        super().__init__(device=device, precision=precision)
        if self.config.get("metadata_encoder") is None:
            raise ValueError("Human SL checkpoint lacks its metadata encoder")
        self.profile = profile
        if policy_expectation_precision not in ('forward','fp32'):
            raise ValueError('Unknown policy expectation precision')
        self.policy_expectation_precision = policy_expectation_precision
        self.row = torch.as_tensor(_profile_row(HUMAN_PROFILES[profile]), device=device)

    def forward(self, spatial, global_input, policy_index) -> np.ndarray:
        import torch
        x = torch.as_tensor(spatial, device=self.device)
        g = torch.as_tensor(global_input, device=self.device)
        idx = torch.as_tensor(policy_index, device=self.device)
        extra = self.extra_type(["trunkfinal"])
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.precision == "bf16"):
            outputs = self.model.postprocess_output(
                self.model(x, g, input_meta=self.row[None].expand(len(x), -1), extra_outputs=extra))[0]
            logits = outputs[0][:, 0].float()
            logp = torch.log_softmax(logits, dim=1)
            p = logp.exp()
            hidden = extra.returned["trunkfinal"].float()
            mean = hidden.mean(dim=(2, 3))
            played = hidden.flatten(2)[torch.arange(len(idx), device=self.device), :, idx.clamp(max=360)]
            played = torch.where((idx == PASS)[:, None], mean, played)
            scalars = torch.stack([logp.gather(1, idx[:, None])[:, 0], -(p * logp.clamp_min(-30.)).sum(1),
                                   p.max(1).values, torch.softmax(outputs[1].float(), dim=1)[:, 0],
                                   outputs[10].float()], dim=1)
            centered = _policy_centered(hidden, logits, x, idx, precision=self.policy_expectation_precision)
            out = torch.cat([mean, played, scalars, centered, logp], dim=1).float().cpu().numpy()
        if not np.isfinite(out).all():
            raise ValueError("non-finite features")
        return out


def _profile_row(inverse_rank: int) -> np.ndarray:
    """SGF metadata row for a game between two humans of the same rank (KGS, byo-yomi, 2020-03-01)."""
    _import_katago()
    meta_type = importlib.import_module("katago.game.sgfmetadata").SGFMetadata
    board = importlib.import_module("katago.game.board").Board
    meta = meta_type(inverseBRank=inverse_rank, inverseWRank=inverse_rank, bIsHuman=True, wIsHuman=True,
                     tcIsUnknown=False, tcIsByoYomi=True, mainTimeSeconds=1200.0, periodTimeSeconds=30.0,
                     byoYomiPeriods=5, gameDate=datetime.date(2020, 3, 1), source=meta_type.SOURCE_KGS)
    black, white = meta.get_metadata_row(board.BLACK, 361), meta.get_metadata_row(board.WHITE, 361)
    assert np.array_equal(black, white)
    return black


# ----------------------------------------------------------- batching ----
_worker: InputEncoder | None = None
ENCODERS = {"chinese_replay": InputEncoder, "handicap_aware": HandicapAwareEncoder}
# What each board replay does; stored with every shard.
REPLAY_RULES = {
    "chinese_replay": "chinese_replay: Chinese rules, simple ko, default komi, HD ignored, every move replayed",
    "handicap_aware": "handicap_aware: Japanese rules, komi 6.5 (HD 0) / 0.5 (HD>=1), HD>=2 handicap stones, "
                      "normal phase only",
}


def environment() -> dict:
    """GPU and library versions of this process, for shard provenance."""
    import torch
    gpu = torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu"
    cudnn = torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None
    return {"gpu": gpu, "torch": torch.__version__, "cuda": torch.version.cuda,
            "cudnn": str(cudnn) if cudnn else None, "cudnn_benchmark": int(bool(torch.backends.cudnn.benchmark))}


def _worker_init(config: dict, encoder: str = "chinese_replay") -> None:
    global _worker
    _worker = ENCODERS[encoder](config)


def _worker_encode(job) -> GameInputs:
    return _worker.encode(*job)


def encode_games(net: KataGoNet, games: Sequence[tuple[str, str]], *, workers: int = 4,
                 batch_positions: int = 512,
                 select_turns: Callable[[str, str], tuple[int, ...]] | None = own_turns,
                 encoder: str = "chinese_replay",
                 ) -> Iterator[tuple[int, np.ndarray, tuple[int, ...]]]:
    """Yield (game index, (n_turns, width) features, turns) in input order.

    Board replay runs in `workers` processes; forwards are batched across games.
    select_turns=None lets the encoder choose (all target moves of the normal phase).
    """
    import multiprocessing
    from collections import deque
    from concurrent.futures import ProcessPoolExecutor

    window = workers * 8
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(workers, mp_context=ctx, initializer=_worker_init, initargs=(net.config, encoder)) as pool:
        queue: deque = deque()
        jobs = iter(enumerate(games))

        def submit() -> None:
            item = next(jobs, None)
            if item is not None:
                i, (sgf, color) = item
                turns = None if select_turns is None else select_turns(sgf, color)
                queue.append((i, pool.submit(_worker_encode, (sgf, color, turns))))

        for _ in range(window):
            submit()
        pending, size = [], 0
        while queue:
            i, future = queue.popleft()
            inputs = future.result()
            submit()
            pending.append((i, inputs))
            size += len(inputs.turns)
            if size >= batch_positions:
                yield from _flush(net, pending)
                pending, size = [], 0
        if pending:
            yield from _flush(net, pending)


def _flush(net: KataGoNet, pending):
    values = net.forward(np.concatenate([p.spatial for _, p in pending]),
                         np.concatenate([p.global_input for _, p in pending]),
                         np.concatenate([p.policy_index for _, p in pending]))
    start = 0
    for i, p in pending:
        yield i, values[start:start + len(p.turns)], p.turns
        start += len(p.turns)
