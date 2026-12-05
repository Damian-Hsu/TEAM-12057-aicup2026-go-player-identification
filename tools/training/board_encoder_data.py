"""Pack the original board-encoder replay and gallery axes without a feature cache."""

from concurrent.futures import ProcessPoolExecutor
import hashlib
import io
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from .. import PROJECT_ROOT
from ..modeling.bayesian import move_encoder, method
from ..preprocessing.rosters.board_encoder_sources import source_inputs, training_rows
from ..preprocessing.rosters.raw_catalog import normalize_v11_sgf, source_plan
from ..preprocessing.rosters.selection import RANKS
from ..preprocessing.rosters.source_pool_inputs import read_template
from ..preprocessing.rosters.source_pools import matched_pool
from ..preprocessing.rosters.source_roles import candidate_demands, clean_catalog, enough_colors
from ..preprocessing.rosters.source_sgfs import bind_raw
from .board_encoder_control import gallery
from .portability import checked_record

CONTROL = Path('_features/recovery/board_encoder_control/control_receipt.json')
GAMES = 366_516
PLAYERS = 5_904
POSITIONS = 40_861_230
CONFIRM_SHA = '2010294bc8d63138c3202d3d1ec0ed1dcb39bd2a8a580a7290ef70364e1c0b24'
OFFICIAL = {
    'public': ('ac3d7d20d1a19ee7e670638b556f5c3cc021904ca4e1644bc0d0bcec4ff6616d',
               '33485b58da29a43d53526f9f83d92ebdc4610948cb0f5249e07bba5cbdd53d6a'),
    'private': ('8e80f94689284722bd21a3f3306c476ee78aead60a4061e74a0f8aaaede36812',
                '52e01bcc508e3e350f47b6430a7c841531976ac4a9d294fc2328b4570ca8a527'),
}


def roster(*, root=PROJECT_ROOT):
    """Regenerate the source-only board encoder training roster in original row order."""
    catalog, role_path, sources = source_inputs(root)
    rows = training_rows(pd.read_parquet(catalog), pd.read_parquet(role_path))
    return rows, sources


def _replay(pair):
    moves, white = pair
    return move_encoder.replay(moves, bool(white))


def _pack_chunk(parts):
    replayed = [_replay(pair) for pair in parts]
    return (np.concatenate([stones for stones, _ in replayed]), np.concatenate([meta for _, meta in replayed]))


def replay_arrays(games, *, workers):
    """CPU-pack own moves in the same per-game order as the original training shards."""
    white = games.color.eq('W').to_numpy(copy=True)
    moves = [move_encoder.encode_moves(sgf) for sgf in games.sgf_content]
    counts = np.array([np.count_nonzero((x >= move_encoder.WHITE_OFFSET) == w) for x, w in zip(moves, white)])
    parts = list(zip(moves, white))
    stops = np.r_[0, np.cumsum(counts)]
    stones = np.empty((stops[-1], move_encoder.RECORD), np.uint8)
    meta = np.empty((stops[-1], 6), np.int16)
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('spawn')) as pool:
        for batch in range(0, len(parts), 400 * workers):
            offsets = list(range(batch, min(batch + 400 * workers, len(parts)), 400))
            for first, (u, v) in zip(offsets, pool.map(_pack_chunk, [parts[i:i + 400] for i in offsets])):
                last = min(first + 400, len(parts))
                stones[stops[first]:stops[last]] = u
                meta[stops[first]:stops[last]] = v
    return stones, meta, counts, white


def training_arrays(*, root=PROJECT_ROOT, workers):
    """Bind ordered games to pinned raw SGFs and pack their original replay views."""
    rows, sources = roster(root=root)
    paths = source_plan(sources, root, RANKS)
    games = bind_raw(rows, paths, root)
    arrays = replay_arrays(games, workers=workers)
    if (len(rows), rows.player_id.nunique(), len(arrays[0])) != (GAMES, PLAYERS, POSITIONS):
        raise ValueError('Full board replay differs from the original training extent')
    return rows, arrays


def validation_arrays(*, root=PROJECT_ROOT, workers):
    """Bind unlabelled 7,100-gallery features, held-out answers and rebuilt control."""
    games, questions, axes, _ = gallery(root=root)
    receipt = json.loads((root / CONTROL).read_bytes())
    control = checked_record(receipt, root=root)
    with np.load(control, allow_pickle=False) as values:
        np.testing.assert_array_equal(values['question_ids'], axes['question_ids'])
        np.testing.assert_array_equal(values['candidates'], axes['candidates'])
        scores = values['control']
    if hashlib.sha256(scores.tobytes()).hexdigest() != receipt['control_sha256']:
        raise ValueError('Original gallery control output differs from its rebuild receipt')
    return replay_arrays(games, workers=workers), axes, questions.target.to_numpy(), scores, games.row_id.to_numpy().astype(str)


def _official_template(root, scope):
    prefix = 'dataset/testing/player_identification_'
    paths = [checked_record({'path': prefix + f'{kind}2_{scope}.csv', 'sha256': pin}, root=root)
             for kind, pin in zip(('candidates', 'test'), OFFICIAL[scope], strict=True)]
    return read_template(*paths)


def confirmation_games(*, root=PROJECT_ROOT):
    """Regenerate the additional held-out games with the original Private2 color template."""
    settings = json.loads((root / 'models/training/source_pool_inputs.json').read_bytes())
    paths = {name: checked_record(record, root=root) for name, record in settings['inputs'].items()}
    catalog = pd.read_parquet(paths['raw_catalog'])
    lineage = json.loads(paths['role_receipt'].read_bytes())
    parent = paths['role_receipt'].with_name('candidate_matched_roles_01.parquet')
    roles = pd.read_parquet(checked_record({'path': parent.relative_to(root).as_posix(),
                                           'sha256': lineage['files'][parent.name]['sha256']}, root=root))
    clean = clean_catalog(catalog)
    eligible = clean[clean.player_id.isin(roles.loc[roles.role.eq('train'), 'player_id'])]
    eligible = eligible[eligible.player_id.isin(enough_colors(eligible, 10))]
    template = _official_template(root, 'private')
    demands = candidate_demands(template.candidates)
    queries = [[(color, normalize_v11_sgf(sgf)[1]) for color, sgf in zip(row.colors, row.sgfs, strict=True)]
               for row in template.questions.itertuples(index=False)]
    games, _, _ = matched_pool(clean, eligible, demands, queries, seed=20261204)
    raw = catalog.set_index('row_id').loc[games.row_id]
    paths = source_plan(settings['raw_sources'], root, RANKS)
    games['sgf_content'] = bind_raw(raw, paths, root).sgf_content.to_numpy()
    buffer = io.BytesIO()
    games.to_parquet(buffer, index=False)
    if hashlib.sha256(buffer.getbuffer()).hexdigest() != CONFIRM_SHA:
        raise ValueError('Confirmation games differ from the original board-training package')
    return games


def additional_sets(*, root=PROJECT_ROOT):
    """Yield the original confirmation and two separately ordered official embedding pools."""
    games = confirmation_games(root=root)
    yield 'confirm', games, games.row_id.to_numpy().astype(str)
    for scope in ('public', 'private'):
        template = _official_template(root, scope)
        c = template.candidates.sort_values(['player_id', 'game_id'])
        q = template.questions
        sgfs = list(c.sgf_content) + [sgf for row in q.sgfs for sgf in row]
        colors = list(c.color) + [color for row in q.colors for color in row]
        keys = [f'c|{p}|{g}' for p, g in zip(c.player_id, c.game_id)] + [
            f'q|{qid}|{i}' for qid, n in zip(q.question_id, q.num_games) for i in range(n)]
        yield scope + '2', pd.DataFrame(dict(sgf_content=sgfs, color=colors)), np.array(keys)


class Positions:
    """Packed own-turn replay with native GPU unpack and per-game ordering."""

    def __init__(self, stones, meta, counts, white, device):
        self.stones = torch.as_tensor(stones, device=device)
        self.meta = torch.as_tensor(meta, device=device)
        self.counts = counts
        self.starts = np.r_[0, np.cumsum(counts)]
        self.white = torch.as_tensor(white, device=device)
        self.game_of = torch.from_numpy(np.repeat(np.arange(len(counts)), counts)).to(device)

    def batch(self, indices):
        moves = self.meta[indices]
        x = move_encoder.unpack(self.stones[indices], moves, self.white[self.game_of[indices]])
        return x.contiguous(memory_format=torch.channels_last), moves[:, 0].long()

    def select(self, indices, device):
        src = np.concatenate([np.arange(self.starts[i], self.starts[i + 1]) for i in indices])
        return Positions(self.stones[src], self.meta[src], self.counts[indices], self.white[indices], device)


@torch.no_grad()
def embeddings(model, data, device):
    """Embed every own move in original 8,192-position blocks and normalize the game mean."""
    model.eval()
    total = torch.zeros((len(data.counts), move_encoder.WIDTH), device=device)
    for start in range(0, len(data.stones), 8192):
        rows = torch.arange(start, min(start + 8192, len(data.stones)), device=device)
        x, move = data.batch(rows)
        with torch.autocast(device.type, dtype=torch.bfloat16):
            value = model.moves(x, move)
        total.index_add_(0, data.game_of[rows], value.float())
    counts = torch.from_numpy(np.maximum(data.counts, 1)).to(device)[:, None]
    return nn.functional.normalize(total / counts, dim=1)


def cosine_scores(values, refs, queries):
    """Compute the same per-question normalized cosine as the native selection loop."""
    ref = nn.functional.normalize(values[refs].mean(dim=1), dim=1)
    q = nn.functional.normalize((values[queries.clamp_min(0)] * (queries >= 0)[..., None]).sum(dim=1), dim=1)
    return method.zscore((q @ ref.T).cpu().numpy().astype(np.float64))
