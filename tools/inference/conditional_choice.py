"""Frozen conditional recurrent choice matching on a fresh pool registry."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from ..modeling.conditional_choice import ModelConfig,ConditionalChoiceMatcher
from ..modeling.selected_producers import PoolRegistry,ArrayView
from ..modeling.assets import AssetSet as Assets
from ..modeling.residual_heads import rowz
from ..progress import track
from .artifacts import publishing_directory

def core_score(model, support, query, n_candidates, question_index=None, n_questions=None, unconditional=False, chunk=16, normalize_reference_count=False):
    """Same formula as package score_encoded; vectorize equal-R candidates."""
    qk, qv, qp = (query['state_keys'], query['values'], query['population'])
    R = len(support['state_keys']) // n_candidates
    assert len(support['state_keys']) == n_candidates * R
    rk = support['state_keys'].reshape(n_candidates, R, *support['state_keys'].shape[1:])
    rv = support['values'].reshape_as(rk)
    valid = support['valid'].reshape(n_candidates, R, -1)
    colour = support['color'].reshape(n_candidates, R)
    tau = model.log_memory_temperature.exp().clamp(0.03, 1.0)
    kappa = F.softplus(model.raw_kappa) + 0.0001
    prior = F.normalize(qp, dim=-1, eps=1e-06)
    population = (qv * qp).sum(-1)
    pieces = []
    for first in range(0, n_candidates, chunk):
        keys = rk[first:first + chunk]
        values = rv[first:first + chunk]
        mask = query['valid'][:, :, None, None, None] & valid[None, None, first:first + chunk]
        if model.config.same_color_only:
            mask = mask & (query['color'][:, None, None, None, None] == colour[None, None, first:first + chunk, :, None])
        if unconditional:
            kernel = mask.to(qk.dtype).expand(len(qk), qk.shape[1], len(keys), R, keys.shape[2])
        else:
            sim = torch.einsum('qtd,crsd->qtcrs', qk, keys).clamp(-1, 1)
            kernel = torch.where(mask, torch.exp((sim - 1) / tau), torch.zeros_like(sim))
        mass = kernel.sum(-1)
        strength = kernel.amax(-1)
        within = torch.einsum('qtcrs,crsd->qtcrd', kernel, values) / mass.clamp_min(1e-08)[..., None]
        usable = strength.sum(-1)
        memory = (within * strength[..., None]).sum(-2) / usable.clamp_min(1e-08)[..., None]
        confidence_mass = usable
        if normalize_reference_count:
            count = valid[None, first:first + chunk].any(-1).expand(len(qk), -1, -1)
            if model.config.same_color_only:
                count = count & (query['color'][:, None, None] == colour[None, first:first + chunk])
            confidence_mass = usable * 5 / count.sum(-1).clamp_min(1)[:, None, :]
        w = confidence_mass / (confidence_mass + kappa)
        prediction = F.normalize(w[..., None] * memory + (1 - w[..., None]) * prior[:, :, None, :], dim=-1, eps=1e-06)
        local = (qv[:, :, None, :] * prediction).sum(-1) - population[:, :, None]
        info = query['information'][:, :, None]
        pieces.append((local * info).sum(1) / info.sum(1).clamp_min(1e-08))
    game = torch.cat(pieces, -1) * model.logit_scale.exp().clamp(1, 30)
    if question_index is not None:
        return model._aggregate_questions(game, question_index, n_questions)
    return game

def score(model, support, query, n_candidates, question_index=None, n_questions=None, unconditional=False, chunk=16, normalize_reference_count=False):
    game = core_score(model, support, query, n_candidates, chunk=chunk, normalize_reference_count=normalize_reference_count)
    if model.config.use_sequence:
        r = len(support['valid']) // n_candidates
        valid = support['valid'].any(-1).reshape(n_candidates, r)
        embeddings = support['game_embedding'].reshape(n_candidates, r, -1)
        proto = F.normalize((embeddings * valid[..., None]).sum(1) / valid.sum(1).clamp_min(1)[:, None], dim=-1, eps=1e-06)
        game = game + model.logit_scale.exp().clamp(1, 30) * torch.sigmoid(model.raw_sequence_weight) * (query['game_embedding'] @ proto.T)
    return model._aggregate_questions(game, question_index, n_questions) if question_index is not None else game

class Native50Bank:
    """Read original raw3K first50 own moves, with SGF-derived pass masks."""

    def __init__(self, registry):
        from ..features.katago import parse_moves
        self.axes, _ = registry.canonical_axes()
        self.keys = self.axes['game_keys']
        frame = pd.read_parquet(registry.path('bound_axes_parquet'))
        self.frame = frame.loc[self.keys].copy()
        counts = (self.frame.stop - self.frame.start).to_numpy()
        if np.any(counts < 50):
            raise ValueError('Selected GRU recipe requires>=50actual own moves per game; no truncation/padding fallback')
        sgf = pd.concat([pd.read_parquet(registry.path('candidate_games_parquet')), pd.read_parquet(registry.path('query_games_parquet'))], ignore_index=True).set_index('game_key')
        indices = []
        expected_ply = []
        for key, row in self.frame.iterrows():
            lookup = key if key in sgf.index else str(key).split(':', 1)[-1]
            text = sgf.loc[lookup, 'sgf_content']
            moves = parse_moves(text)
            own = [i for i, (c, _) in enumerate(moves) if c == row.color]
            if len(own) < 50:
                raise ValueError('SGF insufficient own moves for selected GRU')
            expected_ply.append(own[:50])
            indices.append([moves[i][1] for i in own[:50]])
        self.indices = np.asarray(indices, np.int64)
        self.plies = np.asarray(expected_ply, np.int64)
        self.colors = (self.frame.color.to_numpy(str) == 'W').astype(np.int64)
        view = registry.path('array_views_json', required=False)
        self.loader = ArrayView(view) if view else np

    def block(self, rows, norm, cfg, device):
        rows = np.asarray(rows, np.int64)
        x = np.empty((len(rows), 50, 768), np.float32)
        groups = {}
        for j, g in enumerate(rows):
            groups.setdefault(str(self.frame.iloc[g].shard), []).append((j, int(g)))
        for path, group in groups.items():
            with self.loader.load(path) as f:
                values = f['feats']
                turns = f['turns']
                for j, g in group:
                    start = int(self.frame.iloc[g].start)
                    np.testing.assert_array_equal(turns[start:start + 50].astype(np.int64), self.plies[g])
                    x[j] = values[start:start + 50]
        if cfg.state_dim != 384 or cfg.action_dim != 384 or cfg.use_local or cfg.use_opponent or cfg.use_archetype_prior or cfg.use_alternatives or (not cfg.use_sequence):
            raise ValueError('Not the selected conditional-only GRU checkpoint config')
        state = torch.as_tensor(x[:, :, :384], device=device)
        action = torch.as_tensor(x[:, :, 384:], device=device)

        def n(k):
            return torch.as_tensor(np.asarray(norm[k], np.float32), device=device)
        return dict(state=(state - n('state_mean')) / n('state_sd'), action=(action - n('action_mean')) / n('action_sd'), turn_mask=torch.as_tensor(self.indices[rows] != 361, device=device), color=torch.as_tensor(self.colors[rows], device=device), ply=torch.as_tensor(self.plies[rows], device=device))

@torch.inference_mode()
def encode(model, bank, norm, rows, device, chunk):
    pieces = {}
    for first in range(0, len(rows), chunk):
        part = model.encode_games(bank.block(rows[first:first + chunk], norm, model.config, device), False)
        for k in ('state_keys', 'values', 'population', 'valid', 'color', 'information', 'game_embedding'):
            pieces.setdefault(k, []).append(part[k])
    return {k: torch.cat(v) for k, v in pieces.items()}

@torch.inference_mode()
def _run(registry, out, device='cuda', candidate_chunk=16):
    r = PoolRegistry.read(registry)
    bank = Native50Bank(r)
    a = bank.axes
    out = Path(out).resolve()
    if out.exists():
        raise FileExistsError('Preserve existing GRU outputs')
    out.mkdir(parents=True)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assets = Assets()
    accum = np.zeros((len(a['num_games']), len(a['candidates'])), np.float64)
    proof = []
    refrows = a['reference_rows'].ravel()
    queries = [row[row >= 0] for row in a['question_game_rows']]
    flat = np.concatenate(queries)
    for fold in (0, 1):
        print(f'{r.pool_name}: encoding conditional choice fold {fold}', flush=True)
        cp = assets.checkpoint('conditional_choice_fold_' + str(fold))
        cfg = ModelConfig(**cp['config'])
        m = ConditionalChoiceMatcher(cfg).to(device).eval()
        m.load_state_dict(cp['model'], strict=True)
        if cp.get('sequence_mode', 'ordered') != 'ordered':
            raise ValueError('Selected GRU must retain ordered sequence')
        support = encode(m, bank, cp['normalizer'], refrows, device, 64)
        print(f'{r.pool_name}: fold {fold}, reference encoding complete', flush=True)
        pieces = []
        for first in track(range(0, len(flat), 16),desc=f'{r.pool_name} conditional choice fold {fold}',unit='batch'):
            query = encode(m, bank, cp['normalizer'], flat[first:first + 16], device, 16)
            pieces.append(score(m, support, query, len(a['candidates']), chunk=candidate_chunk, normalize_reference_count=True).float().cpu().numpy())
        game = np.concatenate(pieces)
        starts = np.r_[0, a['num_games'].cumsum()[:-1]]
        question = np.stack([game[s:s + n].mean(0) for s, n in zip(starts, a['num_games'])])
        accum += 0.5 * rowz(question)
        np.savez(out / f'fold{fold}_raw.npz', game_scores=game, question_scores=question)
        proof.append(dict(fold=fold, source_steps=cp['steps'], source_arm=cp['arm']))
        del support, m
    np.savez(out / 'gru_scores.npz', scores=accum, **{k: a[k] for k in ('candidates', 'question_ids', 'num_games')})
    receipt = dict(passed=True, pool_id=r.pool_name, folds=proof, assets=assets.used, device=device, first_own_moves=50, support_scale=5, normalize_reference_count=True, own_R10=True, query_answers_read=False, no_training=True, root_consumes='Q2 only, coefficient fixed by root graph', pipeline_complete=False)
    (out / 'receipt.json').write_text(json.dumps(receipt, indent=2), encoding='utf8')
    return receipt

def run(registry, out, device='cuda', candidate_chunk=16):
    with publishing_directory(out) as work:
        receipt=_run(registry,work,device,candidate_chunk)
    return receipt

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--registry', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--device', default='cuda')
    p.add_argument('--candidate-chunk', type=int, default=16)
    a = p.parse_args(argv)
    print(json.dumps(run(a.registry, a.out, a.device, a.candidate_chunk), indent=2))

if __name__=="__main__":main()
