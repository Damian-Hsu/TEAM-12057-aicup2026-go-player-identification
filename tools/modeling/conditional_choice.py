"""Conditional choice memory and ordered recurrent game representation."""
from __future__ import annotations
from dataclasses import asdict, dataclass
import math
from typing import Any
import torch
from torch import Tensor, nn
from torch.nn import functional as F

@dataclass
class ModelConfig:
    state_dim: int = 384
    action_dim: int = 384
    local_dim: int = 74
    opponent_dim: int = 16
    hidden_dim: int = 64
    archetypes: int = 8
    candidate_chunk: int = 8
    memory_temperature: float = 0.2
    prior_strength: float = 0.25
    initial_kappa: float = 2.0
    same_color_only: bool = True
    dropout: float = 0.0
    use_local: bool = True
    use_opponent: bool = True
    use_alternatives: bool = True
    use_sequence: bool = True
    use_personal_memory: bool = True
    use_archetype_prior: bool = True
    population_only: bool = False

    def __post_init__(self):
        if min(self.state_dim, self.action_dim, self.hidden_dim, self.archetypes) < 1:
            raise ValueError('State/action/hidden/archetype dimensions must be positive')
        if self.hidden_dim % 4:
            raise ValueError('hidden_dim must be divisible by four')
        if min(self.local_dim, self.opponent_dim) < 0 or self.candidate_chunk < 1:
            raise ValueError('Invalid optional dimension or candidate chunk')
        if self.memory_temperature <= 0 or self.initial_kappa <= 0:
            raise ValueError('Positive temperature and shrinkage are required')
        if not 0 <= self.prior_strength <= 1:
            raise ValueError('prior_strength must lie in [0,1]')

def masked_mean(x: Tensor, mask: Tensor, dim: int) -> Tensor:
    """Missing/padded NaNs do not propagate through a zero-times-NaN product."""
    valid = mask
    while valid.ndim < x.ndim:
        valid = valid.unsqueeze(-1)
    clean = torch.where(valid, x, torch.zeros_like(x))
    return clean.sum(dim) / valid.to(x.dtype).sum(dim).clamp_min(1)

def masked_softmax(logits: Tensor, mask: Tensor, dim: int=-1) -> Tensor:
    if logits.shape[dim] == 0:
        return torch.zeros_like(logits)
    clean = logits.masked_fill(~mask, -10000.0)
    weights = torch.softmax(clean, dim=dim)
    weights = torch.where(mask, weights, torch.zeros_like(weights))
    return weights / weights.sum(dim=dim, keepdim=True).clamp_min(1e-08)

def _mlp(a: int, b: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(a, b), nn.GELU(), nn.Linear(b, b))

class ConditionalChoiceMatcher(nn.Module):

    def __init__(self, config: ModelConfig | dict[str, Any]):
        super().__init__()
        self.config = config if isinstance(config, ModelConfig) else ModelConfig(**config)
        c, d = (self.config, self.config.hidden_dim)
        self.state_encoder = _mlp(c.state_dim, d)
        self.action_encoder = _mlp(c.action_dim, d)
        self.colour = nn.Embedding(2, d)
        self.position = nn.Linear(6, d)
        self.key_norm = nn.LayerNorm(d)
        self.key_projection = nn.Linear(d, d)
        self.population_decoder = _mlp(d, d)
        if c.local_dim:
            self.local_encoder = _mlp(c.local_dim, d)
            self.local_relation = nn.TransformerEncoderLayer(d_model=d, nhead=4, dim_feedforward=2 * d, dropout=c.dropout, batch_first=True, norm_first=True)
            self.local_query = nn.Linear(d, d, bias=False)
        if c.opponent_dim:
            self.opponent_encoder = _mlp(c.opponent_dim, d)
        self.response = nn.GRU(2 * d, d, batch_first=True)
        self.response_projection = nn.Linear(d, d)
        self.archetype_values = nn.Parameter(torch.randn(c.archetypes, d) / math.sqrt(d))
        self.archetype_router = nn.Linear(d, c.archetypes)
        self.context_prior_gate = nn.Linear(d, d)
        self.information_gate = nn.Sequential(nn.Linear(d + 8, 16), nn.GELU(), nn.Linear(16, 1))
        nn.init.zeros_(self.information_gate[-1].weight)
        nn.init.zeros_(self.information_gate[-1].bias)
        self.log_memory_temperature = nn.Parameter(torch.tensor(math.log(c.memory_temperature)))
        self.raw_kappa = nn.Parameter(torch.tensor(math.log(math.expm1(c.initial_kappa))))
        self.logit_scale = nn.Parameter(torch.tensor(math.log(10.0)))
        self.raw_sequence_weight = nn.Parameter(torch.tensor(-2.0))

    def config_dict(self) -> dict[str, Any]:
        return asdict(self.config)

    @staticmethod
    def _position_features(ply: Tensor) -> Tensor:
        p = ply.float().clamp_min(0)
        return torch.stack((p / 200, torch.log1p(p) / 6, torch.sin(p / 10), torch.cos(p / 10), torch.sin(p / 40), torch.cos(p / 40)), -1)

    def _choice_statistics(self, block: dict[str, Tensor], valid: Tensor) -> Tensor:
        """Observable quality descriptors; never used to construct state keys.

        Entropy is marked unavailable for an incomplete/missing policy set.
        A sampled-alternative cross entropy is a contrastive objective, not a
        calibrated full legal-move likelihood.
        """
        out = valid.new_zeros((*valid.shape, 8), dtype=torch.float32)
        if not self.config.use_alternatives or 'alternatives' not in block:
            return out
        k = block['alternatives'].shape[-2]
        if k == 0:
            return out
        alt_mask = block.get('alt_mask', valid.new_zeros((*valid.shape, k))) & valid[..., None]
        logs = block.get('alt_logp', out.new_zeros((*valid.shape, k))).float()
        p_valid = block.get('alt_policy_valid', torch.zeros_like(alt_mask)) & alt_mask
        clean_logs = torch.where(p_valid, logs, torch.zeros_like(logs))
        prob = torch.where(p_valid, torch.exp(clean_logs.clamp(max=0)), torch.zeros_like(logs))
        mass = prob.sum(-1)
        p = prob / mass[..., None].clamp_min(1e-08)
        entropy = -(p * p.clamp_min(1e-08).log()).sum(-1)
        entropy = entropy / p_valid.sum(-1).clamp_min(2).float().log()
        complete = block.get('alternatives_complete', torch.zeros_like(valid)).bool()
        full_policy = complete & (p_valid == alt_mask).all(-1) & (alt_mask.sum(-1) >= 2)
        chosen = block.get('chosen_alt', valid.new_full(valid.shape, -1, dtype=torch.long)).long()
        index = chosen.clamp(0, k - 1).unsqueeze(-1)
        chosen_policy_valid = (chosen >= 0) & (chosen < k) & p_valid.gather(-1, index).squeeze(-1)
        chosen_logp = clean_logs.gather(-1, index).squeeze(-1)
        values = block.get('alt_value', torch.zeros_like(logs)).float()
        v_valid = block.get('alt_value_valid', torch.zeros_like(alt_mask)) & alt_mask
        chosen_value_valid = (chosen >= 0) & (chosen < k) & v_valid.gather(-1, index).squeeze(-1)
        chosen_value = torch.where(v_valid, values, torch.zeros_like(values)).gather(-1, index).squeeze(-1)
        out[..., 0] = torch.where(full_policy, entropy, torch.zeros_like(entropy))
        out[..., 1] = torch.where(chosen_policy_valid, (-chosen_logp).clamp(0, 20) / 20, torch.zeros_like(mass))
        out[..., 2] = mass.clamp(0, 1)
        out[..., 3] = torch.where(chosen_value_valid, torch.tanh(chosen_value / 10), torch.zeros_like(mass))
        out[..., 4] = full_policy.float()
        out[..., 5] = chosen_value_valid.float()
        out[..., 6] = p_valid.any(-1).float()
        out[..., 7] = chosen_policy_valid.float()
        return torch.where(valid[..., None], out, torch.zeros_like(out))

    def encode_games(self, block: dict[str, Tensor], return_aux: bool=True) -> dict[str, Tensor]:
        c, d = (self.config, self.config.hidden_dim)
        state, action = (block['state'].float(), block['action'].float())
        valid = block['turn_mask'].bool()
        g, t = valid.shape
        state = torch.where(valid[..., None], state, torch.zeros_like(state))
        action = torch.where(valid[..., None], action, torch.zeros_like(action))
        base = self.state_encoder(state)
        if c.use_local and c.local_dim and ('local' in block):
            local_mask = block['local_mask'].bool() & valid[..., None]
            local = torch.where(local_mask[..., None], block['local'].float(), torch.zeros_like(block['local'].float()))
            l = local.shape[-2]
            if l:
                h = self.local_encoder(local).reshape(g * t, l, d)
                lm = local_mask.reshape(g * t, l)
                keep = lm.any(-1)
                pooled = base.new_zeros((g * t, d))
                if keep.any():
                    tokens = self.local_relation(h[keep], src_key_padding_mask=~lm[keep])
                    query = self.local_query(base.reshape(g * t, d)[keep])
                    attention = masked_softmax((tokens * query[:, None]).sum(-1) / math.sqrt(d), lm[keep])
                    pooled[keep] = (tokens * attention[..., None]).sum(1)
                base = base + pooled.reshape(g, t, d)
        if c.use_opponent and c.opponent_dim and ('opponent' in block):
            om = block['opponent_valid'].bool() & valid
            opponent = torch.where(om[..., None], block['opponent'].float(), torch.zeros_like(block['opponent'].float()))
            encoded = self.opponent_encoder(opponent)
            base = base + torch.where(om[..., None], encoded, torch.zeros_like(encoded))
        colour = block['color'].long()
        base = base + self.colour(colour)[:, None]
        base = base + self.position(self._position_features(block['ply']))
        context = self.key_norm(base)
        keys = F.normalize(self.key_projection(context), dim=-1, eps=1e-06)
        values = F.normalize(self.action_encoder(action), dim=-1, eps=1e-06)
        population = F.normalize(self.population_decoder(context), dim=-1, eps=1e-06)
        keys = torch.where(valid[..., None], keys, torch.zeros_like(keys))
        values = torch.where(valid[..., None], values, torch.zeros_like(values))
        population = torch.where(valid[..., None], population, torch.zeros_like(population))
        sequence = base.new_zeros((g, t, d))
        lengths = valid.sum(-1)
        keep = lengths > 0
        if c.use_sequence and keep.any():
            observed = torch.cat((keys[keep], values[keep]), -1)
            packed = nn.utils.rnn.pack_padded_sequence(observed, lengths[keep].cpu(), batch_first=True, enforce_sorted=False)
            packed_out, _ = self.response(packed)
            response, _ = nn.utils.rnn.pad_packed_sequence(packed_out, batch_first=True, total_length=t)
            sequence[keep] = response
        game_embedding = F.normalize(self.response_projection(masked_mean(sequence, valid, 1)), dim=-1, eps=1e-06)
        game_embedding = torch.where(keep[:, None], game_embedding, torch.zeros_like(game_embedding))
        statistics = self._choice_statistics(block, valid)
        information = 0.1 + 0.9 * torch.sigmoid(self.information_gate(torch.cat((context, statistics), -1)).squeeze(-1))
        information = torch.where(valid, information, torch.zeros_like(information))
        result = dict(state_keys=keys, values=values, population=population, context=context, valid=valid, color=colour, information=information, game_embedding=game_embedding, residual_profile=masked_mean(values - population, valid, 1))
        if return_aux and c.use_alternatives and ('alternatives' in block):
            am = block['alt_mask'].bool() & valid[..., None]
            raw = torch.where(am[..., None], block['alternatives'].float(), torch.zeros_like(block['alternatives'].float()))
            av = F.normalize(self.action_encoder(raw), dim=-1, eps=1e-06)
            result['alternative_values'] = torch.where(am[..., None], av, torch.zeros_like(av))
            result['alternative_mask'] = am
            result['chosen_alt'] = block.get('chosen_alt', torch.full_like(valid, -1, dtype=torch.long)).long()
            result['alternatives_complete'] = block.get('alternatives_complete', torch.zeros_like(valid)).bool()
        return result

    @staticmethod
    def _aggregate_questions(game_scores: Tensor, question_index: Tensor, n_questions: int) -> Tensor:
        output = game_scores.new_zeros((n_questions, game_scores.shape[-1]))
        output.index_add_(0, question_index, game_scores)
        counts = torch.bincount(question_index, minlength=n_questions).to(game_scores.dtype)
        return output / counts.clamp_min(1)[:, None]

    def score_encoded(self, support: dict[str, Tensor], query: dict[str, Tensor], support_owner: Tensor, question_index: Tensor, n_candidates: int, n_questions: int, return_aux: bool=True) -> dict[str, Tensor]:
        c, d = (self.config, self.config.hidden_dim)
        qk, qv, qp = (query['state_keys'], query['values'], query['population'])
        qvalid, qcolour = (query['valid'], query['color'])
        owner = support_owner.long()
        question_index = question_index.long()
        gq, tq = qvalid.shape
        if n_candidates < 1 or n_questions < 1:
            raise ValueError('An episode needs at least one candidate and question')
        support_game_valid = support['valid'].any(-1)
        counts = qk.new_zeros(n_candidates)
        counts.index_add_(0, owner, support_game_valid.to(qk.dtype))
        profile = qk.new_zeros((n_candidates, d))
        proto = qk.new_zeros((n_candidates, d))
        if owner.numel():
            profile.index_add_(0, owner, torch.where(support_game_valid[:, None], support['residual_profile'], torch.zeros_like(support['residual_profile'])))
            proto.index_add_(0, owner, torch.where(support_game_valid[:, None], support['game_embedding'], torch.zeros_like(support['game_embedding'])))
        profile = profile / counts.clamp_min(1)[:, None]
        proto = F.normalize(proto / counts.clamp_min(1)[:, None], dim=-1, eps=1e-06)
        membership = torch.softmax(self.archetype_router(profile), -1)
        style = membership @ F.normalize(self.archetype_values, dim=-1, eps=1e-06)
        style = torch.where((counts > 0)[:, None], style, torch.zeros_like(style))
        if c.population_only or not c.use_archetype_prior:
            style = torch.zeros_like(style)
        context_gate = torch.tanh(self.context_prior_gate(query['context']))
        tau = self.log_memory_temperature.exp().clamp(0.03, 1.0)
        kappa = F.softplus(self.raw_kappa) + 0.0001
        scale = self.logit_scale.exp().clamp(1.0, 30.0)
        scores, effective, confidence, candidate_choices = ([], [], [], [])
        population_similarity = (qv * qp).sum(-1)
        for start in range(0, n_candidates, c.candidate_chunk):
            stop = min(start + c.candidate_chunk, n_candidates)
            per_scores, per_effective, per_confidence, per_choices = ([], [], [], [])
            for candidate in range(start, stop):
                ix = torch.nonzero(owner == candidate, as_tuple=False).flatten()
                prior = F.normalize(qp + c.prior_strength * context_gate * style[candidate], dim=-1, eps=1e-06)
                usable = qk.new_zeros((gq, tq))
                memory = torch.zeros_like(qk)
                if ix.numel() and c.use_personal_memory and (not c.population_only):
                    rk = support['state_keys'][ix]
                    rv = support['values'][ix]
                    mask = support['valid'][ix]
                    sim = torch.einsum('qtd,rsd->qtrs', qk, rk).clamp(-1, 1)
                    valid_pair = qvalid[:, :, None, None] & mask[None, None]
                    if c.same_color_only:
                        valid_pair = valid_pair & (qcolour[:, None, None, None] == support['color'][ix][None, None, :, None])
                    kernel = torch.where(valid_pair, torch.exp((sim - 1) / tau), torch.zeros_like(sim))
                    per_game_mass = kernel.sum(-1)
                    strength = kernel.amax(-1)
                    within = torch.einsum('qtrs,rsd->qtrd', kernel, rv) / per_game_mass.clamp_min(1e-08)[..., None]
                    usable = strength.sum(-1)
                    memory = (within * strength[..., None]).sum(-2) / usable.clamp_min(1e-08)[..., None]
                weight = usable / (usable + kappa)
                predicted = F.normalize(weight[..., None] * memory + (1 - weight[..., None]) * prior, dim=-1, eps=1e-06)
                local_score = (qv * predicted).sum(-1) - population_similarity
                weights = query['information']
                game_score = (local_score * weights).sum(-1) / weights.sum(-1).clamp_min(1e-08)
                if c.use_sequence and (not c.population_only) and ix.numel():
                    game_score = game_score + torch.sigmoid(self.raw_sequence_weight) * (query['game_embedding'] * proto[candidate]).sum(-1)
                per_scores.append(game_score)
                per_effective.append(usable)
                per_confidence.append(weight)
                if return_aux and 'alternative_values' in query:
                    choice = scale * torch.einsum('qtd,qtkd->qtk', predicted, query['alternative_values'])
                    choice = choice.masked_fill(~query['alternative_mask'], -10000.0)
                    per_choices.append(choice)
            scores.append(torch.stack(per_scores, -1))
            effective.append(torch.stack(per_effective, -1))
            confidence.append(torch.stack(per_confidence, -1))
            if per_choices:
                candidate_choices.append(torch.stack(per_choices, 2))
        game_scores = torch.cat(scores, -1)
        question_scores = self._aggregate_questions(game_scores, question_index, n_questions)
        population_game_score = (population_similarity * query['information']).sum(-1) / query['information'].sum(-1).clamp_min(1e-08)
        population_question_score = self._aggregate_questions(population_game_score[:, None], question_index, n_questions).squeeze(-1)
        result = dict(logits=scale * question_scores, personal_scores=question_scores, population_scores=population_question_score, effective_games=torch.cat(effective, -1), evidence_weight=torch.cat(confidence, -1), game_embeddings={'support': support['game_embedding'], 'query': query['game_embedding']}, archetype_membership=membership, game_scores=game_scores)
        if candidate_choices:
            result['candidate_action_logits'] = torch.cat(candidate_choices, 2)
            population_logits = scale * torch.einsum('qtd,qtkd->qtk', qp, query['alternative_values'])
            am = query['alternative_mask']
            result['aux_action_logits'] = population_logits.masked_fill(~am, -10000.0)
            chosen = query['chosen_alt']
            result['aux_action_target'] = chosen
            k = am.shape[-1]
            chosen_valid = (chosen >= 0) & (chosen < k)
            if k:
                chosen_valid = chosen_valid & am.gather(-1, chosen.clamp(0, k - 1)[..., None]).squeeze(-1)
            result['aux_action_mask'] = qvalid & (am.sum(-1) >= 2) & chosen_valid
            result['aux_alternative_mask'] = am
            result['aux_alternatives_complete'] = query['alternatives_complete']
        return result

    def forward_episode(self, batch: dict[str, Any], return_aux: bool=True) -> dict[str, Tensor]:
        support = self.encode_games(batch['support'], return_aux=False)
        query = self.encode_games(batch['query'], return_aux=return_aux)
        return self.score_encoded(support, query, batch['support_owner'], batch['question_index'], int(batch['n_candidates']), int(batch['n_questions']), return_aux=return_aux)

    def forward(self, batch: dict[str, Any], return_aux: bool=True) -> dict[str, Tensor]:
        return self.forward_episode(batch, return_aux=return_aux)
