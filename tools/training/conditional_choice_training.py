"""Train the ordered source conditional GRU with the original two-fold recipe."""
import numpy as np
import torch
from torch.nn import functional as F

from ..inference.conditional_choice import score
from ..modeling.conditional_choice import ConditionalChoiceMatcher, ModelConfig

STEPS = 500


def model_config():
    return ModelConfig(state_dim=384,action_dim=384,local_dim=0,opponent_dim=0,hidden_dim=64,
        use_local=False,use_opponent=False,use_alternatives=False,use_sequence=True,use_archetype_prior=False,
        candidate_chunk=16,dropout=0.)


def normalizer(raw, moves, training):
    values = {}
    for name, channels in [('state',slice(0,384)),('action',slice(384,768))]:
        total,squares = np.zeros(384),np.zeros(384)
        n = 0
        for start in range(0,len(training),128):
            rows = training[start:start+128]
            x = np.asarray(raw[rows,:,channels],float)[moves[rows]!=361]
            total+=x.sum(0);squares+=(x*x).sum(0);n+=len(x)
        mean = total/n
        sd = np.sqrt(np.maximum(squares/n-mean**2,0))
        values[name+'_mean'] = mean
        values[name+'_sd'] = np.maximum(sd,1e-6)
    return values


def episode(players, refs, queries, rng):
    chosen = rng.choice(players,16,replace=False)
    order = rng.permutation(16)
    games, groups = [], []
    for j, owner in enumerate(order):
        q = int(rng.choice((1,2,3,5)))
        games.extend(rng.choice(queries[chosen[owner]],q,replace=False).tolist())
        groups.extend([j]*q)
    support = refs[chosen].ravel()
    if np.intersect1d(support,games).size:
        raise ValueError('Source episode query and support games overlap')
    return support,np.asarray(games),np.asarray(groups),order


class SourceBank:
    def __init__(self, raw, moves, ply, color, device):
        self.device = device
        self.state = torch.from_numpy(np.ascontiguousarray(raw[:,:,:384])).to(device)
        self.action = torch.from_numpy(np.ascontiguousarray(raw[:,:,384:])).to(device)
        self.valid = torch.from_numpy(moves!=361).to(device)
        self.color = torch.from_numpy(color).to(device)
        self.ply = torch.from_numpy(ply).to(device)

    def block(self, rows, norm):
        ids = torch.as_tensor(rows,dtype=torch.long,device=self.device)
        return dict(state=(self.state[ids].float()-norm['state_mean'])/norm['state_sd'],
            action=(self.action[ids].float()-norm['action_mean'])/norm['action_sd'],
            turn_mask=self.valid[ids],color=self.color[ids],ply=self.ply[ids])


def forward(model, bank, norm, support, query, groups):
    support = model.encode_games(bank.block(support,norm),False)
    query = model.encode_games(bank.block(query,norm),False)
    index = torch.as_tensor(groups,dtype=torch.long,device=bank.device)
    return score(model,support,query,16,index,16,normalize_reference_count=False)


def train_fold(bank, norm, refs, queries, division, *, fold, steps=STEPS):
    """Run the original ordered arm's AdamW schedule for the selected step budget."""
    seed = 2102+fold
    torch.manual_seed(seed)
    model = ConditionalChoiceMatcher(model_config()).to(bank.device).train()
    optimizer = torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-4)
    rng = np.random.default_rng(seed)
    fit_roles = np.flatnonzero(division!=fold)
    normalization = {k:torch.as_tensor(v.astype(np.float32),device=bank.device) for k,v in norm.items()}
    for step in range(1,steps+1):
        support, queries_used, groups, order = episode(fit_roles,refs,queries,rng)
        optimizer.zero_grad(set_to_none=True)
        logits = forward(model,bank,normalization,support,queries_used,groups)
        loss = F.cross_entropy(logits,torch.as_tensor(order,device=bank.device))
        loss.backward()
        gradient = torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        if not torch.isfinite(loss) or not torch.isfinite(gradient):
            raise ValueError('Non-finite conditional GRU loss or gradients')
        optimizer.step()
        if step in (1,20,100,200,300,400,500):
            print(f'Conditional GRU fold {fold} step {step} CE {float(loss.detach()):.6f}',flush=True)
    return dict(model={k:v.detach().cpu() for k,v in model.state_dict().items()},
        config=model.config_dict(),sequence_mode='ordered',arm='conditional',fold=fold,steps=steps,
        normalizer={k:torch.from_numpy(v) for k,v in norm.items()})
