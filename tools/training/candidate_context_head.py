"""Rebuild the selected source-only candidate score-context head."""

import argparse
import hashlib
import json
import os
from pathlib import Path

from filelock import FileLock
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .. import PROJECT_ROOT
from ..features.index import file_sha256
from ..modeling.residual_heads import context_features
from ..storage import require_capacity
from .asset_registries import FROZEN_POLICY, candidate_records
from .candidate_context_normalizers import ASSETS as NORMALIZERS, OUTPUT as NORMALIZER_ROOT
from .candidate_context_normalizers import SCHEMA as NORMALIZER_SCHEMA, _code as normalizer_code
from .candidate_context_normalizers import rebuild as rebuild_normalizers
from .portability import checked_record, project_path
from .source_quality_workflow import _write
from .source_residual_relation import DEPENDENCIES, OUTPUT as PAIRS
from .strong_pair_residual import ResidualHead, inputs, row_z, training_batches


ASSET = 'sourcehead::candidate_context_midrank::score_context_w64_lr0.003_s250'
SCHEMA = 'frozen-source-candidate-score-context.v1'
OUTPUT = Path('models/retrained/frozen_library/candidate_context_head')
MODEL = OUTPUT/'model.pt'
PROTOCOL = dict(
    source_questions=1000, source_candidates=250, batch_size=20, seed=1843,
    full_steps=500, selected_step=250, width=64, learning_rate=.003, penalty=.1,
    optimizer='AdamW', weight_decay=.01, log_scale_weight_decay=0., gradient_clip=1.,
    active_context_fields=4, memory_fraction=.5, precision='float32',
    original_trainer_sha256='3986347bcaf89069d7f9c145d787d3fcbe6a2b786769be99c6c60eccc6f90d6d',
    original_context_sha256='a8d632fd7021d20f13006708244833584eeb5bc11991f2b956074207a8fde503',
)


class ScoreContextHead(ResidualHead):
    """Add the four enabled context features to the original residual head."""

    def __init__(self):
        super().__init__(PROTOCOL['width'])
        self.context_proj = nn.Linear(8, PROTOCOL['width'], bias=False)
        nn.init.zeros_(self.context_proj.weight)

    def forward(self, h, b, q, context, base):
        """Return scaled logits and the bounded residual used by its training loss."""
        context = torch.cat((context[..., :4], torch.zeros_like(context[..., 4:])), -1)
        x = torch.cat((h, b[..., None], b[..., None]*h, b[..., None]*q[:, None, :]), -1)
        hidden = torch.relu(self.net[0](x)+self.context_proj(context))
        delta = self.net[2](hidden).squeeze(-1).tanh()
        return self.log_scale.exp().clamp(1, 30)*(base+delta), delta


def preflight(*, root=PROJECT_ROOT):
    """Show current readiness of the source pair bank and both fitted scales."""
    records = candidate_records(FROZEN_POLICY, root=root)
    missing = [name for name in DEPENDENCIES if name not in records]
    return dict(asset_name=ASSET, ready=not missing, missing=missing,
                pair_bank_ready=(root/PAIRS/'receipt.json').is_file(),
                unbuilt_normalizers=[name for name in NORMALIZERS if name not in records],
                recipe=PROTOCOL)


def _verified_inputs(root):
    pair, axes, native, hidden = inputs(root)
    records = candidate_records(FROZEN_POLICY, root=root)
    provenance = {name:records[name] for name in NORMALIZERS}
    paths = []
    for name, filename in NORMALIZERS.items():
        record = provenance[name]
        path = checked_record(record, root=root)
        receipt = json.loads(checked_record(dict(path=record['receipt'],sha256=record['receipt_sha256']),root=root).read_bytes())
        manifest = checked_record(dict(path=receipt['source_manifest'],sha256=receipt['source_manifest_sha256']),root=root)
        source = json.loads(manifest.read_bytes())
        if (path != root/NORMALIZER_ROOT/filename or manifest != root/NORMALIZER_ROOT/'source_manifest.json'
                or source['data_origin'] != FROZEN_POLICY or source['schema'] != NORMALIZER_SCHEMA
                or source['inputs'] != pair or source['code'] != normalizer_code(root)
                or receipt['asset_name'] != name or not receipt['complete'] or not receipt['acceptance_eligible']
                or receipt['historical_statistics_loaded'] or receipt['historical_checkpoints_loaded']
                or source['outputs'][name] != dict(path=record['path'],sha256=record['sha256'])):
            raise ValueError('Candidate context scales must be newly fitted on the same source pairs')
        paths.append(path)
    return dict(pair=pair, normalizers=provenance), axes, native, hidden, paths


def train(axes, native, hidden, pair_normal, context_normal, batches, *, device):
    """Run the original full source schedule and retain the submitted selection."""
    def tensor(values):
        return torch.as_tensor(values, dtype=torch.float32, device=device)

    features = context_features(native, axes['b'], standardize=row_z)
    context = tensor(np.clip((features-context_normal['mean'])/context_normal['sd'], -8, 8))
    h = tensor(np.array(hidden,copy=True))
    h = ((h-tensor(pair_normal['h_mean']))/tensor(pair_normal['h_sd'])).clamp(-8,8)
    b = tensor(row_z(axes['b']))
    quality = np.stack((axes['depth'],np.log1p(axes['turns'])), 1)
    q = tensor((quality-pair_normal['quality_mean'])/pair_normal['quality_sd'])
    base = tensor(row_z(native))
    truth = torch.arange(250, device=device).repeat(4)

    torch.manual_seed(PROTOCOL['seed'])
    model = ScoreContextHead().to(device).train()
    optimizer = torch.optim.AdamW([
        dict(params=model.net.parameters(), weight_decay=PROTOCOL['weight_decay']),
        dict(params=[model.log_scale], weight_decay=PROTOCOL['log_scale_weight_decay']),
        dict(params=model.context_proj.parameters(), weight_decay=PROTOCOL['weight_decay']),
    ], lr=PROTOCOL['learning_rate'])
    for step, ix in enumerate(batches, 1):
        optimizer.zero_grad(set_to_none=True)
        logits, delta = model(h[ix], b[ix], q[ix], context[ix], base[ix])
        loss = F.cross_entropy(logits,truth[ix])+PROTOCOL['penalty']*delta.square().mean()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), PROTOCOL['gradient_clip'])
        optimizer.step()
        if step==PROTOCOL['selected_step']:
            selected = {name:value.detach().cpu().clone() for name,value in model.state_dict().items()}
    return selected


def _source(root, inputs_proof, output_sha, runtime):
    files = ('tools/training/candidate_context_head.py', 'tools/training/strong_pair_residual.py',
             'tools/training/candidate_context_normalizers.py', 'tools/modeling/residual_heads.py')
    code = {name:hashlib.sha256((root/name).read_bytes().replace(b'\r\n',b'\n')).hexdigest() for name in files}
    batches = np.asarray(training_batches(), dtype='<i8')
    return dict(schema=SCHEMA, asset_name=ASSET, data_origin=FROZEN_POLICY, recipe=PROTOCOL,
                model_path=MODEL.as_posix(), completed_steps=PROTOCOL['full_steps'],
                selected_checkpoint_step=PROTOCOL['selected_step'], runtime=runtime, inputs=inputs_proof,
                schedule_sha256=hashlib.sha256(batches.tobytes()).hexdigest(), code=code, output_sha256=output_sha)


def audit_inputs(manifest, *, root=PROJECT_ROOT):
    """Check original training recipe, current pinned input bank and published weight SHA."""
    proof = json.loads(manifest.read_bytes())
    inputs_proof, *_ = _verified_inputs(root)
    runtime = proof['runtime']
    if (manifest!=root/OUTPUT/'source_manifest.json' or runtime['device']!='cuda'
            or runtime['precision']!='float32' or runtime['matmul_allow_tf32']
            or proof!=_source(root,inputs_proof,file_sha256(root/MODEL),runtime)):
        raise ValueError('Candidate score-context checkpoint provenance differs')
    return dict(proof, passed=True)


def rebuild(*, root=PROJECT_ROOT):
    """Fit the source head on CUDA and register its selected new checkpoint."""
    from .registry import register

    root = Path(root).resolve()
    report = preflight(root=root)
    if report['missing']:
        raise FileNotFoundError('Publish the rebuilt relation source first: '+', '.join(report['missing']))
    out = project_path(OUTPUT, root=root, must_exist=False)
    out.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(out)+'.lock', timeout=0):
        if not out.exists():
            if report['unbuilt_normalizers']:
                rebuild_normalizers(root)
            require_capacity(root/'_features', 2**20, reserve_gib=12, margin_gib=1)
            proof, axes, native, hidden, paths = _verified_inputs(root)
            torch.set_num_threads(2)
            torch.cuda.set_per_process_memory_fraction(PROTOCOL['memory_fraction'], 0)
            torch.backends.cuda.matmul.allow_tf32 = False
            with np.load(paths[0], allow_pickle=False) as pair_normal, np.load(paths[1], allow_pickle=False) as context_normal:
                state = train(axes, native, hidden, pair_normal, context_normal, training_batches(), device='cuda:0')
            pending = out.with_suffix('.pending')
            pending.mkdir()
            target = pending/MODEL.name
            with target.open('xb') as file:
                torch.save(dict(state=state, width=64, lr=.003, step=250, arm='joint',
                                context_mode='score_context', residual_penalty=.1), file)
                file.flush()
                os.fsync(file.fileno())
            runtime = dict(device='cuda', gpu=torch.cuda.get_device_name(0), precision='float32',
                           torch=str(torch.__version__), cuda=torch.version.cuda, matmul_allow_tf32=False)
            source = _source(root,proof,file_sha256(target),runtime)
            manifest = pending/'source_manifest.json'
            _write(manifest, source)
            _write(pending/'receipt.json', dict(
                asset_name=ASSET, complete=True, passed=True, acceptance_eligible=True,
                data_origin=FROZEN_POLICY, data_policy=FROZEN_POLICY, full_input_provenance_bound=True,
                source_selection_verified=True, historical_feature_values_read=True, fresh_sgf_extraction=False,
                historical_statistics_loaded=False, historical_checkpoints_loaded=False, historical_scores_loaded=False,
                source_manifest=(OUTPUT/manifest.name).as_posix(), source_manifest_sha256=file_sha256(manifest),
                completed_steps=source['completed_steps'], selected_checkpoint_step=source['selected_checkpoint_step'],
                output_sha256=source['output_sha256'],
            ))
            pending.rename(out)
        register(ASSET, MODEL, OUTPUT/'receipt.json', root=root, data_policy=FROZEN_POLICY)
    return out


def main():
    """Display readiness or execute the selected original source training recipe."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    print(rebuild() if args.execute else json.dumps(preflight(),indent=2))


if __name__=='__main__':
    main()
