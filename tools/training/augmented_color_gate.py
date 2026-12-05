"""Fit the submitted augmented colour gate using four source-reference draws."""

import argparse
from collections import defaultdict
from contextlib import closing
import hashlib
import json
from pathlib import Path

from filelock import FileLock
import numpy as np
from threadpoolctl import threadpool_limits
import torch
from torch.nn import functional as F

from .. import PROJECT_ROOT
from ..features.extract import FeatureReader
from ..features.index import file_sha256
from ..modeling.bayes_factors import reference_fit_scores
from ..modeling.game_bayes import game_fit
from ..modeling.move_matching import colour_gate
from ..storage import require_capacity
from .asset_registries import FROZEN_POLICY, candidate_records
from .color_gate import VIEWS, reference_redraws
from .redraw_source import encode_panel, indices_sha256
from .source_linear_heads import _native_inputs, source_rowz
from .source_quality_workflow import EXTRACTOR, _write
from .source_residual_bayes import source_panel
from .source_residual_relation import DEPENDENCIES, OUTPUT as PAIRS


ASSET = 'later6::color_gate_heads::augmented_gate_s10_coefficients'
SCHEMA = 'frozen-source-augmented-color-gate.v1'
OUTPUT = Path('models/retrained/frozen_library/augmented_color_gate')
DEPTHS = (1,2,3,5)
RECIPE = dict(
    views=list(VIEWS), depths=list(DEPTHS), source_episodes=4000, unique_source_questions=1000,
    candidates=250, source_only=True, full_steps=500, selected_step=10, batch_size=4000,
    optimizer='Adam', learning_rate=.01, gate_l2=.01, bf_initial_weight=.741177,
    initial_scale=2.64373756, training_precision='float32', relation_precision='bf16',
    original_trainer_sha256='0686c01ae1ab750b177393874166d6901fdf77f9681932bd549df1f4315a5802',
    original_feature_producer_sha256='183ac5fa53733b81e95bf1f1fdbcd01d3a33686095bbb16437202686f3ba970b',
)


def source_plan(panel):
    """Bind the four reference variants to one unchanged source query and candidate axis."""
    _,rows,fields,candidates,refs,queries = panel
    black = np.array([row['color']=='B' for row in rows])
    owners = [field['player_id'] for field in fields]
    plan = {depth:dict(zip(VIEWS,draws,strict=True)) for depth,draws in
            reference_redraws(candidates,owners,black,refs,queries)}
    return black,plan


def source_evidence_arrays(root, panel, black, plan):
    """Refit both Bayesian channels and evaluate all four source gate views in RAM."""
    _,rows,fields,candidates,refs,queries = panel
    colours = np.where(black,'B','W')
    groups = defaultdict(list)
    for i,row in enumerate(rows):
        groups[row['path']].append(i)
    lengths = np.array([row['n_rows'] for row in rows])
    sums = np.empty((len(rows),384),np.float64)
    weighted = np.empty_like(sums)
    mass = np.empty(len(rows),np.float64)
    draws = {('original',0):refs}
    draws.update({(name,depth):plan[depth][name] for name in VIEWS[1:] for depth in DEPTHS[:-1]})
    selected = {key:np.isin(np.arange(len(rows)),chosen) for key,chosen in draws.items()}
    gram = {key:np.zeros((384,384),np.float64) for key in draws}
    first = rows[refs[0,0]]
    with threadpool_limits(limits=2,user_api='blas'), closing(FeatureReader(
            EXTRACTOR,root/'_features',read_only=True,mmap_stored=True)) as reader:
        first_values = reader.get([(first['game_id'],first['color'])],['policy_centered384'])[0]['policy_centered384']
        anchor = first_values[0].astype(np.float64)
        for indices in groups.values():
            keys = [(rows[i]['game_id'],rows[i]['color']) for i in indices]
            blocks = reader.get(keys,['policy_centered384'])
            centered = []
            for i,block in zip(indices,blocks,strict=True):
                turns,features = block['turns'],block['policy_centered384']
                if (turns.dtype!=np.dtype('<i4') or features.dtype!=np.float16
                        or hashlib.sha256(turns.tobytes()).hexdigest()!=fields[i]['own_turns_sha256']):
                    raise ValueError('Augmented colour gate requires the indexed FP16 policy and SGF own-turn order')
                values = features.astype(np.float64)
                anchored = values-anchor
                sums[i] = anchored.sum(0)
                weights = np.exp(-turns.astype(np.float64)/150)
                weighted[i],mass[i] = weights@values,weights.sum()
                centered.append(anchored)
            for key,mask in selected.items():
                parts = [values for i,values in zip(indices,centered,strict=True) if mask[i]]
                if parts:
                    block = np.concatenate(parts)
                    gram[key] += block.T@block

        original_bayes = reference_fit_scores(sums,lengths,gram['original',0],colours,refs,queries)
        original_game = game_fit(weighted,mass,colours,refs,queries)[0]
        original_gate = colour_gate(black,refs,queries)
        features = np.empty((len(VIEWS),*original_bayes.shape,2),np.float32)
        gates = np.empty((len(VIEWS),*original_bayes.shape),np.float32)
        features[0] = np.stack((source_rowz(original_bayes),source_rowz(original_game)),-1)
        gates[0] = original_gate
        n = len(candidates)
        for i,name in enumerate(VIEWS[1:],1):
            for j,depth in enumerate(DEPTHS[:-1]):
                area = slice(n*j,n*(j+1))
                refs,qs = draws[name,depth],queries[area]
                bayes = reference_fit_scores(sums,lengths,gram[name,depth],colours,refs,qs)
                game = game_fit(weighted,mass,colours,refs,qs)[0]
                features[i,area] = np.stack((source_rowz(bayes),source_rowz(game)),-1)
                gates[i,area] = colour_gate(black,refs,qs)
            features[i,750:],gates[i,750:] = features[0,750:],gates[0,750:]
    return features.reshape(-1,n,2),gates.reshape(-1,n)


@torch.inference_mode()
def native_offsets(model, descriptors, original, queries, plan):
    """Re-evaluate the changed query/reference pairs with the newly rebuilt BF16 relation model."""
    scores = np.tile(original[None],(len(VIEWS),1,1))
    device = descriptors.device
    with torch.autocast('cuda',dtype=torch.bfloat16):
        for i,depth in enumerate(DEPTHS[:-1]):
            area = slice(i*250,(i+1)*250)
            slots = torch.as_tensor(np.stack(queries[area]),device=device)
            query = model.encode_side(descriptors,slots,0)
            for j,name in enumerate(VIEWS[1:],1):
                refs = torch.as_tensor(plan[depth][name],device=device)
                reference = torch.cat([model.encode_side(descriptors,part,1) for part in refs.split(64)])
                scores[j,area] = model.compare(query,reference).float().cpu().numpy()
    return source_rowz(scores.reshape(-1,original.shape[1])).astype(np.float32)


def fit(features, base, gate, *, device='cuda:0', steps=500, selected_step=10):
    """Run the full-batch augmented conditional Adam recipe and retain its chosen step."""
    x,base,gate = [torch.as_tensor(a,dtype=torch.float32,device=device) for a in (features,base,gate)]
    target = torch.arange(base.shape[1],device=device).repeat(len(base)//base.shape[1])
    weights = torch.nn.Parameter(torch.tensor([RECIPE['bf_initial_weight'],0,0,0],dtype=torch.float32,device=device))
    logscale = torch.nn.Parameter(torch.tensor(np.log(RECIPE['initial_scale']),dtype=torch.float32,device=device))
    mask = torch.ones(4,dtype=weights.dtype,device=device)
    optimizer = torch.optim.Adam([weights,logscale],lr=RECIPE['learning_rate'])
    for step in range(1,steps+1):
        optimizer.zero_grad(set_to_none=True)
        logits = base+(x*(weights[:2]*mask[:2])).sum(-1)+gate*(x*(weights[2:]*mask[2:])).sum(-1)
        loss = F.cross_entropy(logscale.exp().clamp(1,30)*logits,target)+RECIPE['gate_l2']*(weights[2:]*mask[2:]).square().sum()
        loss.backward()
        optimizer.step()
        if step==selected_step:
            selected = (weights*mask).detach().cpu().tolist()
    return dict(weights=selected)


def preflight(*, root=PROJECT_ROOT):
    """Show which original-source artifacts still need to be produced."""
    records = candidate_records(FROZEN_POLICY,root=root)
    missing = [name for name in DEPENDENCIES if name not in records]
    pair_bank = (root/PAIRS/'receipt.json').is_file()
    return dict(asset_name=ASSET,ready=not missing and pair_bank,historical_scores_loaded=False,
                missing=missing,original_pair_bank_ready=pair_bank,augmented_arrays_written_to_disk=False,recipe=RECIPE)


def _binding(root):
    panel = source_panel(root)
    black,plan = source_plan(panel)
    native,relation = _native_inputs(root,panel[0])
    proof = dict(source=panel[0],draws_sha256=indices_sha256(plan),relation=relation)
    return proof,native,panel,black,plan


def _source(root, proof, runtime, array_shas, target):
    paths = ('tools/training/augmented_color_gate.py','tools/training/color_gate.py','tools/training/redraw_source.py',
             'tools/training/source_linear_heads.py','tools/modeling/bayes_factors.py','tools/modeling/game_bayes.py',
             'tools/modeling/relation.py','tools/modeling/move_matching.py')
    code = {name:hashlib.sha256((root/name).read_bytes().replace(b'\r\n',b'\n')).hexdigest() for name in paths}
    return dict(schema=SCHEMA,asset_name=ASSET,data_origin=FROZEN_POLICY,recipe=RECIPE,inputs=proof,runtime=runtime,
                code=code,training_arrays_sha256=array_shas,output_sha256=file_sha256(target))


def audit_inputs(manifest, *, root=PROJECT_ROOT):
    """Revalidate the four-run source layout, rebuilt relation inputs and output identity."""
    source = json.loads(manifest.read_bytes())
    proof,*_ = _binding(root)
    runtime = source['runtime']
    if (manifest!=root/OUTPUT/'source_manifest.json' or runtime['device']!='cuda'
            or runtime['matmul_allow_tf32'] or runtime['cudnn_allow_tf32'] or runtime['cudnn_benchmark']
            or source!=_source(root,proof,runtime,source['training_arrays_sha256'],root/OUTPUT/'coefficients.json')):
        raise ValueError('Augmented colour gate source recipe or output identity differs')
    return dict(source,passed=True)


def rebuild(*, root=PROJECT_ROOT):
    """Generate the augmented evidence and publish only the newly fitted coefficients."""
    from .registry import register

    root = Path(root).resolve()
    report = preflight(root=root)
    if report['missing']:
        raise FileNotFoundError('Publish the rebuilt relation source first: '+', '.join(report['missing']))
    if not report['original_pair_bank_ready']:
        raise FileNotFoundError('Generate the verified original-reference pair bank first')
    out = root/OUTPUT
    out.parent.mkdir(parents=True,exist_ok=True)
    with FileLock(str(out)+'.lock',timeout=0):
        if not out.exists():
            require_capacity(root/'_features',2**20,reserve_gib=12,margin_gib=1)
            proof,native,panel,black,plan = _binding(root)
            features,gate = source_evidence_arrays(root,panel,black,plan)
            torch.set_num_threads(2)
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cudnn.benchmark = False
            torch.cuda.set_per_process_memory_fraction(.55,0)
            model,descriptors = encode_panel(root,panel,proof['relation']['dependencies'])
            base = native_offsets(model,descriptors,np.load(native,allow_pickle=False),panel[-1],plan)
            del model,descriptors
            torch.cuda.empty_cache()
            torch.cuda.set_per_process_memory_fraction(.25,0)
            weights = fit(features,base,gate,steps=RECIPE['full_steps'],selected_step=RECIPE['selected_step'])
            array_shas = {key:hashlib.sha256(memoryview(value).cast('B')).hexdigest()
                          for key,value in [('features',features),('base',base),('gate',gate)]}
            runtime = dict(device='cuda',gpu=torch.cuda.get_device_name(0),torch=str(torch.__version__),
                           cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),
                           matmul_allow_tf32=False,cudnn_allow_tf32=False,cudnn_benchmark=False)
            pending = out.with_suffix('.pending')
            pending.mkdir()
            target = pending/'coefficients.json'
            _write(target,weights)
            manifest = pending/'source_manifest.json'
            proof = _source(root,proof,runtime,array_shas,target)
            _write(manifest,proof)
            _write(pending/'receipt.json',dict(
                asset_name=ASSET,passed=True,complete=True,acceptance_eligible=True,data_origin=FROZEN_POLICY,
                data_policy=FROZEN_POLICY,full_input_provenance_bound=True,source_selection_verified=True,
                historical_feature_values_read=True,historical_statistics_loaded=False,historical_checkpoints_loaded=False,
                historical_scores_loaded=False,fresh_sgf_extraction=False,completed_steps=RECIPE['full_steps'],
                selected_checkpoint_step=RECIPE['selected_step'],output_sha256=proof['output_sha256'],
                source_manifest=(OUTPUT/manifest.name).as_posix(),source_manifest_sha256=file_sha256(manifest),
            ))
            pending.rename(out)
        register(ASSET,OUTPUT/'coefficients.json',OUTPUT/'receipt.json',root=root,data_policy=FROZEN_POLICY)
    return out


def main():
    """Display readiness or run the original augmented colour-gate fit."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute',action='store_true')
    args = parser.parse_args()
    print(rebuild() if args.execute else json.dumps(preflight(),indent=2))


if __name__=='__main__':
    main()
