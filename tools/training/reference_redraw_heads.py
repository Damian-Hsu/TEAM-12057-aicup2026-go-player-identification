"""Rebuild the delivered reference-redraw heads using the new auxiliary relation model."""

import argparse
import hashlib
import json
import os
from pathlib import Path

from filelock import FileLock
import numpy as np
import torch

from .. import PROJECT_ROOT
from ..features.index import file_sha256
from ..storage import require_capacity
from .asset_registries import FROZEN_POLICY, candidate_records
from .capacity_source_normalizers import NPZ, OUTPUT as NORMALIZERS, _source as normalizer_manifest
from .portability import checked_record, project_path
from .redraw_source import ARMS, changed_pairs, draw_plan, encode_panel, fit_bayes, indices_sha256
from .source_quality_workflow import _write
from .source_residual_bayes import source_panel
from .source_residual_relation import DEPENDENCIES, OUTPUT as PAIRS
from .strong_pair_residual import SEED, STEPS, inputs, train, training_batches


SCHEMA = 'frozen-source-reference-redraw-heads.v1'
OUTPUT = Path('models/retrained/frozen_library/reference_redraw_heads')
FAMILIES = ('reference_redraw_heads', 'opposite_color_redraw_heads')
NORMALIZER_ASSETS = tuple(family+'::'+NPZ for family in FAMILIES)
ASSETS = {
    'sourcehead::reference_redraw_heads::balanced_s500': dict(file='balanced_reference.pt', sampling='balanced',step=500),
    'sourcehead::reference_redraw_heads::old_s25': dict(file='original_reference.pt', sampling='old',step=25),
    'sourcehead::opposite_color_redraw_heads::extreme_s10': dict(file='opposite_color_reference.pt', sampling='extreme',step=10),
    'sourcehead::opposite_color_redraw_heads::old_s25': dict(file='original_reference.pt', sampling='old',step=25),
}
RECIPE = dict(
    source_games=3750, source_candidates=250, source_questions=1000, depths=[1,2,3,5],
    references_per_candidate=10, q5_uses_original_reference=True,
    training_seed=SEED, full_steps=STEPS, batch_size=20, optimizer='AdamW', learning_rate=.003,
    weight_decay=.01, log_scale_weight_decay=0, residual_penalty=.1, gradient_clip=1,
    feature_precision='bf16', descriptor_dtype='float32', training_precision='float32',
    game_outer_batch=125, reference_batch=64, queries_per_depth=250, pair_batch=1024,
    reference_trainer_sha256='af15908792bb470dec97c2968bac82d1380b6561d5859819c7f0b5298ca4620e',
    opposite_trainer_sha256='17795d2cc3863c5d2a33337c1d922cf7da99308641922b1f79cb749bd3b93437',
    reference_producer_sha256='9e620b5cde5d6932ff479150f46ce8b48e9bfbe7bc1ff00470a3edf92aa01ed0',
    opposite_producer_sha256='d064a25a0d1a1e09373dcfc226eaf8b0ecd23f04e2b20dc9e48ddd59a65c2afd',
)


def preflight(*, root=PROJECT_ROOT):
    """Describe the exact model, pair bank, and normalizer assets needed by the run."""
    records = candidate_records(FROZEN_POLICY, root=root)
    missing = [name for name in (*DEPENDENCIES,*NORMALIZER_ASSETS) if name not in records]
    pair_bank = (root/PAIRS/'receipt.json').is_file()
    return dict(assets=ASSETS, ready=not missing and pair_bank, missing=missing,
                original_pair_bank_ready=pair_bank, changed_pairs_written_to_disk=False, recipe=RECIPE)


def _verified_inputs(root):
    pair,axes,native,hidden = inputs(root)
    records = candidate_records(FROZEN_POLICY,root=root)
    normalizers = {name:records[name] for name in NORMALIZER_ASSETS}
    norm_path = root/NORMALIZERS/NPZ
    source = normalizer_manifest(root,pair,norm_path)
    for name,record in normalizers.items():
        receipt_path = checked_record(dict(path=record['receipt'],sha256=record['receipt_sha256']),root=root)
        receipt = json.loads(receipt_path.read_bytes())
        manifest = checked_record(dict(path=receipt['source_manifest'],sha256=receipt['source_manifest_sha256']),root=root)
        if (manifest!=root/NORMALIZERS/'source_manifest.json' or json.loads(manifest.read_bytes())!=source
                or source['outputs'][name]!=dict(path=record['path'],sha256=record['sha256'])
                or receipt['asset_name']!=name or not receipt['complete'] or not receipt['acceptance_eligible']
                or receipt['historical_statistics_loaded'] or receipt['historical_checkpoints_loaded']):
            raise ValueError('Redraw heads require the newly fitted original-reference normalization')
    panel = source_panel(root)
    plan = draw_plan(panel)
    relation = {name:records[name] for name in DEPENDENCIES}
    proof = dict(pair_bank=pair, shared_normalizers=normalizers, relation=relation,
                 source_axes_sha256=panel[0]['ordered_axes_sha256'], draws_sha256=indices_sha256(plan))
    return proof,axes,native,hidden,norm_path,panel,plan


def _fit_arm(axes, native, hidden, normal, step, *, device='cuda:0'):
    """Reuse the shared 515-input residual loop and preserve one selected snapshot."""
    result = {}

    def capture(_, state):
        result.update({name:value.clone() for name,value in state.items()})

    train(hidden,native,axes,normal,device,capture,recipes=(),
          extra_recipes=(('reference_redraw_heads','selected',(step,),SEED,.1),))
    return result


def _code(root):
    paths = ('tools/training/reference_redraw_heads.py','tools/training/redraw_source.py',
             'tools/training/strong_pair_residual.py','tools/training/color_gate.py',
             'tools/training/source_residual_relation.py','tools/modeling/relation.py','tools/modeling/anchored_bayes.py')
    return {name:hashlib.sha256((root/name).read_bytes().replace(b'\r\n',b'\n')).hexdigest() for name in paths}


def _source(root, proof, directory, runtime, variant_arrays):
    return dict(schema=SCHEMA,data_origin=FROZEN_POLICY,recipe=RECIPE,selection=ASSETS,inputs=proof,
                code=_code(root),runtime=runtime,variant_arrays=variant_arrays,
                schedule_sha256=hashlib.sha256(np.asarray(training_batches(),dtype='<i8').tobytes()).hexdigest(),
                outputs={name:dict(path=(OUTPUT/item['file']).as_posix(),sha256=file_sha256(directory/item['file']))
                         for name,item in ASSETS.items()})


def audit_inputs(manifest, *, root=PROJECT_ROOT):
    """Validate the shared source bindings, selected step and output identity for each arm."""
    proof = json.loads(manifest.read_bytes())
    bound,*_ = _verified_inputs(root)
    runtime = proof['runtime']
    if (manifest!=root/OUTPUT/'source_manifest.json' or runtime['device']!='cuda'
            or runtime['matmul_allow_tf32'] or runtime['cudnn_allow_tf32'] or runtime['cudnn_benchmark']
            or set(proof['variant_arrays'])!=set(ARMS)
            or proof!=_source(root,bound,root/OUTPUT,runtime,proof['variant_arrays'])):
        raise ValueError('Rebuilt reference-redraw source weights or training provenance differ')
    return dict(proof, passed=True)


def _save(path, state, sampling, step):
    with path.open('xb') as handle:
        torch.save(dict(state=state,width=64,step=step,arm='joint',reference_sampling=sampling),handle)
        handle.flush()
        os.fsync(handle.fileno())


def _train_and_publish(root,out):
    proof,axes,native,hidden,norm_path,panel,plan = _verified_inputs(root)
    require_capacity(root/'_features',2**20,reserve_gib=12,margin_gib=1)
    bayes = fit_bayes(root,panel,plan)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.cuda.set_per_process_memory_fraction(.55,0)
    model,descriptors = encode_panel(root,panel,proof['relation'])
    pending = out.with_suffix('.pending')
    pending.mkdir()
    variant_arrays = {}
    with np.load(norm_path,allow_pickle=False) as normal:
        torch.cuda.empty_cache()
        torch.cuda.set_per_process_memory_fraction(.5,0)
        state = _fit_arm(axes,native,hidden,normal,25)
        _save(pending/'original_reference.pt',state,'old',25)
        for arm,step,filename,sampling in (
                ('balanced',500,'balanced_reference.pt','balanced'),
                ('opposite',10,'opposite_color_reference.pt','extreme')):
            torch.cuda.set_per_process_memory_fraction(.55,0)
            raw,features = changed_pairs(model,descriptors,panel[-1],plan,arm,native,hidden)
            torch.cuda.empty_cache()
            torch.cuda.set_per_process_memory_fraction(.5,0)
            bf = np.concatenate((bayes[arm],axes['b'][750:]))
            variant_arrays[arm] = {key:hashlib.sha256(memoryview(a).cast('B')).hexdigest()
                                   for key,a in [('native',raw),('pair',features),('bayes',bf)]}
            state = _fit_arm(dict(axes,b=bf),raw,features,normal,step)
            _save(pending/filename,state,sampling,step)
            del raw,features
    runtime = dict(device='cuda', gpu=torch.cuda.get_device_name(0), torch=str(torch.__version__),
                   cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                   matmul_allow_tf32=False,cudnn_allow_tf32=False,cudnn_benchmark=False)
    source = _source(root,proof,pending,runtime,variant_arrays)
    manifest = pending/'source_manifest.json'
    _write(manifest,source)
    manifest_sha = file_sha256(manifest)
    for name, selection in ASSETS.items():
        _write(pending/(name.split('::')[1]+'_'+name.split('::')[-1]+'.receipt.json'),dict(
            asset_name=name,data_origin=FROZEN_POLICY,data_policy=FROZEN_POLICY,passed=True,complete=True,
            acceptance_eligible=True,source_selection_verified=True,full_input_provenance_bound=True,
            historical_feature_values_read=True,historical_statistics_loaded=False,historical_checkpoints_loaded=False,
            historical_scores_loaded=False,fresh_sgf_extraction=False,completed_steps=STEPS,
            selected_checkpoint_step=selection['step'],output_sha256=source['outputs'][name]['sha256'],
            source_manifest=(OUTPUT/manifest.name).as_posix(),source_manifest_sha256=manifest_sha,
        ))
    pending.rename(out)


def rebuild(*, root=PROJECT_ROOT):
    """Train three real source arms and register the four original selected names."""
    from .registry import register

    root = Path(root).resolve()
    report = preflight(root=root)
    if report['missing']:
        raise FileNotFoundError('Publish the redraw source dependencies first: '+', '.join(report['missing']))
    if not report['original_pair_bank_ready']:
        raise FileNotFoundError('Generate the verified original-reference pair bank first')
    out = project_path(OUTPUT,root=root,must_exist=False)
    out.parent.mkdir(parents=True,exist_ok=True)
    with FileLock(str(out)+'.lock',timeout=0):
        if not out.exists():
            _train_and_publish(root,out)
        for name, selection in ASSETS.items():
            receipt = name.split('::')[1]+'_'+name.split('::')[-1]+'.receipt.json'
            register(name,OUTPUT/selection['file'],OUTPUT/receipt,root=root,data_policy=FROZEN_POLICY)
    return out


def main():
    """Display the source dependencies or run the redrawn-reference training."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute',action='store_true')
    args = parser.parse_args()
    print(rebuild() if args.execute else json.dumps(preflight(),indent=2))


if __name__=='__main__':
    main()
