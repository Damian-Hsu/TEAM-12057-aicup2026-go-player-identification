"""Frozen CNN forward passes followed by pool-local reference enrollment."""
from contextlib import nullcontext
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .. import MODELS_DIR, FEATURES_DIR
from ..modeling.assets import asset, require_official_manifest,manifest_path
from ..progress import track
from ..features.official_raw import reader_recipe
from ..features.recipes import OFFICIAL_STANDARD_CNN
from ..modeling.indexed_bank import IndexedFeatureBank
from ..modeling.temporal_cnn import build_model, file_sha256, infer_games, load_checkpoint, load_normalization
from ..modeling.reference_classifier import enroll_logits, normalize_question_scores
from .workspace import pool_directory
from .pools import load_pool


STANDARD_MODELS = ('temporal_balanced2000', 'temporal_residual1000')


def _submitted_standard_models(configs, roles, pool, out, features_dir, device, *, isolated=False):
    from .standard_temporal import prepare,infer
    names = [name for name in STANDARD_MODELS if name in configs]
    if not names:
        return {}
    paths = {name: out / f'{name}.npz' for name in names}
    models = {}
    specs = {name: (asset(configs[name]['checkpoint']), asset(configs[name]['normalization'])) for name in names}
    normalizer, = {pair[1] for pair in specs.values()}
    with IndexedFeatureBank('katago_standard_hd', roles.views, features_dir, archive_pool=pool) as bank:
        provenance = dict(historical_feature_sources=np.asarray(bank.sequence.archive_sources),
                          teacher_cnn_input_contract=np.asarray('isolated-pool-original-live-tensors-batch64-fp32.v5'))
        identities = {name: dict(checkpoint_sha256=np.asarray(file_sha256(checkpoint)),
                                 normalization_sha256=np.asarray(file_sha256(norm)), **provenance)
                      for name, (checkpoint, norm) in specs.items()}
        missing = [name for name in names if not paths[name].exists()]
        for name in set(names) - set(missing):
            with np.load(paths[name], allow_pickle=False) as prior:
                np.testing.assert_array_equal(prior['game_keys'], roles.axes['game_keys'])
                np.testing.assert_array_equal(prior['game_color'], roles.axes['game_color'])
                _check_archive_output(prior, identities[name])
        if not missing:
            return paths
        if not isolated:
            argv=[sys.executable,'-u','-m','tools.inference.standard_temporal','--pool',pool,
                  '--run-dir',str(out.parent),'--features-dir',str(features_dir),'--manifest',str(manifest_path()),
                  '--device',device,'--names',*names]
            subprocess.run(argv,check=True,cwd=MODELS_DIR.parent)
            return paths
        for name in names:
            model = build_model(configs[name]['model'])
            load_checkpoint(model, specs[name][0])
            models[name] = model.to(device).eval()
        normalization = load_normalization(normalizer, bank.width, 'cpu')
        packed = prepare(bank,roles,normalization,normalizer,out)
        # The submitted worker evaluates both networks against each batch in this order.
        with torch.backends.cudnn.flags(enabled=True, benchmark=True, deterministic=False, allow_tf32=False):
            result = infer(models, packed, roles, device)
        for name in missing:
            _save_arrays(paths[name], **result[name], **identities[name])
            print(f'{pool}: encoded {name}, {len(roles.views)} games', flush=True)
    return paths


def _check_archive_output(saved, provenance):
    if ('historical_feature_sources' in saved)!=bool(provenance) or any(
            not np.array_equal(saved[key],value) for key,value in provenance.items()):
        raise ValueError('Neural inference output feature provenance differs')


def encode(pool, *, device='cuda', batch_size=32, features_dir=FEATURES_DIR, names=None,archive_features=False):
    """Generate missing per-game CNN logits with recipe-specific submitted runtimes.

    Args:
        pool: Indexed updated-format pool with explicit game/color axes.
        device, batch_size: Fallback inference device/batch for recipes without an
            overriding submitted forward contract.
        features_dir: Primary feature library and scoped run-artifact root.
        names: Optional subset of encoder configuration names.
        archive_features: Require an explicitly scoped manifest and historical
            feature recipes; route original CPU/GPU channels by their configuration.

    Return model-name-to-NPZ paths, including a separate latent channel where
    configured. Logits use canonical game order and retain game IDs/colors plus
    checkpoint/normalizer identities. Existing outputs are verified before reuse;
    stale axes, hashes or archive provenance raise validation errors. Missing
    inputs/failed runtime workers propagate without alternative score-bank inputs.

    May materialize indexed inputs, start reference-runtime workers, run network
    inference, and atomically write NPZ outputs. Sets the parent Torch CPU thread
    count to two and disables TF32; no source model is trained or updated.
    """
    roles = load_pool(pool, features_dir)
    configs = json.loads((MODELS_DIR/'neural/encoders.json').read_text(encoding='utf8'))
    configs = {name:config for name,config in configs.items() if names is None or name in names}
    if archive_features:
        require_official_manifest()
        if any(config['extractor'] not in ('humansl_3k', 'katago_standard_hd') for config in configs.values()):
            raise ValueError('A CNN requests an unsupported archived official feature recipe')
    out = pool_directory(features_dir, pool)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    outputs = _submitted_standard_models(configs, roles, pool, out, features_dir, device) if archive_features else {}
    if archive_features:
        from .temporal_runtime import encode as encode_reference
        outputs.update(encode_reference(pool,roles,configs,features_dir=features_dir))
        latent={name+'_latent':dict(config,submitted_inference=config['latent_inference'])
                for name,config in configs.items() if 'latent_inference' in config}
        configs.update(latent)
    configs = {name: config for name, config in configs.items() if name not in outputs}
    for name, config in track(configs.items(), desc=f'{pool} CNN inference', unit='model'):
        extractor = config['extractor']
        standard_recipe = ((archive_features and extractor == 'katago_standard_hd')
                           or reader_recipe(extractor)[0] == OFFICIAL_STANDARD_CNN)
        submitted_recipe = config.get('submitted_inference') if archive_features else None
        forward_device = submitted_recipe.get('device',device) if submitted_recipe else device
        target = out/f'{name}.npz'
        checkpoint, normalizer = asset(config['checkpoint']), asset(config['normalization'])
        cp_hash, norm_hash = file_sha256(checkpoint), file_sha256(normalizer)
        cached=target.exists()
        scope=(nullcontext() if cached and not archive_features else
               IndexedFeatureBank(config['extractor'],roles.views,features_dir,archive_pool=pool if archive_features else None))
        with scope as bank:
            provenance = (dict(historical_feature_sources=np.asarray(bank.sequence.archive_sources))
                          if archive_features else {})
            if standard_recipe:
                provenance['teacher_cnn_input_contract'] = np.asarray('canonical-batch64-numpy-fp32.v1')
            if submitted_recipe:
                provenance['cnn_forward_contract'] = np.asarray(json.dumps(submitted_recipe, sort_keys=True))
            if cached:
                with np.load(target, allow_pickle=False) as prior:
                    np.testing.assert_array_equal(prior['game_keys'], roles.axes['game_keys'])
                    np.testing.assert_array_equal(prior['game_color'], roles.axes['game_color'])
                    if str(prior['checkpoint_sha256']) != cp_hash or str(prior['normalization_sha256']) != norm_hash:
                        raise ValueError(f'Stale CNN output: {target}')
                    _check_archive_output(prior,provenance)
                outputs[name] = target
                continue
            model = build_model(config['model'])
            load_checkpoint(model, checkpoint)
            normalization = load_normalization(normalizer, bank.width, 'cpu' if standard_recipe else forward_device)
            if submitted_recipe:
                with torch.backends.cudnn.flags(enabled=True, benchmark=submitted_recipe['cudnn_benchmark'], deterministic=False, allow_tf32=False):
                    values = infer_games(model, bank, normalization, rows=np.arange(len(roles.views)),
                                         batch_size=submitted_recipe['batch_size'], device=forward_device,
                                         mask_mode=config['normalization_mask'])
            elif standard_recipe:
                with torch.backends.cudnn.flags(enabled=True, benchmark=True, deterministic=False, allow_tf32=False):
                    values = infer_games(model, bank, normalization, batch_size=64, device=device)
            else:
                values = infer_games(model, bank, normalization, rows=bank.disk_order, batch_size=batch_size, device=device,
                                     mask_mode=config['normalization_mask'])
            restore = np.argsort(values['game_indices'])
            values = {k: value[restore] for k,value in values.items()}
        values.update(checkpoint_sha256=np.asarray(cp_hash), normalization_sha256=np.asarray(norm_hash),**provenance)
        tmp = target.with_suffix('.tmp')
        with tmp.open('wb') as handle:
            np.savez(handle, **values)
        tmp.replace(target)
        outputs[name] = target
        print(f'{pool}: encoded {name}, {len(roles.views)} games', flush=True)
        del model
    if not archive_features:
        for name,config in configs.items():
            if 'latent_inference' in config:
                source=outputs[name];target=out/(name+'_latent.npz')
                if target.exists():
                    if file_sha256(target)!=file_sha256(source):raise ValueError('Latent inference cache differs')
                else:os.link(source,target)
                outputs[name+'_latent']=target
    return outputs


def score(pool, *, features_dir=FEATURES_DIR, archive_features=False):
    """Write the combined standard channel and five HumanSL CNN question channels.

    Read/enroll the configured model outputs for this pool, average the two standard
    raw matrices before row normalization, and normalize each HumanSL family by its
    declared rule. archive_features preserves the submitted FP32 serialization then
    FP64 standard-row normalization. Return the written cnn_scores.npz path; all
    question matrices share explicit (Q, C) axes. Reads current-run logits/heads,
    writes the combined score archive, and does not load archived official scores.
    """
    roles = load_pool(pool, features_dir)
    configs = json.loads((MODELS_DIR/'neural/encoders.json').read_text(encoding='utf8'))
    root = pool_directory(features_dir, pool)
    torch.set_num_threads(2)
    paths=score_models(pool,names=list(configs),features_dir=features_dir)
    raw = {}
    for name,path in paths.items():
        with np.load(path,allow_pickle=False) as values:
            raw[name]=values['raw_scores']
    standard = STANDARD_MODELS
    standard_raw = sum(raw[name] for name in standard) / 2
    if archive_features:
        # The submitted ensemble row-normalized the exported FP32 standard-CNN score matrix in FP64.
        standard_raw = standard_raw.astype(np.float32).astype(np.float64)
    scores = {'standard_temporal': normalize_question_scores(standard_raw, 'cur')}
    for name, config in configs.items():
        if name not in standard:
            scores[name] = normalize_question_scores(raw[name], config['family'])
    target = root/'cnn_scores.npz'
    np.savez(target, **scores, **{k: roles.axes[k] for k in ('candidates', 'question_ids', 'num_games')})
    return target


def score_models(pool, *, names, features_dir=FEATURES_DIR):
    """Enroll requested CNN branches from this run's per-game logits.

    names indexes the encoder configuration; each source must have canonical
    game/color axes and matching checkpoint/normalizer identities. The reference
    games define the candidate classifier; query labels are not inputs. Return a
    mapping to per-branch NPZs with raw_scores/scores (Q, C), candidate/question IDs,
    num_games and source-logit SHA. Newly fitted reference heads and their receipts
    are saved separately. Existing enrollment outputs must match source and runtime
    identities; missing branches are never replaced by another model's scores.
    """
    from ..modeling.temporal_cnn import file_sha256
    roles=load_pool(pool,features_dir)
    configs=json.loads((MODELS_DIR/'neural/encoders.json').read_text(encoding='utf8'))
    root=pool_directory(features_dir, pool)
    torch.set_num_threads(2)
    outputs={}
    for name in names:
        config=configs[name];source=root/f'{name}.npz';source_sha=file_sha256(source)
        target=root/f'{name}_scores.npz'
        if target.exists():
            with np.load(target,allow_pickle=False) as prior:
                for k in ('candidates','question_ids','num_games'):np.testing.assert_array_equal(prior[k],roles.axes[k])
                if str(prior['source_logits_sha256'])!=source_sha:raise ValueError('Stale enrolled CNN scores')
            if 'reference_blas_threads' in config:
                receipt=json.loads(target.with_suffix('.receipt.json').read_text(encoding='utf8'))
                if receipt.get('reference_blas_threads')!=config['reference_blas_threads']:
                    raise ValueError('Stale CNN reference-fit runtime')
        else:
            with np.load(source,allow_pickle=False) as values:
                np.testing.assert_array_equal(values['game_keys'],roles.axes['game_keys'])
                np.testing.assert_array_equal(values['game_color'],roles.axes['game_color'])
                if str(values['checkpoint_sha256'])!=file_sha256(asset(config['checkpoint'])):
                    raise ValueError('CNN checkpoint identity mismatch')
                if str(values['normalization_sha256'])!=file_sha256(asset(config['normalization'])):
                    raise ValueError('CNN normalization identity mismatch')
                limit=config.get('reference_blas_threads')
                with threadpool_limits(limit,user_api='blas') if limit is not None else nullcontext():
                    result=enroll_logits(values['game_logits'],roles.axes)
                if limit is not None:result['receipt']['reference_blas_threads']=limit
            raw=result['raw_question_scores']
            _save_arrays(target,raw_scores=raw,scores=normalize_question_scores(raw,config['family']),
                         source_logits_sha256=np.asarray(source_sha),
                         **{k:roles.axes[k] for k in ('candidates','question_ids','num_games')})
            head=root/f'{name}_reference_head.npz'
            _save_arrays(head,**result['head'],candidates=roles.axes['candidates'],
                         reference_rows=result['head_reference_rows'],reference_colors=result['head_reference_colors'])
            target.with_suffix('.receipt.json').write_text(json.dumps(result['receipt'],indent=2)+'\n',encoding='utf8')
            print(f'{pool}: enrolled {name}',flush=True)
        outputs[name]=target
    return outputs


def _save_arrays(target, **arrays):
    target=Path(target);target.parent.mkdir(parents=True,exist_ok=True)
    temporary=target.with_suffix('.tmp')
    with temporary.open('wb') as handle:
        np.savez(handle,**arrays)
    temporary.replace(target)


def encode_paired(pool, *, device='cuda', batch_size=32, features_dir=FEATURES_DIR, arms=('3k3k','3k9d'),
                  archive_features=False):
    """Generate same-profile and cross-profile paired game logits independently.

    arms selects 3k3k and/or 3k9d. The latter requires both profile banks and their
    normalizers; the former does not acquire a mathematical 9D dependency. Return
    functional model names mapped to canonical per-game NPZs. archive_features
    requires the explicit manifest and delegates to the pinned submitted CPU
    runtime; otherwise device/batch_size control the indexed-bank forward.

    Existing outputs must match game axes/checkpoint/provenance. Missing arrays or
    invalid arms fail without aliasing another profile. Creates input materialization
    and logit artifacts as needed; source weights and the primary library are not
    updated.
    """
    from ..modeling.indexed_bank import IndexedPairedBank
    from ..modeling.paired_cnn import load_model,predict_game_logits,file_sha256
    if archive_features:
        require_official_manifest()
    roles=load_pool(pool,features_dir)
    if archive_features:
        from .paired_runtime import encode as encode_reference
        return encode_reference(pool,roles,arms,features_dir=features_dir)
    root=pool_directory(features_dir, pool)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    outputs={}
    extractor='historical_human_centered_3k' if archive_features else 'humansl_3k'
    with IndexedFeatureBank(extractor,roles.views,features_dir,read_only=archive_features) as raw:
        disk_order=raw.disk_order
    views=[roles.views[i] for i in disk_order]
    restore=np.argsort(disk_order)
    if not arms or not set(arms)<= {'3k3k','3k9d'}:raise ValueError('Unknown paired profile arm')
    norm9=asset('paired_9d_normalizer') if '3k9d' in arms else None
    norm3=asset('paired_3k_normalizer')
    bank=IndexedPairedBank(views,norm3,norm9,features_dir,archive_pool=pool if archive_features else None)
    try:
        selected=[(arm,name) for arm,name in [('3k3k','paired_same_profile'),('3k9d','paired_cross_profile')] if arm in arms]
        for arm,name in track(selected, desc=f'{pool} paired inference', unit='model'):
            target=root/f'{name}.npz';checkpoint=asset(name);digest=file_sha256(checkpoint)
            source={}
            if archive_features:
                profiles=(3,9) if arm=='3k9d' else (3,)
                normalizers={3:norm3,9:norm9}
                source['historical_feature_sources']=np.asarray(json.dumps({p:{
                    'source_indices':bank.raw[p].archive_sources,'normalizer_sha256':file_sha256(normalizers[p])}
                    for p in profiles},sort_keys=True))
            if target.exists():
                with np.load(target,allow_pickle=False) as saved:
                    np.testing.assert_array_equal(saved['game_keys'],roles.axes['game_keys'])
                    if str(saved['checkpoint_sha256'])!=digest:raise ValueError('Stale paired output')
                    _check_archive_output(saved,source)
            else:
                model=load_model(checkpoint,device)
                logits=predict_game_logits(model,bank,bank.keys,arm,device,batch_size)[restore]
                _save_arrays(target,game_logits=logits,game_keys=roles.axes['game_keys'],
                             game_color=roles.axes['game_color'],checkpoint_sha256=np.asarray(digest),**source)
                del model
            outputs[name]=target
    finally:
        bank.close()
    return outputs


def encode_relations(pool, *, device='cuda', features_dir=FEATURES_DIR, include_pair_features=True,archive_features=False):
    """Produce the main and auxiliary relation channels for one updated pool.

    Return a name-to-artifact mapping using the pool's canonical IDs. Normal indexed
    execution loads each model/normalizer, encodes game descriptors and scores
    candidate-reference/query groups on device. include_pair_features also retains
    the auxiliary learned pair representation needed by downstream heads.

    archive_features selects the submitted reference-runtime channels; the native
    auxiliary pair-feature channel is generated separately when requested and is
    not a substitute for the CPU gallery channel. Writes descriptors, scores and
    optional pair_features.npy, verifies reusable identities, and propagates missing
    or stale input errors. It performs no source training or feature re-extraction.
    """
    from ..modeling.indexed_bank import IndexedRelationBank
    from ..modeling.relation import load_model,load_normalizer,encode_games,score_groups,score_groups_with_pair_features,file_sha256
    if archive_features:require_official_manifest()
    roles=load_pool(pool,features_dir);axes=roles.axes
    if archive_features:
        from .relation_runtime import encode as encode_reference
        outputs=encode_reference(pool,roles,features_dir=features_dir)
        if include_pair_features:outputs.update(encode_reference(pool,roles,features_dir=features_dir,native=True))
        return outputs
    candidates=[dict(reference_game_ids=axes['game_keys'][r].tolist()) for r in axes['reference_rows']]
    queries=[dict(game_ids=axes['game_keys'][r[r>=0]].tolist()) for r in axes['question_game_rows']]
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    root=pool_directory(features_dir, pool);outputs={}
    bank=IndexedRelationBank('humansl_3k',roles.views,features_dir,archive_pool=pool if archive_features else None)
    provenance=(dict(historical_feature_sources=np.asarray(bank.archive_sources)) if archive_features else {})
    try:
        for name in track(('relation_main','relation_auxiliary'), desc=f'{pool} relation inference', unit='model'):
            target=root/name;target.mkdir(parents=True,exist_ok=True)
            descriptor_file=target/'descriptors.npz'
            checkpoint=asset(name);normalizer=asset(name+'_normalizer')
            digest=file_sha256(checkpoint);normal_digest=file_sha256(normalizer)
            model,_=load_model(checkpoint,device)
            if descriptor_file.exists():
                with np.load(descriptor_file,allow_pickle=False) as saved:
                    np.testing.assert_array_equal(saved['game_keys'],axes['game_keys'])
                    if str(saved['checkpoint_sha256'])!=digest or str(saved['normalizer_sha256'])!=normal_digest:
                        raise ValueError('Stale relation descriptors')
                    _check_archive_output(saved,provenance)
                    descriptors=saved['descriptors']
            else:
                descriptors=encode_games(model,bank,bank.keys,load_normalizer(normalizer,device),device)
                _save_arrays(descriptor_file,descriptors=descriptors,game_keys=axes['game_keys'],
                             checkpoint_sha256=np.asarray(digest),normalizer_sha256=np.asarray(normal_digest),**provenance)
            scores_file=target/'scores.npz'
            need_pairs=name=='relation_auxiliary' and include_pair_features
            if not scores_file.exists() or (need_pairs and not (target/'pair_features.npy').exists()):
                if need_pairs:
                    scores,hidden=score_groups_with_pair_features(model,descriptors,bank.keys,candidates,queries,device)
                    temporary=target/'pair_features.tmp'
                    with temporary.open('wb') as handle:np.save(handle,hidden)
                    temporary.replace(target/'pair_features.npy')
                else:
                    scores=score_groups(model,descriptors,bank.keys,candidates,queries,device)
                _save_arrays(scores_file,scores=scores,checkpoint_sha256=np.asarray(digest),
                             **provenance,
                             **{k:axes[k] for k in ('candidates','question_ids','num_games')})
            else:
                with np.load(scores_file,allow_pickle=False) as saved:
                    for key in ('candidates','question_ids','num_games'):np.testing.assert_array_equal(saved[key],axes[key])
                    _check_archive_output(saved,provenance)
                    if str(saved['checkpoint_sha256'])!=digest:raise ValueError('Stale relation scores')
            outputs[name]=scores_file
            del model,descriptors
    finally:
        bank.close()
    return outputs
