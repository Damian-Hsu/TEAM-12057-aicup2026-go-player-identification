"""Resumable selected producers, with pool-local dependencies and immutable passed outputs."""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import numpy as np
from .. import FEATURES_DIR,MODELS_DIR
from ..modeling import selected_producers as producers
from ..modeling.move_matching import produce as produce_moves
from ..modeling.temporal_cnn import file_sha256
from .workspace import pool_directory
from .artifacts import publishing_directory,passed_receipt
from .neural import _save_arrays
from .statistical_coefficients import read_coefficients
from ..storage import require_capacity


JOBS=(('paired_profile_gplda',producers.produce_paired_profile_gplda),
      ('tuned_temporal_readouts',producers.produce_tuned_temporal_readouts),
      ('choice_statistics',producers.produce_choice_statistics),
      ('corner_early_fusion',producers.produce_corner_early_fusion),
      ('context_vlad',producers.produce_context_vlad),('choice_fisher',producers.produce_choice_fisher),
      ('nonlinear_normalization',producers.produce_nonlinear_normalization),
      ('cross_color_dual_channel',producers.produce_cross_color_dual_channel),
      ('expert_vlad_fisher_query_count_plda',producers.produce_expert_vlad_fisher_query_count_plda),
      ('opening_choice_split',producers.produce_opening_choice_split),
      ('sgf_macro_fusion',producers.produce_sgf_macro_fusion),
      ('covariance_matching_multimodal_classifier',producers.produce_covariance_matching_multimodal_classifier),
      ('expert_covariance',producers.produce_expert_covariance),('move_matching',produce_moves))
DEPENDENCIES={'corner_early_fusion':('choice_statistics','choice_statistics_Rich','choice_statistics_rich'),
              'cross_color_dual_channel':('nonlinear_normalization','nonlinear_normalization_VLAD','nonlinear_normalization_vlad')}


def _shortlist(root,registry,*,standalone=False,statistical_coefficients='submitted'):
    axes,_=registry.canonical_axes()
    identity={}
    if standalone:
        from .retrieval import score
        source=score(root,axes)
        with np.load(source,allow_pickle=False) as saved:
            shortlist=saved['shortlist']
    else:
        source=root/'evidence/components.npz'
        recipe,coefficients=read_coefficients(statistical_coefficients)
        identity['shortlist_coefficients_sha256']=coefficients['sha256']
        with np.load(source,allow_pickle=False) as saved:
            for key in ('candidates','question_ids','num_games'):np.testing.assert_array_equal(saved[key],axes[key])
            fused=sum(weight*saved[key] for key,weight in recipe['shortlist_weights'].items())
        if not np.isfinite(fused).all():raise ValueError('Invalid source-enrolled shortlist scores')
        shortlist=np.argsort(-fused,axis=1)[:,:100]
    identity['shortlist_source_sha256']=file_sha256(source)
    path=registry.path('inference_inputs_npz')
    with np.load(path,allow_pickle=False) as saved:values=dict(saved)
    if 'shortlist' in values and all(str(values.get(key,''))==digest for key,digest in identity.items()):
        np.testing.assert_array_equal(values['shortlist'],shortlist)
        return
    _save_arrays(path,**{k:v for k,v in values.items()
                         if k not in ('shortlist','shortlist_source_sha256','shortlist_coefficients_sha256')},
                 shortlist=shortlist,**{key:np.asarray(digest) for key,digest in identity.items()})


def _signature(name,registry,axes,selected_dir):
    digest=hashlib.sha256()
    for key in ('candidates','question_ids','num_games','game_keys','game_color','counts'):
        if key in axes:digest.update(key.encode()+np.asarray(axes[key]).tobytes())
    if name=='move_matching':digest.update(np.asarray(axes['shortlist']).tobytes())
    digest.update(json.dumps(registry.data.get('random_seed_family')).encode())
    files=[Path(producers.__file__),MODELS_DIR/'ensemble/producer_intakes.json',MODELS_DIR/'ensemble/producer_modules.json']
    if name=='move_matching':files += [Path(produce_moves.__code__.co_filename),Path(produce_moves.__code__.co_filename).with_name('reference_bins.py')]
    files+=sorted((MODELS_DIR.parents[0]/'tools/modeling/selected_math').glob('*.py'))
    for field in ('candidate_games_parquet','query_games_parquet'):
        files.append(registry.path(field))
    bank=registry.path('inference_inputs_npz').parent
    if name not in ('sgf_macro_fusion','paired_profile_gplda','tuned_temporal_readouts'):
        files.append(registry.path('array_views_json'))
        labels=('three_k','nine_d') if name in ('expert_covariance','expert_vlad_fisher_query_count_plda','move_matching') else ('three_k',)
        for label in labels:
            path=bank/label/'manifest.json'
            if path.exists():files.append(path)
    if name in DEPENDENCIES:files.append(selected_dir/DEPENDENCIES[name][0]/'dependencies.npz')
    logits=[]
    if name in ('paired_profile_gplda','cross_color_dual_channel'):logits=['3k3k_game_logits.npy','3k9d_game_logits.npy']
    elif name=='nonlinear_normalization':logits=['3k3k_game_logits.npy']
    files += [registry.path('paired256_pool_dir')/filename for filename in logits]
    if name=='tuned_temporal_readouts':
        files.append(MODELS_DIR/'neural/encoders.json')
        files += [registry.path('hpo_logits_dir')/(label+'_game_logits.npy') for label in ('temporal_tuned_a','temporal_tuned_b')]
    for path in files:digest.update(str(path).encode()+file_sha256(path).encode())
    return digest.hexdigest()


def score(pool,*,features_dir=FEATURES_DIR,device='cpu',groups=None,standalone_retrieval=False,
          statistical_coefficients='submitted'):
    """Run the selected producer groups and assemble their current-pool signals.

    Args:
        pool: Updated official pool identifier.
        features_dir: Primary library and active run root.
        device: Device forwarded to the move-matching producer.
        groups: Optional JOBS subset; required parent groups are added automatically.
        standalone_retrieval: Use the separately enrolled retrieval head's shortlist
            rather than the alternative evidence-derived shortlist.
        statistical_coefficients: Recipe for the evidence-derived shortlist.

    Return group-to-signal paths for a subset, or selected/scores.npz for all groups.
    Full execution requires exactly final.json's active32 finite (400, 600) signals
    with canonical IDs/depths. Passed groups are reused only when their input
    signature matches; changed inputs raise ValueError instead of overwriting them.

    Writes pending-then-published group outputs, dependencies and receipts, plus the
    final selected archive. Some groups fit on known reference games, and the move
    group may use device acceleration; none reads official query answers or old
    official score banks. A failure retains completed groups for explicit recovery.
    """
    root=pool_directory(features_dir, pool)
    registry=producers.PoolRegistry.read(root/'banks/pool_registry.json')
    wanted={name for name,_ in JOBS} if groups is None else set(groups)
    if wanted-set(dict(JOBS)):raise ValueError('Unknown selected producer group')
    metadata_groups={'sgf_macro_fusion','paired_profile_gplda','tuned_temporal_readouts'}
    if registry.data.get('metadata_only') and not wanted<=metadata_groups:
        raise ValueError('Metadata registry supports SGF and aligned logit producers; export real feature banks for other groups')
    for name in list(wanted):
        if name in DEPENDENCIES:wanted.add(DEPENDENCIES[name][0])
    if 'move_matching' in wanted:
        _shortlist(root,registry,standalone=standalone_retrieval,statistical_coefficients=statistical_coefficients)
    axes,_=registry.canonical_axes();out=root/'selected';out.mkdir(parents=True,exist_ok=True)
    raw={};reports={};targets={}
    for name,fn in JOBS:
        if name not in wanted:continue
        signature=_signature(name,registry,axes,out);target=out/name
        if passed_receipt(target):
            receipt=json.loads((target/'receipt.json').read_text(encoding='utf8'))
            if receipt.get('input_signature')!=signature:raise ValueError('Preserve selected output with changed inputs: '+name)
        else:
            require_capacity(out,2*1024**3)
            kwargs={'device':device} if name=='move_matching' else {}
            if name in DEPENDENCIES:
                parent,key,argument=DEPENDENCIES[name]
                with np.load(out/parent/'dependencies.npz',allow_pickle=False) as saved:kwargs[argument]=saved[key]
            print('START',pool,name,flush=True)
            with publishing_directory(target) as work:
                result=fn(registry,work,**kwargs);signals,current,receipt=result[:3]
                for key in ('candidates','question_ids','num_games'):np.testing.assert_array_equal(current[key],axes[key])
                _save_arrays(work/'signals.npz',**signals,**{k:axes[k] for k in ('candidates','question_ids','num_games')})
                if len(result)>3:_save_arrays(work/'dependencies.npz',**{**result[3],**{k:axes[k] for k in ('candidates','question_ids','num_games')}})
                receipt.update(input_signature=signature)
                (work/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf8')
            del result
            gc.collect()
        with np.load(target/'signals.npz',allow_pickle=False) as saved:
            for key in ('candidates','question_ids','num_games'):np.testing.assert_array_equal(saved[key],axes[key])
            for key in receipt['selected_rules']:
                if key in raw:raise ValueError('Duplicate selected signal: '+key)
                value=saved[key]
                if value.shape!=(400,600) or not np.isfinite(value).all():raise ValueError('Invalid selected scores')
                raw[key]=value
        reports[name]=receipt;targets[name]=target/'signals.npz'
        print('COMPLETE',pool,name,flush=True)
    if groups is not None:return targets
    active=json.loads((MODELS_DIR/'ensemble/final.json').read_text(encoding='utf8'))['active32']
    if set(raw)!=set(active):raise ValueError('Selected producer coverage mismatch')
    signature=json.dumps({key:value['input_signature'] for key,value in reports.items()},sort_keys=True)
    target=out/'scores.npz'
    if target.exists():
        with np.load(target,allow_pickle=False) as saved:
            if str(saved['input_identity'])!=signature:raise ValueError('Preserve existing selected aggregate')
    else:
        _save_arrays(target,**raw,input_identity=np.asarray(signature),**{k:axes[k] for k in ('candidates','question_ids','num_games')})
    return target


def main():
    """Parse a pool and optional producer subset, then run the selected-producer CLI."""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pool',choices=('pub2','priv2'),required=True)
    parser.add_argument('--group',action='append',choices=list(dict(JOBS)))
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--statistical-coefficients',choices=('submitted','retrained'),default='submitted')
    args=parser.parse_args()
    print(score(args.pool,groups=args.group,device=args.device,statistical_coefficients=args.statistical_coefficients),flush=True)


if __name__=='__main__':main()
