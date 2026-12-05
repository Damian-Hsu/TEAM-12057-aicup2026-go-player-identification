"""Fresh-pool inputs and frozen source-statistical evidence ensemble."""
import argparse
from contextlib import closing
import json
from pathlib import Path
import numpy as np
import torch

from .. import FEATURES_DIR
from ..features.katago import own_turns, sample_turns
from ..features.recipes import EXTRACTORS, UPDATED_STANDARD_COMPILED
from ..features.game_aggregates import WIDTHS
from ..features.human_official_aggregates import CONFIG_SHA256 as HUMAN_AGGREGATE_CONFIG, NAME as HUMAN_AGGREGATES
from ..features.official_raw import reader_recipe
from ..features.standard_official_aggregates import DIRECTORY_SHA256, NAME as STANDARD_AGGREGATES
from ..modeling.assets import asset
from ..modeling.bayesian_matching import allmoves_features
from ..modeling.board_move_encoder import encode_games
from ..modeling.indexed_bank import IndexedFeatureBank, IndexedRelationBank
from ..modeling import statistical_components, statistical_ensemble
from ..modeling.temporal_cnn import file_sha256
from ..progress import track
from .workspace import pool_directory
from .legacy import aggregate_game as aggregate_standard
from .neural import _save_arrays
from .pools import load_pool, game_sgfs
from .statistical_coefficients import read_coefficients


def aggregate_human(values, sgf, color):
    """Human profile uses FP64 bins, FP16 aggregates, and actual sampled moves."""
    turns=np.asarray(own_turns(sgf,color),np.int64)
    if values.shape!=(len(turns),768) or not len(turns):
        raise ValueError('Need every chronological own move for human statistics')
    values=np.asarray(values,np.float64)
    sums=np.zeros((1,10,768),np.float64);counts=np.zeros((1,10),np.int32)
    bins=np.minimum(turns//40,9)
    np.add.at(sums[0],bins,values);np.add.at(counts[0],bins,1)
    result={k:v[0].astype(np.float16) for k,v in allmoves_features(sums,counts).items()}
    sampled=values[np.isin(turns,sample_turns(sgf,color))]
    result['MS']=np.concatenate((sampled.mean(0),sampled.std(0))).astype(np.float16)
    return result


def _axes_match(saved,axes):
    for key in ('game_keys','game_color'):
        np.testing.assert_array_equal(saved[key],axes[key])


class _OfficialGameAggregates(IndexedRelationBank):
    profiles = {'katago_standard': 'standard', 'humansl_3k': 'human'}
    archive_recipes = {'standard': ('katago_teacher', STANDARD_AGGREGATES),
                       'human': ('katago_humansl_3k', HUMAN_AGGREGATES)}


def _frozen_game_aggregates(pool, profile, features_dir):
    roles = load_pool(pool, features_dir)
    target = pool_directory(features_dir, pool)/'evidence'/f'{profile}_statistics.npz'
    extractor, expected_config, dtype = (('katago_standard', DIRECTORY_SHA256, np.float32) if profile=='standard'
                                        else ('humansl_3k', HUMAN_AGGREGATE_CONFIG, np.float16))
    with closing(_OfficialGameAggregates(extractor, roles.views, features_dir, archive_pool=pool)) as bank:
        config = bank.reader.index.db.execute('SELECT config_sha256 FROM extractors WHERE extractor_id=?',
                                              (bank.reader.extractor_id,)).fetchone()[0]
        if config != expected_config:
            raise ValueError(f'Historical official {profile} statistics source digest differs')
        identity = dict(extractor_config_sha256=np.asarray(config),
                        historical_feature_sources=np.asarray(bank.archive_sources))
        if target.exists():
            with np.load(target, allow_pickle=False) as saved:
                _axes_match(saved, roles.axes)
                for key, value in identity.items():
                    np.testing.assert_array_equal(saved[key], value)
            return target
        values = {key: np.empty((len(roles.views), width), dtype) for key, width in WIDTHS.items()}
        order = sorted(range(len(roles.views)), key=bank.locations.__getitem__)
        for start in track(range(0,len(order),200),desc=f'{pool} {profile} statistics',unit='batch'):
            indices = order[start:start+200]
            blocks = bank.get([roles.views[i] for i in indices], list(WIDTHS))
            for i, item in zip(indices, blocks, strict=True):
                for key, width in WIDTHS.items():
                    block = item[key]
                    if block.shape != (1, width) or block.dtype != dtype:
                        raise ValueError(f'Historical official {profile} statistics have invalid block layout')
                    values[key][i] = block[0]
    _save_arrays(target, **values, **identity,
                 game_keys=roles.axes['game_keys'], game_color=roles.axes['game_color'])
    return target


def aggregate(pool,profile,*,features_dir=FEATURES_DIR,archive_features=False,compiled=False):
    """Return pool-local EL_all/M_all/MS inputs for the selected evidence profile.

    profile is human or standard. archive_features reads their explicitly registered
    historical game aggregates; otherwise aggregate indexed chronological raw views,
    using the compiled standard recipe only when compiled=True. Shapes are
    (n_views,1536), (n_views,768), (n_views,1536), stored FP16 for HumanSL and FP32 for
    standard. Reusable outputs must retain axes/recipe identity. Writes the needed
    statistics NPZ but never substitutes another profile or archived score matrix.
    """
    if profile not in ('human','standard'):
        raise ValueError('Evidence statistics require human 3k or standard replay')
    if archive_features:
        return _frozen_game_aggregates(pool, profile, features_dir)
    roles=load_pool(pool,features_dir);axes=roles.axes
    extractor='humansl_3k' if profile=='human' else 'katago_standard'
    if profile == 'standard' and compiled:
        extractor = UPDATED_STANDARD_COMPILED
    contract=EXTRACTORS[reader_recipe(extractor)[0]].config_sha256
    target=pool_directory(features_dir, pool)/'evidence'/f'{profile}_statistics.npz'
    with IndexedFeatureBank(extractor,roles.views,features_dir) as bank:
        actual=bank.reader.index.db.execute('SELECT config_sha256 FROM extractors WHERE extractor_id=?',
                                           (bank.reader.extractor_id,)).fetchone()[0]
        if actual!=contract:raise ValueError('Indexed extractor contract changed')
        identity=dict(extractor_config_sha256=np.asarray(actual))
        if target.exists():
            with np.load(target,allow_pickle=False) as saved:
                _axes_match(saved,axes)
                if 'historical_feature_sources' in saved:
                    raise ValueError('Stale evidence feature source: '+str(target))
                for key,value in identity.items():np.testing.assert_array_equal(saved[key],value)
            return target
        sgfs=game_sgfs(pool,features_dir)
        dtype=np.float16 if profile=='human' else np.float32
        values={k:np.empty((len(roles.views),d),dtype) for k,d in (('EL_all',1536),('M_all',768),('MS',1536))}
        for i in track(bank.disk_order,desc=f'{pool} {profile} game statistics',unit='game'):
            blocks=bank.reader.get([roles.views[i]],['board_mean384','played384'])[0]
            np.testing.assert_array_equal(blocks['turns'],own_turns(sgfs[i],roles.views[i][1]))
            raw=np.concatenate((blocks['board_mean384'],blocks['played384']),axis=1)
            result=(aggregate_human if profile=='human' else aggregate_standard)(raw,sgfs[i],roles.views[i][1])
            for key in values:values[key][i]=result[key]
    _save_arrays(target,**values,game_keys=axes['game_keys'],game_color=axes['game_color'],**identity)
    return target


def encode_boards(pool,*,features_dir=FEATURES_DIR,chunk_games=32,archive_features=False,require_archive=False,
                  rebuilt=False):
    """Load historical board embeddings or resume the independent encoder in game chunks.

    Require complete 600 x 10 reference axes and positive chunk_games. archive_features selects
    registered historical board aggregates. require_archive prevents live encoding
    when those inputs are absent. rebuilt uses the trained model's CUDA export.
    Otherwise identity-checked chunks resume CPU FP32
    encoding and retain finite FP16 (n_views,256) embeddings. Return named artifact
    paths. Writes only new chunks/final embeddings; changed checkpoints/axes fail.
    """
    if chunk_games<=0:raise ValueError('chunk_games must be positive')
    roles=load_pool(pool,features_dir);axes=roles.axes
    if axes['reference_rows'].shape!=(600,10):raise ValueError('Evidence ensemble requires 600 candidates with 10 references each')
    root=pool_directory(features_dir, pool)/'evidence'
    outputs={}
    sgfs=None
    torch.set_num_threads(2)
    for name in ('board_encoder_continuation','board_encoder_final'):
        checkpoint=asset(name);sha=file_sha256(checkpoint)
        target=root/f'{name}.npz'
        trained = None
        if rebuilt:
            from .board_cache import read_training_export
            trained = read_training_export(pool, name, sha, roles.views, features_dir)
        if target.exists():
            with np.load(target,allow_pickle=False) as saved:
                _axes_match(saved,axes)
                if str(saved['checkpoint_sha256'])!=sha:raise ValueError('Stale board encoding')
                if rebuilt:np.testing.assert_array_equal(saved['embeddings'],trained)
            outputs[name]=target;continue
        if rebuilt:
            _save_arrays(target,embeddings=trained,checkpoint_sha256=np.asarray(sha),
                         game_keys=axes['game_keys'],game_color=axes['game_color'])
            outputs[name]=target
            continue
        if archive_features:
            from .board_cache import read
            archived=read(pool,name,sha,roles.views,features_dir)
            if archived is not None:
                _save_arrays(target,embeddings=archived,checkpoint_sha256=np.asarray(sha),
                             game_keys=axes['game_keys'],game_color=axes['game_color'])
                outputs[name]=target
                continue
        if require_archive:
            recipe = f'historical_{name}_game_aggregates'
            raise LookupError(f'{pool} | {name} | {recipe} | no original features for checkpoint {sha}')
        if sgfs is None:
            sgfs=game_sgfs(pool,features_dir)
        chunks=root/name;chunks.mkdir(parents=True,exist_ok=True)
        result=np.empty((len(sgfs),256),np.float16)
        for lo in track(range(0,len(sgfs),chunk_games),desc=f'{pool} {name}',unit='batch'):
            hi=min(lo+chunk_games,len(sgfs));part=chunks/f'{lo:05d}_{hi:05d}.npz'
            expected={k:axes[k][lo:hi] for k in ('game_keys','game_color')}
            if part.exists():
                with np.load(part,allow_pickle=False) as saved:
                    _axes_match(saved,expected)
                    if str(saved['checkpoint_sha256'])!=sha:raise ValueError('Stale board chunk')
                    encoded=saved['embeddings']
            else:
                encoded=encode_games(checkpoint,sgfs[lo:hi],axes['game_color'][lo:hi],sha)
                _save_arrays(part,embeddings=encoded,checkpoint_sha256=np.asarray(sha),**expected)
            if encoded.shape!=(hi-lo,256) or encoded.dtype!=np.float16 or not np.isfinite(encoded).all():
                raise ValueError('Invalid board embeddings')
            result[lo:hi]=encoded
        _save_arrays(target,embeddings=result,checkpoint_sha256=np.asarray(sha),
                     game_keys=axes['game_keys'],game_color=axes['game_color'])
        outputs[name]=target
    return outputs


def _read(path,axes):
    with np.load(path,allow_pickle=False) as values:
        _axes_match(values,axes)
        return {k:values[k] for k in values.files}


def base_components(pool,*,features_dir=FEATURES_DIR,archive_features=False,compiled=False,
                    statistical_coefficients='submitted'):
    """Produce the thirteen source-statistic evidence branches from aligned game inputs.

    Read the selected profile aggregates, SGFs, board embeddings and source parameter
    assets under this run. Return the pool-local source_components.npz Path; each
    question component retains canonical candidate/question/depth axes. This stage
    can apply source subspaces and readout heads but does not train their weights or
    consume archived official scores. Invalid component identities propagate.
    """
    roles=load_pool(pool,features_dir);axes=roles.axes
    if axes['reference_rows'].shape!=(600,10):raise ValueError('Evidence ensemble requires 600 candidates with 10 references each')
    root=pool_directory(features_dir, pool)/'evidence'
    # Resolve required fresh inputs before starting expensive source-scatter fits.
    options=dict(features_dir=features_dir,archive_features=archive_features)
    standard=_read(aggregate(pool,'standard',compiled=compiled,**options),axes)
    human=_read(aggregate(pool,'human',**options),axes)
    encoded={name:_read(root/f'{name}.npz',axes)['embeddings']
             for name in ('board_encoder_continuation','board_encoder_final')}
    recipe,coefficients=read_coefficients(statistical_coefficients)
    input_paths=[root/'standard_statistics.npz',root/'human_statistics.npz',
                 *[root/f'{name}.npz' for name in encoded]]
    source_names=[*recipe['source_subspaces'].values(),'source_mean_encoder','local_shape3_vocabulary','local_shape5_vocabulary']
    identity=json.dumps(dict(inputs={p.name:file_sha256(p) for p in input_paths},
        parameters={name:file_sha256(asset(name)) for name in source_names},
        recipe=coefficients['sha256']),sort_keys=True)
    target=root/'source_components.npz';names=list(recipe['weights'])[:13]
    if target.exists():
        with np.load(target,allow_pickle=False) as saved:
            for key in ('candidates','question_ids','num_games'):np.testing.assert_array_equal(saved[key],axes[key])
            if str(saved['input_identity'])!=identity:raise ValueError('Preserve source components with changed inputs')
        return target
    stats={}
    for space,name in recipe['source_subspaces'].items():
        with np.load(asset(name),allow_pickle=False) as saved:stats[space]={k:saved[k] for k in saved.files}
    state=torch.load(asset('source_mean_encoder'),map_location='cpu',weights_only=False)
    vocab=[np.load(asset(f'local_shape{n}_vocabulary'),allow_pickle=False) for n in (3,5)]
    base=statistical_components.produce(axes,standard,human,
        encoded['board_encoder_continuation'],encoded['board_encoder_final'],
        game_sgfs(pool,features_dir),stats,state,*vocab)
    meta={k:axes[k] for k in ('candidates','question_ids','num_games')}
    if set(base)!=set(names) or any(v.shape!=(400,600) or not np.isfinite(v).all() for v in base.values()):
        raise ValueError('Invalid source component coverage')
    _save_arrays(target,**base,**meta,input_identity=np.asarray(identity))
    return target


def score(pool,*,features_dir=FEATURES_DIR,archive_features=False,compiled=False,
          statistical_coefficients='submitted'):
    """Compute the nineteen-branch statistical evidence ensemble for one updated pool.

    features_dir owns the primary library and current run; archive_features selects
    the explicit historical profile contracts, while compiled chooses the separate
    standard raw path when aggregation is required. Require matching raw/centered
    bank provenance and canonical axes. The archive route uses the independent
    registered moveset raw source instead of silently sharing its other 3K channel.

    Return evidence/scores.npz with FP64 row-normalized (400,600) scores. Also write
    named components, raw weighted scores and a receipt. Source parameters are only
    loaded, not refitted; missing features/heads, stale recipes, or invalid axes
    raise errors instead of importing a historical official score bank.
    The selected statistical_coefficients recipe supplies both sets of weights.
    """
    roles=load_pool(pool,features_dir);axes=roles.axes
    root=pool_directory(features_dir, pool)/'evidence'
    options=dict(features_dir=features_dir,archive_features=archive_features)
    recipe,coefficients=read_coefficients(statistical_coefficients)
    path=base_components(pool,compiled=compiled,statistical_coefficients=statistical_coefficients,**options)
    with np.load(path,allow_pickle=False) as saved:base={key:saved[key] for key in list(recipe['weights'])[:13]}
    human=_read(aggregate(pool,'human',**options),axes)
    meta={k:axes[k] for k in ('candidates','question_ids','num_games')}
    bank=pool_directory(features_dir, pool)/'banks/three_k'
    manifest=json.loads((bank/'manifest.json').read_text(encoding='utf8'))
    if manifest['game_keys']!=axes['game_keys'].tolist():
        raise ValueError('Evidence move bank identity differs')
    if archive_features:
        with closing(IndexedRelationBank('humansl_3k',roles.views,features_dir,archive_pool=pool)) as indexed:
            config,weights = indexed.reader.index.db.execute('SELECT config_sha256,weights_sha256 FROM extractors WHERE extractor_id=?',
                (indexed.reader.extractor_id,)).fetchone()
            source=dict(origin='historical_import',raw_source_keys=list(indexed.archive_sources))
        if manifest['source']!=source or manifest['weights_sha256']!=weights or manifest['config_sha256']!=config or manifest['policy_centered_config_sha256']!=config:
            raise ValueError('Evidence requires the matching historical joint raw and policy bank')
    else:
        if manifest['config_sha256']!=EXTRACTORS[reader_recipe('humansl_3k')[0]].config_sha256:
            raise ValueError('Evidence move bank recipe differs')
        if manifest.get('policy_centered_config_sha256')!=EXTRACTORS[reader_recipe('humansl_3k_policy_centered_fp32')[0]].config_sha256:
            raise ValueError('Evidence requires FP32 policy expectation')
    arrays={k:np.load(bank/f'{k}.npy',mmap_mode='r',allow_pickle=False) for k in ('features','centered','turns','bounds')}
    move_source = None
    if archive_features:
        from .evidence_moves import inputs
        arrays['features'], move_source = inputs(pool,features_dir,arrays['turns'],arrays['bounds'])
    checkpoint=asset(recipe['head_asset']);recipe['_checkpoint_path']=str(checkpoint)
    scores,components,receipt=statistical_ensemble.produce(base,human,arrays['features'],arrays['turns'],
        arrays['bounds'],arrays['centered'],axes,torch.load(checkpoint,map_location='cpu',weights_only=False),recipe)
    _save_arrays(root/'scores.npz',scores=statistical_ensemble.zscore(scores),raw_weighted_scores=scores,**meta)
    _save_arrays(root/'components.npz',**components,**meta)
    receipt.update(passed=True,pool=pool,inputs='verified historical features and SGFs' if archive_features else 'fresh indexed features and SGFs',
                   score_normalization='FP64 row-Z of the weighted nineteen-branch sum',historical_scores_used=False,
                   statistical_coefficients=coefficients)
    if move_source is not None:receipt['moveset_source']=move_source
    (root/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf8')
    return root/'scores.npz'


def main():
    """Run one explicit human, standard, board, base-component, or final evidence stage."""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pool',choices=('pub2','priv2'),required=True)
    parser.add_argument('--stage',choices=('human','standard','boards','base','score'),required=True)
    parser.add_argument('--features-dir',type=Path,default=FEATURES_DIR)
    parser.add_argument('--statistical-coefficients',choices=('submitted','retrained'),default='submitted')
    args=parser.parse_args()
    if args.stage in ('human','standard'):result=aggregate(args.pool,args.stage,features_dir=args.features_dir)
    elif args.stage=='boards':result=encode_boards(args.pool,features_dir=args.features_dir)
    else:
        run=base_components if args.stage=='base' else score
        result=run(args.pool,features_dir=args.features_dir,statistical_coefficients=args.statistical_coefficients)
    print(result,flush=True)


if __name__=='__main__':main()
