"""Bind Deep50 CUDA training to verified primary-index features from raw SGFs."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

from filelock import FileLock
import numpy as np

from .. import PROJECT_ROOT
from ..features.index import FeatureIndex, file_sha256
from ..features.katago import HumanSLNet
from ..features.recipes import EXTRACTORS
from ..storage import require_capacity
from . import cnn_normalizer_bank, cnn_source_axes, normalizer_workflow
from .asset_registries import RAW_POLICY, read_records, registry_path
from .portability import checked_record, project_path
from .raw_standard_intake import _registered, roster_union

ASSET = 'temporal_deep50'
NORMALIZER = 'human_normalizer'
RECIPE = 'humansl_3k'
WORKSPACE = f'_features/recovery/rosters/raw_cnn/{ASSET}'
SELECTOR = 'models/training/deep_sequence_roster.json'
CONFIG = 'models/training/temporal_deep50_gpu.json'


def _order(layout, settings):
    train = layout['training']
    batch = settings['training']['batch_size']
    epochs = settings['training']['epochs']
    seed = settings['inputs']['schedule']['order_seed']
    steps = len(train)//batch
    if (len(train),len(layout['holdout']),int(layout['bounds'][-1]),steps*epochs) != (96229,4000,11153147,36075):
        raise ValueError('Deep50 original source roster or full CUDA schedule differs')
    rng = np.random.default_rng(seed)
    draws = np.stack([rng.permutation(train)[:steps*batch].reshape(steps,batch) for _ in range(epochs)])
    return dict(shape=list(draws.shape),sha256=hashlib.sha256(draws.tobytes()).hexdigest(),
        dropped_each_epoch=len(train)-steps*batch)


def prepare(*, execute=False, root=PROJECT_ROOT):
    """Verify the SGF roster and emit training metadata only when feature coverage is complete."""
    root = Path(root).resolve()
    fit_settings = normalizer_workflow.prepare_sources(execute=execute,root=root)
    if isinstance(fit_settings,dict):
        return dict(asset=ASSET,ready=False,source_binding=fit_settings,extraction_started=False)
    selector = project_path(SELECTOR,root=root)
    binding = json.loads(fit_settings.read_bytes())['source_binding']
    source = dict(family='deep_player_extension',binding=binding,
        config=dict(path=SELECTOR,sha256=file_sha256(selector)))
    frame,layout,proof = cnn_source_axes.load(source,root=root)
    if not proof['source_selection_rebuilt'] or not proof['raw_sgfs_verified']:
        raise ValueError('Deep50 requires an independently regenerated raw-SGF roster')
    recipe = project_path(CONFIG,root=root)
    settings = json.loads(recipe.read_bytes())
    schedule = _order(layout,settings)
    _, normalizers = cnn_normalizer_bank.bound_frames(binding,root=root)
    norm = normalizers[NORMALIZER]
    required = roster_union(frame,norm)
    if len(required) != len(frame) or len(norm) != 50000:
        raise ValueError('HumanSL normalizer must fit the original 50,000 Deep50 base training games')
    primary = project_path('_features/index.sqlite',root=root)
    with FeatureIndex(primary,read_only=True) as index:
        registered,_ = _registered(index,required)
    coverage = cnn_normalizer_bank.preflight(required,NORMALIZER,root=root)
    spec = EXTRACTORS[RECIPE]
    signed = json.loads(project_path('models/training/temporal_deep50_data.json',root=root).read_bytes())['extractor']
    if (checked_record(signed['checkpoint'],root=root)!=spec.checkpoint().resolve()
            or (signed['name'],signed['config_sha256'],signed['forward_precision'],signed['encoder'])
            != (spec.name,spec.config_sha256,spec.precision,spec.encoder)):
        raise ValueError('Deep50 upstream checkpoint or extraction recipe differs from its declared contract')
    bytes_by_dtype = dict(float16=2,float32=4)
    bytes_per_position = 4 + sum(HumanSLNet.blocks[block]*bytes_by_dtype[dtype] for block,dtype in spec.storage.items())
    remaining = coverage['missing_positions']*bytes_per_position
    report = dict(asset=ASSET,ready=coverage['ready'],views=len(frame),train_views=len(layout['training']),
        holdout_views=len(layout['holdout']),indexed_memberships=len(registered),normalizer_fit_views=len(norm),
        source_order=schedule,coverage=coverage,features_and_turn_bytes_uncompressed=remaining,
        free_bytes=shutil.disk_usage(root).free,extraction_started=False,training_started=False,
        source_selection_rebuilt=True,raw_sgfs_verified=True,config_sha256=file_sha256(recipe),
        extractor_checkpoint=signed['checkpoint'],extractor_config_sha256=spec.config_sha256,
        raw_normalizer_registered=NORMALIZER in read_records(registry_path(RAW_POLICY,root=root)),
        training_config=f'{WORKSPACE}/training.json')
    if not execute:
        return report
    if not report['ready']:
        raise LookupError('Deep50 raw-SGF training features are incomplete: '+json.dumps(coverage,sort_keys=True))
    from ..modeling.fresh_source_bank import SCHEMA
    output = project_path(WORKSPACE,root=root,must_exist=False)
    manifest = dict(schema=SCHEMA,data_origin='raw_sgf_project',complete=True,feature_profile='three_k',
        index='_features/index.sqlite',normalizer_asset=NORMALIZER,source=source)
    settings['inputs'] = dict(bank_manifest='source_bank.json',normalization=dict(asset=NORMALIZER),
        schedule=settings['inputs']['schedule'])
    settings['full_roster_verified'] = True
    documents = {'source_bank.json':manifest,'training.json':settings}
    require_capacity(root/'_features',4*2**20)
    output.parent.mkdir(parents=True,exist_ok=True)
    with FileLock(str(output)+'.lock',timeout=0):
        if output.exists():
            if any(json.loads((output/name).read_bytes()) != value for name,value in documents.items()):
                raise ValueError('Existing raw Deep50 metadata differs from its verified source')
        else:
            pending = output.with_suffix('.pending')
            pending.mkdir()
            for name,value in documents.items():
                (pending/name).write_text(json.dumps(value,indent=2)+'\n',encoding='utf8',newline='\n')
            pending.rename(output)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute',action='store_true',help='Write metadata for complete fresh features only')
    args=parser.parse_args()
    print(json.dumps(prepare(execute=args.execute),indent=2))


if __name__=='__main__':
    main()
