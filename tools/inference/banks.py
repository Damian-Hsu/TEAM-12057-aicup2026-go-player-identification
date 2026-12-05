"""Build mmap views of this run's indexed arrays for selected distribution producers."""
from contextlib import ExitStack, closing
import os
import json
import numpy as np
import pandas as pd

from .. import FEATURES_DIR,MODELS_DIR
from ..features import FeatureReader
from ..features.blocks import logp_fp16
from ..features.katago import parse_moves,own_turns
from ..features.recipes import EXTRACTORS
from ..features.official_raw import reader_recipe
from ..modeling.assets import asset
from ..modeling.indexed_bank import IndexedRelationBank
from ..progress import track
from .frozen_policy9d import FrozenOfficialPolicy9D
from .workspace import pool_directory
from .pools import load_pool,game_sgfs
from ..storage import require_capacity


def prepare_metadata(pool,*,features_dir=FEATURES_DIR):
    """Write a metadata-only producer registry from an updated pool's real roles/SGFs.

    Require (600, 10) references. Return the run-local banks/pool_registry.json Path,
    reusing an existing registry. Writes canonical counts/bounds, role parquet files
    and array-view metadata, but no neural feature bank. Only metadata-capable
    producers can consume this registry until export installs real arrays.
    """
    roles=load_pool(pool,features_dir);axes=roles.axes
    if axes['reference_rows'].shape!=(600,10):raise ValueError('Metadata requires a complete pool of 600 candidates with 10 references each')
    root=pool_directory(features_dir, pool)/'banks';root.mkdir(parents=True,exist_ok=True)
    registry=root/'pool_registry.json'
    if registry.exists():return registry
    sgfs=game_sgfs(pool,features_dir)
    reader=FeatureReader('humansl_3k',features_dir)
    try:counts=np.array([n for _,_,n in reader.index.locate(reader.extractor_id,roles.views)],np.int64)
    finally:reader.close()
    bounds=np.r_[0,counts.cumsum()]
    from .neural import _save_arrays
    _save_arrays(root/'inference_inputs.npz',**axes,counts=counts,starts=bounds[:-1],offsets=bounds,bounds=bounds)
    folder=root/'three_k';folder.mkdir(exist_ok=True)
    pd.DataFrame(dict(game_key=axes['game_keys'],color=axes['game_color'],
        shard=[str(folder/'shards/bank0000.npz')]*len(counts),start=bounds[:-1],stop=bounds[1:])).set_index('game_key').to_parquet(folder/'bound_axes.parquet')
    candidate_of={int(g):(str(c),i,j) for i,(c,group) in enumerate(zip(axes['candidates'],axes['reference_rows'])) for j,g in enumerate(group)}
    query_of={int(g):(str(q),i,j) for i,(q,group) in enumerate(zip(axes['question_ids'],axes['question_game_rows'])) for j,g in enumerate(group) if g>=0}
    rows=[]
    for i,(key,color,sgf) in enumerate(zip(axes['game_keys'],axes['game_color'],sgfs)):
        axis,index,slot=candidate_of[i] if i<6000 else query_of[i]
        rows.append(dict(game_key=key,role='reference' if i<6000 else 'query',axis_id=axis,axis_index=index,slot=slot,
                         color=color,sgf_content=sgf))
    frame=pd.DataFrame(rows)
    frame.iloc[:6000].to_parquet(root/'candidate_games.parquet',index=False)
    frame.iloc[6000:].to_parquet(root/'query_games.parquet',index=False)
    (root/'array_views.json').write_text(json.dumps(dict(views={}),indent=2)+'\n',encoding='utf8')
    data=dict(pool_name=pool,tag_name=pool,canonical_reference_first=True,metadata_only=True)
    data.update(json.loads((MODELS_DIR/'ensemble/pool_policies.json').read_text(encoding='utf8'))[pool])
    data['paths']=dict(bound_axes_parquet=str(folder/'bound_axes.parquet'),inference_inputs_npz=str(root/'inference_inputs.npz'),
        candidate_games_parquet=str(root/'candidate_games.parquet'),query_games_parquet=str(root/'query_games.parquet'),
        array_views_json=str(root/'array_views.json'),paired256_pool_dir=str(root/'paired'),f9d_pool_dir=str(root/'nine_d'),
        hpo_logits_dir=str(root/'hpo_logits'),relation_auxiliary_norm_npz=str(asset('relation_auxiliary_normalizer')),
        out_scratch_root=str(root/'scratch'))
    registry.write_text(json.dumps(data,indent=2)+'\n',encoding='utf8')
    return registry


def export(pool, *, extractors=('humansl_3k',), features_dir=FEATURES_DIR, nine_d_source='indexed',
           archive_features=False):
    """Materialize selected-producer arrays from this pool's indexed feature recipes.

    extractors selects profile banks. archive_features permits only official
    HumanSL 3K/9D contracts; nine_d_source can explicitly request registered_archive
    only when humansl_9d is selected. Return the completed pool_registry.json Path.

    Validates canonical 600 x 10 reference axes and budgets missing arrays before writing NPY and
    registry metadata. Same-run raw aliases are linked only after every indexed
    view's values are checked; centered/policy channels remain recipe-specific.
    Primary shards are read only. Invalid source selection, missing blocks, unequal
    values or insufficient capacity fail without manufacturing policy scalars.
    """
    if nine_d_source not in ('indexed', 'registered_archive') or (
            nine_d_source == 'registered_archive' and 'humansl_9d' not in extractors):
        raise ValueError('Choose indexed, or request humansl_9d with registered_archive')
    if archive_features and set(extractors) - {'humansl_3k', 'humansl_9d'}:
        raise ValueError('The frozen export supports the official HumanSL banks')
    roles = load_pool(pool, features_dir)
    sources = {}
    with ExitStack() as stack:
        if archive_features and 'humansl_3k' in extractors:
            sources['humansl_3k'] = stack.enter_context(closing(IndexedRelationBank(
                'humansl_3k', roles.views, features_dir, archive_pool=pool)))
        if 'humansl_9d' in extractors and (archive_features or nine_d_source == 'registered_archive'):
            sources['humansl_9d'] = stack.enter_context(FrozenOfficialPolicy9D(pool, features_dir))
        return _export(pool, extractors, features_dir, roles, sources)


def _export(pool, extractors, features_dir, roles, sources):
    axes=roles.axes
    if axes['reference_rows'].shape!=(600,10):raise ValueError('Selected producers require a complete pool of 600 candidates with 10 references each')
    root=pool_directory(features_dir, pool)/'banks';root.mkdir(parents=True,exist_ok=True)
    # Budget every missing bank before writing the first one, so a partial
    # export cannot consume the capacity reserved for original feature shards.
    needed=0
    labels={'humansl_3k':'three_k','humansl_9d':'nine_d','katago_standard_hd':'standard'}
    for name in extractors:
        if (root/labels[name]/'manifest.json').exists():continue
        if name=='humansl_9d' and name in sources:
            positions=sum(n for _,_,n in sources[name].locate(roles.views))
        elif name=='humansl_3k' and name in sources:
            positions=sum(n for _,_,n in sources[name].locations)
        else:
            reader=FeatureReader(name,features_dir,cache_shards=1)
            try:positions=sum(n for _,_,n in reader.index.locate(reader.extractor_id,roles.views))
            finally:reader.close()
        storage=EXTRACTORS[name].storage
        per_position=768*np.dtype(storage['board_mean384']).itemsize+4+2
        shared=root.parent/'cpu_paired_input'/('features3.npy' if name=='humansl_3k' else 'features9.npy')
        if name in ('humansl_3k','humansl_9d') and shared.is_file():
            per_position-=768*np.dtype(storage['board_mean384']).itemsize
        if 'policy_centered384' in storage:
            per_position+=384*np.dtype(storage['policy_centered384']).itemsize+2
            if name=='humansl_9d':per_position+=5*4
        needed+=positions*per_position+(len(roles.views)+1)*8+1024**2
    require_capacity(root,needed)
    sgfs=game_sgfs(pool,features_dir)
    views={};paths={};metadata={};counts3=None
    for extractor in extractors:
        label=labels[extractor];out=root/label;out.mkdir(exist_ok=True)
        receipt_path=out/'manifest.json'
        frozen=extractor in sources
        reader=sources[extractor] if frozen else FeatureReader(extractor,features_dir,cache_shards=2)
        try:
            source='this-run indexed features'
            if frozen and extractor=='humansl_9d':
                locations=reader.locate(roles.views)
                pins=reader.identity
                identity=pins['raw_config_sha256'],pins['weights_sha256']
                centered_contract=pins['policy_config_sha256']
                source=dict(origin='historical_import',raw_source_key=pins['raw_source_key'],
                            policy_source_key=pins['policy_source_key'])
            elif frozen:
                locations=reader.locations
                index=reader.reader
                identity=index.index.db.execute('SELECT config_sha256,weights_sha256 FROM extractors WHERE extractor_id=?',
                                                (index.extractor_id,)).fetchone()
                centered_contract=identity[0]
                source=dict(origin='historical_import', raw_source_keys=reader.archive_sources)
            else:
                locations=list(reader.index.locate(reader.extractor_id,roles.views))
                identity=reader.index.db.execute('SELECT config_sha256,weights_sha256 FROM extractors WHERE extractor_id=?',(reader.extractor_id,)).fetchone()
                if identity[0]!=EXTRACTORS[reader_recipe(extractor)[0]].config_sha256:
                    raise ValueError('Extractor replay/precision contract changed')
                centered_contract=(EXTRACTORS[reader_recipe(extractor+'_policy_centered_fp32')[0]].config_sha256
                                   if extractor in ('humansl_3k','humansl_9d') else None)
            counts=np.array([n for _,_,n in locations],np.int64);bounds=np.r_[0,counts.cumsum()]
            complete=False
            if receipt_path.exists():
                saved=json.loads(receipt_path.read_text(encoding='utf8'))
                complete=(saved['config_sha256']==identity[0] and saved['weights_sha256']==identity[1]
                          and saved['game_keys']==axes['game_keys'].tolist() and saved.get('source')==source)
                if not complete:raise ValueError('Stale exported bank: '+str(out))
            storage=EXTRACTORS[extractor].storage
            if complete and saved.get('policy_centered_config_sha256')!=centered_contract:
                raise ValueError('Bank has stale policy expectation precision; preserve and isolate it: '+str(out))
            dtype=np.dtype(storage['board_mean384']);n=int(bounds[-1])
            specs={'features':((n,768),dtype),'turns':((n,),np.int32),'indices':((n,),np.int16)}
            if 'policy_centered384' in storage:
                specs.update(centered=((n,384),np.dtype(storage['policy_centered384'])),
                             logp=((n,),np.float16))
                if extractor=='humansl_9d':specs['scalars']=((n,5),np.float32)
            if not complete:
                shared=root.parent/'cpu_paired_input'/('features3.npy' if extractor=='humansl_3k' else 'features9.npy')
                reuse=extractor in ('humansl_3k','humansl_9d') and shared.is_file()
                shared_raw=np.load(shared,mmap_mode='r') if reuse else None
                if reuse and (shared_raw.shape!=(n,768) or shared_raw.dtype!=dtype):
                    raise ValueError('Shared raw bank shape or precision differs')
                arrays={k:np.lib.format.open_memmap(out/(k+'.tmp'),mode='w+',dtype=t,shape=shape)
                        for k,(shape,t) in specs.items() if not (reuse and k=='features')}
                try:
                    order = sorted(range(len(locations)),key=lambda j:(locations[j][0],locations[j][1]))
                    for i in track(order,desc=f'{pool} loading {label} bank',unit='game'):
                        x=reader.get([roles.views[i]])[0];lo,hi=bounds[i:i+2]
                        turns=x['turns'];own=np.asarray(own_turns(sgfs[i],roles.views[i][1]),np.int32)
                        if extractor!='katago_standard_hd' and not np.array_equal(turns,own):
                            raise ValueError('Incomplete chronological target-player feature sequence')
                        if extractor=='katago_standard_hd' and not np.isin(turns,own).all():
                            raise ValueError('Handicap-aware bank contains a move by the wrong player')
                        raw=np.concatenate((x['board_mean384'],x['played384']),axis=1)
                        if reuse:np.testing.assert_array_equal(shared_raw[lo:hi],raw)
                        else:arrays['features'][lo:hi]=raw
                        arrays['turns'][lo:hi]=turns
                        moves=parse_moves(sgfs[i]);arrays['indices'][lo:hi]=[moves[int(t)][1] for t in turns]
                        if 'centered' in arrays:
                            arrays['centered'][lo:hi]=x['policy_centered384']
                            if 'scalars' in arrays:arrays['scalars'][lo:hi]=x['scalars5']
                            arrays['logp'][lo:hi]=logp_fp16(x)
                    for x in arrays.values():x.flush();x._mmap.close()
                finally:
                    for x in arrays.values():
                        handle=getattr(x,'_mmap',None)
                        if handle is not None and not handle.closed:handle.close()
                if reuse:
                    shared_raw._mmap.close()
                    os.link(shared,out/'features.npy')
                for k in arrays:(out/(k+'.tmp')).replace(out/(k+'.npy'))
                np.save(out/'bounds.npy',bounds)
                receipt=dict(extractor=extractor,config_sha256=identity[0],weights_sha256=identity[1],
                             policy_centered_config_sha256=centered_contract,
                             exported_arrays=sorted(specs),
                             game_keys=axes['game_keys'].tolist(),moves=n,source=source)
                receipt_path.write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf8')
            fields=dict(feats={'npy':str(out/'features.npy')},turns={'npy':str(out/'turns.npy')},
                        indices={'npy':str(out/'indices.npy')},key={'values':axes['game_keys'].tolist()},
                        offsets={'npy':str(out/'bounds.npy')})
            if 'centered' in specs:
                fields['centered']={'npy':str(out/'centered.npy')};fields['logp']={'npy':str(out/'logp.npy')}
                if 'scalars' in specs:
                    # All original 9D policy statistics, including logp, retain FP32.
                    for j,name in enumerate(('logp','entropy','maxp','win','score')):
                        fields[name]={'npy':str(out/'scalars.npy'),'column':j}
            shard=out/'shards/bank0000.npz'
            (out/'shards').mkdir(exist_ok=True);views[str(shard)]=fields
            table=pd.DataFrame(dict(game_key=axes['game_keys'],color=axes['game_color'],
                                    shard=[str(shard)]*len(counts),start=bounds[:-1],stop=bounds[1:])).set_index('game_key')
            table.to_parquet(out/'bound_axes.parquet');paths[label]=out;metadata[label]=table
            index=pd.DataFrame(dict(ordered_game_index=np.arange(len(counts)),key=axes['game_keys'],color=axes['game_color'],
                                    role=['reference']*6000+['query']*(len(counts)-6000),
                                    shard=['shards/bank0000.npz']*len(counts),shard_offset_start=bounds[:-1],
                                    shard_offset_stop_exclusive=bounds[1:],packed_offset_start=bounds[:-1],
                                    packed_offset_stop_exclusive=bounds[1:],own_move_length=counts))
            index.to_csv(out/'game_index.csv',index=False)
            if label=='three_k':counts3=counts
            if label=='nine_d':
                fused={k:v for k,v in fields.items() if k in ('key','offsets','turns','indices')}
                for name in ('centered','logp','entropy','maxp','win','score'):fused[name+'_9d']=fields[name]
                folder=out/'fused_9D_v1';folder.mkdir(exist_ok=True);views[str(folder/'bank0000.npz')]=fused
        finally:
            if not frozen:reader.close()
    # Preserve previously exported bank views when another teacher becomes ready.
    mapping=root/'array_views.json'
    if mapping.exists():
        old=json.loads(mapping.read_text(encoding='utf8'))['views'];old.update(views);views=old
    mapping.write_text(json.dumps(dict(views=views),indent=2)+'\n',encoding='utf8')
    if counts3 is None:
        p=root/'three_k/bounds.npy'
        if not p.exists():raise ValueError('Export the three_k bank first')
        counts3=np.diff(np.load(p,allow_pickle=False))
    packed=np.r_[0,counts3.cumsum()]
    np.savez(root/'inference_inputs.npz',**axes,counts=counts3,starts=packed[:-1],offsets=packed,bounds=packed)
    rows=[]
    candidate_of={int(g):(str(c),i,j) for i,(c,group) in enumerate(zip(axes['candidates'],axes['reference_rows'])) for j,g in enumerate(group)}
    query_of={int(g):(str(q),i,j) for i,(q,group) in enumerate(zip(axes['question_ids'],axes['question_game_rows'])) for j,g in enumerate(group) if g>=0}
    for i,(key,color,sgf) in enumerate(zip(axes['game_keys'],axes['game_color'],sgfs)):
        axis,index,slot=(candidate_of[i] if i<6000 else query_of[i])
        rows.append(dict(game_key=key,role='reference' if i<6000 else 'query',axis_id=axis,axis_index=index,slot=slot,
                         color=color,sgf_content=sgf))
    frame=pd.DataFrame(rows);frame.iloc[:6000].to_parquet(root/'candidate_games.parquet',index=False)
    frame.iloc[6000:].to_parquet(root/'query_games.parquet',index=False)
    registry=root/'pool_registry.json'
    data=json.loads(registry.read_text(encoding='utf8')) if registry.exists() else dict(pool_name=pool,tag_name=pool,canonical_reference_first=True)
    policies=json.loads((MODELS_DIR/'ensemble/pool_policies.json').read_text(encoding='utf8'))
    data.update(policies[pool])
    data['metadata_only']=False
    p=data.setdefault('paths',{})
    p.update(bound_axes_parquet=str(root/'three_k/bound_axes.parquet'),inference_inputs_npz=str(root/'inference_inputs.npz'),
             candidate_games_parquet=str(root/'candidate_games.parquet'),query_games_parquet=str(root/'query_games.parquet'),
             array_views_json=str(mapping),paired256_pool_dir=str(root/'paired'),f9d_pool_dir=str(root/'nine_d'),
             hpo_logits_dir=str(root/'hpo_logits'),relation_auxiliary_norm_npz=str(asset('relation_auxiliary_normalizer')),
             out_scratch_root=str(root/'scratch'))
    p.pop('hs50_norm_npz',None)
    (root/'paired').mkdir(exist_ok=True);(root/'hpo_logits').mkdir(exist_ok=True)
    pd.read_csv(root/'three_k/game_index.csv').to_csv(root/'paired/game_index.csv',index=False)
    registry.write_text(json.dumps(data,indent=2)+'\n',encoding='utf8')
    return registry


def bind_logits(pool, *, features_dir=FEATURES_DIR):
    """Expose available current-run paired/tuned logits as aligned NPY views.

    Return a mapping of functional model names to materialized paths and source
    NPZ SHAs. Check canonical game/color axes and preserve each profile's logits;
    missing source files are skipped here, leaving required-producer checks to
    their caller. Writes only the run's paired index, NPY logit copies and
    logit_views.json; it does not enroll or train a new candidate classifier.
    """
    from ..modeling.temporal_cnn import file_sha256
    roles=load_pool(pool,features_dir);parent=pool_directory(features_dir, pool)
    root=parent/'banks';records={}
    # Logit-only producers do not require policy-centered move banks.
    # Derive their genuine role index directly from the canonical official pool.
    folder=root/'paired';folder.mkdir(parents=True,exist_ok=True)
    index_path=folder/'game_index.csv'
    index=pd.DataFrame(dict(key=roles.axes['game_keys'],color=roles.axes['game_color']))
    if index_path.exists():
        prior_index=pd.read_csv(index_path,dtype={'key':str,'color':str})
        for key in ('key','color'):np.testing.assert_array_equal(prior_index[key],index[key])
    else:index.to_csv(index_path,index=False)
    recipes={'paired_same_profile':root/'paired/3k3k_game_logits.npy',
             'paired_cross_profile':root/'paired/3k9d_game_logits.npy',
             'temporal_tuned_a':root/'hpo_logits/temporal_tuned_a_game_logits.npy',
             'temporal_tuned_b':root/'hpo_logits/temporal_tuned_b_game_logits.npy'}
    state_file=root/'logit_views.json'
    prior=json.loads(state_file.read_text(encoding='utf8')) if state_file.exists() else {}
    for name,target in recipes.items():
        source=parent/f'{name}.npz'
        if not source.exists():continue
        signature=file_sha256(source)
        with np.load(source,allow_pickle=False) as arrays:
            np.testing.assert_array_equal(arrays['game_keys'],roles.axes['game_keys'])
            np.testing.assert_array_equal(arrays['game_color'],roles.axes['game_color'])
            if not target.exists() or prior.get(name,{}).get('source_sha256')!=signature:
                target.parent.mkdir(parents=True,exist_ok=True)
                temporary=target.with_suffix('.tmp')
                with temporary.open('wb') as handle:np.save(handle,arrays['game_logits'])
                temporary.replace(target)
        records[name]=dict(path=str(target),source_sha256=signature)
    state_file.write_text(json.dumps(records,indent=2)+'\n',encoding='utf8')
    return records
