"""Read canonical relation-training games from the verified frozen primary library."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .. import PROJECT_ROOT
from ..features.extract import FeatureReader
from ..features.index import FeatureIndex,file_sha256
from ..training.portability import checked_record,project_path
from ..training.relation_inputs import source_contract
from .relation import FeatureBank

POLICY='verified_frozen_feature_library'
RECIPES=dict(balanced_train='historical_human_raw_base',base_extra='historical_human_raw_additional',
    move_train='historical_human_raw_training_cutouts',wide_reference='historical_human_raw_wide_reference',
    deep_source='historical_human_raw_deep_source',reference_extra='historical_human_raw_reference_extra',
    role_extension='historical_human_raw_role_extension')


def _resolve(config,root,data_policy):
    if data_policy!=POLICY:raise ValueError('Relation bank requires the explicit verified frozen library policy')
    path=project_path(config,root=root);cfg=json.loads(path.read_bytes())
    if cfg.get('schema')!='relation-source-training.v1' or cfg.get('name') not in ('relation_main','relation_auxiliary'):
        raise ValueError('Canonical relation source-training config required')
    frame,counts,paths=source_contract(cfg,root)
    catalog_path=checked_record(cfg['raw_catalog'],root=root)
    catalog=pd.read_parquet(catalog_path).set_index('row_id').reindex(frame.raw_row_id)
    if catalog.index.has_duplicates or catalog[['sgf_sha256_v11','player_id','color','hd']].isna().any(axis=None):
        raise ValueError('Raw source catalog identities are missing or duplicated')
    for name in ('player_id','color','hd'):
        if not np.array_equal(frame[name],catalog[name]):raise ValueError('Relation raw source identity differs: '+name)
    if not frame.source.isin(RECIPES).all():raise ValueError('Unknown relation source recipe')
    primary=project_path('_features/index.sqlite',root=root);sources={};extractors={};lookup={}
    with FeatureIndex(primary,read_only=True) as index:
        names=sorted({RECIPES[s] for s in frame.source});marks=','.join('?' for _ in names)
        rows=index.db.execute(f'''SELECT g.sgf_sha256,f.color,e.name,f.game_id,f.n_rows,f.row_start,
            s.path,s.sha256,e.extractor_id,a.source_key,m.player_id
            FROM features f JOIN games g USING(game_id) JOIN extractors e USING(extractor_id)
            JOIN shards s USING(shard_id) JOIN historical_view_axes a
                ON a.game_id=f.game_id AND a.color=f.color AND a.extractor_id=f.extractor_id
                AND a.shard_id=f.shard_id AND a.row_start=f.row_start AND a.n_rows=f.n_rows
            JOIN memberships m ON m.game_id=f.game_id AND m.color=f.color
            WHERE e.name IN ({marks}) AND m.dataset='training' AND m.pool='train' AND m.role='train' ''',names)
        for row in rows:
            key=row[:3]
            if key in lookup and lookup[key]!=row:raise ValueError('Ambiguous frozen relation game/recipe/owner identity')
            lookup[key]=row
        ordered=[];missing=[]
        for offset,(r,c) in enumerate(zip(frame.itertuples(),catalog.itertuples(),strict=True)):
            row=lookup.get((c.sgf_sha256_v11,r.color,RECIPES[r.source]))
            if row is None:missing.append(offset);continue
            if row[4]!=r.n_moves or row[10]!=r.player_id:raise ValueError('Frozen relation owner or move count differs')
            if row[9] not in sources:
                value=index.db.execute('SELECT source_sha256,metadata_json,origin,acceptance_eligible FROM historical_sources WHERE source_key=?',(row[9],)).fetchone()
                if value is None or value[2]!='historical_import' or value[3]!=0:
                    raise ValueError('Frozen relation source must retain its historical origin')
                sources[row[9]]=dict(source_sha256=value[0],metadata_sha256=hashlib.sha256(value[1].encode()).hexdigest(),
                    origin=value[2],fresh_acceptance_eligible=False)
            if row[2] not in extractors:
                value=index.db.execute('SELECT profile,weights_sha256,config_sha256 FROM extractors WHERE extractor_id=?',(row[8],)).fetchone()
                extractors[row[2]]=dict(zip(('profile','weights_sha256','config_sha256'),value))
            ordered.append(row)
    shards={r[6]:r[7] for r in ordered}
    for reference in shards:project_path(reference,root=root,base=root/'_features')
    paths=dict(paths,config=path,raw_catalog=catalog_path)
    for reference in ('tools/modeling/frozen_relation_source_bank.py','tools/modeling/relation.py','tools/training/relation_inputs.py',
            'tools/features/extract.py','tools/features/index.py','tools/features/shard_arrays.py'):
        paths[reference]=project_path(reference,root=root)
    producer=json.loads(paths['producer_config'].read_bytes())
    for name,record in producer['inputs'].items():paths['producer_input_'+name]=checked_record(record,root=root)
    pins={p.relative_to(root).as_posix():file_sha256(p) for p in paths.values()}
    pins['ordered_primary_views_sha256']=hashlib.sha256(json.dumps(ordered,separators=(',',':')).encode()).hexdigest()
    pins['primary_shards_sha256']=hashlib.sha256(json.dumps(sorted(shards.items()),separators=(',',':')).encode()).hexdigest()
    pins['historical_sources_sha256']=hashlib.sha256(json.dumps(sources,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    summary=dict(name=cfg['name'],ready=not missing,data_policy=POLICY,counts=counts,indexed_views=len(ordered),
        missing_views=len(missing),first_missing_contract_rows=missing[:8],shards=len(shards),input_dtype='float16',
        source_order='canonical contract key/game_slot order',historical_parameters_loaded=False,
        fresh_sgf_extraction=False,primary_index_written=False,feature_disk_cache_bytes=0,neural_values_read=False)
    return summary,frame,ordered,shards,sources,extractors,pins


def preflight(config,*,data_policy,root=PROJECT_ROOT):
    return _resolve(config,Path(root).resolve(),data_policy)[0]


class FrozenRelationSourceBank(FeatureBank):
    """Use the original per-game normalizer and pack formulas without external feature banks."""
    def __init__(self,config,*,data_policy,root=PROJECT_ROOT,reader=None):
        self.root=Path(root).resolve();self.readers={};self.checked={};self.checkpoint_pool=None
        (self.summary,self.frame,self.rows,self.shards,self.sources,self.extractors,self.pins)=_resolve(config,self.root,data_policy)
        if not self.summary['ready']:raise LookupError('Frozen relation coverage incomplete: '+json.dumps(self.summary))
        self.keys=self.frame.key.tolist();self.records=dict(zip(self.keys,self.rows,strict=True))
        self.meta=self.frame.set_index('key');self.acceptance_eligible=False
        self.input_manifests=[dict(teacher='humansl3k',profile='3k',representation='raw',data_policy=POLICY)]
        try:
            reader_class=FeatureReader;options={}
            if reader is not None:
                if (set(reader)!={'mode','checkpoint_budget_bytes','checkpoint_interval_bytes'}
                        or reader['mode']!='ram_deflate_checkpoints'
                        or any(type(reader[k]) is not int or reader[k]<=0 for k in ('checkpoint_budget_bytes','checkpoint_interval_bytes'))):
                    raise ValueError('Explicit bounded RAM feature reader settings required')
                import psutil
                from ..features.seekable_arrays import CheckpointPool,SeekableFeatureReader
                if psutil.virtual_memory().available<reader['checkpoint_budget_bytes']+4*2**30:
                    raise MemoryError('Keep four GiB available beyond relation feature checkpoints')
                self.checkpoint_pool=CheckpointPool(reader['checkpoint_budget_bytes'],reader['checkpoint_interval_bytes'])
                reader_class=SeekableFeatureReader;options['checkpoint_pool']=self.checkpoint_pool
                path=project_path('tools/features/seekable_arrays.py',root=self.root)
                self.pins[path.relative_to(self.root).as_posix()]=file_sha256(path)
                self.pins['reader_settings_sha256']=hashlib.sha256(json.dumps(reader,sort_keys=True).encode()).hexdigest()
            for recipe in self.extractors:
                self.readers[recipe]=reader_class(recipe,self.root/'_features',read_only=True,cache_shards=2,mmap_stored=True,**options)
        except BaseException:self.close();raise

    def _verify_shard(self,path):
        target=project_path(path,root=self.root,base=self.root/'_features');stat=target.stat()
        version=(stat.st_size,stat.st_mtime_ns,self.shards[path])
        if self.checked.get(path)!=version:
            if file_sha256(target)!=self.shards[path]:raise ValueError('Frozen relation shard checksum differs: '+path)
            self.checked[path]=version

    def audit(self):
        for path in self.shards:self._verify_shard(path)
        return dict(self.summary,passed=True,input_pins=self.pins,sources=self.sources,extractors=self.extractors)

    def game(self,key):
        key=str(key);row=self.records[key];source=self.meta.loc[key];self._verify_shard(row[6])
        reader=self.readers[row[2]];reader.index.db.execute('BEGIN')
        try:
            current=reader.index.db.execute('''SELECT f.n_rows,f.row_start,s.path,s.sha256 FROM features f
                JOIN shards s USING(shard_id) WHERE f.game_id=? AND f.color=? AND f.extractor_id=?''',
                (row[3],row[1],row[8])).fetchone()
            if current!=tuple(row[i] for i in (4,5,6,7)):raise ValueError('Frozen relation indexed location changed')
            value=reader.get([(row[3],row[1])],['board_mean384','played384'])[0]
        finally:reader.index.db.rollback()
        turns=value['turns'];halves=[value[n] for n in ('board_mean384','played384')]
        if (turns.dtype!=np.dtype('<i4') or turns.shape!=(source.n_moves,)
                or hashlib.sha256(turns.tobytes()).hexdigest()!=source.ply_sha256):
            raise ValueError('Frozen relation turn order differs from regenerated raw SGF')
        if any(v.dtype!=np.float16 or v.shape!=(len(turns),384) or not np.isfinite(v).all() for v in halves):
            raise ValueError('Frozen relation raw FP16 blocks differ')
        self.summary['neural_values_read']=True
        return np.concatenate(halves,axis=1),turns,row[1]

    def close(self):
        for reader in self.readers.values():reader.close()
        self.readers.clear()
        if self.checkpoint_pool is not None:self.checkpoint_pool.clear()

    def __enter__(self):return self
    def __exit__(self,*args):self.close()
