"""Read immutable source-training game aggregates from the authoritative feature index."""
import hashlib
import json
from pathlib import Path

import numpy as np

from .. import PROJECT_ROOT
from ..features.aggregate_archive_inputs import bind
from ..features.extract import FeatureReader
from ..features.game_aggregates import WIDTHS,FORMAT
from ..features.index import file_sha256
from ..features.register_archive import ro

POLICY='verified_frozen_feature_library'


class FrozenGameAggregateBank:
    def __init__(self,config,*,root=PROJECT_ROOT,data_policy=None):
        if data_policy!=POLICY:raise ValueError('Explicit verified frozen-library policy required')
        self.project=Path(root).resolve();self.root=self.project/'_features'
        path=Path(config)
        if not path.is_absolute():path=self.project/path
        self.bound=bind(path,project_root=self.project,features_dir=self.root)
        self.spec=self.bound['spec'];self.frame=self.bound['rows'];self.reader=None
        self.db=ro(self.root/'index.sqlite')
        try:
            self.db.execute('BEGIN')
            recipe=self.spec['recipe'];extractor=self.db.execute('SELECT * FROM extractors WHERE name=?',(recipe['name'],)).fetchone()
            if extractor is None or tuple(extractor)[2:]!=(recipe['profile'],recipe['weights_sha256'],self.bound['signature']):
                raise ValueError('Canonical frozen game aggregate extractor is not registered')
            self.eid=extractor['extractor_id']
            records=list(self.db.execute('''SELECT f.*,s.path,s.sha256,a.source_key,a.physical_game_id
                FROM features f JOIN shards s USING(shard_id)
                LEFT JOIN historical_view_axes a ON a.game_id=f.game_id AND a.color=f.color
                    AND a.extractor_id=f.extractor_id AND a.shard_id=f.shard_id AND a.row_start=f.row_start
                WHERE f.extractor_id=?''',(self.eid,)))
            required=list(zip(self.frame.primary_game_id,self.frame.color,strict=True))
            by_key={(r['game_id'],r['color']):dict(r) for r in records}
            if (len(records)!=len(required) or len(by_key)!=len(required) or set(by_key)!=set(required)
                    or any(r['n_rows']!=1 or r['source_key'] is None for r in records)):
                raise ValueError('Canonical aggregate coverage or game row unit differs')
            source_keys={r['source_key'] for r in records}
            if len(source_keys)!=1:raise ValueError('Source-training aggregates need one immutable import contract')
            self.source_key=next(iter(source_keys))
            source=self.db.execute('SELECT * FROM historical_sources WHERE source_key=?',(self.source_key,)).fetchone()
            if source is None or source['origin']!='historical_import' or source['acceptance_eligible']!=0:
                raise ValueError('Original historical feature provenance required')
            meta={k:json.loads(v) for k,v in json.loads(source['metadata_json']).items() if k!='import_signature'}
            if (meta.get('representation')!='game_aggregate' or meta.get('row_unit')!='game'
                    or meta.get('aggregate_format')!=FORMAT or meta.get('aggregate_dtype')!=self.spec['dtype']
                    or set(meta.get('available_blocks',[]))!=set(WIDTHS) or meta.get('import_complete') is not True
                    or meta.get('destination_dataset')!='training' or meta.get('destination_pool')!='train'
                    or meta.get('source_plan',{}).get('source_proofs')!=self.bound['source_proofs']):
                raise ValueError('Aggregate source representation, precision or canonical inputs differ')
            payloads=[json.loads(r[0]) for r in self.db.execute('SELECT payload_json FROM historical_roster_rows WHERE source_key=? ORDER BY archive_row',(self.source_key,))]
            if len(payloads)!=len(required):raise ValueError('Original aggregate roster axes are missing')
            for row,payload in zip(self.frame.itertuples(),payloads,strict=True):
                expected=(int(row.archive_row),int(row.row_id),int(row.primary_game_id),row.color,row.player_id,self.eid)
                if tuple(payload.get(k) for k in ('archive_row','raw_row_id','game_id','color','player_id','extractor_id'))!=expected:
                    raise ValueError('Original aggregate row order, owner or source identity differs')
            category='katago_humansl_3k' if self.spec['family']=='human' else 'katago_teacher'
            self.shards={r['path']:r['sha256'] for r in records}
            for name in self.shards:
                (self.root/name).resolve().relative_to(self.root/category/'training')
            self.views=required
            self.fingerprint=dict(config=self.bound['source_proofs'],recipe=recipe,signature=self.bound['signature'],
                source_key=self.source_key,source_metadata_sha256=hashlib.sha256(source['metadata_json'].encode()).hexdigest(),
                ordered_views_sha256=hashlib.sha256(json.dumps(required,separators=(',',':')).encode()).hexdigest(),
                shards=self.shards,views=len(required),players=int(self.frame.player_id.nunique()),dtype=self.spec['dtype'])
            self.reader=FeatureReader(recipe['name'],self.root,cache_shards=2,read_only=True,mmap_stored=True)
            self.reader.index.db.execute('BEGIN')
            observed=self.reader.index.db.execute('SELECT game_id,color,shard_id,row_start,n_rows FROM features WHERE extractor_id=?',(self.eid,)).fetchall()
            expected=[(r['game_id'],r['color'],r['shard_id'],r['row_start'],r['n_rows']) for r in records]
            if sorted(observed)!=sorted(expected):raise ValueError('Aggregate reader snapshot differs from verified source axes')
        except BaseException:self.close();raise

    def audit(self):
        for path,pin in self.bound['source_proofs'].items():
            if file_sha256(self.project/path)!=pin:raise ValueError('Canonical aggregate metadata changed')
        for name,pin in self.shards.items():
            if file_sha256(self.root/name)!=pin:raise ValueError('Frozen source aggregate shard SHA differs')
        return self.fingerprint

    def matrix(self,block):
        if block not in WIDTHS:raise ValueError('Unknown deterministic aggregate block')
        return AggregateMatrix(self,block)

    def close(self):
        if self.reader is not None:self.reader.close();self.reader=None
        self.db.close()

    def __enter__(self):return self
    def __exit__(self,*_):self.close()


class AggregateMatrix:
    def __init__(self,bank,block):self.bank=bank;self.block=block;self.shape=(len(bank.views),WIDTHS[block])
    def __len__(self):return self.shape[0]
    def __getitem__(self,item):
        if not isinstance(item,slice) or item.step not in (None,1):raise TypeError('Contiguous source-order slices required')
        start,stop,_=item.indices(len(self));parts=[]
        for lo in range(start,stop,256):
            values=self.bank.reader.get(self.bank.views[lo:min(stop,lo+256)],blocks=[self.block])
            for value in values:
                array=value[self.block]
                if array.shape!=(1,self.shape[1]) or array.dtype!=np.dtype(self.bank.spec['dtype']) or not np.isfinite(array).all():
                    raise ValueError('Frozen aggregate payload shape or precision differs')
                parts.append(array)
        return np.concatenate(parts,axis=0) if parts else np.empty((0,self.shape[1]),dtype=self.bank.spec['dtype'])
