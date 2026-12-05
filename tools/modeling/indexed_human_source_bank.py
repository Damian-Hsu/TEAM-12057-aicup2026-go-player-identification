"""Stream archived HumanSL sequences through the primary index for explicit controls."""
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd

from .. import PROJECT_ROOT
from ..features.extract import FeatureReader
from ..training.portability import checked_record,project_path
from .temporal_cnn import ExternalFeatureBank,file_sha256,load_normalization


class IndexedHumanSourceBank(ExternalFeatureBank):
    """Keep archived raw FP16 values; normalize only bounded training batches."""
    def __init__(self,manifest_path,profile='three_k',*,root=PROJECT_ROOT):
        root=Path(root).resolve()
        self.path=Path(manifest_path).resolve();self.path.relative_to(root)
        spec=json.loads(self.path.read_bytes())
        self.validate_spec(spec,profile)
        index=project_path(spec['index'],root=root)
        if index!=root/'_features/index.sqlite':raise ValueError('HumanSL source lookup requires the primary feature index')
        roster_path=checked_record(spec['roster'],root=root)
        receipt_path=checked_record(spec['roster_receipt'],root=root)
        receipt=json.loads(receipt_path.read_bytes())
        if (receipt.get('complete') is not True or receipt.get('historical_roster_used_as_generation_input') is not False
                or receipt.get('learned_features_read') is not False or receipt.get('gpu') is not False
                or receipt.get('historical_weights_read') is not False or receipt.get('sqlite_written') is not False
                or roster_path!=receipt_path.parent/'roster.parquet'
                or receipt['outputs']['roster.parquet']['sha256']!=file_sha256(roster_path)):
            raise ValueError('HumanSL source rows are not bound to independent roster generation')
        roster=pd.read_parquet(roster_path)
        n=len(roster);training=roster[roster.role.eq('train')].sort_values('training_order').row.to_numpy(np.int64)
        held=roster.loc[roster.role.eq('holdout'),'row'].to_numpy(np.int64)
        if (n!=spec['games'] or not np.array_equal(roster.row,np.arange(n))
                or not roster.role.isin(['train','holdout']).all()
                or not np.array_equal(np.sort(np.r_[training,held]),np.arange(n))
                or not np.array_equal(roster.iloc[training].training_order,np.arange(len(training)))
                or not roster.iloc[held].training_order.eq(-1).all()
                or roster.duplicated(['sgf_sha256','color']).any()):
            raise ValueError('HumanSL source roster has invalid row, role or identity axes')
        names=spec['extractors']
        if names!={'base':'historical_human_raw_base','additional':'historical_human_raw_additional'}:
            raise ValueError('Separate base/additional archive recipes are required')
        with closing(sqlite3.connect(index.as_uri()+'?mode=ro',uri=True)) as db:
            rows=db.execute('''SELECT g.sgf_sha256,f.game_id,f.color,e.name,f.n_rows,s.path,s.sha256
                FROM features f JOIN games g ON g.game_id=f.game_id
                JOIN extractors e ON e.extractor_id=f.extractor_id
                JOIN shards s ON s.shard_id=f.shard_id
                JOIN historical_view_axes a ON a.game_id=f.game_id AND a.color=f.color
                    AND a.extractor_id=f.extractor_id AND a.shard_id=f.shard_id
                    AND a.row_start=f.row_start AND a.n_rows=f.n_rows
                JOIN historical_sources h ON h.source_key=a.source_key
                WHERE e.name IN (?,?) AND h.origin='historical_import' AND h.acceptance_eligible=0''',
                (names['base'],names['additional'])).fetchall()
        lookup={}
        for row in rows:
            key=(row[0],row[2],row[3])
            if key in lookup and lookup[key]!=row:raise ValueError('Ambiguous historical raw source view')
            lookup[key]=row
        self.rows=[]
        for r in roster.itertuples():
            recipe=names['base' if r.row<spec['base_games'] else 'additional']
            row=lookup.get((r.sgf_sha256,r.color,recipe))
            if row is None:raise LookupError(f'Unregistered HumanSL source view at row {r.row}: {recipe}')
            if row[4]!=len(r.turns):raise ValueError('HumanSL source position count differs from regenerated turns')
            self.rows.append(row)
        self.width,self.already_normalized=768,False
        self.bounds=np.r_[0,np.cumsum([r[4] for r in self.rows],dtype=np.int64)]
        self.turns=[np.asarray(t,dtype=np.int32) for t in roster.turns]
        self.game_keys=roster.sgf_sha256.to_numpy(dtype=str)
        self.game_color=roster.color.to_numpy(dtype=str)
        labels=roster.class_index.to_numpy()
        if (labels.dtype.kind not in 'iu' or labels.min()<0 or labels.max()>=spec['classes']
                or self.bounds[-1]!=spec['positions'] or len(training)!=spec['training_games']
                or len(held)!=spec['holdout_games'] or np.any(np.diff(self.bounds)<=0)):
            raise ValueError('HumanSL source dimensions, classes or split differ')
        self.layout=dict(bounds=self.bounds,labels=labels,training=training,holdout=held,
                         game_keys=self.game_keys,game_color=self.game_color)
        self.normalization_path=self.resolve_normalization(spec,root)
        load_normalization(self.normalization_path,768,'cpu')
        shards={r[5]:r[6] for r in self.rows}
        self.shards={path:(project_path(path,root=root,base=index.parent),sha) for path,sha in shards.items()}
        self.verified_shards={}
        self.readers={name:FeatureReader(name,index.parent,read_only=True,cache_shards=2,mmap_stored=True)
                      for name in set(r[3] for r in self.rows)}
        self.pins={p.relative_to(root).as_posix():file_sha256(p) for p in
                   (self.path,roster_path,receipt_path,self.normalization_path)}
        self.pins['primary_source_order_sha256']=hashlib.sha256(json.dumps(self.rows,separators=(',',':')).encode()).hexdigest()
        self.pins['primary_shards_sha256']=hashlib.sha256(json.dumps(sorted(shards.items()),separators=(',',':')).encode()).hexdigest()
        self.origin,self.acceptance_eligible='historical_import',False
        self.summary=dict(games=n,positions=int(self.bounds[-1]),shards=len(shards),dtype='float16',
            training_games=len(training),holdout_games=len(held),materialized_feature_bytes=0,
            normalization='raw FP16 -> bounded FP32 batch -> explicit comparison normalizer',
            shard_verification='full SHA on first access per reader',primary_index_written=False,acceptance_eligible=False)

    def validate_spec(self,spec,profile):
        if (spec.get('schema')!='primary-index-human-source-bank.v1' or profile!='three_k'
                or spec.get('origin')!='historical_import' or spec.get('acceptance_eligible') is not False):
            raise ValueError('Explicit comparison-only historical HumanSL source bank required')

    def resolve_normalization(self,spec,root):
        return checked_record(spec['normalization'],root=root)

    def read_raw_game(self,index):
        if not 0<=int(index)<len(self.rows):raise IndexError(index)
        _,gid,color,recipe,count,path,_=self.rows[int(index)]
        resolved,expected=self.shards[path]
        stat=resolved.stat();version=(stat.st_size,stat.st_mtime_ns)
        if self.verified_shards.get(path)!=version:
            if file_sha256(resolved)!=expected:raise ValueError('Historical HumanSL shard checksum differs')
            self.verified_shards[path]=version
        value=self.readers[recipe].get([(gid,color)],['board_mean384','played384'])[0]
        if not np.array_equal(value['turns'],self.turns[int(index)]):raise ValueError('HumanSL stored turns differ from raw SGF roster')
        raw=np.concatenate((value['board_mean384'],value['played384']),axis=1)
        if raw.dtype!=np.float16 or raw.shape!=(count,768):raise ValueError('Historical HumanSL raw FP16 sequence differs')
        return raw

    def read_game(self,index):return self.read_raw_game(index)

    def materialize_fp32(self,normalization=None):
        raise MemoryError('Use indexed HumanSL bounded batches; full feature materialization is disabled')

    def close(self):
        for reader in self.readers.values():reader.close()
        self.readers.clear()
