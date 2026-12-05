"""Stream ordered source-training games from fresh primary-index shards."""
import hashlib
import json
from pathlib import Path

import numpy as np

from .. import PROJECT_ROOT
from ..features.extract import FeatureReader
from ..features.index import FeatureIndex,FeatureRows
from ..features import provenance
from ..features.recipes import EXTRACTORS
from .portability import checked_record,project_path

RECIPES={'human_normalizer':('humansl_3k','float16'),
         'standard_normalizer':('katago_standard_hd','float32')}


def bound_frames(record,*,root=PROJECT_ROOT):
    import pandas as pd
    from .cnn_normalizer_inputs import verify_binding
    root=Path(root).resolve();proof=verify_binding(record,root=root)
    path=checked_record(record,root=root);report=json.loads(path.read_bytes())
    frames={name:pd.read_parquet(checked_record(report['files'][name+'.parquet'],root=root,base=path.parent))
            for name in RECIPES}
    return proof,frames


def _resolve(frame,name,root):
    if name not in RECIPES:
        raise ValueError('Unknown source CNN normalization family')
    return _resolve_recipe(frame,*RECIPES[name],root)


def _resolve_recipe(frame,recipe,dtype,root):
    required={'fit_order','source_file','source_row','color','sgf_sha256','sgf_sha256_v11',
              'n_positions','turns_sha256'}
    if not required<=set(frame):
        raise ValueError('Normalization source roster lacks raw identities or turn evidence')
    if (frame.empty or not np.array_equal(frame.fit_order.to_numpy(),np.arange(len(frame)))
            or frame[list(required)].isna().any(axis=None)
            or frame.duplicated(['source_file','source_row','color']).any()
            or not frame.color.isin(['B','W']).all() or frame.n_positions.le(0).any()):
        raise ValueError('Normalization source order, identities or lengths are invalid')
    if any(frame[key].dtype.kind not in 'iu' for key in ('fit_order','source_row','n_positions')) or frame.source_row.lt(0).any():
        raise ValueError('Normalization source offsets and counts must be nonnegative integers')
    for reference in frame.source_file.unique():
        project_path(reference,root=root)
    ordered=[];missing=[];invalid={};shards={};dependencies={}
    primary=project_path('_features/index.sqlite',root=root)
    with FeatureIndex(primary,read_only=True) as index:
        ext=index.db.execute('SELECT extractor_id FROM extractors WHERE name=?',(recipe,)).fetchone()
        if ext:
            rows=index.db.execute('''SELECT g.source_file,g.source_row,f.color,g.game_id,g.sgf_sha256,
                f.shard_id,f.n_rows,s.path,s.sha256,g.source_col,f.row_start
                FROM games g JOIN features f USING(game_id) JOIN shards s USING(shard_id)
                WHERE f.extractor_id=? AND g.source_col='sgf_content' ''',ext).fetchall()
        else:rows=[]
        requested=set(zip(frame.source_file,frame.source_row,frame.color))
        lookup={}
        for row in rows:
            key=row[:3]
            if key not in requested:continue
            if key in lookup:
                raise ValueError('Ambiguous source location/color in the primary index')
            lookup[key]=row
        for source in frame.itertuples(index=False):
            key=(source.source_file,int(source.source_row),source.color)
            row=lookup.get(key)
            if row is None:
                missing.append(int(source.fit_order));continue
            if (row[4] not in {source.sgf_sha256,source.sgf_sha256_v11} or row[6]!=source.n_positions
                    or row[9]!='sgf_content'):
                raise ValueError('Primary source identity, SGF column or position count differs')
            ordered.append(row)
            shard=row[5]
            if shard not in shards:
                try:
                    receipt=provenance.read(index.db,shard)
                    indexed=[FeatureRows(*value) for value in index.db.execute(
                        'SELECT game_id,color,row_start,n_rows FROM features WHERE shard_id=? ORDER BY row_start',(shard,))]
                    provenance.validate_for_commit(index.db,ext[0],indexed,row[8],receipt)
                    spec=EXTRACTORS[recipe]
                    if (receipt['extractor']['name']!=recipe or receipt['extractor']['config_sha256']!=spec.config_sha256
                            or receipt['extractor']['storage']!=spec.storage or receipt['extractor']['profile']!=spec.profile
                            or receipt['extractor']['encoder']!=spec.encoder or receipt['extractor']['forward_precision']!=spec.precision
                            or (root/receipt['extractor']['checkpoint']).resolve()!=spec.checkpoint().resolve()
                            or (provenance.required_batch(spec) is not None
                                and receipt['environment']['batch_positions']!=provenance.required_batch(spec))):
                        raise ValueError('Normalizer source extraction recipe differs')
                    provenance.validate_files(receipt,root=root,cache=dependencies)
                    if receipt['route']['dataset']!='training' or receipt['route']['pool']!='train':
                        raise ValueError('Normalizer features must come from the source-training pool')
                    shards[shard]=(row[7],row[8],hashlib.sha256(json.dumps(receipt,sort_keys=True,separators=(',',':')).encode()).hexdigest())
                except ValueError as error:
                    invalid[shard]=str(error)
                    shards[shard]=None
    plan=dict(ready=not missing and not invalid,recipe=recipe,input_dtype=dtype,games=len(frame),
        positions=int(frame.n_positions.sum()),indexed_views=len(ordered),missing_views=len(missing),
        missing_positions=int(frame.n_positions.iloc[missing].sum()),
        first_missing_fit_orders=missing[:8],unproven_shards=len(invalid),
        rejection_reasons=sorted(set(invalid.values())),shards=len(shards),
        ordered_source_sha256=hashlib.sha256(json.dumps(ordered,separators=(',',':')).encode()).hexdigest(),
        neural_values_read=False,primary_index_written=False,materialized_feature_bytes=0)
    return plan,ordered,shards


def preflight(frame,name,*,root=PROJECT_ROOT):
    """Check coverage and receipt metadata without loading any feature values."""
    return _resolve(frame,name,Path(root).resolve())[0]


def preflight_recipe(frame,recipe,dtype,*,root=PROJECT_ROOT):
    return _resolve_recipe(frame,recipe,dtype,Path(root).resolve())[0]


class FreshNormalizerBank:
    def __init__(self,frame,name,*,root=PROJECT_ROOT):
        self._open(frame,name,_resolve(frame,name,Path(root).resolve()),root)

    @classmethod
    def from_recipe(cls,frame,recipe,dtype,*,root=PROJECT_ROOT):
        instance=cls.__new__(cls)
        instance._open(frame,recipe,_resolve_recipe(frame,recipe,dtype,Path(root).resolve()),root)
        return instance

    def _open(self,frame,name,binding,root):
        self.root=Path(root).resolve();self.name=name
        self.summary,self.rows,self.shards=binding
        if not self.summary['ready']:
            raise ValueError('Fresh normalization features are incomplete: '+json.dumps(self.summary,sort_keys=True))
        self.frame=frame.reset_index(drop=True).copy()
        self.reader=FeatureReader(self.summary['recipe'],self.root/'_features',cache_shards=2,
            policy_centered_fp32=False,read_only=True,mmap_stored=True,require_fresh=True,project_root=self.root)
        self.reader.index.db.execute('BEGIN')
        self.reader.index.db.execute('SELECT game_id FROM features LIMIT 1').fetchone()
        self.completed=False

    def __iter__(self):
        self.completed=False
        for index in range(len(self.frame)):
            yield self.read_game(index)
        self.completed=True

    def read_game(self,index):
        if isinstance(index,bool) or not isinstance(index,(int,np.integer)) or not 0<=index<len(self.frame):
            raise IndexError(index)
        source=self.frame.iloc[index];row=self.rows[index]
        current=self.reader.index.db.execute('''SELECT f.shard_id,f.n_rows,s.path,s.sha256,f.row_start
            FROM features f JOIN shards s USING(shard_id)
            WHERE f.game_id=? AND f.color=? AND f.extractor_id=?''',
            (row[3],row[2],self.reader.extractor_id)).fetchone()
        if current!=tuple(row[i] for i in (5,6,7,8,10)):
            raise ValueError('Primary source changed between normalization planning and reading')
        value=self.reader.get([(row[3],row[2])],['board_mean384','played384'])[0]
        turns=np.asarray(value['turns'],dtype='<i4')
        if (len(turns)!=source.n_positions
                or hashlib.sha256(turns.tobytes()).hexdigest()!=source.turns_sha256):
            raise ValueError('Fresh normalizer game has different own-turn ordering')
        halves=[value[key] for key in ('board_mean384','played384')]
        if any(x.shape!=(len(turns),384) or x.dtype!=np.dtype(self.summary['input_dtype']) for x in halves):
            raise ValueError('Fresh normalizer input dimensions or precision differ')
        return np.concatenate(halves,axis=1)

    def close(self):self.reader.close()
    def __enter__(self):return self
    def __exit__(self,*args):self.close()
