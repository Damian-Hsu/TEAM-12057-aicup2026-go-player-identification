"""Read source normalizer games from verified, unchanged historical feature shards."""
import hashlib
import json
from pathlib import Path

import numpy as np

from .. import PROJECT_ROOT
from ..features.extract import FeatureReader
from ..features.index import FeatureIndex,file_sha256
from .portability import project_path

POLICY='verified_frozen_feature_library'
RECIPES={'human_normalizer':('historical_human_raw_base',),
    'standard_normalizer':('historical_standard_raw_checkpoint_bound','historical_standard_raw_checkpoint_unknown')}


class FrozenNormalizerBank:
    def __init__(self,frame,name,*,root=PROJECT_ROOT,progress_every=0):
        self.root=Path(root).resolve();self.features=project_path('_features',root=self.root)
        primary=project_path('_features/index.sqlite',root=self.root)
        if name not in RECIPES:raise ValueError('Unknown frozen normalizer family')
        required=['fit_order','n_positions','turns_sha256','color','sgf_sha256','sgf_sha256_v11']
        if (not set(required)<=set(frame) or frame.empty or frame[required].isna().any(axis=None)
                or not np.array_equal(frame.fit_order,np.arange(len(frame))) or frame.n_positions.le(0).any()):
            raise ValueError('Frozen normalization requires the complete ordered source roster')
        self.frame=frame.reset_index(drop=True).copy();self.name=name;human=name=='human_normalizer'
        self.dtype=np.dtype('float16' if human else 'float32');self.progress_every=progress_every
        self.rows=[];self.shards={};self.sources={};self.extractors={};missing=[]
        with FeatureIndex(primary,read_only=True) as index:
            marks=','.join('?' for _ in RECIPES[name])
            if human:
                rows=index.db.execute(f'''SELECT g.sgf_sha256,f.color,f.game_id,e.name,f.n_rows,f.row_start,s.path,s.sha256,
                    a.source_key,e.extractor_id,NULL FROM features f JOIN games g USING(game_id)
                    JOIN extractors e USING(extractor_id) JOIN shards s USING(shard_id)
                    JOIN historical_view_axes a ON a.game_id=f.game_id AND a.color=f.color AND a.extractor_id=f.extractor_id
                        AND a.shard_id=f.shard_id AND a.row_start=f.row_start AND a.n_rows=f.n_rows
                    WHERE e.name IN ({marks})''',RECIPES[name]).fetchall()
            else:
                rows=index.db.execute(f'''SELECT json_extract(h.payload_json,'$.source_key'),f.color,f.game_id,e.name,
                    f.n_rows,f.row_start,s.path,s.sha256,h.source_key,e.extractor_id,
                    json_extract(h.payload_json,'$.original_ply_sha256') FROM historical_roster_rows h
                    JOIN features f ON f.game_id=json_extract(h.payload_json,'$.game_id')
                        AND f.color=json_extract(h.payload_json,'$.color') AND f.extractor_id=json_extract(h.payload_json,'$.extractor_id')
                    JOIN extractors e USING(extractor_id) JOIN shards s USING(shard_id)
                    WHERE e.name IN ({marks})''',RECIPES[name]).fetchall()
            lookup={}
            for row in rows:
                key=(row[0] if human else tuple(json.loads(row[0])),row[1])
                if key in lookup and lookup[key]!=row:raise ValueError('Ambiguous frozen source feature identity')
                lookup[key]=row
            for source in frame.itertuples(index=False):
                if human:
                    candidates={lookup[key] for key in ((source.sgf_sha256,source.color),(source.sgf_sha256_v11,source.color)) if key in lookup}
                    if len(candidates)>1:raise ValueError('Frozen raw SGF hash scopes select different views')
                    row=next(iter(candidates)) if candidates else None
                else:row=lookup.get(((source.rank,source.player_id,source.game_id,source.color),source.color))
                if row is None:missing.append(int(source.fit_order));continue
                if row[4]!=source.n_positions or not human and row[10]!=source.turns_sha256:
                    raise ValueError('Frozen feature count or original own-turn evidence differs')
                self.rows.append(row);self.shards[row[6]]=row[7]
                if row[8] not in self.sources:
                    record=index.db.execute('SELECT source_sha256,metadata_json,origin,acceptance_eligible FROM historical_sources WHERE source_key=?',(row[8],)).fetchone()
                    if record is None or record[2]!='historical_import' or record[3]!=0:
                        raise ValueError('Frozen source must retain its registered historical origin')
                    self.sources[row[8]]=dict(source_sha256=record[0],metadata_sha256=hashlib.sha256(record[1].encode()).hexdigest(),
                        origin=record[2],fresh_acceptance_eligible=False)
                if row[3] not in self.extractors:
                    record=index.db.execute('SELECT profile,weights_sha256,config_sha256 FROM extractors WHERE extractor_id=?',(row[9],)).fetchone()
                    self.extractors[row[3]]=dict(zip(('profile','weights_sha256','config_sha256'),record))
        if missing:raise LookupError(f'Frozen {name} lacks {len(missing)}/{len(frame)} required views; first fit_order values: {missing[:8]}')
        for path in self.shards:
            project_path(path,root=self.root,base=self.features)
        self.readers={}
        try:
            for recipe in self.extractors:
                reader=FeatureReader(recipe,self.features,cache_shards=2,policy_centered_fp32=False,read_only=True,mmap_stored=True)
                self.readers[recipe]=reader
        except BaseException:self.close();raise
        self.checked={};self.verified_views=0;self.completed=False
        self.summary=dict(games=len(frame),positions=int(frame.n_positions.sum()),shards=len(self.shards),
            input_dtype=str(self.dtype),policy=POLICY,origin='historical_import',primary_index_written=False,
            raw_feature_copies_written=0,metadata_order_sha256=hashlib.sha256(json.dumps(self.rows,separators=(',',':')).encode()).hexdigest())

    def verify_shard(self,path):
        target=project_path(path,root=self.root,base=self.features);stat=target.stat()
        fingerprint=(stat.st_size,stat.st_mtime_ns,self.shards[path])
        if self.checked.get(path)!=fingerprint:
            if file_sha256(target)!=self.shards[path]:raise ValueError('Frozen source shard SHA differs: '+path)
            self.checked[path]=fingerprint

    def read_game(self,index):
        if isinstance(index,bool) or not isinstance(index,(int,np.integer)) or not 0<=index<len(self.rows):raise IndexError(index)
        row=self.rows[index];source=self.frame.iloc[index];reader=self.readers[row[3]]
        self.verify_shard(row[6])
        reader.index.db.execute('BEGIN')
        try:
            current=reader.index.db.execute('''SELECT f.n_rows,f.row_start,s.path,s.sha256 FROM features f JOIN shards s USING(shard_id)
                WHERE f.game_id=? AND f.color=? AND f.extractor_id=?''',(row[2],row[1],row[9])).fetchone()
            if current!=tuple(row[i] for i in (4,5,6,7)):raise ValueError('Frozen indexed source location changed')
            value=reader.get([(row[2],row[1])],['board_mean384','played384'])[0]
        finally:reader.index.db.rollback()
        turns=np.asarray(value['turns'],dtype='<i4')
        if len(turns)!=source.n_positions or hashlib.sha256(turns.tobytes()).hexdigest()!=source.turns_sha256:
            raise ValueError('Frozen Reader own-turn order differs from the raw SGF roster')
        halves=[value[name] for name in ('board_mean384','played384')]
        if any(x.dtype!=self.dtype or x.shape!=(len(turns),384) for x in halves):
            raise ValueError('Frozen Reader raw halves differ in precision or shape')
        self.verified_views+=1
        return np.concatenate(halves,axis=1)

    def __iter__(self):
        self.completed=False;self.verified_views=0
        for index in range(len(self.rows)):
            yield self.read_game(index)
            if self.progress_every and (index+1)%self.progress_every==0:print(f'{self.name}: verified {index+1}/{len(self.rows)} frozen source views',flush=True)
        self.completed=True

    def fingerprint(self):return dict(summary=self.summary,shards=self.shards,sources=self.sources,extractors=self.extractors)
    def close(self):
        for reader in self.readers.values():reader.close()
        self.readers.clear()
    def __enter__(self):return self
    def __exit__(self,*args):self.close()
