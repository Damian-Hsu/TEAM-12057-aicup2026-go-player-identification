"""Resolve native sampled-mean source inputs and unlabeled episode templates inside the project."""
from contextlib import closing
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .. import PROJECT_ROOT
from ..features.extract import FeatureReader
from ..features.index import file_sha256
from ..features.register_archive import ro
from ..features.sampled_mean_inputs import bind
from .portability import checked_record

POLICY='verified_frozen_feature_library'


def templates(spec,root):
    paths={k:checked_record(v,root=root) for k,v in spec.items()}
    if set(paths)!={'candidates','questions'}:raise ValueError('Both unlabeled public episode-template CSVs required')
    candidate=pd.read_csv(paths['candidates'],dtype=str,keep_default_na=False,usecols=['player_id','color'])
    question=pd.read_csv(paths['questions'],dtype=str,keep_default_na=False,
        usecols=lambda name:name.strip()=='num_games' or name.strip().startswith('color_'))
    for frame in (candidate,question):
        frame.columns=[c.strip() for c in frame.columns]
        for c in frame:frame[c]=frame[c].str.strip()
    black=candidate.groupby('player_id').color.apply(lambda s:int(s.eq('B').sum())).to_numpy(np.int64)
    colors=[]
    for row in question.itertuples(index=False):
        n=int(row.num_games);value=[getattr(row,'color_'+str(i)) for i in range(1,n+1)]
        if n not in (1,2,3,5) or not set(value)<={'B','W'}:raise ValueError('Invalid original query-color template')
        colors.append(value)
    if len(black)!=600 or len(colors)!=400 or not candidate.groupby('player_id').size().eq(10).all():
        raise ValueError('Original 600-player/400-question template required')
    fingerprint=hashlib.sha256(json.dumps(dict(black_counts=black.tolist(),query_colors=colors),separators=(',',':')).encode()).hexdigest()
    return black,colors,dict(files={k:dict(path=p.relative_to(root).as_posix(),sha256=file_sha256(p)) for k,p in paths.items()},ordered_template_sha256=fingerprint,
        origin='unlabeled Public2 layout metadata',used_fields=['candidate grouped color counts','query num_games and color sequence'],
        player_ids_used_only_for_grouping=True,sgf_or_neural_features_used=False,answer_labels_used=False,
        raw_training_only_template_generation=False,inference_pool_isolation_is_a_separate_contract=True)


class MetricSourceBank:
    def __init__(self,config,*,root=PROJECT_ROOT):
        self.root=Path(root).resolve();self.config=Path(config)
        if not self.config.is_absolute():self.config=self.root/self.config
        self.config=self.config.resolve();self.config.relative_to(self.root);self.cfg=json.loads(self.config.read_bytes())
        if (self.cfg.get('schema')!='source-metric-encoder-training.v1' or self.cfg.get('name')!='source_mean_encoder'
                or self.cfg.get('data_policy')!=POLICY):raise ValueError('Explicit source mean-encoder contract required')
        intake=checked_record(self.cfg['native_intake'],root=self.root)
        self.bound=bind(intake,project_root=self.root,features_dir=self.root/'_features')
        self.frame=self.bound['rows'];self.views=list(zip(self.frame.primary_game_id,self.frame.color,strict=True))
        if (len(self.frame),self.frame.player_id.nunique())!=(self.cfg['expected_source']['games'],self.cfg['expected_source']['players']):
            raise ValueError('Native metric source roster extent differs')
        counts=self.frame.groupby(['player_id','color']).size().unstack(fill_value=0).reindex(columns=['B','W'],fill_value=0)
        if not counts.min(axis=1).ge(10).all():raise ValueError('Metric source players require both color groups')
        self.black_counts,self.query_colors,self.template_proof=templates(self.cfg['templates'],self.root)
        self.reader=None;self.db=ro(self.root/'_features/index.sqlite');self.records=[];self.ready=False
        try:
            self.db.execute('BEGIN');recipe=self.bound['spec']['recipe']
            e=self.db.execute('SELECT * FROM extractors WHERE name=?',(recipe['name'],)).fetchone()
            if e is None:self.missing_views=len(self.views);return
            if tuple(e)[2:]!=(recipe['profile'],recipe['weights_sha256'],self.bound['signature']):raise ValueError('Native mean extractor identity differs')
            self.eid=e['extractor_id']
            records=self.db.execute('''SELECT f.*,s.path,s.sha256,a.source_key FROM features f JOIN shards s USING(shard_id)
                LEFT JOIN historical_view_axes a ON a.game_id=f.game_id AND a.color=f.color AND a.extractor_id=f.extractor_id
                    AND a.shard_id=f.shard_id AND a.row_start=f.row_start WHERE f.extractor_id=?''',(self.eid,)).fetchall()
            bykey={(r['game_id'],r['color']):dict(r) for r in records}
            self.missing_views=sum(k not in bykey for k in self.views)
            if self.missing_views:return
            if len(records)!=len(self.views) or len(bykey)!=len(records) or any(r['n_rows']!=1 or r['source_key'] is None for r in records):
                raise ValueError('Native mean feature rows repeat or are not per-game')
            keys={r['source_key'] for r in records}
            if len(keys)!=1:raise ValueError('One immutable native mean import required')
            source=self.db.execute('SELECT * FROM historical_sources WHERE source_key=?',(next(iter(keys)),)).fetchone()
            meta={k:json.loads(v) for k,v in json.loads(source['metadata_json']).items() if k!='import_signature'}
            if (source['origin']!='historical_import' or source['acceptance_eligible']!=0
                    or meta.get('aggregate_format')!='sampled_mean768.v1' or meta.get('aggregate_dtype')!='float32'
                    or meta.get('row_unit')!='game' or meta.get('available_blocks')!=['sampled_mean768']
                    or meta.get('destination_dataset')!='training' or meta.get('destination_pool')!='train'
                    or meta.get('import_complete') is not True or meta['source_plan']['source_proofs']!=self.bound['source_proofs']):
                raise ValueError('Native mean input provenance or block contract differs')
            payloads=[json.loads(r[0]) for r in self.db.execute('SELECT payload_json FROM historical_roster_rows WHERE source_key=? ORDER BY archive_row',(source['source_key'],))]
            if len(payloads)!=len(self.frame):raise ValueError('Native mean original row axes are missing')
            for r,old in zip(self.frame.itertuples(),payloads,strict=True):
                if tuple(old.get(k) for k in ('archive_row','raw_row_id','game_id','color','player_id'))!=(int(r.archive_row),int(r.row_id),int(r.primary_game_id),r.color,r.player_id):
                    raise ValueError('Native mean ordered source identity differs')
            self.records=[bykey[k] for k in self.views];self.shards={r['path']:r['sha256'] for r in records}
            for path in self.shards:(self.root/'_features'/path).resolve().relative_to(self.root/'_features/katago_teacher/training')
            self.fingerprint=dict(source_proofs=self.bound['source_proofs'],recipe=recipe,signature=self.bound['signature'],
                source_key=source['source_key'],source_metadata_sha256=hashlib.sha256(source['metadata_json'].encode()).hexdigest(),
                ordered_views_sha256=hashlib.sha256(json.dumps(self.views,separators=(',',':')).encode()).hexdigest(),shards=self.shards,
                games=len(self.views),players=int(self.frame.player_id.nunique()),templates=self.template_proof)
            self.reader=FeatureReader(recipe['name'],self.root/'_features',read_only=True,cache_shards=2,mmap_stored=True)
            self.reader.index.db.execute('BEGIN')
            observed=self.reader.index.db.execute('SELECT game_id,color,shard_id,row_start,n_rows FROM features WHERE extractor_id=?',(self.eid,)).fetchall()
            if sorted(observed)!=sorted((r['game_id'],r['color'],r['shard_id'],r['row_start'],r['n_rows']) for r in records):
                raise ValueError('Native mean reader snapshot differs')
            self.ready=True
        except BaseException:self.close();raise

    def audit(self):
        if not self.ready:raise RuntimeError(f'Native sampled-mean library coverage missing: {self.missing_views}/{len(self.views)}')
        for record in self.template_proof['files'].values():checked_record(record,root=self.root)
        for path,pin in self.bound['source_proofs'].items():
            if file_sha256(self.root/path)!=pin:raise ValueError('Native source metadata changed')
        for path,pin in self.shards.items():
            if file_sha256(self.root/'_features'/path)!=pin:raise ValueError('Native source feature SHA differs')
        return self.fingerprint

    def load(self):
        self.audit();values=np.empty((len(self.views),768),np.float32)
        for lo in range(0,len(self.views),256):
            data=self.reader.get(self.views[lo:lo+256],['sampled_mean768'])
            for i,value in enumerate(data):
                x=value['sampled_mean768']
                if x.shape!=(1,768) or x.dtype!=np.float32 or not np.isfinite(x).all():raise ValueError('Native mean payload differs')
                values[lo+i]=x[0]
        return values

    def close(self):
        if self.reader is not None:self.reader.close();self.reader=None
        self.db.close()

    def __enter__(self):return self
    def __exit__(self,*_):self.close()
