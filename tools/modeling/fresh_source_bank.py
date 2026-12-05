"""Stream acceptance CNN inputs from fresh shards and rebuilt normalization assets."""
import hashlib
import json
from pathlib import Path

import numpy as np

from .. import PROJECT_ROOT
from ..features.provenance import validate_indexed
from ..training.cnn_normalizer_bank import FreshNormalizerBank
from ..training.cnn_source_axes import load as load_axes
from ..training.acceptance import validate_record
from ..training.asset_registries import raw_registry_for_read
from ..training.portability import project_path
from .temporal_cnn import ExternalFeatureBank,file_sha256

SCHEMA='primary-index-fresh-source-bank.v1'
PROFILES={'standard':('standard_normalizer',True),'three_k':('human_normalizer',False)}


class FreshIndexedSourceBank(ExternalFeatureBank):
    def __init__(self,manifest_path,profile,*,root=PROJECT_ROOT):
        self.root=Path(root).resolve();self.path=Path(manifest_path).resolve();self.path.relative_to(self.root)
        self.spec=json.loads(self.path.read_bytes())
        if (self.spec.get('schema')!=SCHEMA or self.spec.get('data_origin')!='raw_sgf_project'
                or self.spec.get('complete') is not True or profile not in PROFILES
                or self.spec.get('feature_profile')!=profile):
            raise ValueError('A complete fresh source CNN bank and matching profile are required')
        index=project_path(self.spec['index'],root=self.root)
        if index!=(self.root/'_features/index.sqlite').resolve():
            raise ValueError('CNN inputs must use the primary feature index')
        self.normalizer_name,self.already_normalized=PROFILES[profile]
        if self.spec.get('normalizer_asset')!=self.normalizer_name:
            raise ValueError('Source profile requires its own rebuilt normalization family')
        frame,self.layout,self.source_proof=load_axes(self.spec['source'],root=self.root)
        self.raw=FreshNormalizerBank(frame,self.normalizer_name,root=self.root)
        try:
            registry=project_path(raw_registry_for_read(root=self.root).relative_to(self.root),root=self.root)
            records=json.loads(registry.read_bytes())
            if self.normalizer_name not in records:raise ValueError('Missing rebuilt CNN normalizer: '+self.normalizer_name)
            record=records[self.normalizer_name];validate_record(self.normalizer_name,record,root=self.root)
            self.normalization_path=project_path(record['path'],root=self.root)
            with np.load(self.normalization_path,allow_pickle=False) as values:self.mean,self.std=values['mean'],values['std']
            if (self.mean.shape!=(768,) or self.std.shape!=(768,) or self.mean.dtype!=np.float32 or self.std.dtype!=np.float32
                    or not np.isfinite(self.mean).all() or not np.isfinite(self.std).all() or np.any(self.std<=0)):
                raise ValueError('Rebuilt CNN normalization must contain finite FP32 mean/std and positive scales')
            self.normalizer_record=record
        except BaseException:
            self.raw.close();raise
        self.width=768;self.bounds=self.layout['bounds'];self.game_keys=self.layout['game_keys'];self.game_color=self.layout['game_color']
        if not np.array_equal(np.diff(self.bounds),frame.n_positions.to_numpy()):
            self.raw.close();raise ValueError('Source CNN bounds differ from raw SGF own-turn counts')
        self.pins={self.path.relative_to(self.root).as_posix():file_sha256(self.path),
            self.normalization_path.relative_to(self.root).as_posix():record['sha256'],
            record['receipt']:record['receipt_sha256'],
            'raw_source_axis_sha256':hashlib.sha256(json.dumps(self.source_proof,sort_keys=True,separators=(',',':')).encode()).hexdigest(),
            'source_layout_sha256':hashlib.sha256(json.dumps({name:value.tolist() for name,value in self.layout.items()},
                sort_keys=True,separators=(',',':')).encode()).hexdigest(),
            'primary_source_order_sha256':self.raw.summary['ordered_source_sha256'],
            'primary_source_shards_sha256':hashlib.sha256(json.dumps(sorted(self.raw.shards.items()),separators=(',',':')).encode()).hexdigest()}
        self.origin='raw_sgf_project';self.acceptance_eligible=True
        self.summary=dict(self.raw.summary,normalizer_asset=self.normalizer_name,already_normalized=self.already_normalized,
            normalization='CPU FP32 before padding' if self.already_normalized else 'raw FP16; torch FP32 per batch',
            source_membership_provenance=self.source_proof)

    def read_raw_game(self,index):return self.raw.read_game(index)

    def read_game(self,index):
        value=self.read_raw_game(index)
        return (value-self.mean)/self.std if self.already_normalized else value

    def materialize_fp32(self,normalization=None):
        raise MemoryError('Fresh indexed CNN banks stream games and batches; full materialization is disabled')

    def audit(self):
        for shard in self.raw.shards:
            validate_indexed(self.raw.reader.index,shard,self.root/'_features',root=self.root,cache=self.raw.reader._fresh_dependencies)
        return dict(passed=True,manifest_sha256=file_sha256(self.path),data_origin='raw_sgf_project',
            source_membership_provenance=self.source_proof,input_pins=self.pins)

    def close(self):self.raw.close()
