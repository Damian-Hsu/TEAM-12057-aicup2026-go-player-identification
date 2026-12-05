"""Read frozen Teacher training sequences with independently refitted normalization."""
import json
from pathlib import Path

from .. import PROJECT_ROOT
from ..training.acceptance import validate_record
from ..training.portability import project_path
from .indexed_source_bank import IndexedSourceBank
from .temporal_cnn import file_sha256

SCHEMA='primary-index-frozen-standard-source-bank.v1'
POLICY='verified_frozen_feature_library'


class FrozenStandardSourceBank(IndexedSourceBank):
    def __init__(self,manifest_path,profile='standard',*,root=PROJECT_ROOT):
        super().__init__(manifest_path,profile,root=root)
        self.root=Path(root).resolve()
        self.pins[self.normalizer_record['receipt']]=self.normalizer_record['receipt_sha256']
        for name in ('indexed_source_bank.py','frozen_standard_source_bank.py'):
            path=self.root/'tools/modeling'/name
            self.pins[path.relative_to(self.root).as_posix()]=file_sha256(path)
        self.origin=POLICY
        self.summary.update(data_policy=POLICY,normalizer_asset=self.normalizer_name,
            historical_feature_values_read=True,historical_statistics_loaded=False,
            historical_checkpoints_loaded=False,fresh_sgf_extraction=False)

    def validate_spec(self,spec,profile):
        if (spec.get('schema')!=SCHEMA or spec.get('data_policy')!=POLICY
                or spec.get('origin')!='historical_import' or spec.get('complete') is not True
                or spec.get('fresh_sgf_extraction') is not False or profile!='standard'
                or spec.get('normalizer_asset')!='standard_normalizer' or 'normalization' in spec
                or set(spec.get('extractors',[]))!={'historical_standard_raw_checkpoint_bound',
                    'historical_standard_raw_checkpoint_unknown'}):
            raise ValueError('An explicit frozen Teacher bank with a rebuilt standard normalizer is required')

    def resolve_normalization(self,spec,root):
        self.normalizer_name=spec['normalizer_asset']
        registry=project_path('models/retrained/assets.json',root=root)
        records=json.loads(registry.read_bytes())
        if self.normalizer_name not in records:raise ValueError('Missing independently fitted standard normalizer')
        record=records[self.normalizer_name]
        proof=validate_record(self.normalizer_name,record,root=root,data_policy=POLICY)
        if proof.get('data_origin')!=POLICY:
            raise ValueError('Frozen Teacher bank requires independently fitted frozen-library statistics')
        self.normalizer_record=record
        return project_path(record['path'],root=root)

    def audit(self):
        for resolved,sha in self.shards.values():
            if file_sha256(resolved)!=sha:raise ValueError('Frozen Teacher source shard checksum differs')
        return dict(passed=True,data_origin=POLICY,data_policy=POLICY,games=len(self.rows),
            positions=int(self.bounds[-1]),shards=len(self.shards),input_pins=self.pins,
            historical_parameters_loaded=False,fresh_sgf_extraction=False)
