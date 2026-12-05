"""Train new HumanSL CNN weights from the verified frozen primary library."""
import hashlib
import json
from pathlib import Path

from .. import PROJECT_ROOT
from ..training.acceptance import validate_record
from ..training.portability import project_path
from .indexed_human_source_bank import IndexedHumanSourceBank
from .temporal_cnn import file_sha256

SCHEMA='primary-index-frozen-human-source-bank.v1'
POLICY='verified_frozen_feature_library'


class FrozenHumanSourceBank(IndexedHumanSourceBank):
    def __init__(self,manifest_path,profile='three_k',*,root=PROJECT_ROOT):
        self.checkpoint_pool=None
        super().__init__(manifest_path,profile,root=root)
        self.root=Path(root).resolve()
        self.pins[self.normalizer_record['receipt']]=self.normalizer_record['receipt_sha256']
        for name in ('indexed_human_source_bank.py','frozen_human_source_bank.py'):
            path=self.root/'tools/modeling'/name
            self.pins[path.relative_to(self.root).as_posix()]=file_sha256(path)
        self.origin=POLICY
        self.summary.update(data_policy=POLICY,normalizer_asset=self.normalizer_name,
            historical_feature_values_read=True,historical_statistics_loaded=False,
            historical_checkpoints_loaded=False,fresh_sgf_extraction=False,
            normalization='raw FP16 -> bounded FP32 batch -> newly fitted normalizer',
            acceptance_eligible=False)
        try:self._configure_reader(json.loads(self.path.read_bytes()))
        except BaseException:
            self.close();raise

    def _configure_reader(self,spec):
        settings=spec.get('reader')
        if settings is None:return
        if (set(settings)!={'mode','checkpoint_budget_bytes','checkpoint_interval_bytes'}
                or settings['mode']!='ram_deflate_checkpoints'
                or any(type(settings[k]) is not int for k in ('checkpoint_budget_bytes','checkpoint_interval_bytes'))):
            raise ValueError('Invalid explicit RAM feature reader configuration')
        import psutil
        from ..features.seekable_arrays import CheckpointPool,SeekableFeatureReader
        budget=settings['checkpoint_budget_bytes']
        if psutil.virtual_memory().available<budget+4*1024**3:
            raise MemoryError('Keep four GiB available beyond the configured RAM feature checkpoint budget')
        self.checkpoint_pool=CheckpointPool(budget,settings['checkpoint_interval_bytes'])
        readers={}
        try:
            for name in self.readers:
                readers[name]=SeekableFeatureReader(name,self.root/'_features',read_only=True,cache_shards=8,
                    checkpoint_pool=self.checkpoint_pool)
        except BaseException:
            for reader in readers.values():reader.close()
            raise
        for reader in self.readers.values():reader.close()
        self.readers=readers
        path=self.root/'tools/features/seekable_arrays.py'
        self.pins[path.relative_to(self.root).as_posix()]=file_sha256(path)
        self.summary.update(reader=settings,feature_disk_cache_bytes=0)

    def close(self):
        super().close()
        if self.checkpoint_pool is not None:self.checkpoint_pool.clear()

    def validate_spec(self,spec,profile):
        if (spec.get('schema')!=SCHEMA or spec.get('data_policy')!=POLICY
                or spec.get('origin')!='historical_import' or spec.get('complete') is not True
                or spec.get('fresh_sgf_extraction') is not False or profile!='three_k'
                or spec.get('normalizer_asset')!='human_normalizer' or 'normalization' in spec):
            raise ValueError('An explicit frozen HumanSL bank with a rebuilt normalizer asset is required')

    def resolve_normalization(self,spec,root):
        self.normalizer_name=spec['normalizer_asset']
        registry=project_path('models/retrained/assets.json',root=root)
        records=json.loads(registry.read_bytes())
        if self.normalizer_name not in records:raise ValueError('Missing newly fitted HumanSL normalizer')
        record=records[self.normalizer_name]
        proof=validate_record(self.normalizer_name,record,root=root,data_policy=POLICY)
        if proof.get('data_origin')!=POLICY:
            raise ValueError('Frozen CNN requires its independently fitted frozen-library normalizer')
        self.normalizer_record=record
        return project_path(record['path'],root=root)

    def audit(self):
        for path,(resolved,expected) in self.shards.items():
            stat=resolved.stat()
            if file_sha256(resolved)!=expected:raise ValueError('Frozen HumanSL shard checksum differs')
            self.verified_shards[path]=(stat.st_size,stat.st_mtime_ns)
        return dict(passed=True,data_policy=POLICY,data_origin=POLICY,games=len(self.rows),
            positions=int(self.bounds[-1]),shards=len(self.shards),input_pins=self.pins,
            historical_parameters_loaded=False,fresh_sgf_extraction=False,
            source_order_sha256=self.pins['primary_source_order_sha256'],
            layout_sha256=hashlib.sha256(json.dumps({k:v.tolist() for k,v in self.layout.items()},
                sort_keys=True,separators=(',',':')).encode()).hexdigest())
