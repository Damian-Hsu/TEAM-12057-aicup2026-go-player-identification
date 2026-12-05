"""Use indexed feature shards directly, preserving complete sequences and source dtypes."""
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch

from .. import FEATURES_DIR
from ..features.extract import FeatureReader
from ..features.index import file_sha256
from ..features.standard_official_archive import NAME as STANDARD_OFFICIAL_ARCHIVE
from ..features.official_raw import reader_recipe
from ..features.recipes import OFFICIAL_STANDARD_CNN
from .temporal_cnn import ExternalFeatureBank


class IndexedFeatureBank(ExternalFeatureBank):
    def __init__(self, extractor, views, features_dir=FEATURES_DIR, *, read_only=False, archive_pool=None):
        self.views = list(views)
        bank_type = IndexedOfficialTeacherBank if extractor == 'katago_standard_hd' else IndexedRelationBank
        self.sequence = (bank_type(extractor,self.views,features_dir,archive_pool=archive_pool)
                         if archive_pool is not None else None)
        self.standard_cnn_contract = (isinstance(self.sequence, IndexedOfficialTeacherBank)
                                      or reader_recipe(extractor)[0] == OFFICIAL_STANDARD_CNN)
        self.reader = (self.sequence.reader if self.sequence else
                       FeatureReader(extractor, features_dir, cache_shards=2, read_only=read_only))
        self.width = 768
        self.already_normalized = False
        self.game_keys = np.array([f'{g}:{c}' for g, c in self.views])
        self.game_color = np.array([c for _, c in self.views])
        locations = (self.sequence.locations if self.sequence else
                     list(self.reader.index.locate(self.reader.extractor_id, self.views)))
        self.disk_order = np.array(sorted(range(len(locations)), key=lambda i: (locations[i][0], locations[i][1])))
        sizes = np.array([n for _, _, n in locations], dtype=np.int64)
        if np.any(sizes <= 0):
            raise ValueError('Empty target-player sequence')
        self.bounds = np.r_[0, sizes.cumsum()]
        self.layout = dict(bounds=self.bounds, game_keys=self.game_keys, game_color=self.game_color)

    def read_game(self, index):
        if self.sequence:
            return self.sequence.game(self.sequence.keys[int(index)])[0]
        blocks = self.reader.get([self.views[int(index)]], ['board_mean384', 'played384'])[0]
        return np.concatenate((blocks['board_mean384'], blocks['played384']), axis=1)

    def batch(self, rows, normalization, device='cpu', mask_mode='masked_fill'):
        if not self.standard_cnn_contract:
            return super().batch(rows, normalization, device, mask_mode)
        rows = np.asarray(rows, dtype=np.int64)
        sizes = np.diff(self.bounds)[rows]
        data = np.zeros((len(rows), self.width, int(sizes.max())), dtype=np.float32)
        mean, std = (tensor.numpy() for tensor in normalization)
        for j, row in enumerate(rows):
            normalized = (self.read_game(row) - mean) / std
            data[j, :, :sizes[j]] = normalized.T
        mask = np.arange(data.shape[-1])[None, :] < sizes[:, None]
        return torch.from_numpy(data).to(device), torch.from_numpy(mask[:, None]).to(device)

    def close(self):
        if self.sequence:
            self.sequence.close()
        else:
            self.reader.close()
            self.reader._cache.clear()

    def materialize_fp32(self, normalization=None):
        result = np.empty((int(self.bounds[-1]), self.width), dtype=np.float32)
        for i in range(len(self.views)):
            value = self.read_game(i).astype(np.float32)
            if normalization is not None:
                value = (value-normalization[0])/normalization[1]
            result[self.bounds[i]:self.bounds[i+1]] = value
        return result


from .relation import FeatureBank as RelationFeatureBank
from .paired_cnn import Bank as PairedFeatureBank, read_norm


class IndexedRelationBank(RelationFeatureBank):
    """The relation model's keyed sequence interface, backed by the same index."""
    profiles = {'humansl_3k': '3k', 'humansl_9d': '9d'}
    archive_recipes = {
        '3k': ('katago_humansl_3k', 'historical_human_centered_3k'),
        '9d': ('katago_humansl_9d', 'historical_human_raw_9d'),
    }

    def __init__(self, extractor, views, features_dir=FEATURES_DIR, *, archive_pool=None):
        if extractor not in self.profiles:
            raise ValueError('Indexed sequence extractor is unsupported for this reader')
        profile=self.profiles[extractor]
        if archive_pool is not None:
            if archive_pool not in ('pub2','priv2'):
                raise ValueError('Official archived features require Public2 or Private2')
            family, extractor = self.archive_recipes[profile]
        self.root=Path(features_dir).resolve()
        self.reader = FeatureReader(extractor, features_dir, cache_shards=2,read_only=archive_pool is not None)
        self.views = list(views)
        # Validate complete coverage before any model forward pass.
        with ExitStack() as failures:
            failures.callback(self.close)
            self.locations=list(self.reader.index.locate(self.reader.extractor_id, self.views))
            self.archive_rows={};self.archive_sources=[];self.checked_paths={}
            if archive_pool is not None:self._bind_archive(archive_pool,family,extractor,self.locations)
            failures.pop_all()
        self.keys = [f'{g}:{c}' for g,c in self.views]
        self.lookup = dict(zip(self.keys,self.views,strict=True))
        self.input_manifests = [dict(teacher='humansl', profile=profile,
                                    representation='raw', all_own_moves=True)]

    def _bind_archive(self,pool,family,extractor,locations):
        db=self.reader.index.db
        rows=db.execute('''SELECT a.game_id,a.color,s.path,s.sha256,a.row_start,a.n_rows,h.source_key
            FROM historical_sources h JOIN historical_view_axes a USING(source_key)
            JOIN shards s ON s.shard_id=a.shard_id
            WHERE h.origin='historical_import' AND h.acceptance_eligible=0 AND a.extractor_id=?
            AND json_extract(h.metadata_json,'$.destination_dataset')='"official"'
            AND json_extract(h.metadata_json,'$.destination_pool')=?
            AND json_extract(h.metadata_json,'$.import_complete')='true' ''',
            (self.reader.extractor_id,'"'+pool+'"')).fetchall()
        self.archive_rows={(gid,color):(path,sha,start,count) for gid,color,path,sha,start,count,_ in rows}
        self.archive_sources=sorted({key for *_,key in rows})
        if len(rows)!=len(self.archive_rows) or not self.archive_sources:
            raise ValueError('Ambiguous or missing archived official pool sources')
        prefix=f'{family}/official/{pool}/{extractor}/'
        for view,location in zip(self.views,locations,strict=True):
            path,_,start,count=self.archive_rows[view]
            if not path.startswith(prefix) or location!=(path,start,count) or count<=0:
                raise ValueError('Archived feature slice does not match the selected pool')

    def game(self, key):
        view = self.lookup[str(key)]
        x = self.get([view], ['board_mean384','played384'])[0]
        return np.concatenate((x['board_mean384'],x['played384']),axis=1), x['turns'], view[1]

    def get(self, views, blocks=None):
        for view in views if self.archive_rows else ():
            relative,sha,_,_=self.archive_rows[view]
            path=(self.root/relative).resolve();path.relative_to(self.root)
            if relative not in self.checked_paths:
                if file_sha256(path)!=sha:raise ValueError('Archived official feature shard SHA differs')
                self.checked_paths[relative]=sha
        return self.reader.get(views, blocks)

    def close(self):
        self.reader.close()
        self.reader._cache.clear()


class IndexedOfficialTeacherBank(IndexedRelationBank):
    """Read only the historical recipe for the updated official Teacher CNNs."""
    profiles = {'katago_standard_hd': 'standard'}
    archive_recipes = {'standard': ('katago_teacher', STANDARD_OFFICIAL_ARCHIVE)}


class IndexedPairedBank(PairedFeatureBank):
    def __init__(self, views, norm3, norm9=None, features_dir=FEATURES_DIR, *, archive_pool=None):
        self.raw = {}
        self.norm = {3: read_norm(norm3)}
        try:
            self.raw[3] = IndexedRelationBank('humansl_3k',views,features_dir,archive_pool=archive_pool)
            if norm9 is not None:
                self.norm[9] = read_norm(norm9)
                self.raw[9] = IndexedRelationBank('humansl_9d',views,features_dir,archive_pool=archive_pool)
            self.keys = self.raw[3].keys
            self.identity = {k: {} for k in self.raw}
        except BaseException:
            self.close()
            raise
