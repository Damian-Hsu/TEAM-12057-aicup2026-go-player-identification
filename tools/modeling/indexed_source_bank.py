"""Read historical source sequences in original order from the primary feature index."""
from collections import Counter
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3

import numpy as np

from .. import PROJECT_ROOT
from ..features.extract import FeatureReader
from ..training.portability import checked_record, project_path
from .temporal_cnn import ExternalFeatureBank, file_sha256


class IndexedSourceBank(ExternalFeatureBank):
    """Comparison-only bank with bounded reads and original CPU FP32 normalization."""
    def __init__(self, manifest_path, profile='standard', *, root=PROJECT_ROOT):
        root = Path(root).resolve()
        self.path = Path(manifest_path).resolve()
        self.path.relative_to(root)
        spec = json.loads(self.path.read_text(encoding='utf8'))
        self.validate_spec(spec,profile)
        index = project_path(spec['index'], root=root)
        if index != root/'_features/index.sqlite':
            raise ValueError('Source sequences must be resolved through the primary feature index')
        self.normalization_path = self.resolve_normalization(spec,root)
        with np.load(self.normalization_path, allow_pickle=False) as norm:
            self.mean, self.std = norm['mean'], norm['std']
        if (self.mean.shape != (768,) or self.std.shape != (768,) or self.mean.dtype != np.float32
                or self.std.dtype != np.float32 or not np.isfinite(self.mean).all()
                or not np.isfinite(self.std).all() or np.any(self.std <= 0)):
            raise ValueError('Original finite FP32 mean/std with positive scales required')
        source_hashes=spec.get('source_roster_manifest_sha256s')
        if source_hashes is None:source_hashes=[spec['source_roster_manifest_sha256']]
        if not isinstance(source_hashes,list) or not source_hashes:
            raise ValueError('Pinned original source roster identities are required')
        with closing(sqlite3.connect(index.as_uri()+'?mode=ro', uri=True)) as db:
            sources = []
            for key, text in db.execute('SELECT source_key,metadata_json FROM historical_sources'):
                meta = json.loads(text)
                plan = json.loads(meta.get('source_plan', '{}'))
                if set(source_hashes)&set(plan.get('source_proofs', {}).values()):
                    if json.loads(meta['origin']) != 'historical_import' or json.loads(meta['acceptance_eligible']) is not False:
                        raise ValueError('Source registry origin differs from the historical contract')
                    sources.append(key)
            if not sources:
                raise LookupError('The original source roster is not registered in the primary index')
            marks = ','.join('?' for _ in sources)
            rows = db.execute(f'''SELECT h.archive_row, f.game_id, f.color, e.name,
                json_extract(h.payload_json,'$.source_key'), json_extract(h.payload_json,'$.training_role'),
                json_extract(h.payload_json,'$.class_index'), json_extract(h.payload_json,'$.original_ply_sha256'),
                f.n_rows, s.path, s.sha256 FROM historical_roster_rows h
                JOIN features f ON f.game_id=json_extract(h.payload_json,'$.game_id')
                    AND f.color=json_extract(h.payload_json,'$.color')
                    AND f.extractor_id=json_extract(h.payload_json,'$.extractor_id')
                JOIN shards s ON s.shard_id=f.shard_id JOIN extractors e ON e.extractor_id=f.extractor_id
                WHERE h.source_key IN ({marks}) ORDER BY h.archive_row''', sources).fetchall()
        ordered_layout=None
        roster_path=None
        if 'roster' in spec:
            roster_path=checked_record(spec['roster'],root=root)
            with np.load(roster_path,allow_pickle=False) as archive:
                ordered_layout={key:archive[key] for key in ('game_keys','game_color','labels','training','holdout')}
            requested=[tuple(json.loads(str(key))) for key in ordered_layout['game_keys']]
            if len(requested)!=spec['games'] or len(set(requested))!=len(requested):
                raise ValueError('Invalid ordered source roster keys')
            training,held=ordered_layout['training'],ordered_layout['holdout']
            if (any(v.ndim!=1 or v.dtype.kind not in 'iu' for v in (training,held))
                    or not np.array_equal(np.sort(np.r_[training,held]),np.arange(len(requested)))):
                raise ValueError('Source roster requires an exact disjoint training/holdout partition')
            if (ordered_layout['labels'].shape!=(len(requested),) or ordered_layout['labels'].dtype.kind not in 'iu'
                    or ordered_layout['game_color'].shape!=(len(requested),)):
                raise ValueError('Invalid source roster labels/colors')
            roles=np.full(len(requested),'train',dtype='<U7');roles[held]='holdout'
            lookup={}
            for row in rows:
                key=tuple(json.loads(row[4]))
                if key in lookup and tuple(lookup[key][j] for j in (1,2,3,7,8,9,10))!=tuple(row[j] for j in (1,2,3,7,8,9,10)):
                    raise ValueError('Ambiguous raw source identity in primary index')
                lookup[key]=row
            missing=sum(key not in lookup for key in requested)
            if missing:raise LookupError(f'Source roster needs {missing} unregistered game/color views')
            rows=[(i,*lookup[key][1:4],json.dumps(list(key)),str(roles[i]),int(ordered_layout['labels'][i]),*lookup[key][7:])
                  for i,key in enumerate(requested)]
            np.testing.assert_array_equal(ordered_layout['game_color'],np.array([r[2] for r in rows]))
        elif [r[0] for r in rows] != list(range(spec['games'])):
            raise ValueError('Original source order is incomplete or duplicated')
        if any(r[3] not in spec['extractors'] or r[5] not in ('train', 'holdout') for r in rows):
            raise ValueError('Source recipe or training role differs from the contract')
        self.rows = rows
        self.width, self.already_normalized = 768, True
        self.bounds = np.r_[0, np.cumsum([r[8] for r in rows], dtype=np.int64)]
        self.game_keys = np.array([r[4] for r in rows], dtype=str)
        self.game_color = np.array([r[2] for r in rows], dtype=str)
        labels = np.array([r[6] for r in rows], dtype=np.int64)
        training = ordered_layout['training'] if ordered_layout is not None else np.array([r[0] for r in rows if r[5] == 'train'], dtype=np.int64)
        held = ordered_layout['holdout'] if ordered_layout is not None else np.array([r[0] for r in rows if r[5] == 'holdout'], dtype=np.int64)
        if (len(set(self.game_keys)) != len(rows) or np.any(np.diff(self.bounds) <= 0)
                or int(self.bounds[-1]) != spec['positions'] or len(training) != spec['training_games']
                or len(held) != spec['holdout_games'] or labels.min() < 0 or labels.max() >= spec['classes']):
            raise ValueError('Original source dimensions, classes or split differ')
        if spec.get('training_prefix') and not np.array_equal(training, np.arange(len(training))):
            raise ValueError('Original training-prefix order differs')
        self.layout = dict(bounds=self.bounds, game_keys=self.game_keys, game_color=self.game_color,
                           labels=labels, training=training, holdout=held)
        self.pins = {self.path.relative_to(root).as_posix(): file_sha256(self.path),
                     self.normalization_path.relative_to(root).as_posix(): file_sha256(self.normalization_path)}
        if roster_path is not None:self.pins[roster_path.relative_to(root).as_posix()]=file_sha256(roster_path)
        shards = {}
        for *_, path, sha in rows:
            if path in shards and shards[path] != sha:
                raise ValueError('Conflicting primary shard SHA')
            shards[path] = sha
        for path, sha in shards.items():
            resolved = project_path(path, root=root, base=index.parent)
            if file_sha256(resolved) != sha:
                raise ValueError('Primary source shard SHA differs')
        self.shards={path:(project_path(path,root=root,base=index.parent),sha) for path,sha in shards.items()}
        self.pins['primary_source_order_sha256'] = hashlib.sha256(json.dumps(rows, separators=(',', ':')).encode()).hexdigest()
        self.pins['primary_shards_sha256'] = hashlib.sha256(json.dumps(sorted(shards.items()), separators=(',', ':')).encode()).hexdigest()
        self.readers = {name: FeatureReader(name, index.parent, cache_shards=8,
                         read_only=True, mmap_stored=True) for name in sorted({r[3] for r in rows})}
        self.origin = 'historical_import'
        self.acceptance_eligible = False
        self.summary = dict(games=len(rows), positions=int(self.bounds[-1]), source_roles=dict(Counter(r[5] for r in rows)),
                            shards=len(shards), recipes=dict(Counter(r[3] for r in rows)),
                            dtype='float32', normalization='CPU NumPy FP32 (raw-mean)/std before padding',
                            materialized_feature_bytes=0, primary_index_written=False, acceptance_eligible=False)

    def validate_spec(self,spec,profile):
        if (spec['schema'] != 'primary-index-source-bank.v1' or profile != 'standard'
                or spec['origin'] != 'historical_import' or spec['acceptance_eligible'] is not False):
            raise ValueError('Explicit historical standard source-bank contract required')

    def resolve_normalization(self,spec,root):
        return checked_record(spec['normalization'],root=root)

    def read_raw_game(self, index):
        if not 0 <= int(index) < len(self.rows):
            raise IndexError(index)
        _, gid, color, recipe, _, _, _, turns_sha, count, _, _ = self.rows[int(index)]
        value = self.readers[recipe].get([(gid, color)], ['board_mean384', 'played384'])[0]
        if hashlib.sha256(np.asarray(value['turns'], dtype='<i4').tobytes()).hexdigest() != turns_sha:
            raise ValueError('Original source ply order differs')
        raw = np.concatenate((value['board_mean384'], value['played384']), axis=1)
        if raw.dtype != np.float32 or raw.shape != (count, 768):
            raise ValueError('Source raw FP32 sequence differs')
        return raw

    def read_game(self, index):
        return (self.read_raw_game(index)-self.mean)/self.std

    def materialize_fp32(self, normalization=None):
        raise MemoryError('Indexed source banks use read_game()/batch(); full feature materialization is disabled')

    def close(self):
        for reader in self.readers.values():
            reader.close()
        self.readers.clear()
