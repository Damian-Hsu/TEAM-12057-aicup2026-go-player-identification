"""Read frozen relation games through verified memory maps."""

from collections import defaultdict
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np

from .. import PROJECT_ROOT
from ..features.index import file_sha256
from ..features.shard_arrays import read_arrays
from ..training.deep50_mmap import BANK, CACHE, open_cache
from ..training.portability import project_path
from .frozen_human_source_bank import FrozenHumanSourceBank
from .frozen_relation_source_bank import FrozenRelationSourceBank, RECIPES


_DEEP_RECIPES = (RECIPES['balanced_train'], RECIPES['base_extra'])
_BLOCKS = ('board_mean384', 'played384', 'turns')


class FastFrozenRelationSourceBank(FrozenRelationSourceBank):
    """Reuse verified Deep50 FP16 data and retain maps of stored shards across steps."""

    def __init__(self, config, *, data_policy, root=PROJECT_ROOT, reader=None):
        self.values = None
        self.stored = {}
        self.compressed = set()
        self.deep_views = {}
        super().__init__(config, data_policy=data_policy, root=root, reader=reader)
        with ExitStack() as cleanup:
            cleanup.callback(self.close)
            self.paths = {path: project_path(path, root=self.root, base=self.root/'_features')
                          for path in self.shards}
            source = Path(__file__).resolve().relative_to(PROJECT_ROOT).as_posix()
            self.acceleration = dict(mode='verified_primary_memory_maps',
                                     source=source, source_sha256=file_sha256(self.root/source),
                                     deep50_mmap=None)
            cache = self.root/CACHE
            if cache.is_dir():
                self._attach_deep50(cache)
            cleanup.pop_all()

    def _attach_deep50(self, cache):
        # The original cache receipt binds every FP16 row and the ordered Deep50 roster.
        with FrozenHumanSourceBank(project_path(BANK, root=self.root), root=self.root) as deep:
            deep_order = {row: i for i, row in enumerate(deep.rows)}
            query = '''SELECT f.game_id,f.color,e.name,s.path,f.row_start,f.n_rows,a.physical_game_id
                FROM features f JOIN extractors e USING(extractor_id) JOIN shards s USING(shard_id)
                JOIN historical_view_axes a USING(game_id,color,extractor_id,shard_id,row_start,n_rows)
                WHERE e.name IN (?,?)'''
            index = self.readers[_DEEP_RECIPES[0]].index
            physical = {(row[0], row[1], row[2], row[3], row[4], row[5]): row[6]
                        for row in index.db.execute(query, _DEEP_RECIPES)}
            shard_views = defaultdict(set)
            for key, row in self.records.items():
                sgf, color, recipe, game, count, start, path, sha = row[:8]
                if recipe not in _DEEP_RECIPES:
                    continue
                i = deep_order[(sgf, game, color, recipe, count, path, sha)]
                physical_id = physical[(game, color, recipe, path, start, count)]
                shard_views[path].add((physical_id, color, start, start+count))
                self.deep_views[key] = (int(deep.bounds[i]), int(deep.bounds[i+1]), deep.turns[i])

            for path, expected in shard_views.items():
                with np.load(self.paths[path], allow_pickle=False) as shard:
                    offsets = shard['offsets']
                    actual = set(zip(shard['game_id'], shard['color'], offsets[:-1], offsets[1:], strict=True))
                if not expected <= actual:
                    raise ValueError('Deep50 physical feature axes differ from the primary index: '+path)

            receipt_path = project_path(f'{CACHE}/receipt.json', root=self.root)
            receipt = json.loads(receipt_path.read_bytes())
            self.values = open_cache(deep, cache)
            self.acceleration['deep50_mmap'] = dict(receipt=f'{CACHE}/receipt.json',
                receipt_sha256=file_sha256(receipt_path), file_sha256=receipt['file_sha256'],
                axis_sha256=receipt['axis_sha256'], ordered_source_sha256=deep.pins['primary_source_order_sha256'],
                views=len(self.deep_views), shards=len(shard_views))

    def game(self, key):
        """Return original FP16 rows, exact SGF turns and game color in source order."""
        key = str(key)
        row = self.records[key]
        _, color, recipe, game, count, start, path, sha, extractor = row[:9]
        if path in self.compressed:
            return super().game(key)
        self._verify_shard(path)
        db = self.readers[recipe].index.db
        current = db.execute('''SELECT f.n_rows,f.row_start,s.path,s.sha256 FROM features f
            JOIN shards s USING(shard_id) WHERE f.game_id=? AND f.color=? AND f.extractor_id=?''',
            (game, color, extractor)).fetchone()
        if current != (count, start, path, sha):
            raise ValueError('Frozen relation indexed location changed')

        if key in self.deep_views:
            lo, hi, turns = self.deep_views[key]
            raw = self.values[lo:hi].copy()
        else:
            if path not in self.stored:
                with zipfile.ZipFile(self.paths[path]) as archive:
                    if any(entry.compress_type != zipfile.ZIP_STORED for entry in archive.infolist()):
                        self.compressed.add(path)
                        return super().game(key)
                arrays = read_arrays(self.paths[path], mmap_stored=True)
                self.stored[path] = tuple(arrays[name] for name in _BLOCKS)
            board_mean, played, ply = self.stored[path]
            stop = start+count
            raw = np.concatenate((board_mean[start:stop], played[start:stop]), axis=1)
            turns = ply[start:stop].copy()

        if hashlib.sha256(turns.tobytes()).hexdigest() != self.meta.at[key, 'ply_sha256']:
            raise ValueError('Frozen relation turn order differs from regenerated raw SGF')
        if raw.dtype != np.float16 or raw.shape != (count, 768) or not np.isfinite(raw).all():
            raise ValueError('Frozen relation raw FP16 blocks differ')
        self.summary['neural_values_read'] = True
        return raw, turns, color

    def close(self):
        """Release the Deep50 map, stored shard maps and inherited primary readers."""
        if self.values is not None:
            self.values._mmap.close()
            self.values = None
        for arrays in self.stored.values():
            for array in arrays:
                array._mmap.close()
        self.stored.clear()
        super().close()
