"""Read raw paired CNN training sequences from the verified frozen primary library."""
from collections import defaultdict
from pathlib import Path

import numpy as np
import psutil

from .. import PROJECT_ROOT
from ..features.index import file_sha256
from ..features.seekable_arrays import CheckpointPool, SeekableFeatureReader
from ..training.paired_source_axes import DEFAULT, NINE_D, THREE_K, bind
from ..training.portability import project_path

BLOCKS = ("board_mean384", "played384")


class PrimaryPairedSourceBank:
    """Consume bound physical rows with per-shard SHA and per-game own-turn checks."""

    def __init__(self, config=DEFAULT, *, root=PROJECT_ROOT, checkpoint_budget=1280 * 2**20):
        if psutil.virtual_memory().available < checkpoint_budget + 4 * 2**30:
            raise MemoryError("Paired source reader requires its checkpoint budget plus four GiB of RAM")
        self.root = Path(root).resolve()
        self.features = self.root / "_features"
        self.axes, self.rows, self.audit = bind(config, root=self.root)
        self.checkpoints = CheckpointPool(budget_bytes=checkpoint_budget)
        self.readers = {}
        self.verified = {}

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        for reader in self.readers.values():
            reader.close()
        self.readers.clear()
        self.checkpoints.clear()

    def pack(self, rows, arm, normalizers):
        from .paired_cnn import pack_raw_batch

        if arm not in ("3k3k", "3k9d"):
            raise ValueError("Expected paired 3k3k or 3k9d arm")
        norm3 = normalizers["3k"]
        norm9 = normalizers["9d"] if arm == "3k9d" else None
        three_k = self.read("3k", rows)
        nine_d = self.read("9d", rows) if arm == "3k9d" else None
        return pack_raw_batch(three_k, norm3, nine_d=nine_d, norm9=norm9)

    def _reader(self, name):
        if name not in self.readers:
            self.readers[name] = SeekableFeatureReader(name, self.features, read_only=True,
                cache_shards=16, checkpoint_pool=self.checkpoints)
        return self.readers[name]

    def _version(self, relative, sha):
        path = project_path(relative, base=self.features, root=self.root)
        stat = path.stat()
        version = stat.st_size, stat.st_mtime_ns
        if relative not in self.verified:
            if file_sha256(path) != sha:
                raise ValueError(f"Paired NPZ SHA differs: {relative}")
            self.verified[relative] = sha, version
        if self.verified[relative] != (sha, version):
            raise ValueError(f"Paired NPZ changed after source binding: {relative}")
        return version

    def read(self, profile, rows):
        """Return raw FP16 matrices in the requested order, including repeated rows."""
        if profile not in ("3k", "9d"):
            raise ValueError("Expected paired 3k or 9d source profile")
        rows = np.asarray(rows)
        if rows.ndim != 1 or rows.dtype.kind not in "iu" or np.any(rows >= len(self.rows)) or np.any(rows < 0):
            raise IndexError("Expected valid one-dimensional paired physical row indices")
        groups = defaultdict(list)
        for position, row in enumerate(rows):
            three_k, nine_d = self.rows[row]
            if profile == "3k":
                name = THREE_K[0] if row < 54000 else THREE_K[1]
                game, length, relative, sha, _, _, start = three_k
            else:
                name = NINE_D
                game, length, relative, sha, _, _, start = nine_d
            groups[name, relative, sha].append((position, row, game, length, start))
        result = [None] * len(rows)
        for (name, relative, sha), group in groups.items():
            self._version(relative, sha)
            reader = self._reader(name)
            views = [(game, self.axes["colors"][row]) for _, row, game, _, _ in group]
            with reader.index.db as db:
                db.execute("BEGIN")
                locations = reader.index.locate(reader.extractor_id, views)
                if any(location != (relative, start, length)
                       for location, (_, _, _, length, start) in zip(locations, group, strict=True)):
                    raise ValueError(f"Paired indexed locations changed after source binding: {relative}")
                values = reader.get(views, BLOCKS)
            self._version(relative, sha)
            for (position, row, _, length, _), value in zip(group, values, strict=True):
                if not np.array_equal(value["turns"], self.axes["turns"][row]):
                    raise ValueError(f"Paired {profile} own turns differ at physical row {row}")
                halves = [value[name] for name in BLOCKS]
                if any(half.dtype != np.dtype("<f2") or half.shape != (length, 384) for half in halves):
                    raise ValueError(f"Paired {profile} FP16 shape or storage differs at physical row {row}")
                result[position] = np.concatenate(halves, axis=1)
        return result
