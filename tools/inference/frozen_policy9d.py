"""Read verified raw and supplemental 9D measurements within one official pool."""
from contextlib import ExitStack, closing
import json
from pathlib import Path

import numpy as np

from .. import FEATURES_DIR
from ..features.extract import FeatureReader
from ..features.import_official_policy_archive import LANES, NAME, PARENT
from ..features.index import FeatureIndex, file_sha256
from .pools import load_pool

DTYPES = {"board_mean384": np.dtype("<f2"), "played384": np.dtype("<f2"),
          "policy_centered384": np.dtype("<f2"), "scalars5": np.dtype("<f4")}


class FrozenOfficialPolicy9D:
    def __init__(self, pool, features_dir=FEATURES_DIR):
        if pool not in LANES:
            raise ValueError("Official frozen policy 9D is available only for Public2 and Private2")
        self.root = Path(features_dir).resolve()
        self.pool = pool
        self.views = set(load_pool(pool, self.root).views)
        self.locations, self.identity = self._bind()
        self.verified = {}
        self.stack = ExitStack()
        try:
            self.readers = {name: self.stack.enter_context(closing(FeatureReader(
                name, self.root, read_only=True, cache_shards=2, mmap_stored=True)))
                for name in (PARENT, NAME)}
        except BaseException:
            self.stack.close()
            raise

    def _bind(self):
        pool, root = self.pool, self.root
        raw_source = f"recovery/raw_official_import/{pool}/source.sqlite"
        policy_source = f"recovery/historical_policy9d_official_import/{pool}/source.sqlite"
        with FeatureIndex(root / "index.sqlite", read_only=True) as index:
            db = index.db
            db.execute("BEGIN")
            extractors = {
                name: (profile, weights, config)
                for name, profile, weights, config in db.execute("""
                    SELECT name,profile,weights_sha256,config_sha256 FROM extractors WHERE name IN (?,?)
                """, (PARENT, NAME))
            }
            if NAME not in extractors:
                raise LookupError(f"{pool}: registered official 9D policy supplement is missing")
            if PARENT not in extractors or extractors[PARENT][0] != "inverse_rank_1" or extractors[PARENT][:2] != extractors[NAME][:2]:
                raise ValueError(f"{pool}: official 9D archive profile or network differs")
            proofs = {}
            for path in (raw_source, policy_source):
                rows = db.execute("""
                    SELECT source_key,metadata_json FROM historical_sources
                    WHERE source_path=? AND origin='historical_import' AND acceptance_eligible=0
                """, (path,)).fetchall()
                if len(rows) != 1:
                    raise LookupError(f"{pool}: missing or ambiguous registered 9D source: {path}")
                key, value = rows[0]
                proof = {name: json.loads(field) for name, field in json.loads(value).items()
                         if name in ("import_complete", "destination_dataset", "destination_pool",
                                     "roster_sha256", "source_plan", "supplemental_to", "source_receipts")}
                if proof.get("destination_dataset") != "official" or proof.get("destination_pool") != pool:
                    raise ValueError(f"{pool}: registered 9D source was bound to another scope")
                proofs[path] = key, proof
            raw_key, raw = proofs[raw_source]
            policy_key, policy = proofs[policy_source]
            plan = policy["source_plan"]
            if (policy.get("import_complete") is not True or policy.get("supplemental_to") != PARENT
                    or plan["pool"] != pool or plan["views"] != len(self.views)
                    or plan["roster_sha256"] != raw["roster_sha256"]
                    or plan["config_sha256"] != extractors[NAME][2]
                    or plan["recipe"]["protocol"]["model_sha256"] != extractors[NAME][1]):
                raise ValueError(f"{pool}: official 9D policy supplement does not bind its raw parent")
            parents = {r["receipt"]["packet"]: r["receipt"]["input_sha256"] for r in raw["source_receipts"]}
            supplements = {Path(job["filename"]).stem: job["source_input_sha256"] for job in plan["jobs"]}
            if len(supplements) != len(plan["jobs"]) or supplements != parents:
                raise ValueError(f"{pool}: official 9D raw and policy packet input SHA differs")
            locations = {}
            for name, source_key in ((PARENT, raw_key), (NAME, policy_key)):
                bound = {}
                for game, color, path, start, count, sha in db.execute("""
                    SELECT f.game_id,f.color,s.path,f.row_start,f.n_rows,s.sha256 FROM features f
                    JOIN extractors e USING(extractor_id) JOIN shards s USING(shard_id)
                    JOIN historical_view_axes a ON a.shard_id=f.shard_id AND a.extractor_id=f.extractor_id
                        AND a.game_id=f.game_id AND a.color=f.color AND a.n_rows=f.n_rows AND a.row_start=f.row_start
                    WHERE e.name=? AND a.source_key=?
                """, (name, source_key)):
                    view = (game, color)
                    if view in bound:
                        raise ValueError(f"{pool}: repeated 9D source view")
                    bound[view] = path, start, count, sha
                if set(bound) != self.views:
                    raise LookupError(f"{pool}: official 9D coverage differs for {name}")
                locations[name] = bound
        if any(locations[PARENT][view][2] != locations[NAME][view][2] for view in self.views):
            raise ValueError(f"{pool}: 9D raw and policy move counts differ")
        identity = dict(weights_sha256=extractors[PARENT][1], raw_config_sha256=extractors[PARENT][2],
                        policy_config_sha256=extractors[NAME][2], raw_source_key=raw_key, policy_source_key=policy_key)
        return locations, identity

    def _verified_path(self, relative, sha):
        path = (self.root / relative).resolve()
        path.relative_to(self.root)
        stat = path.stat()
        version = (stat.st_size, stat.st_mtime_ns, sha)
        if self.verified.get(relative) != version:
            if file_sha256(path) != sha:
                raise ValueError(f"{self.pool}: official 9D archive shard SHA differs")
            self.verified[relative] = version
        return version

    def locate(self, views):
        return [self.locations[PARENT][view][:3] for view in views]

    def get(self, views):
        """Return raw FP16, centered FP16 and original scalar FP32 blocks in view order."""
        if any(view not in self.views for view in views):
            raise ValueError(f"{self.pool}: request includes a view from another pool")
        values = []
        for name, blocks in ((PARENT, ["board_mean384", "played384"]), (NAME, ["policy_centered384", "scalars5"])):
            reader = self.readers[name]
            rows = [self.locations[name][view] for view in views]
            pins = {(path, sha): self._verified_path(path, sha) for path, _, _, sha in rows}
            with reader.index.db as db:
                db.execute("BEGIN")
                current = reader.index.locate(reader.extractor_id, views)
                if list(current) != [row[:3] for row in rows]:
                    raise ValueError(f"{self.pool}: official 9D shard offsets changed")
                values.append(reader.get(views, blocks))
            if any(self._verified_path(*key) != version for key, version in pins.items()):
                raise ValueError(f"{self.pool}: official 9D shard changed during read")
        result = []
        for raw, policy in zip(*values, strict=True):
            if (raw["turns"].dtype != np.dtype("<i4") or policy["turns"].dtype != np.dtype("<i4")
                    or not np.array_equal(raw["turns"], policy["turns"])):
                raise ValueError(f"{self.pool}: official 9D own-turn axes differ")
            item = {**raw, **policy}
            for name, dtype in DTYPES.items():
                width = 5 if name == "scalars5" else 384
                if (item[name].dtype != dtype or item[name].shape != (len(raw["turns"]), width)
                        or not np.isfinite(item[name]).all()):
                    raise ValueError(f"{self.pool}: official 9D block differs: {name}")
            result.append({name: np.array(value, copy=True) for name, value in item.items()})
        return result

    def close(self):
        self.stack.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
