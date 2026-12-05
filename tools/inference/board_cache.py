"""Read pool-specific board features for the matching encoder checkpoint."""
from contextlib import closing
import json
from pathlib import Path
import sqlite3

import numpy as np

from .. import PROJECT_ROOT
from ..features.board_aggregates import BLOCK, FORMAT
from ..features.extract import FeatureReader
from ..features.index import file_sha256
from ..modeling.assets import manifest_path
from ..training.portability import checked_record


def read(pool, name, checkpoint_sha256, views, features_dir):
    root = Path(features_dir).resolve()
    recipe = f'historical_{name}_game_aggregates'
    with closing(sqlite3.connect((root/'index.sqlite').as_uri()+'?mode=ro', uri=True)) as db:
        known = db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='historical_view_axes'").fetchone()
        if not known:
            return None
        rows = db.execute('''SELECT a.game_id,a.color,s.path,s.sha256 FROM historical_view_axes a
            JOIN historical_sources h USING(source_key) JOIN extractors e USING(extractor_id)
            JOIN shards s USING(shard_id) WHERE e.name=? AND e.profile=? AND e.weights_sha256=?
            AND h.origin='historical_import' AND json_extract(h.metadata_json,'$.destination_pool')=?
            AND json_extract(h.metadata_json,'$.aggregate_format')=?''',
            (recipe, name, checkpoint_sha256, f'"{pool}"', f'"{FORMAT}"')).fetchall()
    if not rows:
        return None
    if len(rows) != len(views) or {(game, color) for game, color, _, _ in rows} != set(views):
        raise ValueError(f'Archived board feature axes differ: {pool}/{name}')
    for relative, sha in {(path, digest) for _, _, path, digest in rows}:
        path = (root / relative).resolve()
        path.relative_to(root)
        if file_sha256(path) != sha:
            raise ValueError(f'Archived board feature shard SHA differs: {relative}')
    with closing(FeatureReader(recipe, root, cache_shards=1, read_only=True)) as reader:
        return np.concatenate([row[BLOCK] for row in reader.get(views, [BLOCK])])


def read_training_export(pool, name, checkpoint_sha256, views, features_dir, *, root=PROJECT_ROOT):
    """Read the rebuilt checkpoint's verified CUDA export in canonical pool order."""
    record = json.loads(manifest_path().read_bytes())[name]
    path = checked_record(dict(path=record['receipt'], sha256=record['receipt_sha256']), root=root)
    receipt = json.loads(path.read_bytes())
    if receipt['asset_name'] != name or receipt['output_sha256'] != checkpoint_sha256:
        raise ValueError(f'Board training export belongs to another checkpoint: {name}')
    scope = {'pub2': 'public2', 'priv2': 'private2'}[pool]
    export = checked_record(receipt['evaluation_embeddings'][scope], root=root, base=path.parent)
    with closing(sqlite3.connect((Path(features_dir)/'index.sqlite').resolve().as_uri()+'?mode=ro', uri=True)) as db:
        rows = db.execute("""SELECT game_id,color,role,item_id,slot,player_id FROM memberships
                             WHERE dataset='official' AND pool=?""", (pool,))
        keys_by_view = {(game, color): f'c|{player}|{item}' if role == 'reference' else f'q|{item}|{slot-1}'
                        for game, color, role, item, slot, player in rows}
    expected = [keys_by_view[view] for view in views]
    with np.load(export, allow_pickle=False) as source:
        keys, values = source['keys'], source['embeddings']
    order = {key: i for i, key in enumerate(keys)}
    if len(keys) != len(expected) or len(order) != len(keys) or order.keys() != set(expected):
        raise ValueError(f'Board training export axes differ: {pool}/{name}')
    if values.shape != (len(keys), 256) or values.dtype != np.float16 or not np.isfinite(values).all():
        raise ValueError(f'Invalid CUDA board embeddings: {pool}/{name}')
    return values[[order[key] for key in expected]]
