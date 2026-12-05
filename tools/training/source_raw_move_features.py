"""Read the two original raw played-point blocks for source training."""

from collections import defaultdict
from contextlib import closing
import hashlib

import numpy as np

from ..features.extract import FeatureReader
from ..features.index import file_sha256
from ..features.register_archive import ro
from .portability import project_path
from .source_quality_workflow import EXTRACTOR

RECIPES = {'3K':EXTRACTOR,'9D':'historical_human_raw_paired_9d'}


def played_blocks(root, panel, profile):
    """Read raw played points keyed by source game, actor color and verified own plies."""
    _, rows, fields, _, _, _ = panel
    counts = np.asarray([row['n_rows'] for row in rows])
    offsets = np.r_[0,counts.cumsum()]
    groups = defaultdict(list)
    name = RECIPES[profile]
    features = root/'_features'
    raw = np.empty((offsets[-1],384),np.float16)
    with closing(ro(features/'index.sqlite')) as db:
        stored = {(f['game_id'],f['color']):f for f in db.execute('''SELECT game_id,color,shards.path,shards.sha256
            FROM features JOIN shards USING(shard_id) JOIN extractors ON extractors.extractor_id=features.extractor_id
            WHERE extractors.name=?''',(name,))}
    for i, row in enumerate(rows):
        key = row['game_id'],row['color']
        groups[stored[key]['path']].append((i,key))
    hashes = {}
    with closing(FeatureReader(name,features,read_only=True,mmap_stored=True)) as reader:
        for rel, pairs in groups.items():
            keys = [key for _,key in pairs]
            sha = file_sha256(project_path(rel,base=features,root=root))
            if sha!=stored[keys[0]]['sha256']:
                raise ValueError('Source played-point shard fingerprint differs')
            hashes[rel] = sha
            for (i,_),values in zip(pairs,reader.get(keys,['played384']),strict=True):
                ply = np.asarray(values['turns'],dtype='<i4')
                block = values['played384']
                if (block.dtype!=np.float16 or len(block)!=counts[i]
                        or hashlib.sha256(ply.tobytes()).hexdigest()!=fields[i]['own_turns_sha256']):
                    raise ValueError('Source played-point precision or ply order differs')
                raw[offsets[i]:offsets[i+1]] = block
    return raw, offsets, dict(recipe=name,views=len(rows),positions=int(offsets[-1]),shards=hashes)
