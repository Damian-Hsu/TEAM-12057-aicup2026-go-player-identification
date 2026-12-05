"""Score original-format pools from indexed aggregates or explicit raw features.

score requires the original-format geometry of 400 candidates with 100 references each. FrozenOriginalPool reads the
declared historical EL_all/M_all/MS game aggregates from the primary library;
aggregate provides the independent per-move path. Both use the same source
statistics and ranking formula.
"""
import hashlib
import json
from pathlib import Path
import numpy as np

from .. import FEATURES_DIR, MODELS_DIR
from ..features.katago import own_turns, sample_turns
from ..modeling.indexed_bank import IndexedFeatureBank
from ..modeling.bayesian_matching import allmoves_features, game_features, zscore, canonical_opening, opening_scores, add_opening, sinkhorn_log
from ..modeling.source_statistics import rank
from .workspace import pool_directory
from .pools import load_pool,game_sgfs
from ..modeling.assets import asset
from ..progress import track


def aggregate_game(values,sgf,color):
    """Return one game's original EL_all, M_all and MS vectors from raw768.

    values must be (len(own_turns(sgf, color)), 768) in chronological target-player
    order. Accumulate the original 40-ply bins in FP64, store their sums in FP32,
    and retain the original zero-padded sample16 contract for MS. Invalid shape or
    an empty target sequence raises ValueError. No files or parameters are changed.
    """
    turns = np.asarray(own_turns(sgf,color),dtype=np.int64)
    if values.shape != (len(turns),768) or not len(turns):
        raise ValueError('Need the complete raw chronological target-player sequence')
    bins = np.minimum(turns//40,9)
    sums = np.zeros((1,10,768),np.float64)
    counts = np.zeros((1,10),np.int32)
    np.add.at(sums[0],bins,values.astype(np.float64))
    np.add.at(counts[0],bins,1)
    features = allmoves_features(sums.astype(np.float32),counts)
    selected = values[np.isin(turns,sample_turns(sgf,color))]
    sample = np.zeros((1,16,768),np.float32)
    sample[0,:len(selected)] = selected
    features['MS'] = game_features(sample)['MS']
    return {k:v[0] for k,v in features.items()}


def aggregate(pool, *, features_dir=FEATURES_DIR, extractor="katago_standard"):
    """Materialize this original pool's per-game statistics from its indexed raw recipe.

    Return the pool-local statistics NPZ Path. Existing output must have identical
    game/color axes and is returned without rewriting. Otherwise read complete raw
    sequences and matching SGFs, aggregate them, and write explicit axes with
    EL_all/M_all/MS. extractor identifies the independent raw recipe; this function
    does not alias it to the registered historical game-aggregate recipe.
    """
    roles = load_pool(pool,features_dir)
    sgfs = game_sgfs(pool,features_dir)
    out = pool_directory(features_dir, pool)
    out.mkdir(parents=True,exist_ok=True)
    statistics_name = ("standard_game_statistics.npz" if extractor == "katago_standard"
                       else f"{extractor}_game_statistics.npz")
    target = out/statistics_name
    if target.exists():
        with np.load(target,allow_pickle=False) as saved:
            np.testing.assert_array_equal(saved['game_keys'],roles.axes['game_keys'])
        return target
    arrays = {k:np.empty((len(roles.views),width),np.float32) for k,width in [('EL_all',1536),('M_all',768),('MS',1536)]}
    with IndexedFeatureBank(extractor,roles.views,features_dir) as bank:
        for i in bank.disk_order:
            value = aggregate_game(bank.read_game(i),sgfs[i],roles.views[i][1])
            for k in arrays:
                arrays[k][i] = value[k]
    tmp = target.with_suffix('.tmp')
    with tmp.open('wb') as handle:
        np.savez(handle,**arrays,game_keys=roles.axes['game_keys'])
    tmp.replace(target)
    return target


def score(pool, *, features_dir=FEATURES_DIR, extractor="katago_standard", archive_features=False):
    """Recompute one original pool's final (400, 400) candidate score matrix.

    pool must be pub/priv with 400 candidates and 100 reference games each.
    archive_features=True uses FrozenOriginalPool; False uses aggregate with the
    specified raw extractor. Both apply the selected legacy source statistics,
    opening contribution and original normalization/capacity procedure, then write
    final_scores.npz with explicit IDs/depths. Return that Path. Missing sources,
    invalid geometry and changed input axes fail; no old submission rows are read.
    """
    if pool not in ('pub','priv'):
        raise ValueError('Original-format inference requires an original-format official pool')
    roles = load_pool(pool,features_dir)
    if roles.axes['reference_rows'].shape != (400,100):
        raise ValueError('Original format requires 400 candidates with 100 references each')
    if archive_features:
        frozen = FrozenOriginalPool(pool,features_dir)
        return _score(pool,roles,frozen.matrix,features_dir)
    feature_path = aggregate(pool,features_dir=features_dir,extractor=extractor)
    with np.load(feature_path,allow_pickle=False) as values:
        np.testing.assert_array_equal(values['game_keys'],roles.axes['game_keys'])
        return _score(pool,roles,values.__getitem__,features_dir)


def _score(pool,roles,matrix,features_dir):
    total = 0.
    for system,weight,scale in track([('EL_all',1.,4.),('M_all',.5,4.),('MS',1.,.12)],
            desc=f'{pool} original-format inference',unit='statistic'):
        name={'EL_all':'early_late','M_all':'mean','MS':'sampled_distribution'}[system]
        with np.load(asset('legacy_standard_'+name),allow_pickle=False) as stats:
            total = total+weight*zscore(rank(stats,matrix(system),roles.axes,between_scale=scale))
    sgfs = game_sgfs(pool,features_dir)
    openings = [canonical_opening(s) for s in sgfs]
    refs = [[openings[i] for i in group] for group in roles.axes['reference_rows']]
    queries = [[openings[i] for i in group if i>=0] for group in roles.axes['question_game_rows']]
    total = add_opening(total,opening_scores(refs,queries),.2)
    scores = zscore(sinkhorn_log(total,.2,iters=500))
    target = pool_directory(features_dir,pool)/'final_scores.npz'
    target.parent.mkdir(parents=True,exist_ok=True)
    np.savez(target,scores=scores,**{k:roles.axes[k] for k in ('candidates','question_ids','num_games')})
    return target


class FrozenOriginalPool:
    """Bind read-only historical original-pool game aggregates to canonical axes.

    The fixed extractor identifies float32 one-row-per-game EL_all/M_all/MS blocks,
    not a generic per-move cache alias. Construction validates source declaration,
    complete unique 45,000-view membership, relative pool-contained shard paths and
    every shard SHA. matrix reads one requested block at a time in inference order,
    checking its declared ordered payload digest without creating a disk cache.
    """

    extractor = 'historical_teacher_original_official_game_aggregates'

    def __init__(self, pool, features_dir=FEATURES_DIR):
        """Validate a pub/priv aggregate source and its complete canonical view/shard mapping."""
        from collections import defaultdict
        from contextlib import closing
        from ..features.extract import FeatureReader
        from ..features.game_aggregates import declaration, WIDTHS
        from ..features.index import file_sha256

        if pool not in ('pub', 'priv'):
            raise ValueError('Original-format aggregate reader requires pub or priv')
        self.root = Path(features_dir).resolve()
        self.roles = load_pool(pool, self.root)
        r = self.roles
        if r.axes['reference_rows'].shape != (400, 100) or len(r.views) != 45000:
            raise ValueError('Unexpected original-pool role geometry')
        order = {view: i for i, view in enumerate(r.views)}
        self.groups = defaultdict(list)
        with closing(FeatureReader(self.extractor, self.root, cache_shards=1, read_only=True)) as reader:
            db = reader.index.db
            sources = db.execute("""
                SELECT h.source_key,h.metadata_json FROM historical_sources h
                WHERE json_extract(h.metadata_json,'$.destination_pool')=?
                  AND EXISTS(SELECT 1 FROM historical_view_axes a
                             WHERE a.source_key=h.source_key AND a.extractor_id=?)
                """, (json.dumps(pool), reader.extractor_id)).fetchall()
            if len(sources) != 1:
                raise ValueError('Missing or ambiguous frozen original-pool source')
            self.source_key, raw_metadata = sources[0]
            meta = json.loads(raw_metadata)
            if (json.loads(meta['destination_dataset']) != 'official'
                    or not json.loads(meta['import_complete'])
                    or declaration(meta, list(WIDTHS), dataset='official', pool=pool,
                                   supplemental_to=None) != 'float32'):
                raise ValueError('Invalid original-pool aggregate provenance')
            self.hashes = json.loads(meta['payload_sha256'])
            found = set()
            rows = db.execute("""
                SELECT a.game_id,a.color,s.path,a.row_start,a.n_rows,s.sha256
                FROM historical_view_axes a JOIN shards s USING(shard_id)
                JOIN features f ON f.game_id=a.game_id AND f.color=a.color
                  AND f.extractor_id=a.extractor_id AND f.shard_id=a.shard_id
                  AND f.row_start=a.row_start AND f.n_rows=a.n_rows
                WHERE a.source_key=? AND a.extractor_id=? ORDER BY s.path,a.row_start
                """, (self.source_key, reader.extractor_id))
            for gid, color, path, start, count, digest in rows:
                view = (gid, color)
                if view not in order or view in found or count != 1:
                    raise ValueError('Missing, repeated or cross-pool aggregate view')
                found.add(view)
                self.groups[(path, digest)].append((view, order[view], start))
            if found != set(order):
                raise ValueError('Incomplete frozen original-pool feature coverage')
            for (path, digest), group in self.groups.items():
                target = (self.root / path).resolve()
                target.relative_to(self.root / 'katago_teacher' / 'official' / pool / self.extractor)
                if [v[2] for v in group] != list(range(len(group))) or file_sha256(target) != digest:
                    raise ValueError('Original-pool shard axis or SHA differs')

    def matrix(self, block):
        """Return one complete FP32 aggregate matrix in canonical inference order.

        block is an original aggregate name declared in WIDTHS. Read each indexed
        view through FeatureReader into (45000, WIDTHS[block]), validate the full ordered
        payload SHA, and return the array. Shape, membership or digest mismatch raises
        ValueError; the library is read-only and no replacement cache is written.
        """
        from contextlib import closing
        from ..features.extract import FeatureReader
        from ..features.game_aggregates import WIDTHS

        width = WIDTHS[block]
        result = np.empty((len(self.roles.views), width), dtype=np.float32)
        digest = hashlib.sha256()
        with closing(FeatureReader(self.extractor, self.root, cache_shards=1, read_only=True)) as reader:
            for group in self.groups.values():
                for (_, dest, _), data in zip(group, reader.get([v[0] for v in group], [block]), strict=True):
                    value = data[block]
                    if set(data) != {block} or value.shape != (1, width) or value.dtype != np.float32:
                        raise ValueError('Original-pool block schema differs')
                    digest.update(value.tobytes())
                    result[dest] = value[0]
        if digest.hexdigest() != self.hashes[block]:
            raise ValueError('Original-pool ordered aggregate digest differs')
        return result
