"""Extract registered view features and read indexed NPZ blocks.

extract is the single-machine implementation; dispatch.extract is the package's
multi-worker entry. FeatureReader locates arrays by game/color and recipe using
the primary index. Writers publish finished shards through commit_shard only
after file completion, using routing.shard_folder to separate dataset and pool.
Stored dtypes and available blocks are recipe-specific; turns retain SGF plies.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import time
import uuid

import numpy as np

from .. import DATA_ROOT, FEATURES_DIR, PROJECT_ROOT
from ..preprocessing.official import load_sgfs
from . import katago
from .index import FeatureRows, open_index
from .official_raw import BASE_NAMES, RAW_NAMES, check_scope, reader_recipe
from .recipes import EXTRACTORS, UPDATED_STANDARD_COMPILED, Extractor, split_blocks
from .routing import partition_views,shard_folder


def extract(extractor: str, *, dataset: str | None = None, pool: str | None = None, role: str | None = None,
            limit: int | None = None, device: str = "cuda", workers: int = 12, batch_positions: int = 512,
            games_per_shard: int = 1000, data_root: str | Path = DATA_ROOT,
            features_dir: str | Path = FEATURES_DIR, record_fresh: bool = False) -> dict:
    """Fill missing views for one recipe on a single device and publish completed shards.

    Args:
        extractor: Name in EXTRACTORS, binding network/profile/precision/storage.
        dataset, pool, role: Membership filters; None selects all matching uses.
        limit: Optional maximum missing view count for a bounded run.
        device, workers, batch_positions: Network device, replay workers and forward batch.
        games_per_shard: Maximum views per routed output shard.
        data_root, features_dir: SGF root and primary-index/output root.
        record_fresh: Bind raw SGF, packet, code/model and actual runtime evidence.

    Return extracted view count, move count and elapsed seconds. Existing indexed
    views are skipped. NPZ blocks have a leading target-move axis plus int32 turns,
    with physical view offsets stored separately. Routing prevents mixed official
    pools. Fixed original-packet recipes must use the dispatch entry instead.

    Can load a network, use GPU/CPU replay workers, write shards and update SQLite.
    Invalid recipe scope, batch/precision, or empty views raises ValueError; missing
    files, network and SQLite errors propagate. Completed shards remain indexed if
    a later shard fails; no older shard is overwritten.
    """
    spec = EXTRACTORS[extractor]
    check_scope((extractor,), dataset, pool, record_fresh)
    if spec.replay_games or spec.replay_positions:
        raise ValueError('Use tools.features.extract for the original fixed official packet plan')
    features_dir, data_root = Path(features_dir), Path(data_root)
    with open_index(features_dir) as index:
        katago._check_checkpoint(spec.checkpoint())
        with spec.checkpoint().open("rb") as handle:
            weights_sha = hashlib.file_digest(handle, "sha256").hexdigest()
        ext_id = index.extractor_id(spec.name, spec.profile, weights_sha, spec.config_sha256)
        todo = index.missing(ext_id, dataset=dataset, pool=pool, role=role)
        if limit is not None:
            todo = todo[:limit]
        print(f"{extractor}: {len(todo)} game views to extract", flush=True)
        if not todo:
            return {"extracted": 0, "moves": 0, "seconds": 0.0}

        routed=partition_views(index,todo,dataset=dataset,pool=pool,role=role)

        source_context=None
        if record_fresh:
            from .provenance import RawSourceContext,required_batch
            if required_batch(spec) is not None and batch_positions!=required_batch(spec):
                raise ValueError(f'{extractor} fresh extraction requires batch_positions={required_batch(spec)}')
            source_context=RawSourceContext(todo,root=data_root)

        net = spec.build(device)
        if record_fresh and net.precision!=spec.precision:
            raise ValueError('Fresh extraction requires the declared forward precision')
        if record_fresh:
            from .provenance import model_contract
            loaded_contract={extractor:model_contract(extractor,net)}
        widths = net.blocks
        start, done, moves = time.perf_counter(), 0, 0
        chunks=[(route,views[lo:lo+games_per_shard]) for route,views in routed.items() for lo in range(0,len(views),games_per_shard)]
        for route,chunk in chunks:
            out_dir=shard_folder(features_dir,route,spec=spec)
            out_dir.mkdir(parents=True,exist_ok=True)
            sgfs = source_context.sgfs if source_context else load_sgfs(data_root, chunk)
            games = [(sgfs[(v.source_file, v.source_row, v.source_col)], v.color) for v in chunk]
            parts: list = [None] * len(chunk)
            if spec.encoder == "handicap_aware":
                select = None  # the replay itself decides which target moves are in the normal phase
            else:
                select = katago.sample_turns if spec.turns == "sample16" else katago.own_turns
            packet=None;environment=None
            if source_context:
                from . import packets
                from .provenance import forward_packet,forward_environment
                packet=packets.build([(v.game_id,v.color,games[i][0],None) for i,v in enumerate(chunk)],
                    spec.encoder,spec.turns,net.config)
                import torch
                previous=torch.backends.cudnn.benchmark
                try:
                    if getattr(spec,'compile_batch',None) is not None:torch.backends.cudnn.benchmark=False
                    flat,sizes=forward_packet(net,packet,batch_positions)
                    environment=forward_environment(batch_positions,sizes)
                finally:torch.backends.cudnn.benchmark=previous
                for i,(left,right) in enumerate(zip(packet.offsets[:-1],packet.offsets[1:],strict=True)):
                    parts[i]=(flat[left:right],packet.turns[left:right])
            else:
                for i, values, turns in katago.encode_games(net, games, workers=workers, batch_positions=batch_positions,
                                                            select_turns=select, encoder=spec.encoder):
                    parts[i] = (values, turns)
            if any(p is None or len(p[1]) == 0 for p in parts):
                raise ValueError("a game has no move by its target player")
            values = np.concatenate([p[0] for p in parts])
            arrays = {"turns": np.concatenate([np.asarray(p[1], np.int32) for p in parts]),
                      'offsets':np.r_[0,np.cumsum([len(p[1]) for p in parts])].astype(np.int64),
                      'game_id':np.asarray([v.game_id for v in chunk],np.int64),
                      'color':np.asarray([v.color for v in chunk]),
                      **split_blocks(spec, widths, values)}
            rows, row = [], 0
            for v, (_, turns) in zip(chunk, parts):
                rows.append(FeatureRows(v.game_id, v.color, row, len(turns)))
                row += len(turns)
            shard = out_dir / f"{uuid.uuid4().hex}.npz"
            tmp = shard.with_suffix(".tmp")
            with tmp.open("wb") as handle:
                np.savez(handle, **arrays)
                handle.flush()
                os.fsync(handle.fileno())
            tmp.rename(shard)
            fresh=None
            if source_context:
                from .provenance import worker_evidence
                with shard.open('rb') as handle:digest=hashlib.file_digest(handle,'sha256').hexdigest()
                witness=worker_evidence(packet,{extractor:net},{extractor:digest},{extractor:environment},root=data_root,
                    loaded_code=source_context.code,loaded_contracts=loaded_contract)
                fresh=source_context.receipt(extractor,packet,digest,environment,witness,route=route,rows=rows)
            index.commit_shard(ext_id, features_dir, shard, rows,
                               {**(environment or katago.environment()), "replay_rule": katago.REPLAY_RULES[spec.encoder],
                                "batch_positions": batch_positions, "forward_precision": net.precision,
                                "storage": json.dumps(spec.storage)},fresh_receipt=fresh)
            done += len(chunk)
            moves += row
            rate = done / (time.perf_counter() - start)
            print(f"{extractor}: {done}/{len(todo)} views, {moves} moves, {rate:.1f} views/s", flush=True)
    return {"extracted": done, "moves": moves, "seconds": time.perf_counter() - start}


# Per-packet metadata stored in shards written by the dispatcher; not per-move arrays.
_SHARD_META = {"offsets", "game_id", "color", "encoder"}


class FeatureReader:
    """Read recipe-specific view blocks through the primary SQLite index.

    get accepts ordered (game_id, color) pairs and returns one array dictionary per
    view. Array leading axes follow indexed row extents; raw per-move recipes include
    turns, while declared aggregate recipes can have one row per game. Stored dtypes
    are preserved. The reader caches shard containers and never extracts gaps.

    Use close to release owned caches, optional centered reader, and connections.
    Returned arrays can be views into a cached/mapped file and retain their own base
    references; the reader does not copy all blocks merely to detach them.
    """

    def __init__(self, extractor: str, features_dir: str | Path = FEATURES_DIR, cache_shards: int = 8,
                 policy_centered_fp32: bool = True, read_only: bool = False, mmap_stored: bool = False,
                 require_fresh: bool = False, project_root: str | Path = PROJECT_ROOT):
        """Open a recipe reader and configure block/provenance behavior.

        Args:
            extractor: Indexed recipe name, optionally remapped by the active raw scope.
            features_dir: Library containing index.sqlite and relative NPZ paths.
            cache_shards: Maximum cached shard containers, evicted in insertion order.
            policy_centered_fp32: Supplement recognized base HumanSL recipes with their
                separately indexed FP32 centered/policy blocks when requested.
            read_only: Open SQLite without schema creation or migration.
            mmap_stored: Memory-map eligible uncompressed NPZ arrays; compressed arrays
                retain the normal reader behavior.
            require_fresh: Verify raw-source provenance before returning shard values.
            project_root: Source root used for that opt-in provenance validation.

        Raw official namespaces force read_only and require_fresh. Unknown recipes raise
        LookupError after closing the connection. Opening the reader does not read every
        array or validate all pool coverage; those checks occur in get or higher stages.
        """
        from .index import FeatureIndex
        extractor, official_root = reader_recipe(extractor)
        official_raw = extractor in BASE_NAMES or extractor == UPDATED_STANDARD_COMPILED
        if official_raw:
            read_only = require_fresh = True
            if official_root is not None:
                project_root = official_root
        self.features_dir = Path(features_dir)
        self.index = FeatureIndex(self.features_dir / "index.sqlite", read_only=read_only)
        self.read_only = read_only
        self.mmap_stored = mmap_stored
        self.require_fresh = require_fresh
        self.project_root = Path(project_root).resolve()
        self._fresh_checked = set()
        self._fresh_dependencies = {}
        row = self.index.db.execute("SELECT extractor_id FROM extractors WHERE name=?", (extractor,)).fetchone()
        if row is None:
            self.index.close()
            raise LookupError(f"no features from {extractor}; run features.extract('{extractor}') first")
        self.extractor_id, self.cache_shards = row[0], cache_shards
        self._cache: dict[str, dict] = {}
        base = BASE_NAMES.get(extractor, extractor)
        self._centered_name = None
        if policy_centered_fp32 and base in ('humansl_3k', 'humansl_9d'):
            centered = base+'_policy_centered_fp32'
            self._centered_name = RAW_NAMES[centered] if official_raw else centered
        self._centered_reader = None

    def _shard(self, path: str) -> dict:
        if path not in self._cache:
            if len(self._cache) >= self.cache_shards:
                self._cache.pop(next(iter(self._cache)))
            from .shard_arrays import read_arrays
            self._cache[path] = read_arrays(self.features_dir / path, mmap_stored=self.mmap_stored)
        return self._cache[path]

    def get(self, views: list[tuple[int, str]], blocks: list[str] | None = None) -> list[dict[str, np.ndarray]]:
        """Return requested view blocks in exactly the supplied view order.

        ``views`` is a list of (game_id, color); ``blocks=None`` returns every data
        block, otherwise only named blocks plus turns. Shard metadata such as physical
        offsets is excluded. Each array is sliced on its leading axis; widths and dtypes
        come from the recipe, not a universal 768D coercion.

        When enabled, fresh provenance is checked once per shard and supplemental FP32
        policy blocks must have identical turns before merging. Missing views/receipts
        raise LookupError or provenance errors; mismatched turns raise AssertionError.
        Reads/caches shards and can open the supplemental reader, without index writes
        when configured read-only and without any extraction fallback.
        """
        out = []
        if self.require_fresh:
            from .provenance import validate_indexed
            for game,color in views:
                row=self.index.db.execute('SELECT shard_id FROM features WHERE game_id=? AND color=? AND extractor_id=?',
                    (game,color,self.extractor_id)).fetchone()
                if row is None:
                    raise LookupError(f'No independently extracted feature for {game}/{color}')
                if row[0] not in self._fresh_checked:
                    validate_indexed(self.index,row[0],self.features_dir,root=self.project_root,cache=self._fresh_dependencies)
                    self._fresh_checked.add(row[0])
        for path, start, n in self.index.locate(self.extractor_id, views):
            shard = self._shard(path)
            out.append({k: v[start:start + n] for k, v in shard.items()
                        if k not in _SHARD_META and (blocks is None or k in blocks or k == "turns")})
        supplemental = list(EXTRACTORS[self._centered_name].storage) if self._centered_name else []
        requested = supplemental if blocks is None else [key for key in supplemental if key in blocks]
        if requested:
            if self._centered_reader is None:
                self._centered_reader=FeatureReader(self._centered_name,self.features_dir,self.cache_shards,
                                                    read_only=self.read_only,mmap_stored=self.mmap_stored,
                                                    require_fresh=self.require_fresh,project_root=self.project_root)
            centered=self._centered_reader.get(views,requested)
            for value,corrected in zip(out,centered,strict=True):
                np.testing.assert_array_equal(value['turns'],corrected['turns'])
                value.update({key: corrected[key] for key in requested})
        return out

    def close(self) -> None:
        """Release reader-owned shard/provenance caches, any supplemental reader, and SQLite."""
        if self._centered_reader is not None:self._centered_reader.close()
        self._cache.clear()
        self._fresh_checked.clear()
        self._fresh_dependencies.clear()
        self.index.close()
