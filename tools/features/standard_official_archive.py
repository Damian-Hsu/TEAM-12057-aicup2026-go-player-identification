"""Bind and stage original official Teacher packets for primary registration."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import uuid

from filelock import FileLock
import numpy as np

from .. import FEATURES_DIR
from ..inference.pools import load_pool
from ..preprocessing.official import OFFICIAL_POOLS, TESTING_DIR, official_members
from ..storage import require_capacity
from .import_game_aggregate_archive import source_handle
from .import_humansl_archive import assert_equal
from .import_official_raw_archive import canonical_roles
from .index import FeatureIndex, FeatureRows, file_sha256
from .katago import HandicapAwareEncoder

NAME = 'historical_teacher_standard_official'
STORAGE = {'turns': 'int32', 'board_mean384': 'float32', 'played384': 'float32'}
GAMES_PER_SHARD = 64
MAX_PACKET_BYTES = 64 * 2**20


def bind(pool, features_dir, source_csv_sha256, offsets):
    """Reconstruct the producer's CSV grouping and replay its target turns."""
    root = Path(features_dir).resolve()
    project = root.parent
    if pool not in ('pub2', 'priv2'):
        raise ValueError('Only the updated official pools have this Teacher recipe')
    sources = {f'{TESTING_DIR}/{name}' for name in OFFICIAL_POOLS[pool]}
    if set(source_csv_sha256) != sources:
        raise ValueError('Official Teacher receipt must bind both pool CSVs')
    for name, digest in source_csv_sha256.items():
        path = (project / name).resolve()
        path.relative_to(project)
        if file_sha256(path) != digest:
            raise ValueError(f'Official Teacher source CSV SHA differs: {name}')

    canonical = canonical_roles(pool, root)
    references, queries = {}, []
    for row in official_members(project, pool):
        if row.role == 'reference':
            key = f'c|{row.player_id}|{row.item_id}'
            references.setdefault(row.player_id, []).append(key)
        else:
            queries.append(f'q|{row.item_id}|{row.slot - 1}')
    if len(references) != 600 or {len(group) for group in references.values()} != {10} or len(queries) != 1100:
        raise ValueError('Official Teacher views do not have 6,000 references and 1,100 queries')
    keys = [key for group in references.values() for key in group] + queries
    views = [(canonical['_expected'][key]['game_id'], canonical['_expected'][key]['color']) for key in keys]
    if views != load_pool(pool, root).views:
        raise ValueError('Official Teacher producer order differs from canonical role order')
    if offsets.dtype.kind != 'i' or offsets.shape != (len(views) + 1,) or offsets[0] != 0 or np.any(np.diff(offsets) <= 0):
        raise ValueError('Official Teacher archive offsets are invalid')

    encoder = HandicapAwareEncoder({'version': 14})
    turns = []
    for i, view in enumerate(views):
        sgf = canonical['_sgfs'][view]
        target = view[1]
        played = np.fromiter((ply for ply, color, *_ in encoder._positions(sgf) if color == target), dtype=np.int32)
        if len(played) != offsets[i + 1] - offsets[i]:
            raise ValueError(f'Official Teacher replay length differs: {pool}/{keys[i]}')
        turns.append(played)
    return canonical, views, turns


def decode(handle, views, turns, offsets):
    """Convert a SHA-verified source packet to standard raw blocks without changing FP32 bytes."""
    with np.load(handle, allow_pickle=False) as packet:
        if set(packet.files) != {'bounds', 'vectors'}:
            raise ValueError('Unexpected official Teacher packet blocks')
        raw, bounds = packet['vectors'], packet['bounds']
    if bounds.dtype.kind != 'i' or not np.array_equal(bounds, offsets):
        raise ValueError('Official Teacher packet offsets differ from the historical index')
    if raw.dtype != np.dtype('<f4') or raw.shape != (int(offsets[-1]), 768) or not np.isfinite(raw).all():
        raise ValueError('Invalid FP32 official Teacher packet')
    if len(views) + 1 != len(offsets) or not np.array_equal(np.diff(offsets), [len(turn) for turn in turns]):
        raise ValueError('Official Teacher packet views or replay turns differ')
    return dict(
        game_id=np.array([game for game, _ in views], dtype=np.int64),
        color=np.array([color for _, color in views]),
        offsets=offsets,
        turns=np.concatenate(turns),
        board_mean384=raw[:, :384],
        played384=raw[:, 384:],
    )


def stage(pool, root, manifest, offsets_file, transport, *, execute=False):
    root = Path(root).resolve()
    receipt = json.loads(Path(manifest).read_bytes())
    spec = receipt['pools'][pool]
    recipe = receipt['recipe']
    if file_sha256(offsets_file) != spec['offsets_sha256']:
        raise ValueError('Official Teacher offset file SHA differs')
    offsets = np.load(offsets_file, allow_pickle=False)
    canonical, views, turns = bind(pool, root, spec['source_csv_sha256'], offsets)
    count = (len(views) + GAMES_PER_SHARD - 1) // GAMES_PER_SHARD
    filenames = [f'shard_{i:04}.npz' for i in range(count)]
    if set(filenames) != set(spec['shard_sha256']) or set(filenames) != set(transport):
        raise ValueError('Official Teacher transport must cover exactly the historical packets of one pool')
    if offsets[-1] != spec['positions'] or len(views) != spec['views']:
        raise ValueError('Official Teacher receipt counts differ')

    side = (root / 'recovery' / NAME / pool / 'source.sqlite').resolve()
    folder = (root / 'katago_teacher' / 'official' / pool / NAME).resolve()
    folder.relative_to(root)
    index_bytes = (root / 'index.sqlite').stat().st_size
    worst = int(offsets[-1]) * (4 * 769) + count * 8192 + len(views) * 32
    peak = worst + 2 * index_bytes + 192 * 2**20 + 2 * MAX_PACKET_BYTES
    summary = dict(pool=pool, views=len(views), positions=int(offsets[-1]), shards=count,
                   planned_disk_peak_bytes=peak, source_index=side.relative_to(root).as_posix())
    if not execute:
        return summary

    require_capacity(root, peak, reserve_gib=12, margin_gib=.25)
    signature = hashlib.sha256(json.dumps([pool, recipe, spec], sort_keys=True).encode()).hexdigest()
    config_sha = hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()
    lock = root / 'recovery' / 'main_index_registration.lock'
    with FileLock(str(lock), timeout=0), FeatureIndex(side) as index:
        old = index.db.execute("SELECT value FROM meta WHERE key='import_signature'").fetchone()
        if old and old[0] != signature:
            raise ValueError('Official Teacher import identity changed')
        if not old:
            meta = dict(origin='historical_import', acceptance_eligible=False, import_complete=False,
                        destination_dataset='official', destination_pool=pool, shard_path_base='features_root',
                        available_blocks=list(STORAGE), source=spec, recipe=recipe,
                        conversion_source_sha256=file_sha256(Path(__file__)))
            with index.db:
                index.db.executemany('INSERT INTO games VALUES (?,?,?,?,?,?,?)',
                                     [tuple(game.values()) for game in canonical['games'].values()])
                index.db.executemany('INSERT INTO memberships VALUES (?,?,?,?,?,?,?,?,?)',
                                     [tuple(row.values()) for row in canonical['memberships']])
                index.db.executemany('INSERT INTO meta VALUES (?,?)',
                                     [(key, json.dumps(value)) for key, value in meta.items()])
                index.db.execute('INSERT INTO meta VALUES (?,?)', ('import_signature', signature))
        eid = index.extractor_id(NAME, recipe['replay'], recipe['checkpoint_sha256'], config_sha)
        folder.mkdir(parents=True, exist_ok=True)
        for i, filename in enumerate(filenames):
            with source_handle({'id': filename}, transport) as (handle, finish):
                payload = handle.read(MAX_PACKET_BYTES + 1)
                if len(payload) > MAX_PACKET_BYTES or hashlib.sha256(payload).hexdigest() != spec['shard_sha256'][filename]:
                    raise ValueError(f'Official Teacher source packet SHA or size differs: {filename}')
                if finish:
                    finish()
            start = i * GAMES_PER_SHARD
            stop = min(start + GAMES_PER_SHARD, len(views))
            local = offsets[start:stop + 1] - offsets[start]
            values = decode(io.BytesIO(payload), views[start:stop], turns[start:stop], local)
            target = folder / filename
            if not target.exists():
                pending = target.with_suffix('.pending-' + uuid.uuid4().hex)
                with pending.open('xb') as out:
                    np.savez(out, **values)
                    out.flush()
                    os.fsync(out.fileno())
                pending.replace(target)
            assert_equal(target, values)
            rel = target.relative_to(root).as_posix()
            row = index.db.execute('SELECT sha256 FROM shards WHERE path=?', (rel,)).fetchone()
            if row and row[0] != file_sha256(target):
                raise ValueError(f'Official Teacher staged packet changed: {filename}')
            if not row:
                shard_rows = [FeatureRows(game, color, int(local[j]), int(local[j + 1] - local[j]))
                              for j, (game, color) in enumerate(views[start:stop])]
                provenance = dict(batch_positions=recipe['batch_positions'], forward_precision=recipe['forward_precision'],
                                  replay_rule='handicap_aware', storage=json.dumps(STORAGE))
                index.commit_shard(eid, root, target, shard_rows, provenance)
            print(f'{pool} {i + 1}/{len(filenames)} verified Teacher packets', flush=True)
        actual = index.db.execute('SELECT count(*),sum(n_rows) FROM features').fetchone()
        if tuple(actual) != (len(views), int(offsets[-1])):
            raise ValueError('Official Teacher staged coverage differs')
        with index.db:
            index.db.execute("UPDATE meta SET value='true' WHERE key='import_complete'")
    return dict(summary, import_complete=True, primary_written=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pool', choices=('pub2', 'priv2'), required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--offsets', type=Path, required=True)
    parser.add_argument('--source-map', type=Path, required=True)
    parser.add_argument('--features-dir', type=Path, default=FEATURES_DIR)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    content = stage(args.pool, args.features_dir, args.manifest, args.offsets,
                    json.loads(args.source_map.read_bytes()), execute=args.execute)
    print(json.dumps(content, indent=2))


if __name__ == '__main__':
    main()
