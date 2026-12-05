"""Stage official updated-pool standard game statistics with the original bytes."""
import argparse
from contextlib import ExitStack
import hashlib
import io
import json
import os
from pathlib import Path
import uuid

from filelock import FileLock
import numpy as np

from .. import FEATURES_DIR
from ..storage import require_capacity
from .game_aggregates import WIDTHS, metadata
from .import_game_aggregate_archive import packets, source_handle
from .import_humansl_archive import assert_equal
from .import_official_raw_archive import canonical_roles
from .index import FeatureIndex, FeatureRows, file_sha256

NAME = 'historical_teacher_updated_official_game_aggregates'
DIRECTORY_SHA256 = '463584f3ec0c571f1952238156d298755cd5971dd97f23ea675052a3183f58df'
WEIGHTS_SHA256 = 'a25d2048f4995f4006dfb5a46d47e99dd0b13f9ef82fcfc43e7c6dcd6f6e29c5'
POOLS = ('pub2', 'priv2')


def _read(opener, filename, files):
    pin = files[filename]
    with opener({'id': filename}) as (handle, finish):
        data = handle.read(pin['bytes'] + 1)
        if len(data) != pin['bytes'] or hashlib.sha256(data).hexdigest() != pin['sha256']:
            raise ValueError(f'Original game statistic source SHA or size differs: {filename}')
        if finish:
            finish()
    return data


def bind(root, proof, opener):
    files = proof['files']
    names = {'color.npy', 'sgf_sha256.npy', 'manifest.json'} | {key + '.npy' for key in WIDTHS}
    digest = hashlib.sha256(''.join(f"{name}\0{files[name]['sha256']}\n"
                                    for name in sorted(files)).encode()).hexdigest()
    if set(files) != names or digest != DIRECTORY_SHA256 or proof['digest'] != digest:
        raise ValueError('Original game statistics directory SHA differs')
    manifest = json.loads(_read(opener, 'manifest.json', files))
    if manifest != proof['manifest'] or manifest['schema'] != 'game_features_v2' or manifest['rows'] != 14200:
        raise ValueError('Original game statistics manifest differs')
    colors = np.load(io.BytesIO(_read(opener, 'color.npy', files)), allow_pickle=False)
    hashes = np.load(io.BytesIO(_read(opener, 'sgf_sha256.npy', files)), allow_pickle=False)
    if colors.shape != (14200,) or hashes.shape != colors.shape:
        raise ValueError('Original game statistics view axis differs')

    pools = {pool: canonical_roles(pool, root) for pool in POOLS}
    views = {}
    for pool, contract in pools.items():
        for row in contract['memberships']:
            game, color = row['game_id'], row['color']
            key = contract['games'][game]['sgf_sha256'], color
            if key in views:
                raise ValueError('Repeated official statistics game/color')
            views[key] = pool, game, color
    keys = list(zip(hashes.astype(str), colors.astype(str), strict=True))
    if len(keys) != len(views) or set(keys) != set(views):
        raise ValueError('Original game statistics source axis differs from official SGF/color keys')
    return pools, [views[key] for key in keys]


def stage(root, proof, transport, *, execute=False):
    root = Path(root).resolve()
    opener = lambda record: source_handle(record, transport)
    pools, axes = bind(root, proof, opener)
    files = proof['files']
    records = [dict(files[key+'.npy'], id=key+'.npy', block=key) for key in WIDTHS]
    routing = np.array([pool for pool, _, _ in axes])
    summary = dict(directory_sha256=DIRECTORY_SHA256, row_unit='game',
                   pool_views={pool: int(np.count_nonzero(routing == pool)) for pool in POOLS},
                   planned_peak_bytes=sum(r['bytes'] for r in records) + 2*(root/'index.sqlite').stat().st_size + 256*2**20)
    if summary['pool_views'] != dict.fromkeys(POOLS, 7100):
        raise ValueError('Original game statistics pool counts differ')
    if not execute:
        return summary
    lock = root/'recovery/main_index_registration.lock'
    require_capacity(root, summary['planned_peak_bytes'], reserve_gib=12, margin_gib=.25)
    bound = {'spec': dict(dtype='float32', format='npy_streams', sources=records), 'rows': axes}
    folders = {pool: (root/'katago_teacher'/'official'/pool/NAME).resolve() for pool in POOLS}
    sides = {pool: (root/'recovery'/NAME/pool/'source.sqlite').resolve() for pool in POOLS}
    for path in (*folders.values(), *sides.values()):
        path.relative_to(root)
    with FileLock(str(lock), timeout=0), ExitStack() as stack:
        indexes = {pool: stack.enter_context(FeatureIndex(sides[pool])) for pool in POOLS}
        ids = {}
        for pool, index in indexes.items():
            old = index.db.execute("SELECT value FROM meta WHERE key='source_directory_sha256'").fetchone()
            if old and json.loads(old[0]) != DIRECTORY_SHA256:
                raise ValueError('Existing staged official statistics have a different source')
            if not old:
                contract = pools[pool]
                meta = dict(origin='historical_import', acceptance_eligible=False, import_complete=False,
                            destination_dataset='official', destination_pool=pool, shard_path_base='features_root',
                            source_directory_sha256=DIRECTORY_SHA256, source_files=files, **metadata('float32'))
                with index.db:
                    index.db.executemany('INSERT INTO games VALUES (?,?,?,?,?,?,?)',
                                         [tuple(game.values()) for game in contract['games'].values()])
                    index.db.executemany('INSERT INTO memberships VALUES (?,?,?,?,?,?,?,?,?)',
                                         [tuple(row.values()) for row in contract['memberships']])
                    index.db.executemany('INSERT INTO meta VALUES (?,?)',
                                         [(key, json.dumps(value)) for key, value in meta.items()])
            ids[pool] = index.extractor_id(NAME, 'chinese_replay_all_and_sample16', WEIGHTS_SHA256, DIRECTORY_SHA256)
            folders[pool].mkdir(parents=True, exist_ok=True)

        for start, values, _ in packets(bound, opener, 200):
            nrows = len(values['M_all'])
            for pool in POOLS:
                chosen = np.flatnonzero(routing[start:start+nrows] == pool)
                if not len(chosen):
                    continue
                games, colors = map(list, zip(*(axes[start+i][1:] for i in chosen), strict=True))
                n = len(games)
                arrays = dict(game_id=np.asarray(games, np.int64), color=np.asarray(colors),
                              offsets=np.arange(n+1), **{key: block[chosen] for key, block in values.items()})
                index = indexes[pool]
                target = folders[pool]/f'part-{start:05}.npz'
                if not target.exists():
                    pending = target.with_suffix('.pending-'+uuid.uuid4().hex)
                    with pending.open('xb') as out:
                        np.savez(out, **arrays)
                        out.flush()
                        os.fsync(out.fileno())
                    pending.replace(target)
                assert_equal(target, arrays)
                row = index.db.execute('SELECT sha256 FROM shards WHERE path=?',
                                       (target.relative_to(root).as_posix(),)).fetchone()
                if row and row[0] != file_sha256(target):
                    raise ValueError('Registered staged game statistics shard changed')
                if not row:
                    index.commit_shard(ids[pool], root, target,
                                       [FeatureRows(game, color, i, 1) for i, (game, color)
                                        in enumerate(zip(games, colors, strict=True))],
                                       dict(storage=json.dumps(dict.fromkeys(WIDTHS, 'float32'))))
        for pool, index in indexes.items():
            if index.db.execute('SELECT count(*),sum(n_rows) FROM features').fetchone() != (7100, 7100):
                raise ValueError('Staged game statistics coverage differs')
            with index.db:
                index.db.execute('INSERT OR REPLACE INTO meta VALUES (?,?)',
                                 ('conversion_source_sha256', json.dumps(file_sha256(Path(__file__)))))
                index.db.execute("UPDATE meta SET value='true' WHERE key='import_complete'")
    return dict(summary, original_sha_verified=True, source_indexes={p: str(sides[p].relative_to(root)) for p in POOLS})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--proof', type=Path, required=True)
    parser.add_argument('--source-map', type=Path, required=True)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    print(json.dumps(stage(FEATURES_DIR, json.loads(args.proof.read_bytes()),
                           json.loads(args.source_map.read_bytes()), execute=args.execute), indent=2))


if __name__ == '__main__':
    main()
