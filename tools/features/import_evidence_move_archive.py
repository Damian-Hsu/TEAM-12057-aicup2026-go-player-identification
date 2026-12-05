"""Import the independently extracted HumanSL move-set recipe without policy fields."""
import hashlib
import io
import json
import os
from pathlib import Path

import numpy as np

from .import_official_raw_archive import canonical_roles
from .index import FeatureIndex, FeatureRows, file_sha256
from .katago import own_turns

NAME = 'historical_human_moveset_3k'
BLOCKS = ['turns', 'board_mean384', 'played384', 'logp']
CHECKPOINT = 'f5fcac3335d032e14aa2a0a7afaaf13b819d4ea97b2f1f38c596387122a54a58'
RECIPE = dict(name=NAME, profile='inverse_rank_12', checkpoint_sha256=CHECKPOINT,
              precision='bf16', storage='float16', blocks=BLOCKS,
              batch_positions='unknown', gpu='unknown', cuda='unknown', cudnn='unknown',
              tail_padding='unknown', origin='historical_import')
CONFIG_SHA256 = hashlib.sha256(json.dumps(RECIPE, sort_keys=True).encode()).hexdigest()


def bind(source, pool, root):
    root = Path(root).resolve()
    canonical = canonical_roles(pool, root)
    manifest, done = source['manifest'], source['done']
    if (manifest['checkpoint_sha256'] != CHECKPOINT or manifest['ranks'] != [12]
            or manifest['mode'] != 'permove' or done['precision'] != 'bf16'
            or source['games_sha256'] != manifest['files_sha256'][source['games_filename']]):
        raise ValueError('Original move-set source contract differs')
    expected = canonical['_expected']
    seen, turns, positions = set(), {}, 0
    for row in source['rows']:
        key = row['key']
        if key not in expected or key in seen:
            raise ValueError('Duplicate or cross-pool source game')
        view = expected[key]
        sgf = canonical['_sgfs'][(view['game_id'], view['color'])]
        if row['color'] != view['color'] or row['sgf_sha256'] != hashlib.sha256(sgf.encode()).hexdigest():
            raise ValueError('Original move-set raw SGF or color differs')
        turns[key] = np.asarray(own_turns(sgf, view['color']), np.int32)
        seen.add(key)
    packet_keys = []
    for packet in source['packets']:
        if packet['sha256'] != done['files_sha256'][packet['name']]:
            raise ValueError('Original packet SHA differs from completion receipt')
        if packet['offsets'][0] != 0 or len(packet['offsets']) != len(packet['keys'])+1:
            raise ValueError('Original packet offsets differ')
        for i, key in enumerate(packet['keys']):
            n = packet['offsets'][i+1]-packet['offsets'][i]
            if n != len(turns[key]):
                raise ValueError('Original own-move count differs')
            positions += n
        packet_keys.extend(packet['keys'])
    if (seen != set(expected) or len(packet_keys) != len(set(packet_keys))
            or set(packet_keys) != seen or positions != done['positions']):
        raise ValueError('Original move-set pool coverage differs')
    return dict(root=root, pool=pool, source=source, canonical=canonical, turns=turns,
                recipe=RECIPE, config_sha256=CONFIG_SHA256, positions=positions,
                source_sha256=hashlib.sha256(json.dumps(source, sort_keys=True).encode()).hexdigest())


def source_index(plan):
    return plan['root']/'recovery/evidence_move_import'/plan['pool']/'index.sqlite'


def convert_packet(plan, ordinal, payload):
    packet = plan['source']['packets'][ordinal]
    if hashlib.sha256(payload).hexdigest() != packet['sha256'] or len(payload) != packet['bytes']:
        raise ValueError('Original move-set packet bytes differ')
    with np.load(io.BytesIO(payload), allow_pickle=False) as z:
        if set(z.files) != {'key', 'offsets', 'feats', 'turns', 'logp'}:
            raise ValueError('Unexpected original move-set fields')
        keys, offsets, raw, turns, logp = (z[k] for k in ('key', 'offsets', 'feats', 'turns', 'logp'))
    np.testing.assert_array_equal(keys, packet['keys'])
    np.testing.assert_array_equal(offsets, packet['offsets'])
    if (raw.dtype != np.float16 or raw.shape != (int(offsets[-1]), 768)
            or logp.dtype != np.float16 or logp.shape != (len(raw),)
            or turns.shape != (len(raw),) or not np.isfinite(raw).all() or not np.isfinite(logp).all()):
        raise ValueError('Original move-set storage differs')
    views = [plan['canonical']['_expected'][str(key)] for key in keys]
    for i, key in enumerate(keys):
        np.testing.assert_array_equal(turns[offsets[i]:offsets[i+1]], plan['turns'][str(key)])
    arrays = dict(game_id=np.asarray([v['game_id'] for v in views], np.int64),
                  color=np.asarray([v['color'] for v in views]), offsets=offsets.astype(np.int64),
                  turns=turns.astype(np.int32), board_mean384=raw[:, :384],
                  played384=raw[:, 384:], logp=logp)
    root, pool = plan['root'], plan['pool']
    target = root/'katago_humansl_3k/official'/pool/NAME/'bf16_fp16'/f'part-{ordinal:05}.npz'
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        pending = target.with_suffix('.pending')
        with pending.open('xb') as handle:
            np.savez(handle, **arrays)
            handle.flush()
            os.fsync(handle.fileno())
        pending.rename(target)
    with np.load(target, allow_pickle=False) as saved:
        for key, value in arrays.items():
            if saved[key].dtype != value.dtype or saved[key].tobytes() != value.tobytes():
                raise ValueError('Standardized move-set bytes differ')
    with FeatureIndex(source_index(plan)) as index:
        signature = index.db.execute("SELECT value FROM meta WHERE key='source_sha256'").fetchone()
        if signature is None:
            canonical = plan['canonical']
            meta = dict(origin='historical_import', acceptance_eligible=False, import_complete=False,
                        destination_dataset='official', destination_pool=pool, shard_path_base='features_root',
                        available_blocks=BLOCKS, source_sha256=plan['source_sha256'],
                        recipe=plan['recipe'], source_receipts=plan['source'])
            with index.db:
                index.db.executemany('INSERT INTO games VALUES (?,?,?,?,?,?,?)',
                                     [tuple(g.values()) for g in canonical['games'].values()])
                index.db.executemany('INSERT INTO memberships VALUES (?,?,?,?,?,?,?,?,?)',
                                     [tuple(m.values()) for m in canonical['memberships']])
                index.db.executemany('INSERT INTO meta VALUES (?,?)', [(k, json.dumps(v)) for k, v in meta.items()])
        elif json.loads(signature[0]) != plan['source_sha256']:
            raise ValueError('Original move-set import source changed')
        eid = index.extractor_id(NAME, 'inverse_rank_12', CHECKPOINT, plan['config_sha256'])
        relative = target.relative_to(root).as_posix()
        found = index.db.execute('SELECT sha256 FROM shards WHERE path=?', (relative,)).fetchone()
        if found:
            if found[0] != file_sha256(target):
                raise ValueError('Indexed move-set shard changed')
        else:
            rows = [FeatureRows(v['game_id'], v['color'], int(offsets[i]), int(offsets[i+1]-offsets[i]))
                    for i, v in enumerate(views)]
            index.commit_shard(eid, root, target, rows, dict(forward_precision='bf16',
                torch=plan['source']['done']['torch'], storage=json.dumps({k:str(arrays[k].dtype) for k in BLOCKS})))
        count = index.db.execute('SELECT count(*),sum(n_rows) FROM features').fetchone()
        if tuple(count) == (len(plan['canonical']['_expected']), plan['positions']):
            with index.db:
                index.db.execute("UPDATE meta SET value='true' WHERE key='import_complete'")
    return dict(packet=packet['name'], source_sha256=packet['sha256'], output_sha256=file_sha256(target),
                views=len(keys), positions=len(raw), all_values_exact=True)
