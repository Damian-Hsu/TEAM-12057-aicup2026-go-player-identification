"""Canonical move-set inputs from its own historical extraction recipe."""
from contextlib import closing
import json
from pathlib import Path

import numpy as np

from ..features.import_evidence_move_archive import NAME, CHECKPOINT, CONFIG_SHA256
from ..features.index import file_sha256
from ..modeling.indexed_bank import IndexedRelationBank
from ..progress import track
from ..storage import require_capacity
from .pools import load_pool
from .workspace import pool_directory


class MoveSetBank(IndexedRelationBank):
    profiles = {'humansl_3k': 'moveset'}
    archive_recipes = {'moveset': ('katago_humansl_3k', NAME)}


def inputs(pool, features_dir, expected_turns, expected_bounds):
    roles = load_pool(pool, features_dir)
    folder = pool_directory(features_dir, pool)/'evidence/original_moves'
    with closing(MoveSetBank('humansl_3k', roles.views, features_dir, archive_pool=pool)) as bank:
        config, weights = bank.reader.index.db.execute(
            'SELECT config_sha256,weights_sha256 FROM extractors WHERE extractor_id=?',
            (bank.reader.extractor_id,)).fetchone()
        if weights != CHECKPOINT or config != CONFIG_SHA256:
            raise ValueError('Original move-set checkpoint differs')
        bounds = np.r_[0, np.cumsum([n for _, _, n in bank.locations])]
        np.testing.assert_array_equal(bounds, expected_bounds)
        identity = dict(recipe=NAME, config_sha256=config, weights_sha256=weights,
                        source_keys=bank.archive_sources, game_keys=roles.axes['game_keys'].tolist(),
                        game_color=roles.axes['game_color'].tolist(), positions=int(bounds[-1]))
        receipt_path = folder/'receipt.json'
        if receipt_path.exists():
            receipt = json.loads(receipt_path.read_bytes())
            if receipt['identity'] != identity:
                raise ValueError('Preserve previous move-set inputs with changed provenance')
            for name, sha in receipt['files'].items():
                if file_sha256(folder/name) != sha:
                    raise ValueError('Materialized move-set feature checksum differs')
            for view in roles.views:
                relative, sha, _, _ = bank.archive_rows[view]
                if relative not in bank.checked_paths:
                    if file_sha256(bank.root/relative) != sha:
                        raise ValueError('Primary move-set shard checksum differs')
                    bank.checked_paths[relative] = sha
        else:
            require_capacity(Path(features_dir), int(bounds[-1])*1536+128*2**20)
            folder.mkdir(parents=True, exist_ok=True)
            pending = folder/'features.pending.npy'
            raw = np.lib.format.open_memmap(pending, mode='w+', dtype=np.float16, shape=(int(bounds[-1]), 768))
            order = sorted(range(len(roles.views)), key=bank.locations.__getitem__)
            for i in track(order, desc=f'{pool} original move-set inputs', unit='game'):
                values = bank.get([roles.views[i]], ['board_mean384', 'played384'])[0]
                lo, hi = bounds[i:i+2]
                np.testing.assert_array_equal(values['turns'], expected_turns[lo:hi])
                raw[lo:hi, :384] = values['board_mean384']
                raw[lo:hi, 384:] = values['played384']
            raw.flush()
            raw._mmap.close()
            pending.rename(folder/'features.npy')
            receipt = dict(identity=identity, files={'features.npy':file_sha256(folder/'features.npy')},
                           historical_scores_used=False, source='primary SQLite historical feature recipe',
                           own_turns_exact=True, policy_fields_read=False)
            receipt_path.write_text(json.dumps(receipt, indent=2)+'\n', encoding='utf8')
    return np.load(folder/'features.npy', mmap_mode='r', allow_pickle=False), receipt
