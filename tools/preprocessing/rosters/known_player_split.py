"""Regenerate the deterministic first-eight/last-two split of source-ordered games."""
import argparse
import json
import os
from pathlib import Path
import uuid

import numpy as np

from ... import PROJECT_ROOT
from ...features.index import file_sha256
from ...storage import require_capacity
from .generate import checked_path
from .known_player_selection import source_keys


def split_indices(rows, *, players=2000):
    if len(rows) != players*10 or players < 1:
        raise ValueError('Known-player sources require ten ordered games per class')
    source_keys([r['key'] for r in rows])
    owners = []
    for first in range(0,len(rows),10):
        block = rows[first:first+10]
        groups = {(r['key'][0],r['key'][1],r['key'][3]) for r in block}
        if len(groups) != 1 or any(r['role'] != 'train' for r in block):
            raise ValueError('Known-player class must preserve source account, rank, color and role')
        owners.append(block[0]['key'][1])
    if len(set(owners)) != players:
        raise ValueError('Known-player source accounts repeat across classes')
    order = np.arange(players*10,dtype=np.int64).reshape(players,10)
    return dict(train=order[:,:8].ravel(), val=order[:,8:].ravel())


def build(*, config=None, output=None, execute=False, project_root=PROJECT_ROOT):
    root = Path(project_root).resolve()
    config = Path(config or root/'models/training/known_player_split.json').resolve()
    config.relative_to(root)
    settings = json.loads(config.read_bytes())
    if settings['schema'] != 'known-player-game-split.v1' or settings['games_per_class'] != [8,2]:
        raise ValueError('Split settings differ from the verified source recipe')
    source = checked_path(settings['source'],root)
    receipt_path = checked_path(settings['source_receipt'],root)
    receipt = json.loads(receipt_path.read_bytes())
    if (receipt.get('complete') is not True or receipt.get('exclusion_selection_rebuilt') is not True
            or receipt['outputs']['known_player_source.json']['sha256'] != file_sha256(source)):
        raise ValueError('Known-player source generation receipt differs')
    rows = json.loads(source.read_bytes())
    arrays = split_indices(rows,players=settings['players'])
    result = dict(mode='plan',config_sha256=file_sha256(config),source=settings['source'],
        source_receipt=settings['source_receipt'],players=settings['players'],
        train_games=len(arrays['train']),holdout_games=len(arrays['val']),seed=None,
        source_code_sha256=file_sha256(Path(__file__)),planned_disk_peak_bytes=2**20,
        validation_source_order_rebuilt=False,original_inventory_gate_rebuilt=False,
        historical_split_used_as_generation_input=False,learned_features_read=False,
        sqlite_written=False,gpu=False,acceptance_eligible=False)
    if not execute:
        return result
    if output is None:
        raise ValueError('A new recovery roster output directory is required')
    out = Path(output).resolve()
    out.relative_to(root/'_features/recovery/rosters')
    if out.exists():
        raise FileExistsError(out)
    require_capacity(root/'_features',result['planned_disk_peak_bytes'])
    pending = out.with_name(out.name+'.pending-'+uuid.uuid4().hex)
    pending.mkdir(parents=True,exist_ok=False)
    for name,values in [('split.npz',arrays),('validation_split.npz',dict(val=arrays['val']))]:
        with (pending/name).open('xb') as handle:
            np.savez(handle,**values)
            handle.flush()
            os.fsync(handle.fileno())
    result.update(mode='generated',complete=True,
        outputs={p.name:dict(sha256=file_sha256(p),bytes=p.stat().st_size) for p in pending.iterdir()})
    with (pending/'receipt.json').open('xb') as handle:
        handle.write((json.dumps(result,indent=2)+'\n').encode())
        handle.flush()
        os.fsync(handle.fileno())
    pending.rename(out)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--execute',action='store_true')
    print(json.dumps(build(**vars(parser.parse_args())),indent=2))


if __name__ == '__main__':
    main()
