"""Official per-game board embeddings in their original FP16 representation."""
import json

from . import game_aggregates


FORMAT = 'board_embedding256.v1'
BLOCK = 'board_embedding256'


def declaration(meta, blocks, *, dataset, pool, supplemental_to):
    if (json.loads(meta.get('row_unit', 'null')) != 'game'
            or json.loads(meta.get('aggregate_format', 'null')) != FORMAT
            or json.loads(meta.get('aggregate_dtype', 'null')) != 'float16'
            or blocks != [BLOCK] or dataset != 'official' or pool not in ('pub2', 'priv2')
            or supplemental_to is not None):
        raise ValueError('Board embeddings require the original FP16 format and one updated official pool')
    return 'float16'


def validate(z, rows, dtype, *, shard_rows):
    game_aggregates.validate(z, rows, dtype, shard_rows=shard_rows, widths={BLOCK: 256})


def metadata():
    return dict(representation='game_aggregate', row_unit='game', aggregate_format=FORMAT,
                aggregate_dtype='float16', available_blocks=[BLOCK])
