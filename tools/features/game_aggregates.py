"""Validate deterministic per-game feature blocks without pretending they are move sequences."""
import json

import numpy as np

WIDTHS={'EL_all':1536,'M_all':768,'MS':1536}
FORMAT='elmms.v1'


def declaration(meta,blocks,*,dataset,pool,supplemental_to):
    if (json.loads(meta.get('row_unit','null'))!='game'
            or json.loads(meta.get('aggregate_format','null'))!=FORMAT
            or supplemental_to is not None or dataset not in ('training','validate','official')
            or not isinstance(pool,str) or not pool or set(blocks)!=set(WIDTHS) or len(blocks)!=len(WIDTHS)):
        raise ValueError('Game aggregates require an explicit format, game row unit, three blocks and one dataset/pool')
    dtype=json.loads(meta.get('aggregate_dtype','null'))
    if dtype not in ('float16','float32'):raise ValueError('Original aggregate FP16/FP32 storage must be declared')
    return dtype


def validate(z,rows,dtype,*,shard_rows,widths=WIDTHS):
    if set(z.files)!=set(widths)|{'game_id','color','offsets'}:
        raise ValueError('Game aggregate shard has missing/extra fields; turns must not be invented')
    ids=z['game_id'];colors=z['color'];offsets=z['offsets'];n=len(ids)
    if (not n or ids.ndim!=1 or ids.dtype.kind not in 'iu' or colors.shape!=(n,)
            or not set(colors.tolist())<={'B','W'} or len(set(zip(ids.tolist(),colors.tolist())))!=n
            or offsets.dtype.kind not in 'iu' or not np.array_equal(offsets,np.arange(n+1))
            or shard_rows!=n or len(rows)!=n or any(r['n_rows']!=1 for r in rows)):
        raise ValueError('Game aggregate axes must index exactly one feature row per unique game/color')
    for key,width in widths.items():
        value=z[key]
        if value.shape!=(n,width) or value.dtype!=np.dtype(dtype) or not np.isfinite(value).all():
            raise ValueError('Game aggregate block shape, precision or finite values differ: '+key)


def metadata(dtype):
    if dtype not in ('float16','float32'):raise ValueError('Original aggregate storage dtype required')
    return dict(representation='game_aggregate',row_unit='game',aggregate_format=FORMAT,
        aggregate_dtype=dtype,available_blocks=list(WIDTHS))
