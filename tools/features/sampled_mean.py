"""Validate preserved sampled-mean features without substituting other mean representations."""
import json

import numpy as np

FORMAT='sampled_mean768.v1'
WIDTHS={'sampled_mean768':768}


def declaration(meta,blocks,*,dataset,pool,supplemental_to):
    if (json.loads(meta.get('row_unit','null'))!='game' or json.loads(meta.get('aggregate_format','null'))!=FORMAT
            or json.loads(meta.get('aggregate_dtype','null'))!='float32' or blocks!=list(WIDTHS)
            or dataset!='training' or pool!='train' or supplemental_to is not None):
        raise ValueError('Explicit FP32 sampled-mean source-training contract required')
    return 'float32'


def validate(z,rows,dtype,*,shard_rows):
    if set(z.files)!={'game_id','color','offsets',*WIDTHS}:raise ValueError('Only real sampled-mean fields may be stored')
    ids=z['game_id'];colors=z['color'];offsets=z['offsets'];value=z['sampled_mean768'];n=len(ids)
    if (not n or ids.ndim!=1 or ids.dtype.kind not in 'iu' or colors.shape!=(n,)
            or not set(colors.tolist())<={'B','W'} or len(set(zip(ids.tolist(),colors.tolist())))!=n
            or offsets.dtype.kind not in 'iu' or not np.array_equal(offsets,np.arange(n+1))
            or shard_rows!=n or len(rows)!=n or any(r['n_rows']!=1 for r in rows)
            or dtype!='float32' or value.shape!=(n,768) or value.dtype!=np.float32 or not np.isfinite(value).all()):
        raise ValueError('Sampled-mean axes, row unit or original FP32 precision differ')


def metadata(dtype):
    if dtype!='float32':raise ValueError('Original sampled-mean storage is FP32')
    return dict(representation='game_aggregate',row_unit='game',aggregate_format=FORMAT,aggregate_dtype=dtype,available_blocks=list(WIDTHS))
