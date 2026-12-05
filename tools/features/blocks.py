"""Read stored feature blocks."""
import numpy as np


def logp_fp16(blocks):
    """Return played-move log probabilities in the consumer's stored precision."""
    count = len(blocks['turns'])
    scalar_logp = None
    if 'scalars5' in blocks:
        scalars = np.asarray(blocks['scalars5'])
        if scalars.shape != (count, 5) or scalars.dtype.kind != 'f':
            raise ValueError('scalars5 must be a floating array with shape (positions, 5)')
        scalar_logp = scalars[:, 0].astype(np.float16)
    if 'logp' in blocks:
        direct = np.asarray(blocks['logp'])
        if direct.shape != (count,) or direct.dtype.kind != 'f':
            raise ValueError('logp must be a floating array with shape (positions,)')
        value = direct.astype(np.float16)
        if scalar_logp is not None and not np.array_equal(value, scalar_logp):
            raise ValueError('logp and scalars5 disagree at FP16 storage precision')
    elif scalar_logp is not None:
        value = scalar_logp
    else:
        raise KeyError('Played-move probability requires a real logp or scalars5 block')
    if not np.isfinite(value).all():
        raise ValueError('Nonfinite played-move log probability')
    return value
