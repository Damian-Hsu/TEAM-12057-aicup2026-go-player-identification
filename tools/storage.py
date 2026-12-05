"""Reserve disk headroom before writing large derived artifacts."""
from pathlib import Path
import shutil
import json
from datetime import datetime,timezone

GIB=1024**3

def capacity_policy(directory,*,reserve_gib=None,margin_gib=2):
    """Return the applicable OS reserve/margin, honoring only a valid matching run override."""
    path=Path(directory).resolve()
    if reserve_gib is None:
        reserve_gib=40
        from . import FEATURES_DIR
        policy=Path(FEATURES_DIR)/'recovery/capacity_run_budget.json'
        if path.is_relative_to(Path(FEATURES_DIR).resolve()) and policy.exists():
            record=json.loads(policy.read_text(encoding='utf8'))
            if datetime.now(timezone.utc)<datetime.fromisoformat(record['expires_utc']):
                if Path(record['features_dir']).resolve()!=Path(FEATURES_DIR).resolve():
                    raise ValueError('Capacity override belongs to another workspace')
                reserve_gib=float(record['reserve_gib'])
                margin_gib=float(record['margin_gib'])
                if reserve_gib<4 or margin_gib<1:raise ValueError('Run reserve is below the OS safety minimum')
    return reserve_gib,margin_gib


def require_capacity(directory,additional_bytes,*,reserve_gib=None,margin_gib=2):
    """Check free disk space before a planned allocation and return the applied budget.

    ``directory`` is resolved to an existing ancestor for disk measurement;
    ``additional_bytes`` is the proposed write size. Optional reserve_gib/margin_gib
    override defaults; a valid scoped run policy can supply them when no reserve is
    explicit. Return free bytes, additional bytes, reserve and margin. Invalid
    budgets/overrides raise ValueError; insufficient space raises OSError without
    deleting data, allocating the planned bytes, or disabling subsequent guards.
    """
    path=Path(directory).resolve()
    reserve_gib,margin_gib=capacity_policy(path,reserve_gib=reserve_gib,margin_gib=margin_gib)
    while not path.exists():path=path.parent
    if additional_bytes<0 or reserve_gib<0 or margin_gib<0:raise ValueError('Capacity budgets must be nonnegative')
    free=shutil.disk_usage(path).free
    required=int(additional_bytes)+(reserve_gib+margin_gib)*GIB
    if free<required:
        raise OSError(f'Capacity reserve: {free/GIB:.2f} GiB free at {path}; '
            f'need {additional_bytes/GIB:.2f} GiB plus {reserve_gib} GiB reserve '
            f'and {margin_gib} GiB margin. Existing artifacts are preserved; '
            'free verified storage before resuming.')
    return dict(free_bytes=free,additional_bytes=int(additional_bytes),reserve_gib=reserve_gib,margin_gib=margin_gib)
