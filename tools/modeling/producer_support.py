"""Explicit fresh-pool paths and reference-length metadata for selected producers."""
from dataclasses import dataclass
from pathlib import Path
import numpy as np


@dataclass
class PoolInputPaths:
    pool_name: str
    tag_name: str
    bound_axes_parquet: Path
    f9d_pool_dir: Path
    inference_inputs_npz: Path
    candidate_games_parquet: Path
    query_games_parquet: Path
    paired256_pool_dir: Path
    hpo_logits_dir: Path
    out_scratch_root: Path
    relation_auxiliary_norm_npz: Path
    source_scr_root: Path


def ensure_context_move_length_calibration_z_logN_stub(paths):
    directory=paths.out_scratch_root/'context_move_length_calibration'
    directory.mkdir(parents=True,exist_ok=True)
    target=directory/f'{paths.pool_name}_refonly_z_sweep_f64.npz'
    if not target.exists():
        with np.load(paths.inference_inputs_npz,allow_pickle=False) as axes:
            counts=axes['counts'][:6000].astype(np.float64).reshape(600,10).sum(1)
        value=np.log(np.maximum(counts,1.))
        value=(value-value.mean())/max(float(value.std()),1e-12)
        np.savez(target,reference_length_logz=value)
    return target
