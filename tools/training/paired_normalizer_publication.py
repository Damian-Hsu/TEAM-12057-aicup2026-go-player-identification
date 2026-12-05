"""Publish paired normalizers newly fitted from the explicit frozen library."""
import hashlib
import json
import os
from pathlib import Path

from filelock import FileLock
import numpy as np

from .. import PROJECT_ROOT
from ..features.index import file_sha256
from ..storage import require_capacity
from .asset_registries import FROZEN_POLICY
from .paired_normalizers import CHUNK, FIT_RANGES, WIDTH, fit_primary, training_shards
from .paired_source_axes import DEFAULT, bind
from .portability import checked_record, project_path

SCHEMA = "frozen-paired-normalizer.v1"
ASSETS = {"paired_3k_normalizer": "3k", "paired_9d_normalizer": "9d"}
CODE = (
    "tools/training/paired_normalizer_publication.py", "tools/training/paired_normalizers.py",
    "tools/training/paired_source_axes.py", "tools/modeling/primary_paired_source_bank.py",
    "tools/features/extract.py", "tools/features/index.py", "tools/features/seekable_arrays.py",
    "tools/features/shard_arrays.py",
)


def _code(root):
    return {name: file_sha256(root / name) for name in CODE}


def _value_hashes(arrays):
    if set(arrays) != {"mean", "std"}:
        raise ValueError("Paired normalization requires only mean and std")
    if (any(a.shape != (WIDTH,) or a.dtype != np.dtype("<f4") or not np.isfinite(a).all()
            for a in arrays.values()) or np.any(arrays["std"] <= 0)):
        raise ValueError("Paired normalization requires finite FP32-768 values and positive scale")
    return {key: hashlib.sha256(value.tobytes()).hexdigest() for key, value in arrays.items()}


def _destination(name, root):
    return root / "models/retrained/frozen_library" / name


def publish(name, *, root=PROJECT_ROOT):
    """Run the complete training-only reduction and atomically publish its outputs."""
    root = Path(root).resolve()
    profile = ASSETS[name]
    out = _destination(name, root)
    project_path(out.relative_to(root), root=root, must_exist=False).relative_to(root / "models/retrained/frozen_library")
    pending = out.with_name(out.name + ".pending")
    out.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(out) + ".lock", timeout=0):
        if out.exists() or pending.exists():
            raise FileExistsError(out if out.exists() else pending)
        require_capacity(root / "_features", 2 * 2**20)
        config = project_path(DEFAULT, root=root)
        config_sha = file_sha256(config)
        code = _code(root)
        protocol = json.loads(config.read_bytes())["normalization"]
        values, fit = fit_primary(profile, root=root)
        hashes = _value_hashes(values)
        if hashes != protocol["comparison_value_sha256"][profile]:
            raise ValueError("Rebuilt paired values differ from the independent historical fingerprint")
        if file_sha256(config) != config_sha or _code(root) != code:
            raise ValueError("Paired normalizer implementation or settings changed during fit")
        pending.mkdir()
        target = pending / "normalization.npz"
        with target.open("xb") as file:
            np.savez(file, **values)
            file.flush()
            os.fsync(file.fileno())
        source = dict(schema=SCHEMA, asset_name=name, data_origin=FROZEN_POLICY, complete=True,
                      fit_config=dict(path=DEFAULT, sha256=config_sha), source_code_sha256=code,
                      fit=fit, value_sha256=hashes,
                      normalization_path=(out / target.name).relative_to(root).as_posix())
        source_path = pending / "source_manifest.json"
        with source_path.open("x", encoding="utf8", newline="\n") as file:
            json.dump(source, file, indent=2)
            file.write("\n")
            file.flush()
            os.fsync(file.fileno())
        receipt = dict(passed=True, complete=True, asset_name=name, data_origin=FROZEN_POLICY,
                       data_policy=FROZEN_POLICY, acceptance_eligible=True, full_input_provenance_bound=True,
                       source_selection_verified=True, historical_checkpoints_loaded=False,
                       historical_statistics_loaded=False, historical_feature_values_read=True,
                       fresh_sgf_extraction=False, counts=fit["counts"],
                       source_manifest=(out / source_path.name).relative_to(root).as_posix(),
                       source_manifest_sha256=file_sha256(source_path), output_sha256=file_sha256(target))
        with (pending / "receipt.json").open("x", encoding="utf8", newline="\n") as file:
            json.dump(receipt, file, indent=2)
            file.write("\n")
            file.flush()
            os.fsync(file.fileno())
        pending.rename(out)
    return out


def audit_inputs(manifest, *, root=PROJECT_ROOT):
    root = Path(root).resolve()
    source = json.loads(Path(manifest).read_bytes())
    name = source.get("asset_name")
    if (source.get("schema") != SCHEMA or name not in ASSETS or source.get("data_origin") != FROZEN_POLICY
            or source.get("complete") is not True or source.get("source_code_sha256") != _code(root)):
        raise ValueError("Paired normalization source contract or implementation differs")
    out = _destination(name, root)
    if Path(manifest).resolve() != out / "source_manifest.json":
        raise ValueError("Paired normalization must use its published manifest")
    config = checked_record(source["fit_config"], root=root)
    if config != project_path(DEFAULT, root=root):
        raise ValueError("Paired normalization must use its canonical configuration")
    expected_path = (out / "normalization.npz").relative_to(root).as_posix()
    if source["normalization_path"] != expected_path:
        raise ValueError("Paired normalization output path differs")
    profile = ASSETS[name]
    settings = json.loads(config.read_bytes())["normalization"]
    with np.load(project_path(expected_path, root=root), allow_pickle=False) as data:
        hashes = _value_hashes(dict(data))
    if hashes != source["value_sha256"] or hashes != settings["comparison_value_sha256"][profile]:
        raise ValueError("Paired normalization published values differ")
    axes, rows, binding = bind(root=root)
    shards = training_shards(profile, axes, rows)
    bounds = axes["bounds"]
    fit = source["fit"]
    ranges = [[int(bounds[lo]), int(bounds[hi])] for lo, hi in FIT_RANGES]
    counts = dict(games=len(axes["train_indices"]), positions=sum(hi - lo for lo, hi in ranges))
    if (fit["source"] != binding or fit["profile"] != profile or fit["counts"] != counts
            or fit["fit_position_ranges"] != ranges or fit["training_shards"] != shards
            or fit["chunk_positions"] != CHUNK or fit["variance_floor"] != 1e-12
            or fit["historical_statistics_read"] is not False or fit["historical_features_read"] is not True
            or fit["original_producer_sha256"] != settings["original_producer_sha256"]
            or fit["original_fit_receipt_sha256"] != settings["original_fit_receipt_sha256"]):
        raise ValueError("Paired normalization fit scope or index binding differs")
    for relative, sha in shards.items():
        path = project_path(relative, base=root / "_features", root=root)
        if file_sha256(path) != sha:
            raise ValueError(f"Paired normalizer training shard SHA differs: {relative}")
    return dict(passed=True, data_origin=FROZEN_POLICY, asset_name=name, counts=counts,
                normalization_path=expected_path)


def rebuild(name, *, root=PROJECT_ROOT):
    from .registry import register

    root = Path(root).resolve()
    out = _destination(name, root)
    if not out.exists():
        publish(name, root=root)
    return register(name, (out / "normalization.npz").relative_to(root),
                    (out / "receipt.json").relative_to(root), root=root, data_policy=FROZEN_POLICY)
