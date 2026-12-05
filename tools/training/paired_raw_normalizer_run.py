"""Publish paired normalization fitted from independently extracted raw SGFs."""
import json
import os
from pathlib import Path

from filelock import FileLock
import numpy as np

from .. import PROJECT_ROOT
from ..features.index import file_sha256
from ..features.provenance import validate_indexed
from ..storage import require_capacity
from .asset_registries import RAW_POLICY
from .paired_normalizer_publication import ASSETS, _value_hashes
from .paired_raw_source import DEFAULT_RECEIPT, RawSGFPairedSourceBank, fit_raw_normalizer
from .portability import checked_record, project_path

SCHEMA = "raw-sgf-paired-normalizer.v1"
CODE = (
    "tools/training/paired_raw_normalizer_run.py", "tools/training/paired_raw_source.py",
    "tools/training/paired_source_axes.py", "tools/training/paired_normalizers.py",
    "tools/training/cnn_normalizer_bank.py", "tools/features/provenance.py",
    "tools/features/extract.py", "tools/features/index.py", "tools/features/shard_arrays.py",
)


def _code(root):
    return {name: file_sha256(root / name) for name in CODE}


def _output(name, root):
    return project_path("models/retrained/raw_sgf/" + name, root=root, must_exist=False)


def _write_json(path, value):
    with path.open("x", encoding="utf8", newline="\n") as file:
        json.dump(value, file, indent=2)
        file.write("\n")
        file.flush()
        os.fsync(file.fileno())


def run(name, roster_receipt=DEFAULT_RECEIPT, *, root=PROJECT_ROOT):
    root = Path(root).resolve()
    profile = ASSETS[name]
    output = _output(name, root)
    output.relative_to(root / "models/retrained/raw_sgf")
    pending = output.with_name(output.name + ".pending")
    if output.exists() or pending.exists():
        raise FileExistsError(output if output.exists() else pending)

    code = _code(root)
    capacity = require_capacity(root / "_features", 2 * 2**20)
    arrays, fit = fit_raw_normalizer(profile, roster_receipt, root=root)
    value_sha = _value_hashes(arrays)
    output.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output) + ".lock", timeout=0):
        if output.exists() or pending.exists():
            raise FileExistsError(output if output.exists() else pending)
        if code != _code(root):
            raise ValueError("Raw paired normalization code changed during fitting")
        checked_record(fit["roster"]["roster_receipt"], root=root)
        pending.mkdir()
        target = pending / "normalization.npz"
        with target.open("xb") as f:
            np.savez(f, **arrays)
            f.flush()
            os.fsync(f.fileno())
        source = pending / "source_manifest.json"
        normalized = (output / target.name).relative_to(root).as_posix()
        _write_json(source, dict(schema=SCHEMA, asset_name=name, data_origin=RAW_POLICY,
            complete=True, fit=fit, value_sha256=value_sha, normalization_path=normalized,
            feature_values_verified=True,
            source_code_sha256=code, historical_statistics_loaded=False,
            historical_feature_values_read=False, historical_checkpoints_loaded=False))
        _write_json(pending / "receipt.json", dict(passed=True, complete=True, asset_name=name,
            data_origin=RAW_POLICY, acceptance_eligible=True, full_input_provenance_bound=True,
            source_selection_verified=True, historical_checkpoints_loaded=False, historical_statistics_loaded=False,
            counts=fit["counts"], output_sha256=file_sha256(target), capacity=capacity,
            source_manifest=(output / source.name).relative_to(root).as_posix(),
            source_manifest_sha256=file_sha256(source)))
        pending.rename(output)
    return output


def audit_inputs(manifest, *, root=PROJECT_ROOT):
    root = Path(root).resolve()
    path = Path(manifest).resolve()
    source = json.loads(path.read_bytes())
    name = source.get("asset_name")
    if (name not in ASSETS or source.get("schema") != SCHEMA or source.get("data_origin") != RAW_POLICY
            or source.get("complete") is not True or source.get("feature_values_verified") is not True
            or source.get("source_code_sha256") != _code(root)
            or any(source.get(key) is not False for key in
                   ("historical_statistics_loaded", "historical_feature_values_read", "historical_checkpoints_loaded"))):
        raise ValueError("Raw paired normalization source or implementation differs")
    output = _output(name, root)
    output.relative_to(root / "models/retrained/raw_sgf")
    expected_path = (output / "normalization.npz").relative_to(root).as_posix()
    if path != output / "source_manifest.json" or source["normalization_path"] != expected_path:
        raise ValueError("Raw paired normalization output or manifest path differs")
    with np.load(project_path(expected_path, root=root), allow_pickle=False) as data:
        if _value_hashes(dict(data)) != source["value_sha256"]:
            raise ValueError("Raw paired normalization value fingerprint differs")
    profile = ASSETS[name]
    fit = source["fit"]
    receipt = checked_record(fit["roster"]["roster_receipt"], root=root).relative_to(root)
    with RawSGFPairedSourceBank(receipt, profiles=(profile,), root=root) as bank:
        evidence = bank.fit_evidence(profile)
        indices = bank.axes["train_indices"]
        counts = dict(games=len(indices), positions=int(np.diff(bank.axes["bounds"])[indices].sum()))
        expected = dict(counts=counts, profile=profile, data_origin=RAW_POLICY, **evidence)
        if fit != expected:
            raise ValueError("Raw paired normalization source roster, counts or fresh shard pins differ")
        reader = bank.readers[profile].reader
        for shard in evidence["training_shards"]:
            validate_indexed(reader.index, shard["shard"], root / "_features", root=root,
                             cache=reader._fresh_dependencies)
    return dict(passed=True, asset_name=name, data_origin=RAW_POLICY, counts=counts, normalization_path=expected_path)


def rebuild(name, *, root=PROJECT_ROOT):
    from .registry import register

    root = Path(root).resolve()
    output = _output(name, root)
    if not output.exists():
        run(name, root=root)
    return register(name, (output / "normalization.npz").relative_to(root),
                    (output / "receipt.json").relative_to(root), root=root, data_policy=RAW_POLICY)
