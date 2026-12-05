"""Publish only terminal paired weights from a verified original-budget training run."""
from argparse import ArgumentParser
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

from filelock import FileLock
import torch

from .. import PROJECT_ROOT
from ..features.provenance import validate_indexed
from ..features.index import file_sha256
from ..storage import require_capacity
from .asset_registries import RAW_POLICY, FROZEN_POLICY
from .paired_gpu import ARMS, CONFIG, OUTPUT_POLICIES, _normalizers, _open_source, preflight, source_code, source_sha
from .paired_raw_normalizer_run import _write_json
from .paired_source_axes import DEFAULT as SOURCE_CONFIG
from .portability import checked_record, project_path

SCHEMA = "paired-cnn-terminal.v1"


def _output(name, policy, root):
    if name not in ARMS:
        raise ValueError("Unknown paired model")
    return root / "models/retrained" / OUTPUT_POLICIES[policy] / name


def _preconditions(checkpoint, name, policy, settings):
    protocol = checkpoint["protocol"]
    terminal = settings["terminal_step"]
    scheduler = checkpoint["scheduler"]
    if (checkpoint["step"] != terminal or scheduler["last_epoch"] != terminal
            or scheduler["T_max"] != terminal or scheduler["eta_min"] != settings["minimum_learning_rate"]
            or protocol["scope"] != policy or protocol["asset"] != name
            or protocol["settings"] != settings
            or protocol["actual_initial_state_sha256"] != settings["initial_state_sha256"]):
        raise ValueError("Paired weights require the complete original schedule and initialized runtime")
    epochs = checkpoint["held"]
    expected_steps = list(range(2405, terminal + 1, 2405))
    if [value["step"] for value in epochs] != expected_steps or any(
        not math.isfinite(value["mean_ce"]) or not 0 <= value["held_top1"] <= value["held_top5"] <= 1
        for value in epochs
    ):
        raise ValueError("Paired run does not have its complete heldout epoch history")
    runtime = protocol["runtime"]
    if (runtime["device"] != settings["original_accelerator"] or runtime["torch"] != settings["original_torch"]
            or runtime["cudnn"] != settings["original_cudnn"] or runtime["dtype"] != "float32"
            or runtime["deterministic"] is not True
            or any(runtime[key] is not False for key in ("matmul_tf32", "cudnn_tf32", "cudnn_benchmark", "autocast"))
            or any(value not in (None, "", "0") for value in runtime["tf32_overrides"].values())):
        raise ValueError("Paired terminal proof is missing the original CUDA runtime")
    states = checkpoint["optimizer"]["state"].values()
    if (len(states) != 15 or any(float(row["step"]) != terminal for row in states)
            or not isinstance(checkpoint["cuda_rng"], torch.Tensor) or not checkpoint["cuda_rng"].numel()):
        raise ValueError("Paired terminal optimizer or CUDA RNG state is incomplete")


def _verify_run(name, run, policy, root):
    run.relative_to(root / "models/retrained" / OUTPUT_POLICIES[policy])
    latest, terminal = run / "latest.pt", run / "terminal.pt"
    pins = {path.name: dict(path=path.relative_to(root).as_posix(), sha256=file_sha256(path))
            for path in (latest, terminal)}
    checkpoint = torch.load(latest, map_location="cpu", weights_only=True)
    settings = json.loads(project_path(CONFIG, root=root).read_bytes())
    _preconditions(checkpoint, name, policy, settings)
    protocol = checkpoint["protocol"]
    plan = preflight(name, data_policy=policy, root=root)
    if (not plan["source_ready"] or plan["missing_normalizers"]
            or protocol["config_sha256"] != plan["config_sha256"]
            or protocol["source_config_sha256"] != file_sha256(project_path(SOURCE_CONFIG, root=root))
            or protocol["source_code_sha256"] != source_code(root)
            or protocol["source"] != plan["training_source"]):
        raise ValueError("Paired terminal protocol and project input pins differ")
    _, normals = _normalizers(name, plan, root)
    if protocol["normalizers"] != normals:
        raise ValueError("Paired terminal normalizer pins differ")
    with _open_source(name, plan, root=root) as bank:
        if source_sha(bank, policy) != protocol["source_sha256"]:
            raise ValueError("Paired terminal source rows differ")
        if policy == RAW_POLICY:
            for source in bank.readers.values():
                reader = source.reader
                for shard in source.shards:
                    validate_indexed(reader.index, shard, root / "_features", root=root,
                                     cache=reader._fresh_dependencies)
        else:
            profiles = (0, 1) if ARMS[name] == "3k9d" else (0,)
            for relative, sha in {pair[i][2]: pair[i][3] for pair in bank.rows for i in profiles}.items():
                if file_sha256(project_path(relative, root=root, base=root / "_features")) != sha:
                    raise ValueError(f"Paired terminal source shard differs: {relative}")
    lean = torch.load(terminal, map_location="cpu", weights_only=True)
    state = checkpoint["model"]
    if (state.keys() != lean.keys() or set(lean) != {
            "a.weight", "a.bias", "b.weight", "b.bias", "l1.weight", "l1.bias", "l2.weight", "l2.bias",
            "head.weight", "head.bias", "pool_adapter.weight", "phase_attention.weight",
            "context.0.weight", "context.0.bias", "context.2.weight"}
            or lean["a.weight"].shape != (256, 1536, 3) or lean["head.weight"].shape != (2000, 256)
            or any(value.dtype != torch.float32 or not torch.isfinite(value).all()
                   or not torch.equal(value, state[key]) for key, value in lean.items())):
        raise ValueError("Paired lean terminal weights differ from the completed training checkpoint")
    for record in pins.values():
        checked_record(record, root=root)
    return pins, checkpoint["step"]


def publish(name, run, policy, *, root=PROJECT_ROOT):
    from .registry import register

    root = Path(root).resolve()
    run = project_path(run, root=root)
    out = _output(name, policy, root)
    project_path(out.relative_to(root), root=root, must_exist=False).relative_to(out.parent)
    pending = out.with_name(out.name + ".pending")
    with FileLock(str(out) + ".lock", timeout=0):
        if out.exists() or pending.exists():
            raise FileExistsError(out if out.exists() else pending)
        pins, step = _verify_run(name, run, policy, root)
        terminal = checked_record(pins["terminal.pt"], root=root)
        require_capacity(root / "_features", terminal.stat().st_size * 2)
        pending.mkdir()
        target = pending / "weights.pt"
        with terminal.open("rb") as src, target.open("xb") as dst:
            shutil.copyfileobj(src, dst)
            dst.flush()
            os.fsync(dst.fileno())
        if file_sha256(target) != pins["terminal.pt"]["sha256"]:
            raise ValueError("Paired terminal payload changed during publication")
        source = pending / "source_manifest.json"
        _write_json(source, dict(schema=SCHEMA, data_origin=policy, asset_name=name, completed_steps=step,
            run=run.relative_to(root).as_posix(), artifacts=pins,
            model_path=(out / target.name).relative_to(root).as_posix()))
        _write_json(pending / "receipt.json", dict(
            passed=True, complete=True, acceptance_eligible=True, asset_name=name, asset_family="paired_cnn",
            completed_steps=step, selected_checkpoint_step=step, data_origin=policy, data_policy=policy,
            source_selection_verified=True, full_input_provenance_bound=True, historical_checkpoints_loaded=False,
            historical_statistics_loaded=False, historical_feature_values_read=policy == FROZEN_POLICY,
            fresh_sgf_extraction=policy == RAW_POLICY, output_sha256=pins["terminal.pt"]["sha256"],
            source_manifest=(out / source.name).relative_to(root).as_posix(),
            source_manifest_sha256=file_sha256(source)))
        pending.rename(out)
    return register(name, (out / "weights.pt").relative_to(root), (out / "receipt.json").relative_to(root),
                    root=root, data_policy=policy)


def audit_inputs(manifest, *, root=PROJECT_ROOT):
    root = Path(root).resolve()
    path = Path(manifest).resolve()
    source = json.loads(path.read_bytes())
    name, policy = source["asset_name"], source["data_origin"]
    out = _output(name, policy, root)
    if (source["schema"] != SCHEMA or path != out / "source_manifest.json"
            or source["model_path"] != (out / "weights.pt").relative_to(root).as_posix()):
        raise ValueError("Paired model publication path differs")
    pins, step = _verify_run(name, project_path(source["run"], root=root), policy, root)
    if (pins != source["artifacts"] or step != source["completed_steps"]
            or file_sha256(out / "weights.pt") != pins["terminal.pt"]["sha256"]):
        raise ValueError("Paired published model and its bound terminal output differ")
    return dict(passed=True, asset_name=name, data_origin=policy, completed_steps=step,
                model_path=source["model_path"])



def rebuild(name, *, data_policy=RAW_POLICY, root=PROJECT_ROOT):
    from .registry import register

    root = Path(root).resolve()
    out = _output(name, data_policy, root)
    if out.exists():
        return register(name, (out / "weights.pt").relative_to(root),
                        (out / "receipt.json").relative_to(root), root=root, data_policy=data_policy)
    run = out.parent / "gpu" / name
    if run.exists() and not (run / "terminal.pt").is_file():
        raise RuntimeError(f"Preserved partial paired run requires explicit resume: {run}")
    if not run.exists():
        subprocess.run([sys.executable, "-m", "tools.training.paired_gpu", "--asset", name,
                        "--data-policy", data_policy, "--execute", "--output", run.relative_to(root).as_posix()],
                       cwd=root, check=True)
    return publish(name, run.relative_to(root), data_policy, root=root)

def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--asset", choices=ARMS, required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--data-policy", choices=OUTPUT_POLICIES, default=RAW_POLICY)
    args = parser.parse_args()
    print(publish(args.asset, args.run, args.data_policy))


if __name__ == "__main__":
    main()
