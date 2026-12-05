"""Rebuild a paired CNN from independently extracted or verified frozen sequences on CUDA."""
from argparse import ArgumentParser
import hashlib
import json
import os
from pathlib import Path

from filelock import FileLock
import numpy as np

from .. import PROJECT_ROOT
from ..features.index import file_sha256
from .asset_registries import RAW_POLICY, FROZEN_POLICY, read_records, registry_path

CONFIG = "models/training/paired_cnn_frozen.json"
ARMS = {"paired_same_profile": "3k3k", "paired_cross_profile": "3k9d"}
NORMALIZERS = {"3k": "paired_3k_normalizer", "9d": "paired_9d_normalizer"}
OUTPUT_POLICIES = {RAW_POLICY: "raw_sgf", FROZEN_POLICY: "frozen_library"}


def _required(name):
    return ("3k", "9d") if ARMS[name] == "3k9d" else ("3k",)


def preflight(name, *, data_policy=RAW_POLICY, root=PROJECT_ROOT):
    from .portability import project_path

    root = Path(root).resolve()
    config = project_path(CONFIG, root=root)
    if data_policy == RAW_POLICY:
        from .paired_raw_source import plan_source

        axes, source = plan_source(profiles=_required(name), root=root)
        source_ready = source["ready"]
    elif data_policy == FROZEN_POLICY:
        from .paired_source_axes import bind

        axes, _, source = bind(root=root)
        source_ready = source["passed"]
    else:
        raise ValueError("Unknown paired training data policy")
    settings = json.loads(config.read_bytes())
    if (settings["terminal_step"] != int(np.prod(axes["schedule"].shape[:2]))
            or settings["heldout_batch"] != 64
            or len(np.unique(axes["schedule"])) != len(axes["train_indices"])):
        raise ValueError("Paired original training schedule is incomplete")
    host = _initial_state_preflight(settings)
    records = read_records(registry_path(data_policy, root=root))
    missing = [NORMALIZERS[p] for p in _required(name) if NORMALIZERS[p] not in records]
    return dict(ready=source_ready and not missing and host["matches_original"],
                data_policy=data_policy, source_ready=source_ready, asset_name=name, arm=ARMS[name],
                missing_normalizers=missing, host_initial_state=host,
                training_source=source, settings=settings, config_sha256=file_sha256(config),
                planned_disk_bytes=128 * 2**20, cuda_runtime_checked=False, gpu_started=False)


def _initial_state_preflight(settings):
    import torch
    from ..modeling.paired_cnn import Model, init_digest

    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(settings["torch_threads"])
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(settings["model_seed"])
            actual = init_digest(Model())
    finally:
        torch.set_num_threads(threads)
    version = str(torch.__version__)
    return dict(torch=version, actual_sha256=actual, expected_sha256=settings["initial_state_sha256"],
                matches_original=(version == settings["original_torch"] and actual == settings["initial_state_sha256"]))


def _normalizers(name, plan, root):
    from .acceptance import validate_record
    from .portability import project_path
    from ..modeling.paired_cnn import read_norm

    policy = plan["data_policy"]
    records = read_records(registry_path(policy, root=root))
    norms, pins = {}, {}
    for profile in _required(name):
        asset = NORMALIZERS[profile]
        record = records[asset]
        checked = validate_record(asset, record, root=root, data_policy=policy)
        if checked["data_origin"] != policy:
            raise ValueError("Paired CUDA training requires the normalizer rebuilt with its selected policy")
        if policy == RAW_POLICY:
            source = json.loads(project_path(checked["source_manifest"], root=root).read_bytes())
            if (source["fit"]["roster"] != plan["training_source"]["roster"]
                    or source["fit"]["fresh_features"] != plan["training_source"]["profiles"][profile]):
                raise ValueError("Paired raw CUDA training and normalizer source pins differ")
        norms[profile] = read_norm(project_path(record["path"], root=root))
        pins[asset] = record
    return norms, pins


def _settings(settings):
    for name, setting in (("CUBLAS_WORKSPACE_CONFIG", "cublas_workspace_config"),
                          ("CUDNN_CONV_WSCAP_DBG", "cudnn_conv_workspace_cap")):
        if os.environ.setdefault(name, settings[setting]) != settings[setting]:
            raise ValueError(f"Paired CUDA environment differs: {name}")
    if any(os.environ.get(name) not in (None, "", "0")
           for name in ("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", "NVIDIA_TF32_OVERRIDE")):
        raise ValueError("CUDA FP32 training cannot run with a TF32 override")


def run(name, output, *, data_policy=RAW_POLICY, resume=False):
    root = Path(PROJECT_ROOT).resolve()
    config = (root / CONFIG).resolve()
    config.relative_to(root)
    code_config = config.read_bytes()
    _settings(json.loads(code_config))

    from .contracts import training_output
    from .portability import project_path

    plan = preflight(name, data_policy=data_policy, root=root)
    if plan["config_sha256"] != hashlib.sha256(code_config).hexdigest():
        raise ValueError("Paired CUDA settings changed during preflight")
    if not plan["source_ready"]:
        raise ValueError("Paired training source is incomplete: " + json.dumps(plan["training_source"], sort_keys=True))
    if plan["missing_normalizers"]:
        raise ValueError("Missing rebuilt paired normalizers: " + ", ".join(plan["missing_normalizers"]))
    if not plan["ready"]:
        raise ValueError("Paired host constructor or PyTorch release differs from the original run: "
                         + plan["host_initial_state"]["actual_sha256"])
    out = training_output(project_path(output, root=root, must_exist=False), additional_gib=0.125)
    out.relative_to(root / "models/retrained" / OUTPUT_POLICIES[data_policy])
    if resume and not (out / "latest.pt").is_file():
        raise FileNotFoundError(out / "latest.pt")
    if not resume and out.exists():
        raise FileExistsError(out)
    norms, pins = _normalizers(name, plan, root)
    out.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(out) + ".lock", timeout=0):
        return _run_locked(name, out, plan, norms, pins, resume)



def _open_source(name, plan, *, root=PROJECT_ROOT):
    if plan["data_policy"] == RAW_POLICY:
        from .paired_raw_source import RawSGFPairedSourceBank

        receipt = plan["training_source"]["roster"]["roster_receipt"]["path"]
        return RawSGFPairedSourceBank(receipt, profiles=_required(name), root=root)
    from ..modeling.primary_paired_source_bank import PrimaryPairedSourceBank

    return PrimaryPairedSourceBank(root=root)

def source_code(root):
    return {p: file_sha256(root / p) for p in (
        "tools/training/paired_gpu.py", "tools/training/paired.py", "tools/modeling/paired_cnn.py",
        "tools/modeling/primary_paired_source_bank.py", "tools/training/paired_source_axes.py",
        "tools/training/paired_raw_source.py", "tools/training/cnn_normalizer_bank.py")}


def source_sha(bank, data_policy):
    bound = bank.rows if data_policy == FROZEN_POLICY else bank.audit
    return hashlib.sha256(json.dumps(bound, separators=(",", ":")).encode()).hexdigest()


def _run_locked(name, out, plan, norms, pins, resume):
    import torch
    from torch.nn.functional import cross_entropy

    from ..modeling.paired_cnn import MODEL_SEED, Model, init_digest
    from .paired import atomic_pt, held_score
    from .paired_source_axes import DEFAULT as SOURCE_CONFIG

    root = PROJECT_ROOT
    settings = plan["settings"]
    if MODEL_SEED != settings["model_seed"] or str(torch.__version__) != settings["original_torch"]:
        raise ValueError("Paired model seed or PyTorch release differs")
    torch.set_num_threads(settings["torch_threads"])
    torch.manual_seed(MODEL_SEED)
    model = Model()
    actual = init_digest(model)
    if actual != settings["initial_state_sha256"]:
        raise ValueError(f"Paired constructor RNG fingerprint differs from the original run: {actual}")
    if (not torch.cuda.is_available() or torch.cuda.device_count() != 1
            or settings["original_accelerator"] != torch.cuda.get_device_name(0)
            or settings["original_cudnn"] != torch.backends.cudnn.version()):
        raise RuntimeError("The original paired recipe requires one NVIDIA L4 and its recorded cuDNN version")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    torch.cuda.set_per_process_memory_fraction(settings["original_memory_fraction"], 0)
    torch.cuda.manual_seed(MODEL_SEED)
    model.cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"],
                                  weight_decay=settings["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, settings["terminal_step"], eta_min=settings["minimum_learning_rate"])
    arm = ARMS[name]
    with _open_source(name, plan) as bank:
        policy = plan["data_policy"]
        protocol = dict(
            scope=policy, asset=name, source_sha256=source_sha(bank, policy), normalizers=pins, source=bank.audit,
            actual_initial_state_sha256=actual,
            settings=settings, config_sha256=plan["config_sha256"],
            source_config_sha256=file_sha256(root / SOURCE_CONFIG),
            source_code_sha256=source_code(root),
            runtime=dict(device=torch.cuda.get_device_name(0), torch=str(torch.__version__),
                         cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                         dtype="float32", matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
                         cudnn_tf32=torch.backends.cudnn.allow_tf32,
                         cudnn_benchmark=torch.backends.cudnn.benchmark, autocast=False,
                         tf32_overrides={key: os.environ.get(key) for key in
                             ("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", "NVIDIA_TF32_OVERRIDE")},
                         deterministic=torch.are_deterministic_algorithms_enabled()))
        if bank.audit != plan["training_source"]:
            raise ValueError("Paired source changed between preflight and the training lock")
        schedule = bank.axes["schedule"]
        labels, held = bank.axes["labels"], bank.axes["holdout_indices"]

        class DeviceBatch:
            def batch(self, ids, arm, device):
                data, mask = bank.pack(ids, arm, norms)
                return torch.from_numpy(data).to(device), torch.from_numpy(mask).to(device)

        adapter = DeviceBatch()
        latest = out / "latest.pt"
        final = out / "terminal.pt"
        step, held_metrics, loss_sum = 0, [], 0.0
        if resume:
            checkpoint = torch.load(latest, map_location="cpu", weights_only=True)
            if checkpoint["protocol"] != protocol:
                raise ValueError("Paired resume inputs or CUDA runtime differ")
            model.load_state_dict(checkpoint["model"], strict=True)
            optimizer.load_state_dict(checkpoint["optimizer"])
            scheduler.load_state_dict(checkpoint["scheduler"])
            torch.set_rng_state(checkpoint["torch_rng"])
            torch.cuda.set_rng_state(checkpoint["cuda_rng"])
            step, held_metrics, loss_sum = checkpoint["step"], checkpoint["held"], checkpoint["epoch_loss"]
        else:
            out.mkdir(exist_ok=False)
        if not 0 <= step <= settings["terminal_step"] or len(held_metrics) != step // schedule.shape[1]:
            raise ValueError("Paired resume step and completed epoch history disagree")
        batches = schedule.reshape(-1, schedule.shape[-1])
        indices = np.arange(len(labels))
        for i in range(step, len(batches)):
            ids = batches[i]
            model.train()
            x, mask = adapter.batch(ids, arm, "cuda")
            optimizer.zero_grad(set_to_none=True)
            target = torch.as_tensor(labels[ids], device="cuda")
            loss = cross_entropy(model.head(model.drop(model.features(x, mask))), target)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite paired source loss")
            loss.backward()
            optimizer.step()
            scheduler.step()
            step = i + 1
            loss_sum += float(loss.detach())
            end_of_epoch = step % schedule.shape[1] == 0
            if end_of_epoch:
                metrics = held_score(model, adapter, indices, labels, held, arm, "cuda")
                held_metrics.append(dict(step=step, mean_ce=loss_sum / schedule.shape[1], **metrics))
                loss_sum = 0.0
            if end_of_epoch or step % 100 == 0:
                atomic_pt(latest, dict(protocol=protocol, step=step, model=model.state_dict(),
                    optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(), held=held_metrics,
                    epoch_loss=loss_sum, torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state()))
            if end_of_epoch or step % 50 == 0:
                print(json.dumps(dict(step=step, loss=float(loss.detach()), lr=optimizer.param_groups[0]["lr"])),
                      flush=True)
        state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
        if final.exists():
            saved = torch.load(final, map_location="cpu", weights_only=True)
            if saved.keys() != state.keys() or not all(torch.equal(saved[key], value) for key, value in state.items()):
                raise ValueError("Preserved paired terminal model differs")
        else:
            atomic_pt(final, state)
    return dict(asset=name, completed_steps=step, heldout=held_metrics, terminal_sha256=file_sha256(final),
                registered=False)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--asset", choices=ARMS, required=True)
    parser.add_argument("--data-policy", choices=OUTPUT_POLICIES, default=RAW_POLICY)
    parser.add_argument("--output")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.execute:
        if not args.output:
            parser.error("--execute requires --output")
        result = run(args.asset, args.output, data_policy=args.data_policy, resume=args.resume)
    else:
        result = preflight(args.asset, data_policy=args.data_policy)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
