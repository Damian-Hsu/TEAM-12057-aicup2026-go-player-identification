"""GPU worker: turns packets into features. Runs on any GPU, local or remote.

    python -m tools.features.worker --root WORKDIR [--device cuda] [--once]

Protocol (all inside WORKDIR, every file published by an atomic rename):
    inbox/<id>.npz    packet (see packets.py)
    inbox/<id>.json   {"extractors": [...]}           -- written last; marks the job ready
    outbox/<id>.<extractor>.npz   turns, offsets, game_id, color and the stored blocks
    outbox/<id>.done.json         {"outputs": {name: sha256}, "device": ..., "seconds": ...}
    failed/<id>.json              error text; the dispatcher re-queues the packet elsewhere

Models are loaded once and stay resident. The next packet is read from disk in a
background thread while the GPU works on the current one.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import socket
import time
import traceback

import numpy as np

from . import katago
from .packets import Packet
from .recipes import EXTRACTORS, split_blocks
from .provenance import code_pins,model_contract,worker_evidence,forward_environment,forward_packet
from .. import PROJECT_ROOT


def _sha(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _publish_json(path: Path, value) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value))
    os.replace(tmp, path)


class Worker:
    def __init__(self, root: Path, device: str, batch_positions: int, *, project_root: Path = PROJECT_ROOT):
        self.root, self.device, self.batch = Path(root), device, batch_positions
        for d in ("inbox", "outbox", "failed", "working"):
            (self.root / d).mkdir(parents=True, exist_ok=True)
        self.nets: dict = {}
        self.label = f"{socket.gethostname()}:{device}"
        self.environment = None  # filled after torch settings are final (first job)
        self.project_root=Path(project_root).resolve()
        self.loaded_code=code_pins(self.project_root)
        self.loaded_contracts={}

    def net(self, name: str):
        if name not in self.nets:
            spec = EXTRACTORS[name]
            fixed = spec.compile_batch or spec.repeat_last_batch
            if fixed is not None and self.batch != fixed:
                raise ValueError(f"{name} requires forwarding batches of {fixed}")
            self.nets[name] = spec.build(self.device)
            self.loaded_contracts[name]=model_contract(name,self.nets[name])
        return self.nets[name]

    def next_job(self) -> Path | None:
        """Claim the oldest ready job by moving its marker into working/."""
        for marker in sorted((self.root / "inbox").glob("*.json"), key=lambda p: p.stat().st_mtime):
            claimed = self.root / "working" / marker.name
            try:
                os.replace(marker, claimed)
            except OSError:
                continue  # another worker took it
            return claimed
        return None

    def run_job(self, marker: Path, packet: Packet) -> None:
        job_id = marker.stem
        names = json.loads(marker.read_text())["extractors"]
        start = time.perf_counter()
        outputs = {}
        environments={}
        for name in names:
            spec = EXTRACTORS[name]
            if spec.encoder != packet.encoder:
                raise ValueError(f"{name} needs {spec.encoder} inputs, packet has {packet.encoder}")
            import torch
            benchmark = torch.backends.cudnn.benchmark
            cudnn_enabled = torch.backends.cudnn.enabled
            threads = torch.get_num_threads()
            try:
                if spec.policy_benchmark is not None:
                    torch.set_num_threads(2)
                if spec.fixed_benchmark is not None:
                    if spec.fixed_benchmark:
                        torch.backends.cudnn.enabled = True
                    torch.backends.cudnn.benchmark = spec.fixed_benchmark
                net = self.net(name)
                values,sizes = forward_packet(net,packet,self.batch,repeat_last=spec.repeat_last_batch is not None)
                environments[name]=forward_environment(self.batch,sizes)
                if spec.repeat_last_batch is not None:
                    environments[name]['physical_forward_batch_sizes'] = [self.batch] * len(sizes)
                elif spec.replay_positions is not None:
                    environments[name]['physical_forward_batch_sizes'] = sizes
            finally:
                torch.backends.cudnn.benchmark = benchmark
                torch.backends.cudnn.enabled = cudnn_enabled
                if spec.policy_benchmark is not None:
                    torch.set_num_threads(threads)
            path = self.root / "outbox" / f"{job_id}.{name}.npz"
            tmp = path.with_name(path.name + ".tmp")
            with tmp.open("wb") as handle:
                np.savez(handle, turns=packet.turns, offsets=packet.offsets, game_id=packet.game_id,
                         color=packet.color, **split_blocks(spec, net.blocks, values))
            os.replace(tmp, path)
            outputs[name] = _sha(path)
        if self.environment is None:
            self.environment = katago.environment()
        _publish_json(self.root / "outbox" / f"{job_id}.done.json",
                      {"outputs": outputs, "device": self.label, "positions": int(len(packet.indices)),
                       "seconds": time.perf_counter() - start,
                       "environment": {**self.environment, "batch_positions": self.batch},
                       "provenance":worker_evidence(packet,{name:self.nets[name] for name in names},outputs,environments,
                           root=self.project_root,loaded_code=self.loaded_code,
                           loaded_contracts={name:self.loaded_contracts[name] for name in names})})

    def serve(self, once: bool = False, idle_exit: float | None = None) -> None:
        loader = ThreadPoolExecutor(1)
        pending = None  # (marker, future packet)
        idle_since = time.monotonic()
        while True:
            if pending is None:
                marker = self.next_job()
                if marker is None:
                    if once or (idle_exit is not None and time.monotonic() - idle_since > idle_exit):
                        return
                    time.sleep(0.5)
                    continue
                pending = (marker, loader.submit(Packet.load, self.root / "inbox" / f"{marker.stem}.npz"))
            marker, future = pending
            nxt = self.next_job()  # prefetch the next packet while this one runs
            pending = (nxt, loader.submit(Packet.load, self.root / "inbox" / f"{nxt.stem}.npz")) if nxt else None
            try:
                self.run_job(marker, future.result())
            except Exception:
                _publish_json(self.root / "failed" / f"{marker.stem}.json",
                              {"error": traceback.format_exc(), "device": self.label})
            finally:
                (self.root / "inbox" / f"{marker.stem}.npz").unlink(missing_ok=True)
                marker.unlink(missing_ok=True)
            idle_since = time.monotonic()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch-positions", type=int, default=1024)
    p.add_argument("--once", action="store_true", help="exit when the inbox is empty")
    p.add_argument("--idle-exit", type=float, help="exit after this many idle seconds")
    p.add_argument("--no-cudnn-benchmark", action="store_true", help="disable cuDNN autotuning")
    a = p.parse_args()
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = not a.no_cudnn_benchmark  # fixed batch shapes: autotune once
    Worker(a.root, a.device, a.batch_positions).serve(once=a.once, idle_exit=a.idle_exit)


if __name__ == "__main__":
    main()
