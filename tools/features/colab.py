"""Colab GPU workers for dispatch.py, reached through the Colab CLI's SSH proxy.

Requires the Colab CLI (`pip install google-colab-cli`, signed in) and OpenSSH. On
Windows both run inside WSL; on Linux/macOS they run directly. Each ColabTransport owns
one Colab session: it creates it, uploads the code and extractor weights once, starts
worker.py there, and then only moves packets in and results out. A background thread
polls the remote outbox so the dispatcher never waits on SSH.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import platform
import shlex
import subprocess
import tarfile
import threading
import time

from .. import FEATURES_DIR, MODELS_DIR, PROJECT_ROOT

WINDOWS = platform.system() == "Windows"
REMOTE_CODE = "/content/gpid"
REMOTE_WORK = "/content/gpid_work"


def _local(path: Path) -> str:
    """Path as seen by the ssh/scp programs (WSL mount on Windows)."""
    path = Path(path).resolve()
    if not WINDOWS:
        return str(path)
    return "/mnt/" + path.drive[0].lower() + path.as_posix()[2:]


def _run(args: list[str], timeout: float, stdin: bytes | None = None) -> str:
    cmd = (["wsl.exe", "--exec"] if WINDOWS else []) + args
    p = subprocess.run(cmd, input=stdin, capture_output=True, timeout=timeout,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if p.returncode:
        raise RuntimeError(f"{args[0]} failed ({p.returncode}): {(p.stderr + p.stdout).decode(errors='replace')[-800:]}")
    return p.stdout.decode(errors="replace")


def _wsl_home() -> str:
    return _run(["/usr/bin/printenv", "HOME"], 30).strip() if WINDOWS else str(Path.home())


def build_bundle(dest: Path = FEATURES_DIR / "recovery" / "colab_bundle.tar") -> Path:
    """Code and extractor weights that a worker needs; rebuilt when any source is newer."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    sources = [p for p in (PROJECT_ROOT / "tools").rglob("*") if p.is_file() and "__pycache__" not in p.parts]
    sources += sorted((MODELS_DIR / "extractors").glob("*.ckpt"))
    if dest.exists() and dest.stat().st_mtime >= max(p.stat().st_mtime for p in sources):
        return dest
    tmp = dest.with_suffix(".tmp")
    with tarfile.open(tmp, "w") as tar:
        for p in sources:
            tar.add(p, arcname=p.relative_to(PROJECT_ROOT).as_posix())
    os.replace(tmp, dest)
    return dest


class ColabTransport:
    def __init__(self, session: str, *, gpu: str = "L4", slots: int = 6, keep: bool = False,
                 colab: str | None = None, batch_positions: int = 2048):
        self.session, self.slots, self.keep = session, slots, keep
        self.name = f"colab:{session}"
        home = _wsl_home()
        self.colab = colab or f"{home}/.local/bin/colab"
        self.key = f"{home}/.ssh/gpid_colab_ed25519"
        self.known = f"{home}/.ssh/gpid_colab_known_hosts_{session}"
        self.control = f"/tmp/gpid-ssh-{session}"
        self._ensure_key()
        inventory = _run([self.colab, "sessions"], 120)
        if session not in inventory:
            # fails when the CLI is missing, not signed in, or the account has no GPU quota
            _run([self.colab, "new", "--session", session, "--gpu", gpu], 600)
            inventory = _run([self.colab, "sessions"], 120)
        # An alias can point to a newly provisioned runtime with a different host key.
        # Pin per runtime identity reported by the authenticated CLI, retaining strict checks.
        runtime = next((line.strip() for line in inventory.splitlines() if f"[{session}]" in line), None)
        if runtime is None:
            raise RuntimeError(f"Colab did not list the requested runtime: {session}")
        runtime_key = hashlib.sha256(runtime.encode()).hexdigest()[:16]
        self.known = f"{home}/.ssh/gpid_colab_known_hosts_{session}_{runtime_key}"
        self.control = f"/tmp/gpid-ssh-{session}-{runtime_key}"
        # The proxy allows only one live SSH connection. Establish its multiplexed
        # master before asynchronous uploads/polling can race to open connections.
        # Keep WSL's foreground process alive: a forked master can be torn down
        # when its Windows launcher exits, leaving the proxy session occupied.
        logs = PROJECT_ROOT / "_logs" / "features" / "_colab"
        logs.mkdir(parents=True, exist_ok=True)
        self.master_log = (logs / f"master_{session}.log").open("ab")
        self.master = subprocess.Popen(
            (["wsl.exe", "--exec"] if WINDOWS else []) +
            ["/usr/bin/ssh", "-M", *self._opts(), "-o", "ControlPersist=no", "root@colab-runtime", "exec sleep 86400"],
            stdin=subprocess.DEVNULL, stdout=self.master_log, stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        for _ in range(120):
            if self.master.poll() is not None:
                self.master_log.close()
                raise RuntimeError(f"Colab SSH master exited; see master_{session}.log")
            try:
                _run(["/usr/bin/ssh", "-O", "check", "-S", self.control, "root@colab-runtime"], 5)
                break
            except RuntimeError:
                time.sleep(1)
        else:
            self.master.terminate()
            self.master_log.close()
            raise RuntimeError("Colab SSH master did not become ready")
        # empty the work folders: anything left there belongs to an interrupted run
        self.ssh(f"rm -rf {REMOTE_WORK}/inbox {REMOTE_WORK}/outbox {REMOTE_WORK}/failed {REMOTE_WORK}/working; "
                 f"mkdir -p {REMOTE_CODE} {REMOTE_WORK}/inbox {REMOTE_WORK}/outbox {REMOTE_WORK}/failed {REMOTE_WORK}/working"
                 f" && nvidia-smi --query-gpu=name --format=csv,noheader", timeout=600)
        bundle = build_bundle()
        with bundle.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        current = self.ssh(f"cat {REMOTE_CODE}/BUNDLE_SHA256 2>/dev/null; pgrep -f '[t]ools.features.worker' >/dev/null && echo RUNNING; true",
                           timeout=120).split()
        if digest not in current:  # new session or changed code: upload, then (re)start the worker
            self.scp_up(bundle, f"{REMOTE_CODE}/bundle.tar", timeout=3600)
            self.ssh(f"pkill -f '[t]ools.features.worker'; cd {REMOTE_CODE} && tar xf bundle.tar && rm bundle.tar "
                     f"&& echo {digest} > BUNDLE_SHA256", timeout=600)
            current = []
        if "RUNNING" not in current:
            self._start_worker(batch_positions)
        self._done: set[str] = set()
        self._failed: set[str] = set()
        self._alive = True
        self._lock = threading.Lock()
        self._stop = False
        threading.Thread(target=self._poll, daemon=True).start()

    def _start_worker(self, batch_positions: int) -> None:
        """Start worker.py from the Colab kernel. A process started over the Colab SSH proxy
        keeps that connection open until it exits, so the kernel launches it instead."""
        script = FEATURES_DIR / "recovery" / "colab_scripts" / f"start_worker_{self.session}.py"
        script.parent.mkdir(parents=True, exist_ok=True)
        script.parent.mkdir(parents=True, exist_ok=True)
        script.write_text("\n".join([
            "import subprocess",
            f"log = open({REMOTE_WORK + '/worker.log'!r}, 'ab')",
            f"subprocess.Popen(['python', '-m', 'tools.features.worker', '--root', {REMOTE_WORK!r}, '--device', 'cuda',"
            f" '--batch-positions', '{batch_positions}'], cwd={REMOTE_CODE!r}, stdout=log, stderr=log,"
            " stdin=subprocess.DEVNULL, start_new_session=True)",
            "print('WORKER_STARTED')",
        ]) + "\n", encoding="utf-8")
        out = _run([self.colab, "exec", "--session", self.session, "--file", _local(script), "--timeout", "60"], 180)
        if "WORKER_STARTED" not in out:
            raise RuntimeError(f"{self.name}: worker did not start: {out[-500:]}")

    # ---- ssh plumbing -------------------------------------------------
    def _ensure_key(self) -> None:
        _run(["/bin/sh", "-c", f"test -f {self.key} || ssh-keygen -q -t ed25519 -N '' -f {self.key}"], 60)

    def _opts(self) -> list[str]:
        proxy = shlex.join([self.colab, "ssh", "--proxy-mode", "--session", self.session, "--identity", self.key])
        return ["-i", self.key, "-o", "IdentitiesOnly=yes", "-o", "BatchMode=yes",
                "-o", "StrictHostKeyChecking=accept-new", "-o", f"UserKnownHostsFile={self.known}",
                "-o", "ConnectTimeout=120", "-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=4",
                "-o", "ControlMaster=auto", "-o", f"ControlPath={self.control}", "-o", "ControlPersist=900",
                "-o", f"ProxyCommand={proxy}"]

    def ssh(self, command: str, timeout: float = 120, stdin: bytes | None = None) -> str:
        return _run(["/usr/bin/ssh", *self._opts(), "root@colab-runtime", command], timeout, stdin)

    def scp_up(self, local: Path, remote: str, timeout: float = 600) -> None:
        _run(["/usr/bin/scp", "-q", *self._opts(), _local(local), f"root@colab-runtime:{remote}"], timeout)

    def scp_down(self, remotes: list[str], local_dir: Path, timeout: float = 600) -> None:
        _run(["/usr/bin/scp", "-q", *self._opts(), *[f"root@colab-runtime:{r}" for r in remotes],
              _local(local_dir) + "/"], timeout)

    # ---- transport interface (see LocalTransport) ----------------------
    def put(self, job: str, packet: Path, extractors: list[str]) -> None:
        self.scp_up(packet, f"{REMOTE_WORK}/inbox/{job}.npz")
        self.ssh(f"cat > {REMOTE_WORK}/inbox/{job}.json.tmp && mv {REMOTE_WORK}/inbox/{job}.json.tmp "
                 f"{REMOTE_WORK}/inbox/{job}.json", stdin=json.dumps({"extractors": extractors}).encode())

    def _poll(self) -> None:
        while not self._stop:
            try:
                out = self.ssh(f"cd {REMOTE_WORK} && ls outbox failed; pgrep -f '[t]ools.features.worker' >/dev/null && echo ALIVE; true",
                               timeout=120)
                names = out.split()
                with self._lock:
                    self._done = {n[:-len(".done.json")] for n in names if n.endswith(".done.json")}
                    self._failed = {n[:-len(".json")] for n in names if n.endswith(".json") and not n.endswith(".done.json")}
                    self._alive = "ALIVE" in names
            except Exception as error:  # keep polling; the dispatcher's time-out handles a dead session
                print(f"{self.name}: poll failed: {error}", flush=True)
            time.sleep(2.0)

    def finished(self) -> tuple[list[str], list[str]]:
        with self._lock:
            return list(self._done), list(self._failed)

    def fetch(self, job: str, dest: Path) -> dict:
        info = json.loads(self.ssh(f"cat {REMOTE_WORK}/outbox/{job}.done.json"))
        files = [f"{REMOTE_WORK}/outbox/{job}.{name}.npz" for name in info["outputs"]]
        self.scp_down(files, dest)
        self.ssh(f"rm -f {' '.join(files)} {REMOTE_WORK}/outbox/{job}.done.json")
        with self._lock:
            self._done.discard(job)
        return info

    def failure(self, job: str) -> str:
        text = json.loads(self.ssh(f"cat {REMOTE_WORK}/failed/{job}.json && rm -f {REMOTE_WORK}/failed/{job}.json"))["error"]
        with self._lock:
            self._failed.discard(job)
        return text

    def alive(self) -> bool:
        with self._lock:
            return self._alive

    def close(self) -> None:
        self._stop = True
        try:
            self.ssh("pkill -f '[t]ools.features.worker' || true", timeout=60)
        finally:
            if not self.keep:
                _run([self.colab, "stop", "--session", self.session], 300)
            if hasattr(self, "master"):
                self.master.terminate()
                self.master_log.close()
