"""Asynchronous extraction across several GPUs: this machine's GPU and, optionally, Colab L4s.

CPU work (board replay and packing) stays on this machine, where the cores are; each
packet is replayed once and shared by every extractor that reads the same inputs. GPU
workers (worker.py) pull packets from their inbox, compute, and leave results in their
outbox. Each GPU keeps `slots` packets queued in its inbox (the worker reads the next one while
computing), so it never waits for an upload; a packet goes to whichever GPU has a free
slot first, so faster GPUs do more. Finished results free the slot at once and are
downloaded through a separate queue.
Results are checked against the packet (views, offsets) before they enter the index;
a failed or timed-out packet is sent to another GPU. Rerunning only does what is missing.
"""
from __future__ import annotations

from collections import deque
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass, field
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import uuid

import numpy as np

from .. import DATA_ROOT, FEATURES_DIR, PROJECT_ROOT
from ..progress import meter
from ..preprocessing.official import load_sgfs
from . import katago, packets
from .index import FeatureIndex, FeatureRows, file_sha256
from .recipes import EXTRACTORS, replay_name
from .routing import Route,partition_views,assert_route,shard_folder


# ---------------------------------------------------------------- transports
class LocalTransport:
    """A worker process on this machine's GPU, sharing a work directory."""

    def __init__(self, root: Path, device: str = "cuda", slots: int = 3, batch_positions: int = 1024,
                 cudnn_benchmark: bool = True, project_root: Path = PROJECT_ROOT):
        """Start a local GPU worker using a disposable recovery work directory.

        root holds inbox/outbox/failed/working queues, whose interrupted leftovers are
        removed before launch; it must not be a primary shard directory. device, slots,
        batch_positions and cudnn_benchmark configure the worker, and project_root is
        its subprocess working directory. Nonpositive batches raise ValueError. Creates
        queues/logs and starts tools.features.worker immediately; starts no Colab session.
        """
        if batch_positions < 1:raise ValueError('batch_positions must be positive')
        self.name, self.root, self.slots = f"local:{device}", Path(root).resolve(), slots
        for d in ("inbox", "outbox", "failed", "working"):
            folder=(self.root/d).resolve()
            folder.relative_to(self.root)
            shutil.rmtree(folder, ignore_errors=True)  # leftovers of an interrupted run
            (self.root / d).mkdir(parents=True, exist_ok=True)
        command = [sys.executable, "-m", "tools.features.worker", "--root", str(self.root), "--device", device,
                   "--batch-positions", str(batch_positions)]
        if not cudnn_benchmark:
            command.append('--no-cudnn-benchmark')
        logs = PROJECT_ROOT / '_logs' / 'features' / self.root.name
        logs.mkdir(parents=True, exist_ok=True)
        self.process = subprocess.Popen(
            command,
            cwd=project_root, stdout=(logs / "worker.log").open("a"), stderr=subprocess.STDOUT)

    def put(self, job: str, packet: Path, extractors: list[str]) -> None:
        """Copy one packed input and its extractor job JSON into this worker's inbox."""
        shutil.copyfile(packet, self.root / "inbox" / f"{job}.npz")
        _write_json(self.root / "inbox" / f"{job}.json", {"extractors": extractors})

    def finished(self) -> tuple[list[str], list[str]]:
        """Return completed and failed job IDs currently visible in the worker queues."""
        done = [p.name[:-len(".done.json")] for p in (self.root / "outbox").glob("*.done.json")]
        failed = [p.stem for p in (self.root / "failed").glob("*.json")]
        return done, failed

    def fetch(self, job: str, dest: Path) -> dict:
        """Move a completed job's result shards to dest, remove its done marker, and return metadata."""
        info = json.loads((self.root / "outbox" / f"{job}.done.json").read_text())
        for name in info["outputs"]:
            shutil.move(self.root / "outbox" / f"{job}.{name}.npz", dest / f"{job}.{name}.npz")
        (self.root / "outbox" / f"{job}.done.json").unlink()
        return info

    def failure(self, job: str) -> str:
        """Return a failed job's error text and remove its failure marker."""
        path = self.root / "failed" / f"{job}.json"
        text = json.loads(path.read_text())["error"]
        path.unlink()
        return text

    def alive(self) -> bool:
        """Return whether the worker subprocess is still running."""
        return self.process.poll() is None

    def close(self) -> None:
        """Request termination of this transport's worker process."""
        self.process.terminate()


def _write_json(path: Path, value) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value))
    os.replace(tmp, path)


# ----------------------------------------------------------------- planning
@dataclass
class Group:
    """Track recipes sharing one encoder/turn-selection contract and ownership route.

    views and needs describe missing game/color requirements; replay_id and stored
    point to reusable saved packet rows. route separates dataset/pool ownership even
    when recipes share their network input. These are planning records, not arrays
    that combine official public and private pools.
    """

    encoder: str
    turns: str
    extractors: list[str]
    views: list = field(default_factory=list)        # index View objects
    needs: dict = field(default_factory=dict)        # (game_id, colour) -> set of extractor names
    replay_id: int = 0                               # index id of this group's saved replays
    stored: dict = field(default_factory=dict)       # (game_id, colour) -> (shard path, row_start, n_rows)
    route: Route | None = None


def plan(index: FeatureIndex, names: list[str], dataset, pool, role, *, view_order=None) -> list[Group]:
    """Group feature-missing views by replay contract and dataset/pool route.

    ``names`` are EXTRACTORS keys; membership filters select the required views.
    Optional view_order restricts and orders (game_id, color) pairs. Return Group
    records sharing encoder/turn selection/route, with per-view recipe needs and
    already saved replay locations. Registers/verifies extractor and replay recipe
    identities in the supplied writable index, but starts no workers or extraction.
    """
    groups: dict[tuple, Group] = {}
    for name in names:
        spec = EXTRACTORS[name]
        weights = file_sha256(spec.checkpoint())
        ext_id = index.extractor_id(spec.name, spec.profile, weights, spec.config_sha256)
        missing=index.missing(ext_id,dataset=dataset,pool=pool,role=role)
        if view_order is not None:
            by_key={(view.game_id,view.color):view for view in missing}
            missing=[by_key[key] for key in view_order if key in by_key]
        for route,views in partition_views(index,missing,dataset=dataset,pool=pool,role=role).items():
            group=groups.setdefault((spec.encoder,spec.turns,route),Group(spec.encoder,spec.turns,[],route=route))
            group.extractors.append(name)
            for view in views:
                key = (view.game_id, view.color)
                if key not in group.needs:
                    group.views.append(view)
                group.needs.setdefault(key, set()).add(name)
    for g in groups.values():
        # Saved board replays are reused instead of replaying the SGF again.
        name = replay_name(g.encoder, g.turns)
        g.replay_id = index.extractor_id(name, "replay", "none",
                                         hashlib.sha256(f"{g.encoder}|{g.turns}|packets-v1".encode()).hexdigest())
        wanted = set(g.needs)
        for game_id, color, path, start, n in index.db.execute("""
                SELECT f.game_id, f.color, s.path, f.row_start, f.n_rows FROM features f JOIN shards s USING (shard_id)
                WHERE f.extractor_id = ?""", (g.replay_id,)):
            if (game_id, color) in wanted:
                g.stored[(game_id, color)] = (str(index.path.parent / path), start, n)
    return [g for g in groups.values() if g.views]


# ------------------------------------------------------------------ running
def _limit_groups(groups,limit):
    if limit is None:return
    budgets={}
    for group in groups:
        key=(group.encoder,group.turns);remaining=budgets.get(key,limit)
        group.views=group.views[:remaining];budgets[key]=remaining-len(group.views)


def _packet_items(groups, games_per_packet, fixed_packets):
    if fixed_packets is None:
        return [(g, g.views[lo:lo+games_per_packet]) for g in groups
                for lo in range(0, len(g.views), games_per_packet)]
    by_key = {(v.game_id, v.color): (g, v) for g in groups for v in g.views}
    items = []
    for packet in fixed_packets:
        missing = [by_key.pop(key) for key in packet if key in by_key]
        if not missing:
            continue
        group = missing[0][0]
        if (len(missing) != len(packet) or any(g is not group for g, _ in missing)
                or any(group.needs[key] != group.needs[packet[0]] for key in packet)):
            raise ValueError('A historical fixed packet is partly indexed or spans more than one replay group')
        items.append((group, [v for _, v in missing]))
    if by_key:
        raise ValueError('Missing views are outside the fixed replay packets')
    return items


def run(names: list[str], *, dataset=None, pool=None, role=None, transports: list, data_root: Path = DATA_ROOT,
        features_dir: Path = FEATURES_DIR, games_per_packet: int = 80, cpu_workers: int | None = None,
        timeout: float = 3600.0, limit: int | None = None, keep_replay: bool = True,
        record_fresh: bool = False, source_context=None, view_order=None, fixed_packets=None) -> dict:
    """Build/reuse packets, dispatch them to existing transports, and commit validated outputs.

    names/filter arguments select missing views. transports supplies already opened
    workers; data_root/features_dir own source SGFs and the primary index/artifacts.
    games_per_packet/cpu_workers configure replay packing, timeout requeues stalled
    jobs, limit bounds views, and keep_replay retains reusable packet shards.
    record_fresh/source_context bind independently replayed raw inputs; view_order
    and fixed_packets preserve explicit canonical packet order when required.

    Return completed views, positions, elapsed seconds and per-device position rates,
    or {'views':0} when no gaps exist. Writes recovery staging, pool-separated replay
    and feature shards plus atomic SQLite publications. Failed/timed-out workers are
    requeued; no surviving worker raises RuntimeError. Closing transports is the
    outer extract wrapper's responsibility. Completed shards survive later failures.
    """
    from .official_raw import check_scope
    check_scope(names, dataset, pool, record_fresh)
    features_dir = Path(features_dir)
    staging = features_dir / "recovery" / "dispatch_staging"
    staging.mkdir(parents=True, exist_ok=True)
    index = FeatureIndex(features_dir / "index.sqlite")
    groups = plan(index, names, dataset, pool, role, view_order=view_order)
    ext_ids = {r[1]: r[0] for r in index.db.execute("SELECT extractor_id, name FROM extractors")}
    _limit_groups(groups,limit)
    total_views = sum(len(g.views) for g in groups)
    print(f"plan: {total_views} views in {len(groups)} input groups for {names}", flush=True)
    if not total_views:
        index.close()
        return {"views": 0}

    if record_fresh:
        from .provenance import RawSourceContext
        try:
            if source_context is None:
                source_context=RawSourceContext([v for g in groups for v in g.views],root=data_root)
            if any((v.game_id,v.color) not in source_context.views for g in groups for v in g.views):
                raise ValueError('Feature plan changed after its raw-source preflight; replan before forwarding')
        except BaseException:
            index.close();raise
        # A fresh forward must replay raw SGFs instead of consuming archived packets.
        for group in groups:group.stored.clear()
        keep_replay=False

    if fixed_packets is None and any(spec.replay_games or spec.replay_positions for spec in map(EXTRACTORS.__getitem__, names)):
        index.close()
        raise ValueError('This extraction recipe requires its original fixed replay groups')
    items = deque(_packet_items(groups, games_per_packet, fixed_packets))
    config = {"version": 14}  # the CPU replay only reads the input-feature version
    cpu_workers = cpu_workers or max(1, (os.cpu_count() or 4) - 2)
    capacity = sum(t.slots for t in transports)
    ctx = multiprocessing.get_context("spawn")
    builder = ProcessPoolExecutor(cpu_workers, mp_context=ctx)
    io = ThreadPoolExecutor(8)
    building: deque = deque()       # (job, group, views, future)
    ready: deque = deque()          # (job, group, views, packet path)
    inflight: dict = {}             # job -> (transport, group, views, path, t0, put future)
    fetching: dict = {}             # job -> (inflight entry, download future)
    attempts: dict = {}
    sgf_cache: dict = {}
    done_views = done_positions = 0
    start = time.perf_counter()
    last_report = start
    per_device: dict = {}

    # Load all SGF text up front in one pass per file (cheap next to replay).
    sgf_cache.update(source_context.sgfs if source_context else load_sgfs(data_root, [v for g in groups for v in g.views]))

    def top_up():
        while items and len(building) + len(ready) < capacity + cpu_workers:
            g, views = items.popleft()
            job = uuid.uuid4().hex
            jobs = [(v.game_id, v.color,
                     None if (v.game_id, v.color) in g.stored else sgf_cache[(v.source_file, v.source_row, v.source_col)],
                     g.stored.get((v.game_id, v.color))) for v in views]
            building.append((job, g, views, builder.submit(_build_packet, jobs, g.encoder, g.turns, config,
                                                           str(staging / f"{job}.npz"))))

    progress = ExitStack()
    try:
        bar = progress.enter_context(meter(desc='Extracting indexed official features',unit='view',total=total_views))
        top_up()
        while building or ready or inflight or fetching or items:
            # packets that finished building
            while building and building[0][3].done():
                job, g, views, fut = building.popleft()
                path = Path(fut.result())
                if keep_replay:
                    _keep_replay(index, features_dir, g, views, job, path)
                ready.append((job, g, views, path))
            top_up()
            # hand packets to free slots
            for t in transports:
                if not t.alive():
                    continue
                while ready and sum(1 for x in inflight.values() if x[0] is t) < t.slots:
                    job, g, views, path = ready.popleft()
                    wanted = sorted({n for v in views for n in g.needs[(v.game_id, v.color)]})
                    inflight[job] = (t, g, views, path, time.monotonic(), io.submit(t.put, job, path, wanted))
            # results: a finished job frees its GPU slot at once; downloads run in a queue
            for t in transports:
                done, failed = t.finished()
                for job in done:
                    if job in inflight:
                        entry = inflight.pop(job)
                        fetching[job] = (entry, io.submit(t.fetch, job, staging))
                for job in failed:
                    if job in inflight:
                        t_, g, views, path, _, _ = inflight.pop(job)
                        attempts[job] = attempts.get(job, 0) + 1
                        print(f"packet {job} failed on {t_.name}: {t.failure(job)[-300:]}", flush=True)
                        if attempts[job] > 2:
                            raise RuntimeError(f"packet {job} failed three times")
                        ready.appendleft((job, g, views, path))
            for job in [j for j, (_, f) in fetching.items() if f.done()]:
                (t, g, views, path, _, _), fut = fetching.pop(job)
                if fut.exception() is not None:
                    print(f"download of {job} from {t.name} failed: {fut.exception()}; re-queued", flush=True)
                    ready.appendleft((uuid.uuid4().hex, g, views, path))
                    continue
                info = fut.result()
                _commit(index, ext_ids, features_dir, staging, job, info, views, g, path,source_context=source_context)
                done_views += len(views)
                done_positions += info["positions"]
                d = per_device.setdefault(info["device"], [0, 0.0])
                d[0] += info["positions"]
                d[1] += info["seconds"]
                path.unlink(missing_ok=True)
                if bar is not None:
                    bar.update(len(views))
                elif done_views==total_views or time.perf_counter()-last_report>=15:
                    last_report = time.perf_counter()
                    rate = done_positions / (last_report-start)
                    print(f"{done_views}/{total_views} views, {done_positions} positions, {rate:.0f} pos/s",flush=True)
            # time-outs and dead workers
            now = time.monotonic()
            for job, (t, g, views, path, t0, put) in list(inflight.items()):
                if (put.done() and put.exception()) or now - t0 > timeout or not t.alive():
                    inflight.pop(job)
                    reason = put.exception() if put.done() and put.exception() else "time-out or worker down"
                    print(f"re-queue {job} from {t.name}: {reason}", flush=True)
                    ready.appendleft((uuid.uuid4().hex, g, views, path))
            if not any(t.alive() for t in transports):
                raise RuntimeError("no GPU worker is alive")
            time.sleep(0.2)
    finally:
        progress.close()
        builder.shutdown(cancel_futures=True)
        io.shutdown(wait=False)
        index.close()
    seconds = time.perf_counter() - start
    return {"views": done_views, "positions": done_positions, "seconds": seconds,
            "per_device_pos_per_s": {k: v[0] / max(v[1], 1e-9) for k, v in per_device.items()}}


def _build_packet(jobs, encoder, turns, config, path) -> str:
    # Replay is parallelized across processes, not across BLAS threads within each one.
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        packets.build(jobs, encoder, turns, config).save(Path(path))
    return path


def _keep_replay(index, features_dir: Path, g: Group, views, job: str, packet: Path) -> None:
    """Save a freshly built packet as the replay of the views that had none (compressed, ~43 B/position)."""
    assert_route(index,views,g.route)
    new = [i for i, v in enumerate(views) if (v.game_id, v.color) not in g.stored]
    if not new:
        return
    with np.load(packet, allow_pickle=False) as p:
        offsets = p["offsets"]
    dest_dir = shard_folder(features_dir,g.route,replay=replay_name(g.encoder,g.turns))
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / f"{job}.npz"
    shutil.copyfile(packet, dest)
    rows = [FeatureRows(int(views[i].game_id), views[i].color, int(offsets[i]), int(offsets[i + 1] - offsets[i]))
            for i in new]
    index.commit_shard(g.replay_id, features_dir, dest, rows,
                       {"replay_rule": katago.REPLAY_RULES[g.encoder], "gpu": "cpu",
                        "storage": json.dumps({"x_bits": "uint8 packbits", "globals": "float32", "indices": "int64",
                                               "turns": "int32"})})
    for i in new:
        g.stored[(views[i].game_id, views[i].color)] = (str(dest), int(offsets[i]), int(offsets[i + 1] - offsets[i]))


def _commit(index, ext_ids, features_dir: Path, staging: Path, job: str, info: dict, views, g: Group,
            packet_path: Path, *, source_context=None) -> int:
    assert_route(index,views,g.route)
    with np.load(packet_path, allow_pickle=False) as p:
        offsets, game_id, color = p["offsets"], p["game_id"], p["color"]
        turns=p['turns']
    committed = 0
    packet=packets.Packet.load(packet_path) if source_context else None
    for name, sha in info["outputs"].items():
        src = staging / f"{job}.{name}.npz"
        if file_sha256(src) != sha:
            raise ValueError(f"{job}.{name}: transfer corrupted")
        with np.load(src, allow_pickle=False) as out:
            if not (np.array_equal(out["offsets"], offsets) and np.array_equal(out["game_id"], game_id)
                    and np.array_equal(out["color"], color) and np.array_equal(out['turns'],turns)):
                raise ValueError(f"{job}.{name}: result does not match its packet")
        rows = [FeatureRows(int(v.game_id), v.color, int(offsets[i]), int(offsets[i + 1] - offsets[i]))
                for i, v in enumerate(views) if name in g.needs[(v.game_id, v.color)]]
        if rows:
            spec = EXTRACTORS[name]
            witness=info.get('provenance',{})
            environment=witness.get('environments',{}).get(name,info.get('environment',{}))
            fresh=(source_context.receipt(name,packet,sha,environment,witness,route=g.route,rows=rows)
                if source_context else None)
            if fresh:
                from .provenance import validate_for_commit
                validate_for_commit(index.db,ext_ids[name],rows,sha,fresh)
            dest_dir = shard_folder(features_dir,g.route,spec=spec)
            dest_dir.mkdir(parents=True, exist_ok=True)
            dest = dest_dir / f"{job}.npz"
            os.replace(src, dest)
            index.commit_shard(ext_ids[name], features_dir, dest, rows,
                               {**environment, "replay_rule": katago.REPLAY_RULES[g.encoder],
                                "forward_precision": spec.precision, "storage": json.dumps(spec.storage)},
                               fresh_receipt=fresh)
            committed += len(rows)
    return committed


def extract(extractors, *, dataset=None, pool=None, role=None,
            use_colab: bool = False, colab_workers: int = 2, local_gpu: bool = True, keep_colab: bool = False,
            local_batch_positions: int = 1024, local_cudnn_benchmark: bool = True,
            limit: int | None = None, features_dir: Path = FEATURES_DIR,
            record_fresh: bool = False, view_order=None, **options) -> dict:
    """Dispatch missing views to explicitly selected local and optional Colab GPUs.

    Args:
        extractors: Recipe name or list of names in EXTRACTORS.
        dataset, pool, role: Membership filters, accepting one value or a list.
        use_colab, colab_workers, keep_colab: Opt-in remote transport configuration.
        local_gpu: Enable a worker on this machine; at least one transport is needed.
        local_batch_positions, local_cudnn_benchmark: Local worker runtime settings.
        limit: Optional bounded view count; unavailable for fixed official packets.
        features_dir: Primary index and routed feature/replay output root.
        record_fresh: Bind raw inputs and producer evidence to committed shards.
        view_order: Optional unique explicit (game_id, color) dispatch order.
        **options: Arguments forwarded to run, including data_root and CPU workers.

    Return run's completed-view/timing report, or {'views': 0} when no work remains.
    Recipe scope, batch, packet ownership and capacity are checked before launching
    workers. Fixed official recipes retain their original packet plan and restrict
    filters accordingly. Centered and replay outputs use the same pool boundaries.

    Execution starts worker subprocesses, can open opt-in Colab sessions, writes
    routed NPZs/replays/logs, and publishes validated results to SQLite. Unavailable
    Colab transports can be skipped; invalid settings, absent workers and worker/
    capacity errors propagate. Transports are closed on exit; completed indexed
    shards are preserved rather than re-extracted on the next call.
    """
    names = [extractors] if isinstance(extractors, str) else list(extractors)
    from .official_raw import check_scope
    check_scope(names, dataset, pool, record_fresh)
    fixed_packets = None
    specs = [EXTRACTORS[name] for name in names]
    if any(spec.replay_games or spec.replay_positions for spec in specs):
        from .human_official_jobs import indexed_human_groups
        from .recipes import OFFICIAL_STANDARD_CNN, UPDATED_STANDARD_COMPILED
        from .standard_official_jobs import indexed_cnn_groups, indexed_groups
        human_packets = all(spec.replay_positions for spec in specs)
        if ((not human_packets and (len(names) != 1 or names[0] not in (UPDATED_STANDARD_COMPILED, OFFICIAL_STANDARD_CNN)))
                or dataset != 'official' or not pool or set(pool)-{'pub2','priv2'}
                or role is not None or limit is not None or view_order is not None or not record_fresh):
            raise ValueError('This recipe requires updated official pools and the original raw packet plan')
        if human_packets:
            fixed_packets = indexed_human_groups(options.get('data_root', DATA_ROOT), features_dir)
        elif names[0] == OFFICIAL_STANDARD_CNN:
            fixed_packets = indexed_cnn_groups(features_dir)
        else:
            fixed_packets = indexed_groups(options.get('data_root', DATA_ROOT), features_dir)
    if view_order is not None:
        view_order=tuple(view_order)
        if len(set(view_order))!=len(view_order):raise ValueError('Repeated view in extraction order')
    if record_fresh:
        from .provenance import required_batch
        for name in names:
            required=required_batch(EXTRACTORS[name])
            if required is not None and required!=local_batch_positions:
                raise ValueError(f'{name} fresh extraction requires batch_positions={required}')
    # Validate ownership before starting local workers or opening paid runtimes.
    with FeatureIndex(Path(features_dir)/'index.sqlite') as index:
        groups=plan(index,names,dataset,pool,role,view_order=view_order)
        if fixed_packets is not None:
            _packet_items(groups, 0, fixed_packets)
        if not groups:return {'views':0}
        _limit_groups(groups,limit)
        if not any(group.views for group in groups):return {'views':0}
        source_context=None
        if record_fresh:
            from .provenance import RawSourceContext
            source_context=RawSourceContext([v for g in groups for v in g.views],root=options.get('data_root',DATA_ROOT))
        if fixed_packets is not None:
            from ..storage import require_capacity
            positions = [sum(len(katago.own_turns(
                source_context.sgfs[v.source_file, v.source_row, v.source_col], v.color)) for v in views)
                for _, views in _packet_items(groups, 0, fixed_packets)]
            buffering = options.get('cpu_workers') or max(1, (os.cpu_count() or 4) - 2)
            if local_gpu:
                buffering += 6
            if use_colab:
                buffering += 4 * colab_workers
            widths = {**katago.KataGoNet.blocks, **katago.HumanSLNet.blocks}
            stored = sum(4 + sum(widths[key]*np.dtype(dtype).itemsize for key, dtype in spec.storage.items())
                         for spec in specs)
            estimated = sum(positions) * stored + max(positions) * (1100*buffering + 2*stored) + 128*2**20
            require_capacity(features_dir, estimated, reserve_gib=12, margin_gib=.25)
    transports = []
    try:
        if local_gpu:
            transports.append(LocalTransport(Path(features_dir) / "recovery" / "local_worker",
                batch_positions=local_batch_positions,cudnn_benchmark=local_cudnn_benchmark,
                project_root=options.get('data_root',PROJECT_ROOT)))
        if use_colab:
            from .colab import ColabTransport
            for i in range(colab_workers):
                try:
                    transports.append(ColabTransport(f"gpid-l4-{i + 1}", keep=keep_colab,batch_positions=local_batch_positions))
                except Exception as error:
                    # No Colab CLI, not signed in, or no quota: carry on with the GPUs we have.
                    print(f"Colab worker {i + 1} unavailable, continuing without it: {str(error)[-300:]}", flush=True)
                    if not transports:
                        print("using the local GPU only", flush=True)
        if not transports:
            raise ValueError("no GPU selected: enable local_gpu or use_colab")
        return run(names, dataset=dataset, pool=pool, role=role, transports=transports, limit=limit,
                   features_dir=Path(features_dir),record_fresh=record_fresh,source_context=source_context,
                   view_order=view_order, fixed_packets=fixed_packets, **options)
    finally:
        for t in transports:
            try:
                t.close()
            except Exception as error:
                print(f"closing {t.name}: {error}", flush=True)
