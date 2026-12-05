"""Regenerate source supplement membership from raw SGFs and coverage metadata."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import os
from pathlib import Path
import time
import uuid

from filelock import FileLock
import psutil

from ... import PROJECT_ROOT
from ...features.index import file_sha256
from ...features.katago import HandicapAwareEncoder
from ...storage import require_capacity
from ...training.portability import checked_record, project_path
from .additional_selection import select_additions
from .coverage_evidence import read_records, write_gzip
from .raw_catalog import source_plan
from .selection import RANKS
from .source_coverage_replay import replay_candidate, snapshot_coverage


DEFAULT_CONFIG = 'models/training/additional_source_roster.json'


def preflight(config=DEFAULT_CONFIG, *, rank=None, max_added=None, root=PROJECT_ROOT):
    root = Path(root).resolve()
    path = project_path(config, root=root)
    cfg = json.loads(path.read_text(encoding='utf8'))
    if (cfg['schema'] != 'source-supplement-roster.v1' or cfg['seed'] != 10887
            or cfg['per_rank_target'] != 33000 or cfg['rank_order'] != list(RANKS)):
        raise ValueError('Unsupported source supplement selection contract')
    if rank is not None and rank not in RANKS:
        raise ValueError('Unknown source rank')
    if max_added is not None and (type(max_added) is not int or max_added < 1):
        raise ValueError('A positive added-game limit is required for smoke checks')
    manifest_path = checked_record(cfg['metadata'], root=root)
    if any(manifest_path.is_relative_to(root/area) for area in ('_features/audits', '_scripts', '_logs')):
        raise ValueError('Formal selection cannot depend on private audit or script inputs')
    manifest = json.loads(manifest_path.read_text(encoding='utf8'))
    if (manifest['schema'] != 'historical-sampling-evidence.v1' or manifest['complete'] is not True
            or manifest.get('contains_feature_values') is not False
            or manifest.get('additional_targets_included') is not False
            or set(manifest['files']) != {'players', 'queries', 'replay'}):
        raise ValueError('Only frozen source roots, without historical additional targets, are allowed')
    for record in manifest['files'].values():
        checked_record(record, root=root, base=manifest_path.parent)
    paths = source_plan(cfg['raw_sources'], root, RANKS)
    return dict(ready=True, config_sha256=file_sha256(path), metadata=cfg['metadata'],
        raw_sources=cfg['raw_sources'], ranks=[rank] if rank else list(RANKS),
        max_added_per_rank=max_added, smoke_only=rank is not None or max_added is not None,
        seed=10887, per_rank_target=33000, planned_disk_peak_bytes=256*2**20,
        planned_memory_bytes=4*2**30, learned_features_read=False, model_weights_read=False,
        historical_additional_roster_used_as_input=False, primary_sqlite_written=False,
        historical_header_gate_passed=False, original_load_feature_equivalence=False,
        full_127781_selection_rebuilt=False, acceptance_eligible=False, gpu=False,
        execution_started=False,
        source_code_sha256={**{name: file_sha256(Path(__file__).with_name(name)) for name in
            ('additional_roster.py', 'additional_selection.py', 'source_coverage_replay.py', 'sgf_contract.py')},
            'feature_replay.py': file_sha256(Path(__file__).parents[2]/'features/katago.py')}), cfg, manifest_path, manifest, paths


def load_roots(folder, manifest):
    rows = next(read_records(folder, 'players', manifest))['players']
    players = {row['player_id']: row for row in rows}
    if len(players) != len(rows):
        raise ValueError('Duplicate source player coverage root')
    train = {p: row['expected_complete'] for p, row in players.items()
             if row['included'] and row['fold'] == 'train'}
    validation = {p for p, row in players.items() if row['fold'] == 'validation'}
    if set(train) & validation or sum(train.values()) != manifest['expected_complete']:
        raise ValueError('Source role or initial-complete roots differ')
    queries = defaultdict(list)
    for row in read_records(folder, 'queries', manifest):
        queries[tuple(row['key'])].append((row['content_id'], row['query_digest'], int(row['turn_bits'], 16)))
    replay = {}
    for row in read_records(folder, 'replay', manifest):
        key = tuple(row['key'])
        value = row['raw_sha256'], int(row['legal_bits'], 16)
        if key in replay and replay[key] != value:
            raise ValueError('Conflicting source replay metadata')
        replay[key] = value
    return train, validation, queries, replay


def atomic_json(path, value):
    pending = path.with_suffix(path.suffix+'.pending')
    with pending.open('x', encoding='utf8', newline='\n') as handle:
        json.dump(value, handle, indent=2)
        handle.write('\n')
        handle.flush()
        os.fsync(handle.fileno())
    pending.replace(path)


def build(config=DEFAULT_CONFIG, *, output=None, rank=None, max_added=None,
          execute=False, resume=False, root=PROJECT_ROOT):
    root = Path(root).resolve()
    report, cfg, metadata, manifest, paths = preflight(config, rank=rank, max_added=max_added, root=root)
    if not execute:
        return report
    if output is None:
        raise ValueError('A new source-roster output directory is required')
    out = project_path(output, root=root, must_exist=False)
    out.relative_to(root/'_features/recovery/rosters')
    if out.exists():
        raise FileExistsError(out)
    pending = out.with_name(out.name+'.pending')
    pending.resolve().relative_to(root/'_features/recovery/rosters')
    require_capacity(root/'_features', report['planned_disk_peak_bytes'], reserve_gib=12, margin_gib=.25)
    if psutil.virtual_memory().available < report['planned_memory_bytes']+2*2**30:
        raise MemoryError('Source roster replay requires its memory budget plus 2 GiB OS headroom')
    pending.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(pending)+'.lock', timeout=0):
        if pending.exists() and not resume:
            raise FileExistsError('Unfinished metadata run preserved; use --resume: '+str(pending))
        if resume:
            existing = json.loads((pending/'contract.json').read_text(encoding='utf8'))
            if existing != report:
                raise ValueError('Source roster resume contract changed')
        else:
            pending.mkdir(exist_ok=False)
            atomic_json(pending/'contract.json', report)
        unfinished = pending/'receipt.json.pending'
        if unfinished.exists():
            retained = pending/'incomplete'/uuid.uuid4().hex
            retained.mkdir(parents=True)
            unfinished.rename(retained/unfinished.name)
        train, validation, queries, historical_replay = load_roots(metadata.parent, manifest)
        validation_hashes, player_ranks, source_stats = set(), {}, {}
        csv.field_size_limit(1 << 30)
        for source in paths:
            stat = source.stat()
            source_stats[source] = stat.st_size, stat.st_mtime_ns
            with source.open(encoding='utf-8-sig', newline='') as handle:
                for row in csv.DictReader(handle):
                    player = row['player_id']
                    previous = player_ranks.setdefault(player, row['rank'])
                    if previous != row['rank']:
                        raise ValueError('A source player appears in more than one rank')
                    if player in validation:
                        validation_hashes.add(hashlib.sha256(row['sgf_content'].encode()).hexdigest())
        if not set(train) <= player_ranks.keys():
            raise ValueError('Frozen training players are missing from the raw source CSVs')
        encoder = HandicapAwareEncoder({'version': 14})
        results = {}
        for current_rank in report['ranks']:
            receipt_path = pending/f'{current_rank}.json'
            filename = f'{current_rank}.jsonl.gz'
            failures_name = f'{current_rank}.failures.jsonl.gz'
            if receipt_path.exists():
                receipt = json.loads(receipt_path.read_text(encoding='utf8'))
                for record in receipt['files'].values():
                    checked_record(record, root=root, base=pending)
                results[current_rank] = receipt
                continue
            unfinished = [pending/name for name in
                (filename, filename+'.pending', failures_name, failures_name+'.pending',
                 receipt_path.name+'.pending') if (pending/name).exists()]
            if unfinished:
                retained = pending/'incomplete'/uuid.uuid4().hex
                retained.mkdir(parents=True)
                for path in unfinished:
                    path.resolve().relative_to(pending.resolve())
                    path.rename(retained/path.name)
            initial = {p: n for p, n in train.items() if player_ranks[p] == current_rank}
            target = cfg['per_rank_target']
            if max_added is not None:
                target = min(target, sum(initial.values())+max_added)
            rows, snapshots = {}, {}
            inventory_started = time.perf_counter()
            source = paths[RANKS.index(current_rank)]
            with source.open(encoding='utf-8-sig', newline='') as handle:
                for row in csv.DictReader(handle):
                    if row['player_id'] not in initial:
                        continue
                    key = tuple(row[k] for k in ('rank', 'player_id', 'game_id', 'color'))
                    if key in rows or key[0] != current_rank:
                        raise ValueError('Repeated or cross-rank raw source perspective')
                    rows[key] = row['sgf_content']
                    snapshots[key] = snapshot_coverage(rows[key], key[3], queries.get(key, []), historical_replay.get(key))
            complete = Counter(k[1] for k, snapshot in snapshots.items() if snapshot.status == 'complete')
            if any(complete[p] != n for p, n in initial.items()):
                raise ValueError('Raw-bound complete coverage differs from the frozen source root')
            print(json.dumps(dict(rank=current_rank, inventory_games=len(rows), target_added=max(0, target-sum(initial.values())))), flush=True)
            inventory_seconds = time.perf_counter()-inventory_started
            failures = []
            replay_seconds, evaluated = [0.0], [0]
            def evaluate(key):
                started = time.perf_counter()
                try:
                    return replay_candidate(key, rows[key], snapshots[key], queries.get(key, []),
                                            encoder, validation_hashes)
                except ValueError as exc:
                    failures.append(dict(key=key, reason=str(exc)))
                    return None
                finally:
                    replay_seconds[0] += time.perf_counter()-started
                    evaluated[0] += 1
                    if evaluated[0]%500 == 0:
                        print(json.dumps(dict(rank=current_rank, replayed=evaluated[0],
                            replay_seconds=replay_seconds[0], failures=len(failures))), flush=True)
            selected, allocation = select_additions({k: s.status for k, s in snapshots.items()},
                initial, evaluate, goal=target, seed=cfg['seed'])
            for name, values in [(filename, selected), (failures_name, failures)]:
                partial = pending/(name+'.pending')
                write_gzip(partial, values)
                partial.replace(pending/name)
            receipt = dict(rank=current_rank, initial_complete=sum(initial.values()),
                selected=len(selected), projected_complete=sum(allocation.values()),
                phase_counts=dict(Counter(row['selection_phase'] for row in selected)),
                inventory_seconds=inventory_seconds, replay_seconds=replay_seconds[0],
                replayed_candidates=evaluated[0],
                failures=len(failures), files={name: dict(path=name, sha256=file_sha256(pending/name))
                    for name in (filename, failures_name)})
            atomic_json(receipt_path, receipt)
            results[current_rank] = receipt
        for source, expected in source_stats.items():
            stat = source.stat()
            if (stat.st_size, stat.st_mtime_ns) != expected:
                raise ValueError('Raw source changed during membership generation')
        count = sum(record['selected'] for record in results.values())
        report.update(execution_started=True, complete=True, results=results, selected=count,
            validation_raw_hashes=len(validation_hashes),
            full_127781_selection_rebuilt=not report['smoke_only'] and count == 127781)
        atomic_json(pending/'receipt.json', report)
        pending.rename(out)
        return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=DEFAULT_CONFIG)
    parser.add_argument('--output')
    parser.add_argument('--rank', choices=RANKS)
    parser.add_argument('--max-added', type=int)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    print(json.dumps(build(args.config, output=args.output, rank=args.rank, max_added=args.max_added,
                           execute=args.execute, resume=args.resume), indent=2))


if __name__ == '__main__':
    main()
