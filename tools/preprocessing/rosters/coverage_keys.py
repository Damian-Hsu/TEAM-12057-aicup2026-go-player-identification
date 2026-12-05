"""Recompute sampling coverage from raw SGFs and portable historical metadata evidence."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
import os
from pathlib import Path

from ... import PROJECT_ROOT
from ...features.index import file_sha256
from ...storage import require_capacity
from .coverage_evidence import read_records, turns_from_bits, write_gzip
from .raw_catalog import source_plan
from .selection import RANKS
from .sgf_contract import SourceGame


def coverage_status(extracted, target):
    if target is None or target == 0:
        return 'unknown'
    got = extracted & target
    if got == target:
        return 'complete'
    return 'partial' if got else 'unknown'


def load_evidence(folder, manifest, additions=None):
    players = next(read_records(folder, 'players', manifest))['players']
    train = {p['player_id']: p['expected_complete'] for p in players if p['included'] and p['fold'] == 'train'}
    entries = defaultdict(list)
    for row in read_records(folder, 'queries', manifest):
        entries[tuple(row['key'])].append((row['content_id'], row['query_digest'], int(row['turn_bits'], 16)))
    replay = {}
    for row in read_records(folder, 'replay', manifest):
        key, value = tuple(row['key']), (row['raw_sha256'], int(row['legal_bits'], 16))
        if key in replay and replay[key] != value:
            raise ValueError('Conflicting replay evidence')
        replay[key] = value
    if additions is None:
        if 'additional' not in manifest['files']:
            raise FileNotFoundError('Generate supplements with tools.preprocessing.rosters.additional_roster and pass --additional-roster')
        additions = {}
        for row in read_records(folder, 'additional', manifest):
            key = tuple(row['key'])
            if key in additions:
                raise ValueError('Additional sampling identities repeat')
            additions[key] = (row['raw_sha256'], int(row['legal_bits'], 16))
    if any(key[1] not in train for key in additions):
        raise ValueError('Additional sampling identities lie outside the training roster')
    return train, entries, replay, additions


def query_coverage(sgf, color, queries, replay):
    game = SourceGame.build(sgf, color, color_semantics='actual')
    extracted = 0
    for content_id, expected, mask in queries:
        if game.query('n2_' + content_id, turns_from_bits(mask)).digest() != expected:
            raise ValueError('Raw SGF differs from the committed query digest')
        extracted |= mask
    legal = replay[1] if replay and replay[0] == game.raw_sha256 else None
    return game.raw_sha256, legal, coverage_status(extracted, legal)


def build(*, evidence, manifest_sha256, config=None, output=None, execute=False,
          additional_roster=None, project_root=PROJECT_ROOT):
    root = Path(project_root).resolve()
    folder = Path(evidence).resolve()
    folder.relative_to(root)
    manifest_path = folder / 'manifest.json'
    if file_sha256(manifest_path) != manifest_sha256:
        raise ValueError('Sampling evidence manifest checksum differs')
    manifest = json.loads(manifest_path.read_text(encoding='utf8'))
    config = Path(config or root / 'models/training/roster_generation.json').resolve()
    config.relative_to(root)
    settings = json.loads(config.read_text(encoding='utf8'))
    paths = source_plan(settings['raw_sources'], root, RANKS)
    result = dict(mode='plan', evidence_manifest_sha256=manifest_sha256,
        evidence_path=folder.relative_to(root).as_posix(), raw_sources=settings['raw_sources'],
        expected_snapshot_complete=manifest['expected_complete'],
        planned_disk_peak_bytes=128 * 2**20,
        qualification='Historical sampling metadata with raw-query validation; not original payload-loader equivalence',
        historical_header_gate_passed=False, original_load_feature_equivalence=False,
        additional_selection_rebuilt=False, acceptance_eligible=False,
        learned_features_read=False, model_weights_read=False, sqlite_written=False, gpu=False,
        source_code_sha256={p.name: file_sha256(p) for p in
            (Path(__file__), Path(__file__).with_name('coverage_evidence.py'), Path(__file__).with_name('sgf_contract.py'))})
    generated = None
    if additional_roster is not None:
        from .coverage_additions import generated_additions
        generated, proof = generated_additions(additional_roster, evidence_manifest=manifest_path,
            raw_sources=settings['raw_sources'], root=root)
        result.update(additional_selection_rebuilt=True, generated_additional_source=proof)
        result['source_code_sha256']['coverage_additions.py'] = file_sha256(Path(__file__).with_name('coverage_additions.py'))
    if not execute:
        return result
    out = Path(output).resolve()
    out.relative_to(root)
    if out.exists():
        raise FileExistsError(out)
    require_capacity(root, result['planned_disk_peak_bytes'], reserve_gib=12, margin_gib=.25)
    train, entries, replay, additions = load_evidence(folder, manifest, generated)
    snapshot, seen, verified_additions = {}, set(), set()
    statuses, queries_checked = Counter(), 0
    csv.field_size_limit(1 << 30)
    for path in paths:
        with path.open(encoding='utf-8-sig', newline='') as handle:
            for row in csv.DictReader(handle):
                key = tuple(row[k] for k in ('rank', 'player_id', 'game_id', 'color'))
                if key[1] not in train or (key not in entries and key not in additions):
                    continue
                if key in seen:
                    raise ValueError('Repeated raw source perspective')
                seen.add(key)
                if key in entries:
                    raw_sha, legal, status = query_coverage(row['sgf_content'], key[3], entries[key], replay.get(key))
                    statuses[status] += 1
                    queries_checked += len(entries[key])
                    if status == 'complete':
                        snapshot[key] = raw_sha, legal
                if key in additions:
                    game = SourceGame.build(row['sgf_content'], key[3], color_semantics='actual')
                    raw_sha, mask = additions[key]
                    turns = turns_from_bits(mask)
                    if raw_sha != game.raw_sha256 or not turns:
                        raise ValueError('Additional sampling plan differs from raw SGF identity or has empty targets')
                    if any(t >= len(game.moves) or game.moves[t][0] != game.target_color for t in turns):
                        raise ValueError('Additional sampling target order/color differs from raw SGF')
                    verified_additions.add(key)
        print(path.name, 'snapshot complete', len(snapshot), 'additional identities', len(verified_additions), flush=True)
    counts = Counter(k[1] for k in snapshot)
    wanted = {k for k in entries if k[1] in train} | additions.keys()
    if seen != wanted:
        raise ValueError('Committed training perspectives are missing from raw SGFs')
    differences = {p: dict(actual=counts[p], expected=n) for p, n in train.items() if counts[p] != n}
    if differences:
        raise ValueError(f'Computed snapshot coverage differs from the frozen player counts: {differences}')
    if set(additions) != verified_additions or set(snapshot) & set(additions):
        raise ValueError('Additional sampling identities are missing from raw SGFs or overlap complete snapshot games')
    keys = sorted(snapshot.keys() | additions.keys(), key=lambda k: (RANKS.index(k[0]), k[1], k[3], k[2]))
    require_capacity(root, result['planned_disk_peak_bytes'], reserve_gib=12, margin_gib=.25)
    out.mkdir(parents=True, exist_ok=False)
    pending = out / 'feature_availability.pending.json'
    with pending.open('x', encoding='utf8', newline='\n') as handle:
        json.dump(dict(keys=keys), handle, indent=2)
        handle.write('\n')
        handle.flush()
        os.fsync(handle.fileno())
    target = out / 'feature_availability.json'
    pending.replace(target)
    def records():
        for key in keys:
            origin = 'snapshot' if key in snapshot else (
                'rebuilt_additional_selection' if generated is not None else 'frozen_additional_plan')
            raw_sha, legal = snapshot[key] if key in snapshot else additions[key]
            yield dict(key=key, raw_sha256=raw_sha, legal_bits=hex(legal), origin=origin)
    compact = write_gzip(out / 'sampling_records.jsonl.gz', records())
    result.update(mode='generated', complete=True, train_players=len(train),
        snapshot_complete=len(snapshot), additional=len(additions), total=len(keys),
        snapshot_statuses=dict(statuses), raw_query_digests_checked=queries_checked,
        raw_query_validation='passed', additional_raw_identity_validation='passed',
        games_by_rank=dict(Counter(k[0] for k in keys)),
        feature_availability_sha256=file_sha256(target), feature_availability_bytes=target.stat().st_size,
        sampling_records=compact)
    (out / 'receipt.json').write_bytes((json.dumps(result, indent=2) + '\n').encode('utf8'))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence', type=Path, required=True)
    parser.add_argument('--manifest-sha256', required=True)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--additional-roster', type=Path)
    args = parser.parse_args()
    print(json.dumps(build(evidence=args.evidence, manifest_sha256=args.manifest_sha256,
        config=args.config, output=args.output, execute=args.execute,
        additional_roster=args.additional_roster), indent=2))


if __name__ == '__main__':
    main()
