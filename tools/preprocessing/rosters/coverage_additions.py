"""Read independently generated source supplements for coverage reconstruction."""
import gzip
import json
from pathlib import Path
import re

from ...features.index import file_sha256
from ...training.portability import checked_record
from .coverage_evidence import turn_bits
from .selection import RANKS


def candidate_record(row, rank):
    key = tuple(row['key'])
    eligible, existing, missing = (row[name] for name in
                                   ('eligible_turns', 'existing_turns', 'missing_turns'))
    if (len(key) != 4 or not all(isinstance(v, str) for v in key)
            or key[0] != rank or key[3] not in ('B', 'W')
            or not re.fullmatch('[a-f0-9]{64}', row['raw_sha256'])
            or not eligible or any(values != sorted(set(values)) for values in (eligible, existing, missing))):
        raise ValueError('Generated source identity or ordered targets differ')
    target, present, absent = map(turn_bits, (eligible, existing, missing))
    if present & absent or present | absent != target:
        raise ValueError('Generated source existing/missing targets do not partition the legal turns')
    phases = dict(known_partial='partial', unknown_free_reuse='unknown',
                  unknown_partial_reuse='unknown', never_mapped='confirmed_not_extracted')
    phase = row['selection_phase']
    if (phase not in phases or row['prior_status'] != phases[phase]
            or phase == 'unknown_free_reuse' and absent
            or phase in ('known_partial', 'unknown_partial_reuse', 'never_mapped') and not absent
            or phase == 'known_partial' and not present
            or phase == 'never_mapped' and present):
        raise ValueError('Generated source selection phase differs from coverage state')
    return key, (row['raw_sha256'], target)


def generated_additions(directory, *, evidence_manifest, raw_sources, root):
    root = Path(root).resolve()
    directory = Path(directory).resolve()
    directory.relative_to(root/'_features/recovery/rosters')
    receipt_path = directory/'receipt.json'
    receipt = json.loads(receipt_path.read_text(encoding='utf8'))
    if (receipt.get('complete') is not True or receipt.get('smoke_only') is not False
            or receipt.get('full_127781_selection_rebuilt') is not True
            or receipt.get('selected') != 127781
            or receipt.get('historical_additional_roster_used_as_input') is not False
            or receipt.get('learned_features_read') is not False
            or set(receipt['results']) != set(RANKS)):
        raise ValueError('A complete independently generated source supplement roster is required')
    config = root/'models/training/additional_source_roster.json'
    if file_sha256(config) != receipt['config_sha256']:
        raise ValueError('Source supplement configuration differs from its generated receipt')
    settings = json.loads(config.read_text(encoding='utf8'))
    metadata = checked_record(receipt['metadata'], root=root)
    if (metadata != Path(evidence_manifest).resolve() or settings['metadata'] != receipt['metadata']
            or settings['raw_sources'] != raw_sources or receipt['raw_sources'] != raw_sources):
        raise ValueError('Generated supplement source metadata or raw CSV contract differs')
    additions = {}
    for rank in RANKS:
        record = receipt['results'][rank]
        for pin in record['files'].values():
            checked_record(pin, root=root, base=directory)
        path = checked_record(record['files'][rank+'.jsonl.gz'], root=root, base=directory)
        if path != directory/(rank+'.jsonl.gz'):
            raise ValueError('Generated rank shard must use its canonical relative filename')
        count = 0
        with gzip.open(path, 'rt', encoding='utf8') as handle:
            for line in handle:
                key, value = candidate_record(json.loads(line), rank)
                if key in additions:
                    raise ValueError('Repeated generated source perspective')
                additions[key] = value
                count += 1
        if count != record['selected']:
            raise ValueError('Generated rank count differs from its receipt')
    if len(additions) != receipt['selected']:
        raise ValueError('Generated supplement count differs')
    return additions, dict(generated_roster_receipt=dict(
        path=receipt_path.relative_to(root).as_posix(), sha256=file_sha256(receipt_path)),
        source_config=dict(path=config.relative_to(root).as_posix(), sha256=file_sha256(config)),
        source_code_sha256=receipt['source_code_sha256'], selected=len(additions))
