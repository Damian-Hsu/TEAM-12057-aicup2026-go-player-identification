"""Rebuild known-player source cohorts from raw identities and versioned parent metadata."""
import argparse
import gzip
import json
import os
from pathlib import Path
import uuid

import pandas as pd

from ... import PROJECT_ROOT
from ...features.index import file_sha256
from ...storage import require_capacity
from .generate import checked_path
from .known_player_selection import development_keys, exclusion_players, training_keys, transfer_keys
from .exclusion_lineage import rebuild as rebuild_exclusion


def build(*, config=None, output=None, execute=False, project_root=PROJECT_ROOT):
    root = Path(project_root).resolve()
    config = Path(config or root/'models/training/known_player_sources.json').resolve()
    config.relative_to(root)
    settings = json.loads(config.read_bytes())
    if settings['schema'] != 'known-player-source-generation.v1' or settings['seed'] != 10887:
        raise ValueError('Unknown source selection contract')
    inputs = {k: checked_path(v, root) for k, v in settings['inputs'].items()}
    if set(inputs) != {'source_order', 'raw_catalog', 'source_metadata'}:
        raise ValueError('Unexpected source input family')
    manifest = json.loads(inputs['source_metadata'].read_bytes())
    rebuild_parent = manifest['schema'] == 'known-player-source-metadata.v2'
    if (manifest['schema'] not in ('known-player-source-metadata.v1', 'known-player-source-metadata.v2')
            or manifest['feature_values_included'] is not False
            or manifest['output_cohorts_included'] is not False
            or manifest['upstream_selection_rebuilt'] is not False):
        raise ValueError('Unsupported source metadata provenance')
    metadata = {}
    for name in (('validation_pool',) if rebuild_parent else ('exclusion_pool', 'validation_pool')):
        record = manifest[name]
        path = (inputs['source_metadata'].parent/record['path']).resolve()
        path.relative_to(inputs['source_metadata'].parent)
        path.relative_to(root)
        if file_sha256(path) != record['sha256']:
            raise ValueError('Source metadata checksum differs: ' + name)
        metadata[name] = path
    result = dict(mode='plan', config_sha256=file_sha256(config), input_pins=settings['inputs'],
        source_code_sha256={p.name: file_sha256(p) for p in
                            (Path(__file__), Path(__file__).with_name('known_player_selection.py'),
                             Path(__file__).with_name('exclusion_lineage.py'))},
        upstream_selection_rebuilt=False, inventory_own_equals_legal_gate_rebuilt=False,
        exclusion_selection_rebuilt=rebuild_parent, validation_selection_rebuilt=False,
        historical_cohorts_used_as_generation_inputs=False, learned_features_read=False,
        sqlite_written=False, gpu=False, acceptance_eligible=False,
        planned_disk_peak_bytes=64*2**20)
    if not execute:
        return result
    if output is None:
        raise ValueError('A new recovery roster output directory is required')
    out = Path(output).resolve()
    out.relative_to(root/'_features/recovery/rosters')
    if out.exists():
        raise FileExistsError(out)
    require_capacity(root/'_features', result['planned_disk_peak_bytes'])
    order = json.loads(inputs['source_order'].read_bytes())['keys']
    with gzip.open(metadata['validation_pool'], 'rt', encoding='utf8') as handle:
        validation = [json.loads(line) for line in handle]
    if len(validation) != manifest['validation_pool']['records']:
        raise ValueError('Source metadata row count differs')
    q = settings['quotas']
    identity = ['rank', 'player_id', 'game_id', 'color']
    catalog = pd.read_parquet(inputs['raw_catalog'], columns=identity+['sgf_sha256','sgf_sha256_v11'])
    if catalog.duplicated(identity).any() or catalog.isna().any(axis=None):
        raise ValueError('Raw source identity or hashes are ambiguous')
    if rebuild_parent:
        pool, kept, parent_groups, protected = rebuild_exclusion(order, catalog, validation,
            protected_per_rank=q['protection_players_per_rank'],
            minimum_protection_games=q['protection_minimum_games'],
            players_per_rank=q['parent_players_per_rank'], games_per_player=q['source_games_per_player'])
        result['exclusion_lineage'] = dict(kept_games=int(kept.sum()), protected_accounts=len(protected),
                                           selected_parent_accounts=len(parent_groups))
    else:
        pool = json.loads(metadata['exclusion_pool'].read_bytes())
        if len(pool['players']) != manifest['exclusion_pool']['records']:
            raise ValueError('Source metadata row count differs')
    excluded = exclusion_players(pool['players'], pool['targets'], per_rank=q['exclude_per_rank'])
    train = training_keys(order, excluded, per_rank=q['train_players_per_rank'],
                          games_per_player=q['source_games_per_player'])
    selected = train + development_keys([r['key'] for r in validation],
        per_role_per_rank=q['dev_test_players_per_rank'], games_per_player=q['source_games_per_player'])
    catalog = catalog.set_index(identity)
    for row in selected:
        raw = catalog.loc[tuple(row['key'])]
        row['sha_v11'], row['sha_v10'] = raw.sgf_sha256_v11, raw.sgf_sha256
    for field in ('sha_v10', 'sha_v11'):
        if len({r[field] for r in selected}) != len(selected):
            raise ValueError('Selected source games contain repeated SGF hashes')
    for row in validation:
        raw = catalog.loc[tuple(row['key'])]
        if (row['sha_v11'], row['sha_v10']) != (raw.sgf_sha256_v11, raw.sgf_sha256):
            raise ValueError('Validation source hashes disagree with raw catalog')
    transfer = transfer_keys(validation, selected, expected_players=q['transfer_players'],
                             games_per_player=q['transfer_games_per_player'])
    payloads = dict(two_stage_source=selected, known_player_source=train, validation_transfer_source=transfer)
    pending = out.with_name(out.name+'.pending-'+uuid.uuid4().hex)
    pending.mkdir(parents=True, exist_ok=False)
    publication = dict(payloads)
    if rebuild_parent:
        publication['exclusion_pool'] = pool
        publication['parent_source_groups'] = parent_groups
    for name, value in publication.items():
        with (pending/(name+'.json')).open('xb') as handle:
            handle.write((json.dumps(value, indent=2)+'\n').encode())
            handle.flush()
            os.fsync(handle.fileno())
    result.update(mode='generated', complete=True,
        games={k: len(v) for k, v in payloads.items()}, excluded_accounts=len(excluded),
        outputs={p.name: dict(sha256=file_sha256(p), bytes=p.stat().st_size) for p in pending.iterdir()})
    with (pending/'receipt.json').open('xb') as handle:
        handle.write((json.dumps(result, indent=2)+'\n').encode())
        handle.flush()
        os.fsync(handle.fileno())
    pending.rename(out)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--execute', action='store_true')
    print(json.dumps(build(**vars(parser.parse_args())), indent=2))


if __name__ == '__main__':
    main()
