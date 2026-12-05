"""Rebuild the two policy-quality normalizers from the verified primary library."""
import argparse
from collections import defaultdict
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path

from filelock import FileLock
import numpy as np

from .. import PROJECT_ROOT
from ..features.extract import FeatureReader
from ..features.index import file_sha256
from ..features.register_archive import ro
from ..storage import require_capacity
from .asset_registries import FROZEN_POLICY
from .portability import project_path
from .source_quality import fit, source_axes

SCHEMA = 'frozen-source-quality-normalizers.v1'
EXTRACTOR = 'historical_human_centered_source_quality'
ASSETS = ('source_game_quality_normalizer', 'source_pair_quality_normalizer')
OUTPUT = Path('models/retrained/frozen_library/source_quality')


def _digest(value):
    return hashlib.sha256(json.dumps(value, separators=(',', ':'), sort_keys=True).encode()).hexdigest()


def source(root, *, read_values=False):
    features = project_path('_features', root=root)
    with closing(ro(features/'index.sqlite')) as db:
        sources = db.execute('''SELECT DISTINCT a.source_key, h.origin, h.acceptance_eligible, h.metadata_json
            FROM historical_view_axes a JOIN historical_sources h USING(source_key)
            JOIN extractors e USING(extractor_id) WHERE e.name=?''', (EXTRACTOR,)).fetchall()
        if not sources:
            raise LookupError('Register the verified 3,750-view source quality feature archive first')
        entry, = sources
        if (entry['origin'],entry['acceptance_eligible']) != ('historical_import',0):
            raise ValueError('Source quality import origin differs')
        metadata = {k:json.loads(v) for k,v in json.loads(entry['metadata_json']).items()}
        if (metadata['destination_dataset'],metadata['destination_pool'],metadata['import_complete']) != ('training','train',True):
            raise ValueError('Incomplete or non-training quality feature source')
        key = entry['source_key']
        data = db.execute('''SELECT r.archive_row,r.payload_json,a.game_id,a.color,a.n_rows,a.row_start,s.path,s.sha256,
                     g.sgf_sha256,m.player_id
            FROM historical_roster_rows r JOIN historical_view_axes a ON a.source_key=r.source_key
              AND a.game_id=json_extract(r.payload_json,'$.game_id') AND a.color=json_extract(r.payload_json,'$.color')
              AND a.extractor_id=json_extract(r.payload_json,'$.extractor_id')
            JOIN games g ON g.game_id=a.game_id JOIN shards s ON s.shard_id=a.shard_id
            JOIN memberships m ON m.game_id=a.game_id AND m.color=a.color
            WHERE r.source_key=? AND m.dataset='training' AND m.pool='train' AND m.role='train'
            AND NOT EXISTS (SELECT 1 FROM memberships x WHERE x.game_id=a.game_id AND x.dataset='official')
            ORDER BY r.archive_row''', (key,)).fetchall()
    if [row['archive_row'] for row in data] != list(range(3750)) or sum(row['n_rows'] for row in data) != 416389:
        raise ValueError('Source quality roster coverage differs')
    refs = np.full((250,10), -1, dtype=np.int64)
    nested = np.full((250,5), -1, dtype=np.int64)
    owners, colours, candidates = [], [], np.asarray(metadata['calibration_candidates'])
    shards, groups, ply_hashes = {}, defaultdict(list), []
    for row in data:
        fields = json.loads(row['payload_json'])
        i = row['archive_row']
        role = {'reference': refs, 'query': nested}[fields['quality_role']]
        position = (fields['player_slot'],fields['role_slot'])
        if role[position] != -1 or row['player_id'] != fields['player_id']:
            raise ValueError('Repeated source role or mismatched source player')
        role[position] = i
        owners.append(row['player_id']); colours.append(row['color']); ply_hashes.append(fields['own_turns_sha256'])
        shards[row['path']] = row['sha256']; groups[row['path']].append(row)
    source_axes(candidates, owners, refs, nested)
    for path, sha in shards.items():
        if file_sha256(project_path(path, root=root, base=features)) != sha:
            raise ValueError('Registered source quality shard SHA differs')
    code = ('tools/training/source_quality.py','tools/training/source_quality_workflow.py',
            'tools/modeling/quality_profile.py','tools/modeling/quality_pairs.py')
    evidence = dict(source_key=key, ordered_axes_sha256=_digest([tuple(row) for row in data]),
        shards=shards, views=len(data), positions=sum(row['n_rows'] for row in data),
        source_code_sha256={p:file_sha256(project_path(p,root=root)) for p in code})
    if not read_values:
        return evidence, None
    logp, turns = [None]*len(data), [None]*len(data)
    reader = FeatureReader(EXTRACTOR, features, read_only=True, mmap_stored=True)
    try:
        for group in groups.values():
            values = reader.get([(row['game_id'],row['color']) for row in group], ['logp'])
            for row, value in zip(group, values, strict=True):
                i = row['archive_row']
                ply = np.asarray(value['turns'], dtype='<i4')
                if len(ply)!=row['n_rows'] or hashlib.sha256(ply.tobytes()).hexdigest()!=ply_hashes[i]:
                    raise ValueError('Source quality original SGF turn order differs')
                logp[i],turns[i] = value['logp'].copy(),ply.copy()
    finally:
        reader.close()
    return evidence, (logp,turns,colours,candidates,owners,refs,nested)


def _write(path, payload):
    with path.open('x', encoding='utf8', newline='\n') as handle:
        handle.write(json.dumps(payload, indent=2)+'\n');handle.flush();os.fsync(handle.fileno())


def rebuild(*, root=PROJECT_ROOT):
    from .registry import register
    root = Path(root).resolve()
    out = project_path(OUTPUT, root=root, must_exist=False)
    pending = out.with_suffix('.pending')
    out.parent.mkdir(parents=True,exist_ok=True)
    with FileLock(str(out)+'.lock', timeout=0):
        if not out.exists():
            require_capacity(root/'_features', 4*2**20)
            evidence, inputs = source(root, read_values=True)
            fitted = fit(*inputs)
            pending.mkdir()
            outputs = {}
            for name, arrays in zip(ASSETS, fitted, strict=True):
                target=pending/(name+'.npz')
                with target.open('xb') as handle:
                    np.savez(handle, **arrays);handle.flush();os.fsync(handle.fileno())
                outputs[name] = dict(path=(out/target.name).relative_to(root).as_posix(), sha256=file_sha256(target))
            manifest = pending/'source_manifest.json'
            _write(manifest, dict(schema=SCHEMA,data_origin=FROZEN_POLICY, source=evidence, outputs=outputs))
            for name, output in outputs.items():
                _write(pending/(name+'.receipt.json'),dict(asset_name=name,passed=True,complete=True,acceptance_eligible=True,
                    data_origin=FROZEN_POLICY,data_policy=FROZEN_POLICY,historical_feature_values_read=True,
                    historical_statistics_loaded=False,historical_checkpoints_loaded=False,fresh_sgf_extraction=False,
                    source_selection_verified=True,full_input_provenance_bound=True,output_sha256=output['sha256'],
                    source_manifest=(out/manifest.name).relative_to(root).as_posix(),source_manifest_sha256=file_sha256(manifest)))
            pending.rename(out)
    for name in ASSETS:
        register(name,OUTPUT/(name+'.npz'),OUTPUT/(name+'.receipt.json'),root=root,data_policy=FROZEN_POLICY)
    return out


def audit(manifest, *, root=PROJECT_ROOT):
    root = Path(root).resolve()
    path = root/OUTPUT/'source_manifest.json'
    spec = json.loads(manifest.read_bytes())
    if manifest != path or spec['schema'] != SCHEMA or spec['data_origin'] != FROZEN_POLICY:
        raise ValueError('Source quality publication path or policy differs')
    evidence, _ = source(root)
    if evidence != spec['source'] or set(spec['outputs']) != set(ASSETS):
        raise ValueError('Source quality evidence differs from the primary library')
    from .portability import checked_record
    for name, record in spec['outputs'].items():
        if checked_record(record,root=root) != path.parent/(name+'.npz'):
            raise ValueError('Source quality output path differs')
    return dict(passed=True, schema=SCHEMA, data_origin=FROZEN_POLICY, outputs=spec['outputs'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    print(rebuild() if args.execute else json.dumps(source(PROJECT_ROOT)[0], indent=2))


if __name__ == '__main__':
    main()
