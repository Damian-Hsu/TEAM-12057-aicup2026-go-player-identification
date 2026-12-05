"""Certify identical frozen normalizer bytes using an independent current-code fit."""
import argparse
import json
import os
from pathlib import Path

from filelock import FileLock

from .. import PROJECT_ROOT
from ..features.index import file_sha256
from .frozen_normalizers import POLICY, RECIPES, audit_inputs
from .portability import checked_record, project_path

WITNESS = 'source_refit_witness.json'
BASE = Path('models/retrained/frozen_library')


def _json(path):
    return json.loads(path.read_bytes())


def _record(path, root):
    return dict(path=path.relative_to(root).as_posix(), sha256=file_sha256(path))


def _evidence(original, refit_receipt, root):
    source = _json(original)
    name = source['asset_name']
    if name not in RECIPES or original != root/BASE/name/'source_manifest.json':
        raise ValueError('Refit witness requires a canonical frozen normalizer')
    old = project_path(BASE/name/'receipt.json', root=root)
    refit = project_path(refit_receipt, root=root)
    previous, current = _json(old), _json(refit)
    current_source = checked_record(dict(path=current['source_manifest'], sha256=current['source_manifest_sha256']), root=root)
    if (current_source.parent == original.parent or current_source.parent != refit.parent
            or previous['source_manifest'] != original.relative_to(root).as_posix()
            or previous['source_manifest_sha256'] != file_sha256(original)):
        raise ValueError('Original and independent fit manifests must be pinned by their own receipts')
    output = project_path(BASE/name/'normalization.npz', root=root)
    refit_output = project_path((refit.parent/'normalization.npz').relative_to(root), root=root)
    records = {key:_record(path,root) for key,path in (
        ('original_receipt',old),('original_manifest',original),('refit_receipt',refit),
        ('refit_manifest',current_source),('output',output),('refit_output',refit_output))}
    checksum = records['output']['sha256']
    for receipt in (previous, current):
        if (receipt['asset_name'] != name or receipt['data_policy'] != POLICY or receipt['data_origin'] != POLICY
                or not all(receipt[key] is True for key in ('passed','complete','acceptance_eligible','full_input_provenance_bound'))
                or not all(receipt[key] is False for key in ('historical_checkpoints_loaded','historical_statistics_loaded'))
                or receipt['output_sha256'] != checksum):
            raise ValueError('Refit requires two complete independent fits with identical parameters')
    if records['refit_output']['sha256'] != checksum:
        raise ValueError('Refit parameter bytes differ from the registered normalizer')
    refit_source = _json(current_source)
    del source['source_code_sha256'], refit_source['source_code_sha256']
    if source != refit_source:
        raise ValueError('Refit source inputs, ordered coverage or runtime differ')
    proof = audit_inputs(current_source, root=root)
    return dict(schema='frozen-normalizer-refit-witness.v1', asset_name=name, **records), proof


def audit(manifest, *, root=PROJECT_ROOT):
    root = Path(root).resolve()
    manifest = Path(manifest).resolve()
    witness = manifest.with_name(WITNESS)
    if not witness.exists():
        return audit_inputs(manifest, root=root)
    document = _json(project_path(witness.relative_to(root), root=root))
    evidence, proof = _evidence(manifest, document['refit_receipt']['path'], root)
    if evidence != document:
        raise ValueError('CNN normalizer witness no longer matches its pinned files')
    return dict(proof, manifest_sha256=evidence['original_manifest']['sha256'],
        current_refit_manifest_sha256=evidence['refit_manifest']['sha256'])


def bind(name, refit_receipt, *, execute=False, refresh=False, root=PROJECT_ROOT):
    root = Path(root).resolve()
    if name not in RECIPES:
        raise ValueError('Unrecognized frozen CNN normalizer')
    original = project_path(BASE/name/'source_manifest.json', root=root)
    evidence, _ = _evidence(original, refit_receipt, root)
    if execute:
        witness = original.with_name(WITNESS)
        with FileLock(str(witness)+'.lock', timeout=0):
            if witness.exists() and _json(witness) != evidence:
                if not refresh:
                    raise FileExistsError(witness)
                digest = file_sha256(witness)
                archived = witness.with_name(f'{witness.stem}.{digest}.json')
                if not archived.exists():
                    os.link(witness, archived)
            if not witness.exists() or _json(witness) != evidence:
                pending = witness.with_suffix('.pending.json')
                with pending.open('x', encoding='utf8', newline='\n') as handle:
                    handle.write(json.dumps(evidence, indent=2)+'\n')
                    handle.flush()
                    os.fsync(handle.fileno())
                pending.replace(witness)
    return dict(evidence, witness_published=execute)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--asset', required=True, choices=sorted(RECIPES))
    parser.add_argument('--refit-receipt', required=True)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--refresh', action='store_true',
                        help='Archive the previous witness by SHA before selecting an independently verified refit')
    args = parser.parse_args()
    print(json.dumps(bind(args.asset, args.refit_receipt, execute=args.execute, refresh=args.refresh), indent=2))


if __name__ == '__main__':
    main()
