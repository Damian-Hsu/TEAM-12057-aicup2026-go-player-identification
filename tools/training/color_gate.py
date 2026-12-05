"""Regenerate the source-only colour gate clipping bounds from index metadata."""

import argparse
import hashlib
import json
from pathlib import Path

from filelock import FileLock
import numpy as np

from .. import PROJECT_ROOT
from ..features.index import file_sha256
from ..modeling.move_matching import colour_gate
from .asset_registries import FROZEN_POLICY
from .source_quality import DEPTHS
from .source_quality_workflow import _write
from .source_residual_bayes import source_panel

ASSET = 'later6::color_gate_clip::source_gate_clip_before_AB'
SCHEMA = 'frozen-source-color-gate-clip.v1'
OUTPUT = Path('models/retrained/frozen_library/color_gate_clip')
FILENAME = 'source_gate_clip_before_AB.json'
MANIFEST = 'source_manifest.json'
RECEIPT = 'receipt.json'
SEED = 2227
VIEWS = ('original', 'balanced', 'extreme', 'opposite')
SOURCE_CODE = (
    'tools/training/color_gate.py',
    'tools/training/source_residual_bayes.py',
    'tools/modeling/move_matching.py',
)


def reference_redraws(candidates, owners, black, original, queries):
    """Return the four archived source-panel reference draws for each query depth."""
    rng = np.random.default_rng(SEED)
    owners = np.asarray(owners)
    priority = np.stack([rng.permutation(np.flatnonzero(owners == player)) for player in candidates])
    toward_more_black = np.tile([0, 1], len(candidates)//2)
    rng.shuffle(toward_more_black)
    for depth, block in zip(DEPTHS, np.split(np.arange(len(queries)), len(DEPTHS)), strict=True):
        if depth == 5:
            yield depth, (original, original, original, original)
            continue
        rematched = []
        for games, index, high in zip(priority, block, toward_more_black, strict=True):
            eligible = games[~np.isin(games, queries[index])]
            b = eligible[black[eligible]]
            w = eligible[~black[eligible]]
            lower = max(0, 10-len(w))
            upper = min(10, len(b))
            extreme, opposite = (upper, lower) if high else (lower, upper)
            rematched.append([np.sort(np.r_[b[:n], w[:10-n]]) for n in (5, extreme, opposite)])
        balanced, extreme, opposite = np.asarray(rematched).transpose(1, 0, 2)
        yield depth, (original, balanced, extreme, opposite)


def _indices_sha256(rows):
    return hashlib.sha256(np.asarray(rows, dtype='<i8').tobytes()).hexdigest()


def fit(root=PROJECT_ROOT):
    """Read verified role metadata, replay the 4,000 source episodes, and fit bounds."""
    root = Path(root).resolve()
    evidence, rows, fields, candidates, original, queries = source_panel(root)
    black = np.asarray([row['color'] == 'B' for row in rows])
    owners = [f['player_id'] for f in fields]
    n = len(candidates)
    draws = {}
    ranges = []
    for i, (depth, refs) in enumerate(reference_redraws(candidates, owners, black, original, queries)):
        subset = queries[i*n:(i+1)*n]
        for name, refs_view in zip(VIEWS, refs, strict=True):
            gates = colour_gate(black, refs_view, subset).astype(np.float32)
            lower, upper = float(gates.min()), float(gates.max())
            ranges.append((lower, upper))
            draws[f'{name}/Q{depth}'] = dict(
                questions=len(subset), reference_rows_sha256=_indices_sha256(refs_view),
                minimum=lower, maximum=upper,
            )
    bounds = dict(minimum=min(lower for lower, _ in ranges), maximum=max(upper for _, upper in ranges))
    return bounds, dict(
        primary_source=evidence,
        source_roster='verified primary-library ordered training roles and target colours',
        seed=SEED, candidate_count=n, source_questions=len(queries),
        source_episodes=len(queries)*len(VIEWS), query_depths=list(DEPTHS),
        query_row_indices_sha256=_indices_sha256(np.concatenate(queries)),
        target_black_sha256=hashlib.sha256(black.tobytes()).hexdigest(),
        redraws=draws, accumulation_dtype='float32',
        code={name:file_sha256(root/name) for name in SOURCE_CODE},
    )


def _asset_bytes(bounds):
    """Serialize the inference schema with the submitted JSON's line endings."""
    return (json.dumps(bounds, indent=2)+'\n').replace('\n', '\r\n').encode('utf8')


def audit(manifest, *, root=PROJECT_ROOT):
    """Recompute source draws and verify the fitted bounds and published bytes."""
    root = Path(root).resolve()
    manifest = Path(manifest).resolve()
    bounds, evidence = fit(root)
    path = root/OUTPUT/FILENAME
    output = dict(path=(OUTPUT/FILENAME).as_posix(), sha256=file_sha256(path))
    source = json.loads(manifest.read_bytes())
    if (manifest != root/OUTPUT/MANIFEST or source != dict(
            schema=SCHEMA, data_origin=FROZEN_POLICY, source=evidence, outputs={ASSET:output})
            or path.read_bytes() != _asset_bytes(bounds)):
        raise ValueError('Colour gate clip, source draws or publication provenance differs')
    return dict(passed=True, **source)


def rebuild(*, root=PROJECT_ROOT):
    """Publish the new source-only bounds under the frozen-library rebuild registry."""
    from .registry import register

    root = Path(root).resolve()
    out = root/OUTPUT
    pending = out.with_suffix('.pending')
    out.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(out)+'.lock', timeout=0):
        if not out.exists():
            bounds, evidence = fit(root)
            pending.mkdir()
            target = pending/FILENAME
            with target.open('xb') as handle:
                handle.write(_asset_bytes(bounds))
            output = dict(path=(OUTPUT/FILENAME).as_posix(), sha256=file_sha256(target))
            manifest = pending/MANIFEST
            _write(manifest, dict(schema=SCHEMA, data_origin=FROZEN_POLICY, source=evidence, outputs={ASSET:output}))
            _write(pending/RECEIPT, dict(
                asset_name=ASSET, passed=True, complete=True, acceptance_eligible=True,
                data_origin=FROZEN_POLICY, data_policy=FROZEN_POLICY,
                historical_roster_values_read=True, historical_feature_values_read=False,
                historical_statistics_loaded=False, historical_checkpoints_loaded=False,
                historical_scores_loaded=False, fresh_sgf_extraction=False, AB_inputs_read=False,
                official_inputs_read=False, source_selection_verified=True,
                full_input_provenance_bound=True, source_episodes=evidence['source_episodes'],
                output_sha256=output['sha256'], source_manifest=(OUTPUT/MANIFEST).as_posix(),
                source_manifest_sha256=file_sha256(manifest),
            ))
            pending.rename(out)
        register(ASSET, OUTPUT/FILENAME, OUTPUT/RECEIPT, root=root, data_policy=FROZEN_POLICY)
    return out


def main():
    """Preview the source-only fit or publish it with --execute."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if args.execute:
        print(rebuild())
    else:
        bounds, evidence = fit()
        print(json.dumps(dict(bounds=bounds, source_episodes=evidence['source_episodes']), indent=2))


if __name__ == '__main__':
    main()
