"""Rebuild the expanded residual CNN's ordered source layout and same-color schedule."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from ... import PROJECT_ROOT
from ...features.index import file_sha256
from ...storage import require_capacity
from ...training.portability import checked_record, project_path


def replace_same_color_slots(rows, training, base_keys, classes, permutations, slots, *, batch=40):
    game_ids = {key[2] for key in base_keys}
    choices = [[[], []] for _ in classes]
    for i, row in enumerate(rows):
        key = row['key']
        if key[2] in game_ids:
            raise ValueError('Duplicate game ID in the source expansion')
        game_ids.add(key[2])
        choices[classes[row['old_class']]][int(key[3] == 'W')].append(i+len(base_keys))
    white = np.asarray([key[3] == 'W' for key in base_keys])
    offsets = np.zeros((len(classes), 2), dtype=int)
    expanded = []
    for epoch, order in enumerate(permutations):
        games = training.copy()
        positions = (np.arange(slots)+8*epoch) % training.shape[1]
        for label, game in enumerate(games):
            colors = white[game[positions]]
            for color, pool in enumerate(choices[label]):
                matching = positions[colors == color]
                count = min(len(matching), len(pool))
                if count:
                    selected = (np.arange(count)+offsets[label, color]) % len(pool)
                    game[matching[:count]] = np.take(pool, selected)
                    offsets[label, color] += count
        expanded.append(games.ravel()[order].reshape(-1, batch))
    return np.concatenate(expanded)


def layout_data(cohort, known, split, base_keys, additional, *, seed=10935, epochs=20,
                batch=40, replacement_slots=8):
    selected = np.asarray(cohort['selected_old_classes'])
    if selected.ndim != 1 or len(np.unique(selected)) != len(selected):
        raise ValueError('Unique ordered source classes are required')
    classes = {old: i for i, old in enumerate(selected)}
    lookup = {tuple(key): i for i, key in enumerate(base_keys)}
    if len(lookup) != len(base_keys):
        raise ValueError('Duplicate base source identities')
    training = [[] for _ in selected]
    for index in np.sort(split['train']):
        if index//10 in classes:
            training[classes[index//10]].append(lookup[tuple(known[index]['key'])])
    held = np.sort(split['val'][np.isin(split['val']//10, selected)])
    for game in cohort['additional_games']:
        training[classes[game['old_class']]].append(lookup[tuple(game['key'])])
    training = np.asarray(training, dtype=np.int64)
    holdout = np.asarray([lookup[tuple(known[i]['key'])] for i in held], np.int64)
    truth = np.asarray([classes[i//10] for i in held], np.int64)
    if (training.shape != (len(selected), 25) or not np.array_equal(truth, np.repeat(np.arange(len(selected)), 2))
            or np.unique(np.r_[training.ravel(), holdout]).size != len(base_keys)
            or len(base_keys) != 27*len(selected)):
        raise ValueError('Expected 25 training and two held source games per class')
    if min(epochs, batch) < 1 or training.size % batch or not 0 <= replacement_slots <= 25:
        raise ValueError('Invalid source schedule dimensions')
    rng = np.random.default_rng(seed)
    orders = [rng.permutation(training.size) for _ in range(epochs)]
    base_schedule = np.concatenate([training.ravel()[order].reshape(-1, batch) for order in orders])
    schedule = replace_same_color_slots(additional, training, base_keys, classes, orders, replacement_slots, batch=batch)
    cut = len(base_keys)
    used = np.unique(schedule[schedule >= cut]-cut)
    keys = base_keys+[additional[i]['key'] for i in used]
    changed = schedule >= cut
    schedule[changed] = cut+np.searchsorted(used, schedule[changed]-cut)
    labels = np.full(len(keys), -1, np.int64)
    labels[training] = np.arange(len(selected))[:, None]
    labels[holdout] = truth
    labels[cut:] = [classes[additional[i]['old_class']] for i in used]
    colors = np.array([key[3] for key in keys])
    np.testing.assert_array_equal(labels[schedule], labels[base_schedule])
    np.testing.assert_array_equal(colors[schedule], colors[base_schedule])
    train_rows = np.r_[training.ravel(), np.arange(cut, len(keys), dtype=np.int64)]
    if np.any(labels < 0) or set(train_rows)&set(holdout) or len(np.unique(train_rows)) != len(train_rows):
        raise ValueError('Invalid disjoint source training roles')
    return dict(keys=keys, labels=labels, training=train_rows, holdout=holdout,
                source_extra_indices=used, schedule=schedule)


def build(config='models/training/standard_residual_roster.json', *, output=None, execute=False, root=PROJECT_ROOT):
    root = Path(root).resolve()
    config = project_path(config, root=root)
    cfg = json.loads(config.read_text(encoding='utf8'))
    paths = {name: checked_record(record, root=root) for name, record in cfg['inputs'].items()}
    report = dict(config_sha256=file_sha256(config), inputs=cfg['inputs'], recipe=cfg['recipe'],
        historical_schedule_used_as_input=False, feature_values_read=False, model_weights_read=False,
        primary_sqlite_written=False, source_cohort_selection_rebuilt=False, acceptance_eligible=False,
        planned_disk_peak_bytes=64*2**20, gpu=False)
    if not execute:
        return dict(report, ready=True, execution_started=False)
    if output is None:
        raise ValueError('A new project-contained output directory is required')
    out = project_path(output, root=root, must_exist=False)
    out.relative_to(root/'_features/recovery/rosters')
    if out.exists():
        raise FileExistsError(out)
    require_capacity(root/'_features', report['planned_disk_peak_bytes'])
    read = lambda name: json.loads(paths[name].read_text(encoding='utf8'))
    with np.load(paths['split'], allow_pickle=False) as archive:
        split = {name: archive[name] for name in ('train', 'val')}
    data = layout_data(read('cohort'), read('known'), split, read('base_manifest')['keys'], read('additional'), **cfg['recipe'])
    pending = out.with_name(out.name+'.pending')
    pending.mkdir(parents=True, exist_ok=False)
    keys = data.pop('keys')
    schedule = data.pop('schedule')
    frame = pd.DataFrame(keys, columns=['rank', 'player_id', 'game_id', 'color'])
    frame['source_order'] = np.arange(len(frame))
    frame['class_index'] = data['labels']
    frame['role'] = np.where(np.isin(frame.source_order, data['holdout']), 'holdout', 'train')
    frame.to_parquet(pending/'roster.parquet', index=False)
    np.savez(pending/'layout.npz', **data, game_keys=np.array([json.dumps(k) for k in keys]), game_color=frame.color.to_numpy(str))
    np.save(pending/'schedule.npy', schedule, allow_pickle=False)
    hashes = {name: file_sha256(pending/name) for name in ('roster.parquet', 'layout.npz', 'schedule.npy')}
    if hashes['schedule.npy'] != cfg['expected_schedule_sha256']:
        raise ValueError('Generated source schedule differs from the independently pinned historical reference')
    report.update(ready=True, complete=True, games=len(frame), classes=int(frame.class_index.nunique()),
        training_games=len(data['training']), holdout_games=len(data['holdout']), schedule_shape=list(schedule.shape),
        files_sha256=hashes, source_code_sha256=file_sha256(Path(__file__)))
    (pending/'receipt.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf8')
    for path in pending.iterdir():
        with path.open('r+b') as handle:
            os.fsync(handle.fileno())
    pending.rename(out)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='models/training/standard_residual_roster.json')
    parser.add_argument('--output')
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    print(json.dumps(build(args.config, output=args.output, execute=args.execute), indent=2))


if __name__ == '__main__':
    main()
