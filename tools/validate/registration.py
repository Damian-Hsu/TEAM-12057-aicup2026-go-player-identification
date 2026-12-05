"""Bind fixed validation roles to project-contained raw training games."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace

from filelock import FileLock

from .. import FEATURES_DIR, PROJECT_ROOT
from ..features.index import file_sha256
from ..preprocessing.official import load_sgfs
from ..storage import require_capacity


def plan(pool, *, features_dir=FEATURES_DIR, roster=None):
    root = Path(features_dir).resolve()
    project = root.parent
    roster = Path(roster or PROJECT_ROOT/'tools/validate/pools'/f'{pool}.csv').resolve()
    roster.relative_to(project)
    with roster.open(encoding='utf8', newline='') as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError('Empty validation roster')
    db = sqlite3.connect((root/'index.sqlite').as_uri()+'?mode=ro', uri=True)
    db.row_factory = sqlite3.Row
    bound, games, keys, views = [], {}, set(), set()
    try:
        for row in rows:
            if row['pool'] != pool or row['role'] not in ('reference', 'query'):
                raise ValueError('Roster pool or role differs')
            hit = db.execute("""SELECT g.*,m.player_id,m.rank,m.color FROM memberships m
                JOIN games g USING(game_id) WHERE m.dataset='training' AND m.pool='train'
                AND m.role='train' AND m.item_id=? AND m.color=?""",
                (row['training_item'], row['color'])).fetchall()
            if len(hit) != 1:
                raise ValueError('Training item/color is not uniquely registered')
            game = dict(hit[0])
            if game['player_id'] != row['player_id']:
                raise ValueError('Validation player differs from raw training owner')
            source = (project/game['source_file']).resolve()
            source.relative_to(project)
            if not source.is_file():
                raise FileNotFoundError(source)
            slot = int(row['slot'])
            key = (row['role'], row['set_id'], slot)
            view = (game['game_id'], row['color'])
            if slot < 0 or key in keys or view in views:
                raise ValueError('Duplicate validation role/view or invalid slot')
            if row['role'] == 'reference' and row['set_id'] != row['player_id']:
                raise ValueError('Reference identity differs from candidate ID')
            keys.add(key)
            views.add(view)
            bound.append(dict(dataset='validate', pool=pool, role=row['role'],
                item_id=row['set_id'], slot=slot, game_id=game['game_id'],
                color=row['color'], player_id=row['player_id'], rank=game['rank']))
            games[game['game_id']] = {k: game[k] for k in
                ('game_id','sgf_sha256','n_moves','handicap','source_file','source_row','source_col')}
        raw = load_sgfs(project, [SimpleNamespace(**g) for g in games.values()])
        sgfs = {}
        for gid, game in games.items():
            text = raw[(game['source_file'],game['source_row'],game['source_col'])]
            if hashlib.sha256(text.encode()).hexdigest() != game['sgf_sha256']:
                raise ValueError('Raw SGF checksum differs from primary index')
            sgfs[gid] = text
    finally:
        db.close()
    return dict(pool=pool, roster=roster.relative_to(project).as_posix(),
        roster_sha256=file_sha256(roster), memberships=bound, games=games,
        _root=root, _sgfs=sgfs)


def register(p, *, backup=None, execute=False):
    summary = dict(pool=p['pool'], views=len(p['memberships']),
        roster=p['roster'], roster_sha256=p['roster_sha256'], primary_index_written=False)
    if not execute:
        return summary
    root = p['_root']
    if backup is None:
        raise ValueError('Explicit new SQLite backup path required')
    backup = Path(backup).resolve()
    backup.relative_to(root/'recovery')
    require_capacity(root, 2*(root/'index.sqlite').stat().st_size+64*2**20,
                     reserve_gib=12, margin_gib=.25)
    lock = root/'recovery/main_index_registration.lock'
    lock.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(lock), timeout=0):
        if file_sha256(root.parent/p['roster']) != p['roster_sha256']:
            raise ValueError('Validation roster changed after plan')
        if backup.exists():
            raise FileExistsError(backup)
        backup.parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(root/'index.sqlite', isolation_level=None)
        try:
            saved = sqlite3.connect(backup)
            try:
                db.backup(saved)
            finally:
                saved.close()
            db.execute('PRAGMA foreign_keys=ON')
            db.execute('BEGIN IMMEDIATE')
            added = 0
            for member in p['memberships']:
                values = tuple(member[k] for k in
                    ('dataset','pool','role','item_id','slot','game_id','color','player_id','rank'))
                current = db.execute('SELECT * FROM memberships WHERE dataset=? AND pool=? '
                    'AND role=? AND item_id=? AND slot=?', values[:5]).fetchone()
                game = db.execute('SELECT sgf_sha256 FROM games WHERE game_id=?',
                    (member['game_id'],)).fetchone()
                if not game or game[0] != p['games'][member['game_id']]['sgf_sha256']:
                    raise ValueError('Raw game binding changed after plan')
                owner = db.execute("SELECT 1 FROM memberships WHERE dataset='training' "
                    "AND pool='train' AND role='train' AND game_id=? AND color=? "
                    "AND player_id=? AND rank=?", values[5:]).fetchone()
                if owner is None:
                    raise ValueError('Training owner binding changed after plan')
                if current is not None and tuple(current) != values:
                    raise ValueError('Existing validation membership differs')
                if current is None:
                    db.execute('INSERT INTO memberships VALUES (?,?,?,?,?,?,?,?,?)', values)
                    added += 1
            if db.execute('PRAGMA foreign_key_check').fetchall():
                raise ValueError('Foreign key check failed')
            db.commit()
        except BaseException:
            db.rollback()
            raise
        finally:
            db.close()
    return dict(summary, primary_index_written=True, added_memberships=added,
                backup=backup.relative_to(root).as_posix())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pool', required=True)
    parser.add_argument('--features-dir', type=Path, default=FEATURES_DIR)
    parser.add_argument('--roster', type=Path)
    parser.add_argument('--backup', type=Path)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    print(json.dumps(register(plan(args.pool, features_dir=args.features_dir,
        roster=args.roster), backup=args.backup, execute=args.execute), indent=2))


if __name__ == '__main__':
    main()
