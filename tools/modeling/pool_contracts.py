"""Validate a pool before teacher extraction or candidate registration."""
import hashlib
import json
from pathlib import Path
from .paths import resolve_path

def load_games(path):
    """Source extraction list; no fabricated candidate/query episodes required."""
    path=Path(path).resolve();m=json.loads(path.read_text(encoding='utf-8-sig'))
    if not m.get('games'):raise ValueError('Empty source game list')
    if len({g['game_id'] for g in m['games']})!=len(m['games']):raise ValueError('Duplicate game_id')
    seen=set()
    for g in m['games']:
        if g['color'] not in ('B','W'):raise ValueError('color is target player B or W')
        if 'sgf_path' in g:
            p=resolve_path(g['sgf_path'],path.parent);g['_sgf']=p.read_text(encoding='utf-8-sig');g['_sgf_path']=str(p)
        elif isinstance(g.get('sgf'),str):g['_sgf']=g['sgf']
        else:raise ValueError('Game needs sgf_path or sgf')
        digest=hashlib.sha256(g['_sgf'].encode()).hexdigest()
        if g.get('sgf_sha256') and digest!=g['sgf_sha256']:raise ValueError('SGF SHA mismatch')
        identity=(digest,g['color'])
        if identity in seen:raise ValueError('Duplicate physical SGF/perspective under different keys')
        seen.add(identity);g['_sha256']=digest
    m['pool_id']=m.get('dataset_id',m.get('pool_id','external-source'));return m


def load_pool(path, expected_candidates=600):
    path=Path(path).resolve();m=json.loads(path.read_text(encoding='utf-8-sig'))
    for key in ('pool_id','games','candidates','queries'):
        if key not in m:raise ValueError('Missing pool field: '+key)
    games={g['game_id']:g for g in m['games']}
    if len(games)!=len(m['games']):raise ValueError('Duplicate game_id')
    cids=[c['candidate_id'] for c in m['candidates']]
    qids=[q['question_id'] for q in m['queries']]
    if len(cids)!=len(set(cids)) or len(qids)!=len(set(qids)):raise ValueError('Duplicate candidate/question ID')
    if len(cids)!=expected_candidates:raise ValueError(f'Expected {expected_candidates} candidates; got {len(cids)}')
    ref=set();query=set()
    for c in m['candidates']:
        rows=c['reference_game_ids']
        if len(rows)!=10 or len(set(rows))!=10:raise ValueError('Every candidate must have ten distinct references')
        ref.update(rows)
    for q in m['queries']:
        rows=q['game_ids']
        if len(rows) not in (1,2,3,5) or len(set(rows))!=len(rows):raise ValueError('Q must be 1/2/3/5 distinct games')
        query.update(rows)
    if ref&query:raise ValueError('Reference/query game overlap')
    if not (ref|query)<=set(games):raise ValueError('Unknown game in reference/query roles')
    for g in m['games']:
        if g['color'] not in ('B','W'):raise ValueError('color is target player B or W')
        if 'sgf_path' in g:
            p=resolve_path(g['sgf_path'],path.parent)
            g['_sgf']=p.read_text(encoding='utf-8-sig');g['_sgf_path']=str(p)
        elif 'sgf' in g:g['_sgf']=g['sgf']
        else:raise ValueError('Game needs sgf_path or sgf')
        digest=hashlib.sha256(g['_sgf'].encode()).hexdigest()
        if g.get('sgf_sha256') and digest!=g['sgf_sha256']:raise ValueError('SGF SHA mismatch')
        g['_sha256']=digest
    refhash={games[k]['_sha256'] for k in ref};qhash={games[k]['_sha256'] for k in query}
    if refhash&qhash:raise ValueError('Same physical SGF in reference and query under different keys')
    return m
