"""Bind the two original reference galleries and their rebuilt cosine CNN."""

import csv
from contextlib import closing
import hashlib
from itertools import islice
import json
from pathlib import Path
import sqlite3

import numpy as np
import torch

from ..features.index import file_sha256
from ..modeling.indexed_bank import IndexedFeatureBank
from ..modeling.temporal_cnn import build_model, load_checkpoint, load_normalization
from ..modeling.temporal_inference import infer_game_models
from .asset_registries import FROZEN_POLICY, candidate_records
from .portability import project_path

CONFIG = Path('models/training/source_support_corrector.json')


def digest_rows(rows):
    """Hash ordered JSON metadata without depending on the host's newline encoding."""
    return hashlib.sha256(json.dumps(rows, ensure_ascii=True, separators=(',', ':')).encode()).hexdigest()


def bind(root):
    """Select the reference prefix of each pinned roster and its historical index slices."""
    root = Path(root).resolve()
    cfg = json.loads((root / CONFIG).read_bytes())
    n_ref = cfg['candidates_per_pool'] * cfg['reference_games_per_candidate']
    uri = (root / '_features/index.sqlite').as_uri() + '?mode=ro'
    galleries = {}
    with closing(sqlite3.connect(uri, uri=True)) as db:
        for pool, spec in cfg['pools'].items():
            with project_path(spec['roster'], root=root).open(encoding='utf8', newline='') as handle:
                roster = list(islice(csv.DictReader(handle), n_ref))
            if digest_rows(roster) != spec['reference_rows_sha256']:
                raise ValueError(f'{pool} original reference roster differs')
            rows = db.execute("""
                SELECT m.item_id, m.slot, m.game_id, m.color, g.sgf_sha256,
                       f.row_start, f.n_rows, s.path, s.sha256, h.source_sha256
                FROM memberships m JOIN games g USING(game_id)
                JOIN features f USING(game_id,color) JOIN extractors e USING(extractor_id)
                JOIN shards s USING(shard_id,extractor_id)
                JOIN historical_view_axes a USING(game_id,color,extractor_id,shard_id,row_start,n_rows)
                JOIN historical_sources h USING(source_key)
                WHERE m.dataset='validate' AND m.pool=? AND m.role='reference' AND e.name=?
                  AND h.origin='historical_import' AND h.acceptance_eligible=0
                  AND json_extract(h.metadata_json, '$.destination_dataset')='"validate"'
                  AND json_extract(h.metadata_json, '$.destination_pool')=?
                  AND json_extract(h.metadata_json, '$.import_complete')='true'
                """, (pool, cfg['feature_recipe'], json.dumps(pool))).fetchall()
            by_ref = {(row[0], row[1]): row[2:] for row in rows}
            refs = [by_ref[(row['player_id'], int(row['slot']))] for row in roster]
            if digest_rows([(sgf, color) for _, color, sgf, *_ in refs]) != spec['ordered_sgf_color_sha256']:
                raise ValueError(f'{pool} original reference SGF/color axis differs')
            galleries[pool] = refs
    return cfg, galleries


def input_pins(root, cfg, galleries):
    """Verify source feature shards and that both upstream assets are independent rebuilds."""
    from .acceptance import validate_record

    published = candidate_records(FROZEN_POLICY, root=root)
    dependencies = {name: published[name] for name in cfg['dependencies']}
    for name, record in dependencies.items():
        validate_record(name, record, root=root, data_policy=FROZEN_POLICY)
    shards = {path: sha for refs in galleries.values() for *_, path, sha, source in refs}
    for relative, expected in shards.items():
        path = project_path('_features/' + relative, root=root)
        if file_sha256(path) != expected:
            raise ValueError(f'Historical reference shard changed: {relative}')
    return dict(dependencies=dependencies, feature_shards=shards, source_axes={
        pool: digest_rows([row[1:] for row in refs]) for pool, refs in galleries.items()},
        config_sha256=file_sha256(root / CONFIG),
        encoder_config_sha256=file_sha256(root / cfg['encoder_config']))


def reference_logits(root, cfg, galleries, pins):
    """Run the rebuilt cosine classifier on original-order reference rows only."""
    checkpoint, norm = (root / pins['dependencies'][name]['path'] for name in cfg['dependencies'])
    encoder = json.loads((root / cfg['encoder_config']).read_bytes())[cfg['dependencies'][0]]
    recipe = encoder['latent_inference']
    model = build_model(encoder['model'])
    load_checkpoint(model, checkpoint)
    normalization = load_normalization(norm, encoder['model']['input_width'], cfg['device'])
    for pool, refs in galleries.items():
        views = [(game, color) for game, color, *_ in refs]
        with IndexedFeatureBank(cfg['feature_recipe'], views, root / '_features', read_only=True) as bank:
            with torch.backends.cudnn.flags(enabled=True, benchmark=recipe['cudnn_benchmark'],
                                             deterministic=False, allow_tf32=False):
                output = infer_game_models({'source': model}, bank, normalization,
                    batch_size=recipe['batch_size'], device=cfg['device'], mask_mode=encoder['normalization_mask'],
                    progress_desc=f'{pool} reference-only cosine forward')
        shape = cfg['candidates_per_pool'], cfg['reference_games_per_candidate']
        scores = output['source']['game_logits']
        colors = np.array([color for _, color in views]).reshape(shape)
        yield pool, scores.reshape(*shape, scores.shape[-1]), colors
