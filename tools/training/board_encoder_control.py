"""Rebuild the original board encoder's internal gallery control from source features."""

from contextlib import closing
import hashlib
import json
import os
from pathlib import Path

from filelock import FileLock
import numpy as np
import pandas as pd
import torch

from .. import PROJECT_ROOT
from ..features.extract import FeatureReader
from ..features.game_aggregates import WIDTHS
from ..features.index import file_sha256
from ..features.register_archive import ro
from ..modeling.bayesian import behavior, color_plda, lda, local_shapes, method, repertoire
from ..modeling.frozen_game_aggregate_bank import FrozenGameAggregateBank, POLICY
from ..modeling.statistical_components import MetricNet, dense_features
from ..storage import require_capacity
from . import metric_encoder_math
from .metric_encoder_data import MetricSourceBank
from .portability import checked_record
from .source_subspaces import TrainingRows

RECIPE = 'historical_teacher_board_internal_game_aggregates'
ROSTERS = {
    'games': dict(path='_features/recovery/rosters/source_validation_internal/games.parquet',
                  sha256='fc4464b60c5c7e0c6eb6ea893a42478c2edd72f948c1eb9e64e3c11b5ad71538'),
    'questions': dict(path='_features/recovery/rosters/source_validation_internal/questions.parquet',
                      sha256='8dd0cae3765678151af6b5759ba272f4c1acc911a9712a199c6e2237a41d1e49'),
}
CATALOG = dict(path='_features/recovery/rosters/raw_catalog/catalog.parquet',
               sha256='bc641387666f8cc74c5b6211ed0835a26484a2f2c977efa6c4a1ce2415e08a1f')
VALUES_SHA = {
    'EL_all': 'f207e106749d22e037243a014e53476d1f2574410cc6c615bffd8dc512246981',
    'M_all': 'b10777bb27424e90b67c3bde78cffce5c813cac4208a497dbce2d38904f6d015',
    'MS': 'a6e6f2fe6796921d020ada79a2e3555d277b6b669e7b7b88c806b45e3d7055ab',
}


def gallery(*, root=PROJECT_ROOT):
    """Load the independently regenerated internal games and original ordered role axes."""
    games, questions = [pd.read_parquet(checked_record(r, root=root)) for r in ROSTERS.values()]
    by_row = pd.Series(np.arange(len(games)), index=games.row_id)
    candidates = games[games.use.eq('candidate')].sort_values(['player_id', 'slot'])
    ids = np.array(sorted(candidates.player_id.unique()))
    refs = by_row.loc[candidates.row_id].to_numpy(copy=True).reshape(600, 10)
    queries = [by_row.loc[json.loads(rows)].to_numpy(copy=True) for rows in questions.row_ids]
    width = max(questions.num_games)
    padded = np.array([np.pad(x, (0, width - len(x)), constant_values=-1) for x in queries])
    return games, questions, dict(candidates=ids, question_ids=questions.question_id.to_numpy(str),
        num_games=questions.num_games.to_numpy(), reference_rows=refs, question_game_rows=padded,
        game_color=games.color.to_numpy(str)), queries


def source_roster(games, questions, *, root=PROJECT_ROOT):
    """Project canonical training source keys onto the isolated internal validation roles."""
    source = pd.read_parquet(checked_record(CATALOG, root=root),
                             columns=['row_id', 'rank', 'game_id'])
    joined = games[['row_id', 'player_id', 'color']].merge(source, on='row_id', validate='one_to_one')
    projection = {}
    for q in questions.itertuples(index=False):
        projection.update((k, (q.question_id, slot)) for slot, k in enumerate(json.loads(q.row_ids)))
    by_row = joined.set_index('row_id')
    return [dict(pool='internal', role='reference' if g.use == 'candidate' else 'query',
                 set_id=g.player_id if g.use == 'candidate' else projection[g.row_id][0],
                 slot=int(g.slot) if g.use == 'candidate' else projection[g.row_id][1],
                 training_item=by_row.at[g.row_id, 'rank'] + ':' + by_row.at[g.row_id, 'game_id'],
                 color=g.color, player_id=g.player_id) for g in games.itertuples(index=False)]


def read_features(roster, *, root=PROJECT_ROOT):
    """Read and verify the complete ordered FP32 Teacher aggregates from the main index."""
    features = root / '_features'
    with closing(ro(features / 'index.sqlite')) as db:
        members = {(r['role'], r['item_id'], r['slot']): (r['game_id'], r['color'])
                   for r in db.execute("SELECT * FROM memberships WHERE dataset='validate' AND pool='internal'")}
        views = [members[(r['role'], r['set_id'], r['slot'])] for r in roster]
        recipe = db.execute('SELECT extractor_id FROM extractors WHERE name=?', (RECIPE,)).fetchone()
        for shard in db.execute('SELECT path,sha256 FROM shards WHERE extractor_id=?', (recipe['extractor_id'],)):
            path = features / shard['path']
            path.resolve().relative_to(features / 'katago_teacher' / 'validation' / 'internal')
            if file_sha256(path) != shard['sha256']:
                raise ValueError('Indexed internal Teacher aggregate SHA differs')
    bank = {k: np.empty((len(views), d), np.float32) for k, d in WIDTHS.items()}
    with closing(FeatureReader(RECIPE, features, read_only=True, mmap_stored=True)) as reader:
        for start in range(0, len(views), 300):
            values = reader.get(views[start:start + 300], blocks=list(WIDTHS))
            for key, array in bank.items():
                array[start:start + len(values)] = np.concatenate([row[key] for row in values])
    if {k: hashlib.sha256(x.tobytes()).hexdigest() for k, x in bank.items()} != VALUES_SHA:
        raise ValueError('Reader output differs from original ordered internal Teacher features')
    return bank


def teacher_scores(bank, train, labels, axes, queries):
    """Refit the original plain and color-conditioned Teacher projections on source and reference rows."""
    refs = axes['reference_rows']
    ci = refs.ravel()
    white = axes['game_color'] == 'W'
    cw = white[refs]
    qw = [white[ix] for ix in queries]
    plain = np.zeros((len(queries), len(refs)))
    colored = np.zeros_like(plain)
    for name, (weight, scale) in method.SYSTEMS_ALLMOVES.items():
        x, xt = bank[name], train.matrix(name)
        mu, sd = lda.column_stats(xt)
        sw, sb = lda.scatter_parts([(xt, labels), (x[ci], np.repeat(axes['candidates'], 10))], mu, sd)
        w, lam = lda.fit(sw, sb, 128)
        # The baseline projects candidate and query matrices separately.
        reference_projection = ((x[ci].astype(np.float64) - mu) / sd) @ w
        query_projection = [((x[ix].astype(np.float64) - mu) / sd) @ w for ix in queries]
        plain += weight * method.zscore(lda.plda_scores(reference_projection.reshape(600, 10, -1).mean(1), 10,
            np.stack([value.mean(0) for value in query_projection]), axes['num_games'].astype(float), lam * scale))
        projected = ((x.astype(np.float64) - mu) / sd) @ w
        candidates = projected[refs]
        query = [projected[ix] for ix in queries]
        shift = color_plda.white_shift(candidates, cw)
        colored += weight * method.zscore(color_plda.scores(candidates - cw[..., None] * shift, cw,
            [v - wq[:, None] * shift for v, wq in zip(query, qw)], qw, lam * scale, .99))
    return plain, colored


def orientation_scores(axes, sgfs, queries):
    """Score the original D4 orientation classes in the recorded reduction order."""
    orientation = np.array([repertoire.orientation_class(sgf, color) for sgf, color in sgfs])
    white = (axes['game_color'] == 'W').astype(int)
    refs = axes['reference_rows'].ravel()
    counts = np.zeros((len(axes['candidates']), 2, 8))
    np.add.at(counts, (np.repeat(np.arange(len(counts)), 10), white[refs], orientation[refs]), 1)
    background = counts.sum(0) + 1e-3
    background /= background.sum(1, keepdims=True)
    total = counts.sum(2, keepdims=True)
    ratio = np.where(total > 0, np.log((counts + background) / (total + 1.)) - np.log(background), 0.)
    return method.zscore(np.stack([ratio[:, white[ix], orientation[ix]].sum(1) for ix in queries]))


def combine(base, teacher, opening, geometric, neural, shape, orientation):
    """Apply the original sequence of baseline, color, shape and orientation updates."""
    shared = (base + 1.2 * opening) + geometric + 2 * neural
    colored = shared - base + teacher
    return (colored + shape) + orientation


def _replayed_statistic(record, values, axes, queries, root, *, colored):
    receipt = json.loads((root / record['receipt']).read_bytes())
    manifest = checked_record({'path': receipt['source_manifest'], 'sha256': receipt['source_manifest_sha256']}, root=root)
    files = json.loads(manifest.read_bytes())['files']
    with np.load(checked_record(files['layout.npz'], root=root, base=manifest.parent), allow_pickle=False) as layout:
        training = layout['training']
        labels = layout['labels'][training]
    matrix = np.load(checked_record(files['values.npy'], root=root, base=manifest.parent), mmap_mode='r', allow_pickle=False)
    xt = TrainingRows(matrix, training)
    refs = axes['reference_rows']
    mu, sd = lda.column_stats(xt)
    sw, sb = lda.scatter_parts([(xt, labels), (values[refs.ravel()], np.repeat(axes['candidates'], 10))], mu, sd)
    w, lam = lda.fit(sw, sb, 128)
    projected = ((values.astype(np.float64) - mu) / sd) @ w
    candidates = projected[refs]
    targets = [projected[ix] for ix in queries]
    if not colored:
        return method.zscore(lda.plda_scores(candidates.mean(1), 10, np.stack([x.mean(0) for x in targets]),
                                             axes['num_games'].astype(float), lam * .12))
    white = axes['game_color'] == 'W'
    cw, qw = white[refs], [white[ix] for ix in queries]
    shift = color_plda.white_shift(candidates, cw)
    return method.zscore(color_plda.scores(candidates - cw[..., None] * shift, cw,
        [x - wq[:, None] * shift for x, wq in zip(targets, qw)], qw, lam * .12, .99))


@torch.inference_mode()
def mean_scores(values, colors, refs, queries, model_state):
    """Apply the newly rebuilt color-conditional source metric to sampled means."""
    model = MetricNet(model_state['mu'].numpy(), model_state['sd'].numpy())
    model.load_state_dict(model_state)
    model.eval()
    x = torch.from_numpy(values[:, :768].copy())
    color = torch.from_numpy((colors == 'W').astype(np.int64))
    e = torch.cat([model(x[i:i + 1024], color[i:i + 1024]) for i in range(0, len(x), 1024)])
    candidates = torch.nn.functional.normalize(e[refs].mean(1), dim=1)
    query = torch.nn.functional.normalize(torch.stack([e[ix].mean(0) for ix in queries]), dim=1)
    return method.zscore((query @ candidates.T).numpy())


def fit_original_mean(*, root=PROJECT_ROOT):
    """Refit the fixed 400-step CPU metric used to select board encoder checkpoints."""
    settings = root / 'models/training/source_mean_encoder.json'
    recipe = json.loads(settings.read_bytes())['training']
    torch.set_num_threads(recipe['cpu_threads'])
    with MetricSourceBank(settings, root=root) as bank:
        bank.audit()
        values = bank.load()
        mu, sd = lda.column_stats(values)
        x = torch.from_numpy(values)
        colors = torch.from_numpy(bank.frame.color.eq('W').to_numpy(dtype=np.int64))
        groups = [(g.index[g.color.eq('B')].to_numpy(), g.index[g.color.eq('W')].to_numpy())
                  for _, g in bank.frame.groupby('player_id', sort=True)]
        model, optimizer, scheduler, rng = metric_encoder_math.initialize(mu, sd,
            model_seed=recipe['model_seed'], data_seed=recipe['data_seed'], horizon=recipe['schedule_horizon'])
        for _ in range(recipe['max_steps']):
            metric_encoder_math.step(model, optimizer, scheduler, rng, x, colors, groups,
                                     bank.black_counts, bank.query_colors, size=recipe['ways'])
    return model.state_dict()


def score(*, root=PROJECT_ROOT):
    """Recompute each control component with newly rebuilt assets and the internal feature library."""
    from .acceptance import validate_record
    from .asset_registries import candidate_records

    root = Path(root).resolve()
    games, questions, axes, queries = gallery(root=root)
    roster = source_roster(games, questions, root=root)
    bank = read_features(roster, root=root)
    records = candidate_records(POLICY, root=root)
    names = ('source_subspace_geometric_behavior', 'source_subspace_local_shapes',
             'local_shape3_vocabulary', 'local_shape5_vocabulary')
    paths = {name: root / records[name]['path'] for name in names}
    for name in names:
        validate_record(name, records[name], root=root, data_policy=POLICY)
    with FrozenGameAggregateBank('_features/recovery/historical_game_aggregate_import/inputs/standard/intake.json',
                                 root=root, data_policy=POLICY) as training:
        training.audit()
        labels = training.frame.player_id.to_numpy()
        if np.intersect1d(labels, axes['candidates']).size:
            raise ValueError('Internal gallery candidates overlap Teacher source-fit players')
        base, teacher = teacher_scores(bank, training, labels, axes, queries)
    sgfs = list(zip(games.sgf_content, games.color))
    support_sgf = [[sgfs[i] for i in row] for row in axes['reference_rows']]
    query_sgf = [[sgfs[i] for i in row] for row in queries]
    opening = repertoire.combined_scores(support_sgf, query_sgf)
    orientation = orientation_scores(axes, sgfs, queries)
    geometry = np.stack([behavior.game_features(sgf, color) for sgf, color in sgfs])
    geometric = _replayed_statistic(records['source_subspace_geometric_behavior'], geometry, axes, queries, root, colored=False)
    tokens = [local_shapes.game_tokens(sgf, color) for sgf, color in sgfs]
    shapes = np.concatenate([dense_features([row[i] for row in tokens], np.load(paths[f'local_shape{n}_vocabulary']))
                             for i, n in enumerate((3, 5))], axis=1)
    shape = _replayed_statistic(records['source_subspace_local_shapes'], shapes, axes, queries, root, colored=True)
    neural = mean_scores(bank['MS'], axes['game_color'], axes['reference_rows'], queries, fit_original_mean(root=root))
    control = combine(base, teacher, opening, geometric, neural, shape, orientation)
    return dict(question_ids=axes['question_ids'], candidates=axes['candidates'], base=base,
                teacher=teacher, opening=opening, orientation=orientation, geometric=geometric, shape=shape,
                neural=neural, control=control)


def publish(*, root=PROJECT_ROOT):
    """Store the newly computed validation control for the board trainer."""
    directory = root / '_features/recovery/board_encoder_control'
    output = directory / 'control.npz'
    if output.exists():
        raise FileExistsError(output)
    require_capacity(directory, 2 * 2**20, reserve_gib=12, margin_gib=.25)
    with FileLock(str(output) + '.lock', timeout=0):
        values = score(root=root)
        with output.with_suffix('.pending').open('xb') as handle:
            np.savez(handle, **{k: values[k] for k in ('question_ids', 'candidates', 'control')})
            handle.flush()
            os.fsync(handle.fileno())
        output.with_suffix('.pending').replace(output)
        contract = dict(path=output.relative_to(root).as_posix(), sha256=file_sha256(output),
            control_sha256=hashlib.sha256(values['control'].tobytes()).hexdigest(),
            rosters=ROSTERS, teacher_recipe=RECIPE, teacher_values_sha256=VALUES_SHA,
            canonical_shape=list(values['control'].shape), source_mean_device='cpu', source_mean_steps=400,
            historical_scores_or_model_loaded=False, code_sha256=file_sha256(Path(__file__)))
        with (directory / 'control_receipt.json').open('x', encoding='utf8') as handle:
            json.dump(contract, handle, indent=2)
    return contract


if __name__ == '__main__':
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    print(json.dumps(publish(), indent=2), flush=True)
