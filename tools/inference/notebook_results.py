"""Read worked examples from one inference run for the submission notebook."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..modeling.temporal_cnn import file_sha256
from ..validate.submission import read


def completed_release(root):
    """Locate the reviewed run and verify its CSV against the comparison receipt.

    Return the primary library, inference run and submission paths. This optional
    reading mode never constructs a pipeline or writes to the completed run.
    """
    root = Path(root)
    library = root / '_features'
    manifest = json.loads((root / '_submissions/reviewed_run.json').read_bytes())
    run = library / manifest['inference_directory']
    output = root / manifest['submission']
    receipt = json.loads(output.with_suffix('.comparison.json').read_bytes())
    if not receipt['passed'] or file_sha256(output) != receipt['csv_sha256']:
        raise ValueError('Completed submission does not match its release receipt')
    return library, run, output


def score_example(path, columns, question_id=None, count=3):
    """Show one question's leading candidates under the first named score.

    Read a single pool NPZ with explicit question/candidate axes. All requested
    columns are question-by-candidate matrices in that artifact. Showing the same
    candidate IDs across columns makes intermediate scores comparable within a row.
    """
    with np.load(path, allow_pickle=False) as saved:
        questions = saved['question_ids'].astype(str)
        candidates = saved['candidates'].astype(str)
        row = 0 if question_id is None else questions.tolist().index(question_id)
        values = {key: saved[key][row] for key in columns}
        order = np.argsort(-values[columns[0]], kind='stable')[:count]
        return pd.DataFrame({'題號': questions[row], '候選棋手': candidates[order],
                             **{key: column[order] for key, column in values.items()}})


def enrolled_question(run_dir, axes, question_id):
    """Apply the balanced CNN's fitted reference head to one query group.

    Use the current pool's game keys and colors to select the individual games
    from its 2,000-class logits. Return a small table for the leading three
    candidates, plus the discrepancy from the run's saved raw question scores.
    Matrix multiplication for a single group can round differently from the
    full query batch. This illustration does not fit, rank or write a submission.
    """
    from ..features.shard_arrays import read_arrays
    from ..modeling.reference_classifier import score_games_with_head

    root = Path(run_dir)
    name = 'temporal_balanced2000'
    games = read_arrays(root / f'{name}.npz', mmap_stored=True)
    q = axes['question_ids'].tolist().index(question_id)
    rows = axes['question_game_rows'][q, :axes['num_games'][q]]
    np.testing.assert_array_equal(games['game_keys'][rows], axes['game_keys'][rows])
    np.testing.assert_array_equal(games['game_color'][rows], axes['game_color'][rows])
    with np.load(root / f'{name}_reference_head.npz', allow_pickle=False) as head:
        candidates = head['candidates']
        np.testing.assert_array_equal(candidates, axes['candidates'])
        np.testing.assert_array_equal(head['reference_rows'], axes['reference_rows'])
        scores = score_games_with_head(games['game_logits'][rows], games['game_color'][rows], head)
    with np.load(root / f'{name}_scores.npz', allow_pickle=False) as stored:
        np.testing.assert_array_equal(stored['candidates'], candidates)
        reference = stored['raw_scores'][stored['question_ids'].tolist().index(question_id)]
    cols = np.argsort(-reference, kind='stable')[:3]
    frame = pd.DataFrame(scores[:, cols], columns=candidates[cols], index=axes['game_keys'][rows])
    mean = scores.mean(axis=0, dtype=np.float64)
    frame.loc['本題各盤均值'] = mean[cols]
    frame.loc['正式批次的本題分數'] = reference[cols]
    return frame.rename_axis('棋局鍵').reset_index(), float(np.max(np.abs(mean - reference)))


def changed_ranks(output, reference, different_questions):
    """Show each changed rank by question ID after the two CSVs have been compared."""
    actual, original = read(output), read(reference)
    fields = ['題號', '名次', '原提交', '本次結果']
    return pd.DataFrame([
        (qid, i, old, new)
        for qid in different_questions
        for i, (old, new) in enumerate(zip(original[qid], actual[qid], strict=True), 1)
        if old != new
    ], columns=fields)


def score_differences(run_dir, changes):
    """Look up both candidates in this run after comparing two submission CSVs.

    For each changed rank returned by changed_ranks, join on question and
    candidate IDs within the owning pool. Report both current ensemble scores
    and their signed difference, all taken from the same run.
    """
    from ..preprocessing.official import OFFICIAL_POOLS

    records = []
    for pool in OFFICIAL_POOLS:
        subset = changes[changes['題號'].str.startswith(pool + '_q_')]
        if subset.empty:
            continue
        with np.load(Path(run_dir) / pool / 'final_scores.npz', allow_pickle=False) as final:
            row = {str(name): i for i, name in enumerate(final['question_ids'])}
            col = {str(name): i for i, name in enumerate(final['candidates'])}
            scores = final['scores']
            for question, rank, old_id, new_id in subset.itertuples(index=False, name=None):
                previous = float(scores[row[question], col[old_id]])
                current = float(scores[row[question], col[new_id]])
                records.append({'題號': question, '名次': rank, '原提交候選': old_id,
                                '其本輪分數': previous, '本輪候選': new_id, '本輪候選分數': current,
                                '分差（本輪候選 − 原提交候選）': current - previous})
    return pd.DataFrame(records)
