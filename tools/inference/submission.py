"""Write all official rankings in template order and validate candidate identities."""
import csv
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from .. import DATA_ROOT, SUBMISSIONS_DIR
from ..preprocessing.official import read_template, official_members, OFFICIAL_POOLS

COLUMNS = ['question_id', 'top_1', 'top_2', 'top_3', 'top_4', 'top_5']


def ranking_indices(scores, top5=None):
    """Return candidate-column indices while preserving an existing constrained Top-5.

    ``scores`` is a finite (n_questions, n_candidates) matrix with at least five
    candidates. If supplied, ``top5`` must be an integer (n_questions, 5) array of
    distinct, in-range indices and is returned without sorting. Otherwise use a
    stable descending argsort of scores. Invalid shape/values raise ValueError;
    this function neither changes scores nor applies the ensemble's capacity rule.
    """
    scores=np.asarray(scores)
    if scores.ndim!=2 or scores.shape[1]<5 or not np.isfinite(scores).all():
        raise ValueError('Expected a finite complete score matrix')
    if top5 is None:return np.argsort(-scores,axis=1,kind='stable')[:,:5]
    top5=np.asarray(top5)
    if top5.shape!=(len(scores),5) or top5.dtype.kind not in 'iu':
        raise ValueError('Constrained Top-5 must be an integer query-by-five array')
    if np.any(top5<0) or np.any(top5>=scores.shape[1]) or any(len(set(row))!=5 for row in top5):
        raise ValueError('Invalid or repeated constrained candidate indices')
    return top5


def official_axes(data_root=DATA_ROOT):
    """Return each official pool's candidate-ID set and question-to-game-count mapping."""
    result = {}
    for pool in OFFICIAL_POOLS:
        candidates, questions = set(), {}
        for r in official_members(Path(data_root), pool):
            if r.role == 'reference':
                candidates.add(r.player_id)
            else:
                questions[r.item_id] = questions.get(r.item_id, 0)+1
        result[pool] = (candidates, questions)
    return result


@dataclass
class SubmissionLayout:
    """Keep the template and pool membership axes for one validation or write operation."""

    template: list[str]
    pools: dict[str, tuple[set[str], dict[str, int]]]

    @classmethod
    def read(cls, data_root):
        """Read the official files once, including their SGF slot checks."""
        return cls(read_template(Path(data_root)), official_axes(data_root))

    def validate(self, rankings):
        """Require one five-player ranking for every official question in its own pool."""
        if len(self.template) != 1600 or set(rankings) != set(self.template):
            raise ValueError('Rankings must cover exactly the 1,600 official template questions')
        for pool, (candidates, questions) in self.pools.items():
            for qid in questions:
                row = list(rankings[qid])
                choices = set(row)
                if len(row) != 5 or len(choices) != 5 or not choices <= candidates:
                    raise ValueError(f'Invalid Top-5 candidates: {pool}/{qid}')
        return self.template


def validate_rankings(rankings, data_root=DATA_ROOT):
    """Check complete official coverage and five legal, distinct choices per question.

    ``rankings`` maps question IDs to five candidate IDs. ``data_root`` supplies the
    1,600-question template and pool membership files. Return the template's ordered
    IDs. Missing/extra questions, invalid candidate IDs, or repeated choices raise
    ValueError. Mapping iteration order is not checked here; the writer imposes
    template order and delivery.verify_submission checks the resulting CSV order.
    """
    return SubmissionLayout.read(data_root).validate(rankings)


def write(rankings, output=SUBMISSIONS_DIR/'submission.csv', data_root=DATA_ROOT):
    """Create a new six-column CSV in official template order and return its path.

    Validate all rankings before creating parents or opening output with exclusive
    creation. ``output`` defaults to _submissions/submission.csv; existing output
    raises FileExistsError. UTF-8 text uses LF line endings and no index column.
    No existing CSV is overwritten and the rankings are not recalibrated.
    """
    return _write_ordered(rankings, output, validate_rankings(rankings, data_root))


def _write_ordered(rankings, output, template):
    """Write validated rankings in template order to a new UTF-8 file."""
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf8', newline='') as handle:
        writer = csv.writer(handle,lineterminator='\n')
        writer.writerow(COLUMNS)
        writer.writerows([qid, *rankings[qid]] for qid in template)
    return output


def from_scores(score_files, output=SUBMISSIONS_DIR/'submission.csv', data_root=DATA_ROOT):
    """Write rankings from four pool-local score archives using their explicit IDs.

    ``score_files`` maps every official pool to an NPZ with ``scores`` (Q, C),
    ``candidates`` (C,), and ``question_ids`` (Q,). Optional ``top5`` (Q, 5) carries
    the already constrained ranking and takes precedence over raw score sorting.
    Arrays must be finite, their axes unique and exactly equal to that pool's IDs.

    Return the new CSV path from write. Invalid matrices, cross-pool axes, repeated
    questions, or missing pools raise ValueError; existing output is not replaced.
    The only output is the CSV and its parent directory, not a new score bank.
    """
    rankings = {}
    if set(score_files) != set(OFFICIAL_POOLS):
        raise ValueError('Provide final score files for all four official pools')
    layout = SubmissionLayout.read(data_root)
    for pool, path in score_files.items():
        with np.load(path, allow_pickle=False) as arrays:
            scores, ids, qids = arrays['scores'], arrays['candidates'].astype(str), arrays['question_ids'].astype(str)
            if scores.shape != (len(qids),len(ids)):
                raise ValueError(f'Invalid score matrix for {pool}')
            if len(set(ids)) != len(ids) or len(set(qids)) != len(qids):
                raise ValueError(f'Duplicate axes for {pool}')
            candidates, questions = layout.pools[pool]
            if set(ids) != candidates or set(qids) != set(questions):
                raise ValueError(f'Candidate/question axes cross pool boundaries: {pool}')
            ordered=ranking_indices(scores,arrays['top5'] if 'top5' in arrays.files else None)
            for qid, order in zip(qids,ordered):
                if qid in rankings:
                    raise ValueError(f'Duplicate question: {qid}')
                rankings[qid] = ids[order].tolist()
    return _write_ordered(rankings, output, layout.validate(rankings))
