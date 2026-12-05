"""Compare independently generated CSVs; reference outputs are validation inputs only."""
import csv
import hashlib
import json
from pathlib import Path
from .. import DATA_ROOT
from ..inference.submission import COLUMNS, SubmissionLayout


ORIGINAL_SUBMISSION_SHA256 = '4574860126366e957f871ba1ad947ed78f2a056b043d74c30473c868fb410005'


def read(path):
    """Read a six-column UTF-8/BOM-compatible CSV into an ordered qid-to-Top5 dict.

    Require COLUMNS exactly, six fields per row, and unique question IDs; violations
    raise ValueError. This parser alone does not check official coverage/candidates
    or template order. It reads the file without modifying either CSV or metadata.
    """
    with Path(path).open(encoding='utf-8-sig',newline='') as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != COLUMNS:
            raise ValueError(f'Unexpected submission header: {reader.fieldnames}')
        result = {}
        for row in reader:
            if None in row or any(value is None for value in row.values()):
                raise ValueError('Each submission row must contain exactly six columns')
            qid = row['question_id']
            if qid in result:
                raise ValueError(f'Duplicate question: {qid}')
            result[qid] = [row[c] for c in COLUMNS[1:]]
    return result


def compare(actual, reference, *, output=None, data_root=DATA_ROOT, require_template_order=False):
    """Compare two legal submissions by pool and query-game count.

    Args:
        actual: Independently generated CSV.
        reference: Read-only comparison CSV, never a prediction/fitting input here.
        output: Optional JSON report path distinct from both CSV inputs.
        data_root: Official files defining pool candidate sets and query depths.
        require_template_order: Enforce delivery order on the generated CSV before reading the reference.

    Returns:
        Per-group Top-1, ordered Top-5 and set-overlap metrics, differing IDs, both
        SHA256 values, and an exact-comparison ``passed`` flag. That flag requires
        the known original reference SHA, identical bytes, and no different rows.

    Raises ValueError for malformed/illegal CSVs or a report path overlapping an
    input. A mismatch is returned as data rather than raised. Creates the optional
    report's parent directory and writes JSON; neither input CSV is rewritten.
    """
    if output is not None and Path(output).resolve() in {Path(actual).resolve(), Path(reference).resolve()}:
        raise ValueError('Comparison report must be separate from both CSV inputs')
    layout = SubmissionLayout.read(data_root)
    a = read(actual)
    layout.validate(a)
    if require_template_order and list(a) != layout.template:
        raise ValueError('Submission rows must follow the official template order')
    b = read(reference)
    layout.validate(b)
    groups = {}
    for pool, (_, questions) in layout.pools.items():
        for depth in [None, *sorted(set(questions.values()))]:
            qids = [q for q,n in questions.items() if depth is None or n==depth]
            groups[pool+('/all' if depth is None else f'/Q{depth}')] = dict(
                questions=len(qids),
                top1_equal=sum(a[q][0]==b[q][0] for q in qids)/len(qids),
                ordered_top5_equal=sum(a[q]==b[q] for q in qids)/len(qids),
                mean_top5_overlap=sum(len(set(a[q])&set(b[q])) for q in qids)/len(qids),
            )
    different_questions = [q for q in a if a[q] != b[q]]
    actual_sha = hashlib.sha256(Path(actual).read_bytes()).hexdigest()
    reference_sha = hashlib.sha256(Path(reference).read_bytes()).hexdigest()
    result = dict(
        groups=groups,
        different_questions=different_questions,
        ordered_top5_matches=len(a) - len(different_questions),
        questions=len(a),
        csv_sha256=actual_sha,
        reference_csv_sha256=reference_sha,
        csv_sha256_equal=actual_sha == reference_sha,
        reference_is_original=reference_sha == ORIGINAL_SUBMISSION_SHA256,
    )
    result['passed'] = (
        result['reference_is_original'] and result['csv_sha256_equal'] and not different_questions
    )
    if output:
        target=Path(output);target.parent.mkdir(parents=True,exist_ok=True)
        target.write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    return result
