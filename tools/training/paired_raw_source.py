"""Resolve paired CNN training features regenerated from project-contained raw SGF."""
from argparse import ArgumentParser
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .. import PROJECT_ROOT
from ..features.index import file_sha256
from .cnn_normalizer_bank import FreshNormalizerBank, preflight_recipe
from .paired_source_axes import DEFAULT, _npy_sha, ordered_schedule
from .portability import checked_record, project_path

DEFAULT_RECEIPT = "_features/recovery/rosters/deep_sequence_roster/receipt.json"
RECIPES = {"3k": "humansl_3k", "9d": "humansl_9d"}
IDENTITY = ["row", "role", "class_index", "rank", "game_id", "color", "player_id", "training_order"]


def source_frames(receipt=DEFAULT_RECEIPT, *, root=PROJECT_ROOT):
    root = Path(root).resolve()
    path = project_path(receipt, root=root)
    path.relative_to(root / "_features/recovery/rosters")
    proof = json.loads(path.read_bytes())
    if (proof.get("complete") is not True or any(proof.get(key) is not False for key in
            ("historical_roster_used_as_generation_input", "learned_features_read", "historical_weights_read"))):
        raise ValueError("Paired SGF inputs require the independently generated training roster")
    files = {
        name: checked_record(dict(path=name, sha256=proof["outputs"][name]["sha256"]),
                             root=root, base=path.parent)
        for name in ("roster.parquet", "source_rows.parquet")
    }
    roster, source = (pd.read_parquet(files[name]) for name in ("roster.parquet", "source_rows.parquet"))
    if (len(roster) != 100229 or not roster[IDENTITY].equals(source[IDENTITY])
            or not np.array_equal(roster.row, np.arange(len(roster)))
            or not np.array_equal(roster.sgf_sha256, source.sgf_sha256_v11)
            or source.duplicated(["source_file", "source_row", "color"]).any()
            or not roster.role.isin(["train", "holdout"]).all()):
        raise ValueError("Paired fresh roster identities or physical source order differ")
    turns = [np.asarray(value, dtype="<i4") for value in roster.turns]
    counts = np.array([len(value) for value in turns], dtype=np.int64)
    if np.any(counts <= 0):
        raise ValueError("Paired SGFs require nonempty own-turn sequences")
    axes = dict(bounds=np.r_[0, counts.cumsum()], labels=roster.class_index.to_numpy(),
                train_indices=np.flatnonzero(roster.role.eq("train")),
                holdout_indices=np.flatnonzero(roster.role.eq("holdout")))
    settings = json.loads(project_path(DEFAULT, root=root).read_bytes())
    hashes = {key: _npy_sha(value) for key, value in axes.items()}
    if hashes != settings["original_axes_sha256"]:
        raise ValueError("Paired fresh roster axes differ from the verified training layout")
    recipe = settings["schedule"]
    schedule = ordered_schedule(axes["train_indices"], seed=recipe["seed"], epochs=recipe["epochs"], batch=recipe["batch"])
    if _npy_sha(schedule) != recipe["sha256"]:
        raise ValueError("Paired fresh schedule differs")
    axes["schedule"] = schedule
    frame = source[["source_file", "source_row", "color", "sgf_sha256", "sgf_sha256_v11"]].copy()
    frame["fit_order"] = roster.row
    frame["n_positions"] = counts
    frame["turns_sha256"] = [hashlib.sha256(value.tobytes()).hexdigest() for value in turns]
    summary = dict(roster_receipt=dict(path=path.relative_to(root).as_posix(), sha256=file_sha256(path)),
                   axes_sha256=hashes, schedule_sha256=recipe["sha256"])
    return axes, frame, summary


def _report(provenance, coverage):
    return dict(ready=all(value["ready"] for value in coverage.values()),
                policy="raw_sgf_project", roster=provenance, profiles=coverage)


def plan_source(receipt=DEFAULT_RECEIPT, *, profiles=("3k", "9d"), root=PROJECT_ROOT):
    axes, frame, provenance = source_frames(receipt, root=root)
    coverage = {profile: preflight_recipe(frame, RECIPES[profile], "float16", root=root)
                for profile in profiles}
    return axes, _report(provenance, coverage)


def preflight(receipt=DEFAULT_RECEIPT, *, root=PROJECT_ROOT):
    return plan_source(receipt, root=root)[1]


class RawSGFPairedSourceBank:
    """Expose the same physical layout with independently extracted values only."""

    def __init__(self, receipt=DEFAULT_RECEIPT, *, profiles=("3k", "9d"), root=PROJECT_ROOT):
        self.axes, frame, self.provenance = source_frames(receipt, root=root)
        self._stack = ExitStack()
        try:
            self.readers = {profile: self._stack.enter_context(
                FreshNormalizerBank.from_recipe(frame, RECIPES[profile], "float16", root=root))
                for profile in profiles}
        except BaseException:
            self._stack.close()
            raise

    def read(self, profile, rows):
        return [self.readers[profile].read_game(row) for row in rows]

    @property
    def audit(self):
        return _report(self.provenance, {key: reader.summary for key, reader in self.readers.items()})

    def pack(self, rows, arm, normalizers):
        from ..modeling.paired_cnn import pack_raw_batch

        if arm not in ("3k3k", "3k9d"):
            raise ValueError("Expected paired 3k3k or 3k9d arm")
        first = self.read("3k", rows)
        if arm == "3k3k":
            return pack_raw_batch(first, normalizers["3k"])
        return pack_raw_batch(first, normalizers["3k"], nine_d=self.read("9d", rows), norm9=normalizers["9d"])

    def fit_evidence(self, profile):
        source = self.readers[profile]
        indices = self.axes["train_indices"]
        shard_ids = sorted({source.rows[row][5] for row in indices})
        return dict(roster=self.provenance, fresh_features=source.summary,
                    training_shards=[dict(shard=shard, path=source.shards[shard][0],
                        sha256=source.shards[shard][1], receipt_sha256=source.shards[shard][2])
                        for shard in shard_ids])

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self._stack.close()



def fit_raw_normalizer(profile, receipt=DEFAULT_RECEIPT, *, root=PROJECT_ROOT):
    from .paired_normalizers import FIT_RANGES, fit_segments

    with RawSGFPairedSourceBank(receipt, profiles=(profile,), root=root) as bank:
        indices = np.concatenate([np.arange(start, stop) for start, stop in FIT_RANGES])
        np.testing.assert_array_equal(indices, bank.axes["train_indices"])

        def segment(start, stop):
            for row in range(start, stop):
                yield bank.readers[profile].read_game(row)

        arrays, counts = fit_segments(segment(start, stop) for start, stop in FIT_RANGES)
        bounds = bank.axes["bounds"]
        if counts != dict(games=len(indices), positions=int(sum(bounds[hi]-bounds[lo] for lo, hi in FIT_RANGES))):
            raise ValueError("Fresh paired normalization did not consume the complete training ranges")
        return arrays, dict(counts=counts, data_origin="raw_sgf_project", profile=profile,
                            **bank.fit_evidence(profile))

def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--roster-receipt", default=DEFAULT_RECEIPT)
    args = parser.parse_args()
    print(json.dumps(preflight(args.roster_receipt), indent=2))


if __name__ == "__main__":
    main()
