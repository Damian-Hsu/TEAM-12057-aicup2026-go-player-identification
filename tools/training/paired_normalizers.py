"""Fit paired source mean/std using the original split-local population moments."""
from argparse import ArgumentParser
import hashlib
import io
import json
from pathlib import Path

import numpy as np

from .. import PROJECT_ROOT
from ..modeling.primary_paired_source_bank import PrimaryPairedSourceBank
from .paired_source_axes import DEFAULT
from .portability import project_path

CHUNK = 32768
WIDTH = 768
FIT_RANGES = ((0, 50000), (54000, 100229))


def fit_segments(segments, *, width=WIDTH, chunk_size=CHUNK):
    """Reset block boundaries at each contiguous training range."""
    buffer = np.empty((chunk_size, width), dtype=np.float16)
    total = np.zeros(width, dtype=np.float64)
    squares = total.copy()
    positions = games = 0

    def accumulate(block):
        nonlocal positions
        z = block.astype(np.float64)
        total[:] += z.sum(0)
        squares[:] += np.square(z).sum(0)
        positions += len(z)

    for games_in_range in segments:
        used = 0
        for raw in games_in_range:
            if (raw.dtype != np.float16 or raw.ndim != 2 or raw.shape[1] != width
                    or not len(raw) or not np.isfinite(raw).all()):
                raise ValueError("Paired fit requires finite FP16 raw sequences")
            games += 1
            start = 0
            while start < len(raw):
                count = min(chunk_size - used, len(raw) - start)
                buffer[used:used + count] = raw[start:start + count]
                used += count
                start += count
                if used == chunk_size:
                    accumulate(buffer)
                    used = 0
        if used:
            accumulate(buffer[:used])
    if not positions:
        raise ValueError("Paired fit requires source training positions")
    mean = total / positions
    std = np.sqrt(np.maximum(squares / positions - mean**2, 1e-12))
    return dict(mean=mean.astype(np.float32), std=std.astype(np.float32)), dict(games=games, positions=positions)



def training_shards(profile, axes, rows):
    slot = {"3k": 0, "9d": 1}[profile]
    return {rows[row][slot][2]: rows[row][slot][3] for row in axes["train_indices"]}

def fit_primary(profile, config=DEFAULT, *, root=PROJECT_ROOT):
    """Refit from the explicit frozen library without loading archived parameters."""
    root = Path(root).resolve()
    settings = json.loads(project_path(config, root=root).read_bytes())["normalization"]
    with PrimaryPairedSourceBank(config, root=root) as bank:
        train = np.concatenate([np.arange(lo, hi) for lo, hi in FIT_RANGES])
        np.testing.assert_array_equal(train, bank.axes["train_indices"])
        bounds = bank.axes["bounds"]

        def read_range(low, high):
            for start in range(low, high, 256):
                stop = min(start + 256, high)
                yield from bank.read(profile, np.arange(start, stop))
                if stop == high or stop // 8192 != start // 8192:
                    print(f"Paired {profile} fit read up to physical row {stop:,}", flush=True)

        values, counts = fit_segments(read_range(*limits) for limits in FIT_RANGES)
        if counts != dict(games=len(train), positions=int(sum(bounds[hi]-bounds[lo] for lo, hi in FIT_RANGES))):
            raise ValueError("Paired fit did not consume the complete training ranges")
        shards = training_shards(profile, bank.axes, bank.rows)
        reached = {path: digest for path, (digest, _) in bank.verified.items()}
        if reached != shards:
            raise ValueError("Paired fit did not verify exactly the training shards")
        receipt = dict(passed=True, profile=profile, counts=counts, source=bank.audit, training_shards=shards,
            fit_view_ranges=[list(pair) for pair in FIT_RANGES],
            fit_position_ranges=[[int(bounds[lo]), int(bounds[hi])] for lo, hi in FIT_RANGES],
            chunk_positions=CHUNK, input_precision="float16", accumulation_precision="float64",
            variance_floor=1e-12, normalization_precision="float32",
            original_producer_sha256=settings["original_producer_sha256"],
            original_fit_receipt_sha256=settings["original_fit_receipt_sha256"],
            original_output_sha256=settings["comparison_output_sha256"][profile],
            verified_shards=len(bank.verified), historical_statistics_read=False,
            historical_features_read=True, acceptance_eligible=False, gpu=False)
    return values, receipt


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("3k", "9d"), required=True)
    parser.add_argument("--audit-output", required=True)
    args = parser.parse_args()
    output = project_path(args.audit_output, root=PROJECT_ROOT, must_exist=False)
    output.relative_to(PROJECT_ROOT / "_features/audits")
    if output.exists():
        raise FileExistsError(output)
    arrays, receipt = fit_primary(args.profile)
    stream = io.BytesIO()
    np.savez(stream, **arrays)
    result = hashlib.sha256(stream.getbuffer()).hexdigest()
    receipt.update(output_sha256=result, original_output_sha256_equal=result == receipt["original_output_sha256"])
    output.mkdir(parents=True, exist_ok=False)
    with (output / "normalization.npz").open("xb") as handle:
        handle.write(stream.getbuffer())
    with (output / "receipt.json").open("x", encoding="utf8") as handle:
        handle.write(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
