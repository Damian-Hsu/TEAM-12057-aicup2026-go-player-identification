"""Download and prepare the official AI CUP Go training dataset (v1.1)."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path, PurePosixPath
import shutil
import tarfile
import tempfile
import urllib.request

ARCHIVE_NAME = "aicup2026_go_training_v1.1.tar.xz"
DOWNLOAD_URL = (
    "https://github.com/AILAB-NDHU/aicup2026-go-dataset/"
    f"releases/download/v1.1/{ARCHIVE_NAME}"
)
ARCHIVE_SHA256 = "e0880a3e8723f776e931ecce7fbc09eace9a0dd42b18a1d8ebac4a1628d2395e"
TRAINING_FILES = {f"train_{rank}.csv" for rank in ("D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D")}
BLOCK_SIZE = 1024 * 1024


def _download_file(url: str, output_path: Path) -> None:
    print(f"Downloading {url}", flush=True)
    with urllib.request.urlopen(url, timeout=60) as response, output_path.open("xb") as output:
        total = int(response.headers.get("Content-Length") or 0)
        downloaded = 0
        while block := response.read(BLOCK_SIZE):
            output.write(block)
            downloaded += len(block)
            if total:
                print(f"\rDownloading: {downloaded / total:.1%}", end="", flush=True)
        print()


def _verify_archive(archive_path: Path) -> None:
    with archive_path.open("rb") as archive:
        actual = hashlib.file_digest(archive, "sha256").hexdigest()
    if actual != ARCHIVE_SHA256:
        raise ValueError(f"v1.1 SHA-256 mismatch: expected {ARCHIVE_SHA256}, got {actual}")


def _extract_archive(archive_path: Path, output_dir: Path) -> None:
    """Extract only the ten expected regular training CSV files."""
    output_dir.mkdir()
    seen = set()
    archive_root = None
    with tarfile.open(archive_path, mode="r|xz") as tar:
        for member in tar:
            name = PurePosixPath(member.name)
            if name.name not in TRAINING_FILES or name.parent.name != "training":
                continue
            if (not member.isfile() or name.is_absolute() or ".." in name.parts
                    or "\\" in member.name or ":" in member.name):
                raise ValueError(f"Invalid training member: {member.name}")
            if name.name in seen or (archive_root is not None and archive_root != name.parent):
                raise ValueError(f"Ambiguous training member: {member.name}")
            archive_root = name.parent
            payload = tar.extractfile(member)
            if payload is None:
                raise ValueError(f"Cannot read training member: {member.name}")
            with payload, (output_dir / name.name).open("xb") as output:
                shutil.copyfileobj(payload, output, BLOCK_SIZE)
            if (output_dir / name.name).stat().st_size != member.size:
                raise ValueError(f"Incomplete training member: {member.name}")
            seen.add(name.name)
    if seen != TRAINING_FILES:
        raise ValueError(f"Missing training files: {', '.join(sorted(TRAINING_FILES - seen))}")


def download_dataset(project_root: str | Path | None = None, *, archive: str | Path | None = None) -> Path:
    """Install the SHA-verified official v1.1 training CSVs and return _training.

    ``project_root`` defaults to this repository. ``archive`` can name a local
    official archive; None downloads the pinned URL into a temporary directory.
    The archive and expected member files are verified before atomic publication.
    An existing destination or symlink raises FileExistsError; archive/network/file
    errors propagate. Writes staging data then renames it into _training, without
    replacing an installed dataset.
    """
    root = Path(project_root).resolve() if project_root is not None else Path(__file__).resolve().parents[2]
    destination = root / "_training"
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Not overwriting existing dataset: {destination}")
    with tempfile.TemporaryDirectory(prefix="._training-", dir=root) as temp:
        work = Path(temp)
        archive_path = Path(archive).resolve() if archive is not None else work / ARCHIVE_NAME
        if archive is None:
            _download_file(DOWNLOAD_URL, archive_path)
        _verify_archive(archive_path)
        staged = work / "training"
        _extract_archive(archive_path, staged)
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(f"Not overwriting existing dataset: {destination}")
        staged.rename(destination)
    print(f"Training dataset v1.1: {destination}")
    return destination


def main() -> None:
    """Parse dataset installation options and report expected preparation failures with a nonzero exit."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, help="Alternative project directory")
    parser.add_argument("--archive", type=Path, help="Use a local official archive instead of downloading")
    args = parser.parse_args()
    try:
        download_dataset(args.project_root, archive=args.archive)
    except (OSError, ValueError, tarfile.TarError) as error:
        parser.exit(1, f"Dataset preparation failed: {error}\n")


if __name__ == "__main__":
    main()
