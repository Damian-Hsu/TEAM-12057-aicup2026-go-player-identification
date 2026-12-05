"""Install the published feature library one verified Drive package at a time."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import tarfile

from filelock import FileLock

from .. import FEATURES_DIR, PROJECT_ROOT
from ..features.index import FeatureIndex, file_sha256
from ..progress import meter, track
from ..storage import require_capacity


DRIVE_FOLDER = 'https://drive.google.com/drive/folders/1ZCSuzHpf4ors2llyoDkuYtIGA6pSgZuH'
ARCHIVES = PROJECT_ROOT / 'models/ensemble/feature_archives.json'


def _local_library(root, packages):
    """Recognize a manually installed library from its scopes and primary index."""
    if not all((root / scope).exists() for package in packages for scope in package['contents']):
        return False
    with FeatureIndex(root / 'index.sqlite', read_only=True) as index:
        return all((root / path).is_file() for path, in index.db.execute('SELECT path FROM shards'))


def _install(source, destination):
    """Publish a staged file, keeping an identical file already in the library."""
    if destination.exists():
        if file_sha256(source) != file_sha256(destination):
            raise FileExistsError(f'Existing feature file differs from the published copy: {destination}')
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    source.replace(destination)


def _unpack(archive_path, root, cache):
    """Extract one verified tar on the same volume and publish its regular files."""
    with TemporaryDirectory(dir=cache) as stage:
        staged = Path(stage)
        with tarfile.open(archive_path, 'r:') as archive:
            archive.extractall(staged, filter='data')
        files = [path for path in staged.rglob('*') if path.is_file()]
        for path in track(files, desc=f'Installing {archive_path.name}', unit='file'):
            _install(path, root / path.relative_to(staged))


def _download(remote_id, destination, total):
    """Fetch one public file, including Drive's large-file confirmation page."""
    import gdown

    with meter(desc=f'Downloading {destination.name}', unit='B', total=total) as bar:
        def progress(downloaded, _total):
            if bar is not None:
                bar.update(downloaded - bar.n)

        gdown.download(id=remote_id, output=str(destination), quiet=True, use_cookies=False,
                       resume=True, timeout=60, progress=progress)


def download_features(*, packages=None, features_dir=FEATURES_DIR):
    """Download and install published feature packages from the public Drive folder.

    With no package list, install the full library under ``_features`` and run
    the submitted delivery preflight. A manually installed complete library
    is reused. Pass manifest keys such as ``('replay',)`` and a separate
    ``features_dir`` to install only those packages for inspection.

    Keep one tar at a time and check its size and SHA-256 before unpacking it.
    Files publish individually and identical copies are reused on retry. A
    completion receipt is written after the package has been installed, and
    the verified tar is then removed. Return the target directory.
    """
    manifest = json.loads(ARCHIVES.read_bytes())
    root = Path(features_dir).resolve()
    selected = list(manifest.values()) if packages is None else [manifest[key] for key in packages]
    if packages is None and _local_library(root, selected):
        _preflight(root)
        return root

    import gdown

    selected.sort(key=lambda package: (not package['file'].endswith('.tar'), -package['bytes']))
    cache = root / 'recovery/feature_downloads'
    cache.mkdir(parents=True, exist_ok=True)
    with FileLock(cache / 'install.lock'):
        remote = None
        for package in selected:
            name, size, sha = (package[key] for key in ('file', 'bytes', 'sha256'))
            incoming = cache / name
            receipt = cache / f'{name}.sha256'
            if (receipt.is_file() and receipt.read_text(encoding='ascii') == sha
                    and all((root / scope).exists() for scope in package['contents'])):
                incoming.unlink(missing_ok=True)
                continue
            is_tar = incoming.suffix == '.tar'
            needed = size * (1 + is_tar) - (incoming.stat().st_size if incoming.is_file() else 0)
            require_capacity(root, needed)
            if not incoming.is_file():
                if remote is None:
                    remote = {item.path: item.id for item in gdown.download_folder(
                        DRIVE_FOLDER, skip_download=True, quiet=True, use_cookies=False, timeout=60)}
                _download(remote[name], incoming, size)
            if incoming.stat().st_size != size or file_sha256(incoming) != sha:
                incoming.unlink()
                raise ValueError(f'Downloaded feature package size or SHA-256 differs: {name}')
            if is_tar:
                _unpack(incoming, root, cache)
            else:
                _install(incoming, root / name)
            pending = receipt.with_suffix('.pending')
            pending.write_text(sha, encoding='ascii')
            pending.replace(receipt)
            incoming.unlink(missing_ok=True)
            print(f'Installed and verified {name}')
    if packages is None:
        _preflight(root)
    return root


def _preflight(root):
    """Check the installed shards and the standard inference prerequisites."""
    from ..inference.delivery import preflight, require_submitted_features

    if root != FEATURES_DIR:
        require_submitted_features(root)
        return
    report = preflight()
    if report['missing_features']:
        require_submitted_features(root)
