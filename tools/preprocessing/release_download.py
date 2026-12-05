"""Install versioned model, test-data, and training-input attachments."""

import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from urllib.parse import urljoin
from urllib.request import urlopen
from zipfile import ZipFile

from filelock import FileLock

from .. import PROJECT_ROOT
from ..features.index import file_sha256
from ..progress import meter, track
from ..storage import require_capacity

MANIFEST = 'models/ensemble/release_assets.json'
BLOCK_SIZE = 2**20


def _download(url, destination, total):
    """Stream an attachment to a temporary file, following GitHub's redirects."""
    partial = destination.with_suffix('.part')
    with (
        urlopen(url, timeout=60) as source,
        partial.open('wb') as out,
        meter(desc=f'Downloading {destination.name}', unit='B', total=total) as bar,
    ):
        while block := source.read(BLOCK_SIZE):
            out.write(block)
            if bar is not None:
                bar.update(len(block))
    partial.replace(destination)


def _missing_members(package, root):
    """Reuse exact local copies and return the release files that need installing."""
    missing = []
    for member in package['contents']:
        path = (root / member['path']).resolve()
        path.relative_to(root)
        if not path.exists():
            missing.append((member, path))
        elif path.stat().st_size != member['bytes'] or file_sha256(path) != member['sha256']:
            raise FileExistsError(f'Existing file differs from the published release: {path}')
    return missing


def _install(incoming, package, missing, cache):
    """Verify the ZIP and stage its missing members before publishing them."""
    if incoming.stat().st_size != package['bytes'] or file_sha256(incoming) != package['sha256']:
        incoming.unlink()
        raise ValueError(f'Release size or SHA-256 differs: {incoming.name}')
    with TemporaryDirectory(dir=cache) as directory, ZipFile(incoming) as archive:
        stage = Path(directory)
        if archive.namelist() != [member['path'] for member in package['contents']]:
            raise ValueError(f'Release inventory differs: {incoming.name}')
        for member, dest in track(missing, desc=f'Installing {incoming.name}', unit='file'):
            staged = stage / member['path']
            staged.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(member['path']) as source, staged.open('xb') as out:
                shutil.copyfileobj(source, out, BLOCK_SIZE)
            if staged.stat().st_size != member['bytes'] or file_sha256(staged) != member['sha256']:
                raise ValueError(f'Release member differs: {member["path"]}')
            dest.parent.mkdir(parents=True, exist_ok=True)
            staged.replace(dest)
    incoming.unlink()


def download_release_assets(project_root=PROJECT_ROOT):
    """Download, verify, and install the attachments in the release manifest.

    Return the project root after checking the weights, test files, and training inputs.
    Identical local members are reused, and a conflicting local file raises
    FileExistsError. Completed attachments are removed after extraction. An
    interrupted installation reuses complete local files on the next call.
    """
    root = Path(project_root).resolve()
    manifest = json.loads((root / MANIFEST).read_bytes())
    cache = root / '_features/recovery/release_downloads'
    cache.mkdir(parents=True, exist_ok=True)
    with FileLock(cache / 'install.lock'):
        for package in manifest['packages'].values():
            incoming = cache / package['file']
            missing = _missing_members(package, root)
            if not missing:
                incoming.unlink(missing_ok=True)
                continue
            needed = sum(member['bytes'] for member, _ in missing)
            if not incoming.is_file():
                partial = incoming.with_suffix('.part')
                needed += package['bytes'] - (partial.stat().st_size if partial.is_file() else 0)
                require_capacity(root, needed)
                _download(urljoin(manifest['base_url'], incoming.name), incoming, package['bytes'])
            else:
                require_capacity(root, needed)
            _install(incoming, package, missing, cache)
            print(f'Installed and verified {incoming.name}')
    return root
