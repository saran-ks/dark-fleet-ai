"""SHA-256 verification of model bundle files.

Model files are joblib pickles, and unpickling a file can run arbitrary code. A bundle's own manifest only
detects damage: whoever can replace a file can also rewrite the manifest. :func:`verify_pinned` therefore
checks a bundle against checksums pinned inside this package (``bundles.json``), and
:meth:`dark_fleet.CoreModel.load` refuses bundles that are not pinned unless explicitly told otherwise.
"""

from __future__ import annotations

import hashlib
import json
from importlib import resources
from pathlib import Path

from .errors import ModelIntegrityError, ModelNotFoundError

MANIFEST_NAME = "manifest.json"


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    """Return the hex SHA-256 digest of a file, read in chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk_size), b""):
            h.update(block)
    return h.hexdigest()


def read_manifest(bundle_dir: str | Path) -> dict:
    """Read ``manifest.json`` from a bundle directory."""
    bundle_dir = Path(bundle_dir)
    if not bundle_dir.is_dir():
        raise ModelNotFoundError(
            f"Model bundle directory not found: {bundle_dir}. Download it first (see models/README.md) or pass the correct path."
        )
    path = bundle_dir / MANIFEST_NAME
    if not path.is_file():
        raise ModelNotFoundError(f"{MANIFEST_NAME} not found in {bundle_dir}")
    with open(path, encoding="utf-8") as fh:
        manifest = json.load(fh)
    if not isinstance(manifest.get("files"), dict) or not manifest["files"]:
        raise ModelIntegrityError(f"{path} has no 'files' section")
    return manifest


def verify_bundle(bundle_dir: str | Path, manifest: dict | None = None) -> dict:
    """Check that every file listed in the manifest exists and has the recorded size and SHA-256.

    Returns the manifest. Raises :class:`ModelIntegrityError` listing every mismatch.
    """
    bundle_dir = Path(bundle_dir)
    manifest = manifest if manifest is not None else read_manifest(bundle_dir)
    problems = []
    for name, meta in manifest["files"].items():
        if Path(name).name != name:
            problems.append(f"{name}: manifest entries must be plain file names")
            continue
        path = bundle_dir / name
        if not path.is_file():
            problems.append(f"{name}: missing")
            continue
        if "bytes" in meta and path.stat().st_size != meta["bytes"]:
            problems.append(f"{name}: size {path.stat().st_size} != {meta['bytes']}")
            continue
        digest = sha256_file(path)
        if digest != meta.get("sha256"):
            problems.append(f"{name}: sha256 {digest[:12]}... != {str(meta.get('sha256'))[:12]}...")
    if problems:
        raise ModelIntegrityError("Model bundle failed verification:\n  - " + "\n  - ".join(problems))
    return manifest


def known_bundles() -> dict:
    """Bundles this package version pins: name -> version, file names, sizes and SHA-256."""
    with resources.files("dark_fleet").joinpath("bundles.json").open(encoding="utf-8") as fh:
        return json.load(fh)


def pinned_name(bundle_dir: str | Path) -> str | None:
    """Name of the pinned bundle whose manifest matches this directory's ``manifest.json``, or ``None``."""
    path = Path(bundle_dir) / MANIFEST_NAME
    if not path.is_file():
        return None
    digest = sha256_file(path)
    for name, meta in known_bundles().items():
        if meta["files"].get(MANIFEST_NAME, {}).get("sha256") == digest:
            return name
    return None


def verify_pinned(bundle_dir: str | Path) -> str:
    """Check every file of a bundle against the checksums pinned in this package; return the bundle name.

    Raises :class:`ModelIntegrityError` if the bundle is not pinned or any file differs.
    """
    read_manifest(bundle_dir)
    name = pinned_name(bundle_dir)
    if name is None:
        raise ModelIntegrityError(
            f"{bundle_dir} is not a bundle pinned by this package version (its manifest.json matches no entry in "
            "bundles.json). Model files are pickles that can run code when loaded; load an unpinned bundle only if "
            "you trust its source, with CoreModel.load(..., allow_unpinned=True) or --allow-unpinned."
        )
    verify_bundle(bundle_dir, known_bundles()[name])
    return name
