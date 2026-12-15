"""Download a model bundle published as release assets and verify it against checksums pinned in the package.

The package never downloads anything on its own. Call :func:`download_bundle` (or ``dark-fleet download``)
with the URL of the release that hosts the assets.
"""

from __future__ import annotations

import shutil
import urllib.request
from pathlib import Path

from .errors import ModelIntegrityError
from .integrity import known_bundles, sha256_file

__all__ = ["download_bundle", "known_bundles"]


def download_bundle(base_url: str, dest: str | Path, name: str = "dark-fleet-core-v1", timeout: float = 60.0) -> Path:
    """Fetch every file of bundle ``name`` from ``<base_url>/<file>`` into ``dest/<name>/``.

    Each file is written to a ``.part`` file, checked against the pinned size and SHA-256, then renamed.
    Files that are already present and valid are kept. Returns the bundle directory.
    """
    bundles = known_bundles()
    if name not in bundles:
        raise ValueError(f"unknown bundle {name!r}; known: {sorted(bundles)}")
    if not base_url.startswith("https://"):
        raise ValueError("base_url must be an https:// URL")
    out = Path(dest) / name
    out.mkdir(parents=True, exist_ok=True)
    for fname, meta in bundles[name]["files"].items():
        target = out / fname
        if target.is_file() and target.stat().st_size == meta["bytes"] and sha256_file(target) == meta["sha256"]:
            continue
        part = target.with_suffix(target.suffix + ".part")
        with urllib.request.urlopen(f"{base_url.rstrip('/')}/{fname}", timeout=timeout) as resp, open(part, "wb") as fh:
            shutil.copyfileobj(resp, fh, 1 << 20)
        digest = sha256_file(part)
        if part.stat().st_size != meta["bytes"] or digest != meta["sha256"]:
            part.unlink()
            raise ModelIntegrityError(f"{fname}: downloaded file does not match the pinned checksum")
        part.replace(target)
    return out
