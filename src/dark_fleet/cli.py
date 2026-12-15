"""Command-line interface: ``dark-fleet verify | predict | build-features | download``."""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import polars as pl

from .errors import DarkFleetError


def _read_table(path: Path) -> pl.DataFrame:
    if path.suffix == ".parquet":
        return pl.read_parquet(path)
    if path.suffix == ".csv":
        return pl.read_csv(path)
    raise DarkFleetError(f"unsupported file type {path.suffix!r}; use .parquet or .csv")


def _verify(a) -> None:
    from .integrity import pinned_name, verify_bundle

    m = verify_bundle(a.model)
    print(f"OK  {m.get('name')} {m.get('version')}: {len(m['files'])} files match the bundle manifest")
    name = pinned_name(a.model)
    if name is None:
        print("NOTE  this bundle is not pinned by this package version; predict needs --allow-unpinned")
    else:
        from .integrity import verify_pinned

        verify_pinned(a.model)
        print(f"OK  matches the checksums pinned in this package ({name})")


def _predict(a) -> None:
    from .model import CoreModel

    if a.allow_unpinned:
        print(
            "WARNING: --allow-unpinned disables the check against checksums pinned in this package. The model files "
            "are pickles and unpickling them can execute arbitrary code; continue only if you trust their source.",
            file=sys.stderr,
        )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # already reported above
        model = CoreModel.load(a.model, allow_unpinned=a.allow_unpinned)
    if a.n_jobs:
        model.set_n_jobs(a.n_jobs)
    result = model.predict(_read_table(Path(a.features)))
    for w in result.warnings:
        print(f"warning: {w}", file=sys.stderr)
    frame = result.to_frame()
    if not a.scores:
        frame = frame[["ship_id", "label"]]
    if a.out:
        frame.to_csv(a.out, index=False)
        print(f"wrote {len(frame)} predictions to {a.out}")
    else:
        print(frame.to_csv(index=False), end="")


def _build(a) -> None:
    from .features import build_from_directory

    for p in build_from_directory(a.raw_dir, a.out_dir, tuple(a.splits)):
        print(f"wrote {p}")


def _download(a) -> None:
    from .download import download_bundle

    print(f"bundle ready: {download_bundle(a.base_url, a.dest, a.name)}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="dark-fleet", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("verify", help="check a model bundle against its manifest and the checksums pinned in this package")
    p.add_argument("--model", required=True, help="bundle directory")
    p.set_defaults(func=_verify)
    p = sub.add_parser("predict", help="classify ships from a per-ship feature table (.parquet or .csv)")
    p.add_argument("--model", required=True)
    p.add_argument("--features", required=True)
    p.add_argument("--out", help="CSV output path (default: stdout)")
    p.add_argument("--scores", action="store_true", help="also write the decided score of every class")
    p.add_argument("--n-jobs", type=int, default=0, help="threads for the tree ensemble")
    p.add_argument(
        "--allow-unpinned",
        action="store_true",
        help="UNSAFE: load a bundle that is not pinned in this package. Its files are checked only against its own "
        "manifest, and unpickling them can execute arbitrary code. Use only for bundles from a source you trust.",
    )
    p.set_defaults(func=_predict)
    p = sub.add_parser("build-features", help="build feature tables from competition-layout raw files")
    p.add_argument("--raw-dir", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--splits", nargs="+", default=["test"], choices=["train", "unlab", "test"])
    p.set_defaults(func=_build)
    p = sub.add_parser("download", help="download and verify a published model bundle")
    p.add_argument("--base-url", required=True, help="https URL of the release that hosts the bundle files")
    p.add_argument("--dest", default="models")
    p.add_argument("--name", default="dark-fleet-core-v1")
    p.set_defaults(func=_download)
    a = ap.parse_args(argv)
    try:
        a.func(a)
    except (DarkFleetError, ValueError, OSError) as e:  # OSError covers missing files and network failures
        print(f"error: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
