import hashlib
import json

import pytest

from dark_fleet.cli import main
from dark_fleet.download import download_bundle, known_bundles


def test_verify_reports_errors_without_traceback(tmp_path, capsys):
    assert main(["verify", "--model", str(tmp_path / "missing")]) == 2
    assert "error:" in capsys.readouterr().err


def test_verify_ok(tmp_path, capsys):
    (tmp_path / "f").write_bytes(b"x")
    (tmp_path / "manifest.json").write_text(
        json.dumps({"name": "t", "version": "0", "files": {"f": {"sha256": hashlib.sha256(b"x").hexdigest()}}})
    )
    assert main(["verify", "--model", str(tmp_path)]) == 0
    assert "OK" in capsys.readouterr().out


def test_predict_rejects_unknown_file_type(tmp_path, capsys):
    (tmp_path / "manifest.json").write_text("{}")
    (tmp_path / "x.txt").write_text("")
    assert main(["predict", "--model", str(tmp_path), "--features", str(tmp_path / "x.txt")]) == 2


def test_build_features_command(tmp_path, scenario, capsys):
    import polars as pl

    pings, ctx, train_ids, _ = scenario
    pings["unlab"].write_parquet(tmp_path / "unlabelled_pings.parquet")
    pings["test"].write_parquet(tmp_path / "test_pings.parquet")
    pl.DataFrame({"ship_id": train_ids}).write_csv(tmp_path / "train_labels.csv")
    for name in ("vessels", "registry_history", "port_calls", "ports", "protected_zones", "licences"):
        getattr(ctx, name).write_csv(tmp_path / f"{name}.csv")
    assert main(["build-features", "--raw-dir", str(tmp_path), "--out-dir", str(tmp_path / "out")]) == 0
    assert (tmp_path / "out" / "v1addnp_test.parquet").is_file()


def test_bundle_registry_pins_every_file():
    reg = known_bundles()
    files = reg["dark-fleet-core-v1"]["files"]
    assert {"manifest.json", "extratrees.joblib.gz", "stacker.joblib", "feature_schema.json"} == set(files)
    assert all(len(m["sha256"]) == 64 and m["bytes"] > 0 for m in files.values())


def test_download_requires_https(tmp_path):
    with pytest.raises(ValueError):
        download_bundle("http://example.invalid/x", tmp_path)
    with pytest.raises(ValueError, match="unknown bundle"):
        download_bundle("https://example.invalid/x", tmp_path, name="nope")
