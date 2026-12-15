import hashlib
import json

import pytest

from dark_fleet.errors import ModelIntegrityError, ModelNotFoundError
from dark_fleet.integrity import read_manifest, sha256_file, verify_bundle


def _bundle(tmp_path, files=None):
    files = files or {"a.bin": b"alpha", "b.json": b'{"x": 1}'}
    meta = {}
    for name, data in files.items():
        (tmp_path / name).write_bytes(data)
        meta[name] = {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
    (tmp_path / "manifest.json").write_text(json.dumps({"format": 1, "files": meta}))
    return tmp_path


def test_sha256_file(tmp_path):
    p = tmp_path / "x"
    p.write_bytes(b"abc")
    assert sha256_file(p) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_valid_bundle_passes(tmp_path):
    m = verify_bundle(_bundle(tmp_path))
    assert set(m["files"]) == {"a.bin", "b.json"}


def test_modified_file_is_detected(tmp_path):
    b = _bundle(tmp_path)
    (b / "a.bin").write_bytes(b"alphA")  # same size, different content
    with pytest.raises(ModelIntegrityError, match="a.bin: sha256"):
        verify_bundle(b)


def test_truncated_and_missing_files_are_all_reported(tmp_path):
    b = _bundle(tmp_path)
    (b / "a.bin").write_bytes(b"al")
    (b / "b.json").unlink()
    with pytest.raises(ModelIntegrityError) as e:
        verify_bundle(b)
    assert "a.bin: size" in str(e.value) and "b.json: missing" in str(e.value)


def test_manifest_names_cannot_escape_the_bundle(tmp_path):
    b = _bundle(tmp_path)
    m = json.loads((b / "manifest.json").read_text())
    m["files"]["../outside"] = {"sha256": "0" * 64}
    (b / "manifest.json").write_text(json.dumps(m))
    with pytest.raises(ModelIntegrityError, match="plain file names"):
        verify_bundle(b)


def test_missing_directory_and_manifest(tmp_path):
    with pytest.raises(ModelNotFoundError):
        read_manifest(tmp_path / "nope")
    with pytest.raises(ModelNotFoundError):
        read_manifest(tmp_path)


def test_empty_manifest_is_rejected(tmp_path):
    (tmp_path / "manifest.json").write_text(json.dumps({"files": {}}))
    with pytest.raises(ModelIntegrityError):
        read_manifest(tmp_path)


def test_unpinned_bundle_is_refused_before_unpickling(tmp_path):
    from dark_fleet import CoreModel

    b = _bundle(tmp_path)  # self-consistent manifest, but not pinned in bundles.json
    verify_bundle(b)  # passes its own manifest
    with pytest.raises(ModelIntegrityError, match="not a bundle pinned"):
        CoreModel.load(b)


def test_pinned_lookup_uses_manifest_checksum(tmp_path):
    from dark_fleet.integrity import known_bundles, pinned_name

    assert pinned_name(_bundle(tmp_path)) is None
    pins = known_bundles()["dark-fleet-core-v1"]["files"]
    assert {"manifest.json", "extratrees.joblib.gz", "stacker.joblib", "feature_schema.json"} == set(pins)
    assert all(len(m["sha256"]) == 64 and m["bytes"] > 0 for m in pins.values())


def test_allow_unpinned_warns_about_unsafe_deserialization(tmp_path):
    from dark_fleet import CoreModel

    b = _bundle(tmp_path)
    with pytest.warns(UserWarning, match="execute arbitrary code"), pytest.raises(ModelIntegrityError, match="role"):
        CoreModel.load(b, allow_unpinned=True)  # warns before anything is read; this fake bundle then fails


def test_cli_allow_unpinned_prints_warning(tmp_path, capsys):
    from dark_fleet.cli import main

    b = _bundle(tmp_path)
    feats = tmp_path / "f.csv"
    feats.write_text("ship_id\nA\n")
    assert main(["predict", "--model", str(b), "--features", str(feats), "--allow-unpinned"]) == 2
    assert "arbitrary code" in capsys.readouterr().err
