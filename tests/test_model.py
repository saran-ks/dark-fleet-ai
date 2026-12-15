"""Tests that need the trained core bundle (``DARK_FLEET_MODEL_DIR``); they are skipped without it."""

import json
import os
import shutil
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from dark_fleet import CLASSES, CoreModel, ModelIntegrityError, SchemaError, decide
from dark_fleet.cli import main

pytestmark = pytest.mark.model
EXPECTED = Path(__file__).parent / "data" / "core_v1_synthetic_expected.json"


def test_bundle_loads_with_consistent_metadata(core_model):
    assert core_model.manifest["name"] == "dark-fleet-core" and len(core_model.schema.columns) == 259
    assert core_model.flags == ["f_swap", "f_jump3", "f_nav2", "f_enc", "f_gap24", "f_drjump", "f_mpa"]
    assert core_model.decision_weights.shape == (18,) and (core_model.decision_weights > 0).all()


def test_synthetic_inference_outputs(core_model, scenario_features):
    r = core_model.predict(scenario_features)
    n = scenario_features.height
    assert r.base_proba.shape == r.stacker_proba.shape == r.decided_proba.shape == (n, 18)
    assert np.allclose(r.base_proba.sum(1), 1) and np.allclose(r.stacker_proba.sum(1), 1) and np.allclose(r.decided_proba.sum(1), 1)
    assert set(r.labels) <= set(CLASSES)
    assert np.array_equal(np.asarray(CLASSES)[decide(r.stacker_proba, core_model.decision_weights)], r.labels)
    assert r.ship_id == scenario_features["ship_id"].to_list()
    frame = r.to_frame()
    assert list(frame.columns[:2]) == ["ship_id", "label"] and frame.shape == (n, 20)


def test_regression_against_recorded_outputs(core_model, scenario_features):
    """Outputs recorded from the verified bundle on the synthetic scenario (labels and top decided score)."""
    expected = json.loads(EXPECTED.read_text())
    r = core_model.predict(scenario_features)
    got = {s: (lab, float(q.max())) for s, lab, q in zip(r.ship_id, r.labels, r.decided_proba)}
    assert sorted(got) == sorted(expected)
    for s, (label, top) in expected.items():
        assert got[s][0] == label, s
        assert got[s][1] == pytest.approx(top, abs=1e-6), s


def test_row_order_and_thread_count_do_not_change_predictions(core_model, scenario_features):
    a = core_model.predict(scenario_features)
    shuffled = scenario_features.sample(fraction=1.0, shuffle=True, seed=1)
    core_model.set_n_jobs(1)
    try:
        b = core_model.predict(shuffled)
    finally:
        core_model.set_n_jobs(2)
    pa = dict(zip(a.ship_id, a.stacker_proba))
    for s, p in zip(b.ship_id, b.stacker_proba):
        np.testing.assert_allclose(p, pa[s], rtol=0, atol=1e-12)


def test_pandas_input_and_unknown_levels(core_model, scenario_features):
    df = scenario_features.with_columns(flag=pl.lit("ZZ"))
    r = core_model.predict(df.to_pandas())
    assert any("flag" in w for w in r.warnings) and len(r.labels) == df.height


def test_missing_feature_column_is_rejected(core_model, scenario_features):
    with pytest.raises(SchemaError, match="required feature columns are missing"):
        core_model.predict(scenario_features.drop("sog_mean"))


def test_tampered_bundle_is_refused(model_dir, tmp_path):
    for f in os.listdir(model_dir):
        if f.endswith(".joblib.gz"):
            os.symlink(model_dir / f, tmp_path / f)
        else:
            shutil.copy(model_dir / f, tmp_path / f)
    stacker = tmp_path / "stacker.joblib"
    data = bytearray(stacker.read_bytes())
    data[-10] ^= 0xFF
    stacker.write_bytes(bytes(data))
    with pytest.raises(ModelIntegrityError, match="stacker.joblib"):
        CoreModel.load(tmp_path)


def test_rewritten_manifest_does_not_make_a_tampered_bundle_loadable(model_dir, tmp_path):
    from dark_fleet.integrity import sha256_file

    for f in os.listdir(model_dir):
        if f.endswith(".joblib.gz"):
            os.symlink(model_dir / f, tmp_path / f)
        else:
            shutil.copy(model_dir / f, tmp_path / f)
    stacker = tmp_path / "stacker.joblib"
    stacker.write_bytes(stacker.read_bytes() + b"\0")
    m = json.loads((tmp_path / "manifest.json").read_text())
    m["files"]["stacker.joblib"].update(bytes=stacker.stat().st_size, sha256=sha256_file(stacker))
    (tmp_path / "manifest.json").write_text(json.dumps(m))
    with pytest.raises(ModelIntegrityError, match="not a bundle pinned"):
        CoreModel.load(tmp_path)


def test_cli_verify_and_predict(model_dir, scenario_features, tmp_path, capsys):
    assert main(["verify", "--model", str(model_dir)]) == 0
    feats = tmp_path / "features.parquet"
    scenario_features.write_parquet(feats)
    out = tmp_path / "pred.csv"
    assert main(["predict", "--model", str(model_dir), "--features", str(feats), "--out", str(out), "--scores", "--n-jobs", "2"]) == 0
    pred = pl.read_csv(out)
    assert pred.height == scenario_features.height and pred.columns[:2] == ["ship_id", "label"] and pred.width == 20
