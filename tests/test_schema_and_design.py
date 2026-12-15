import datetime as dt

import numpy as np
import polars as pl
import pytest

from dark_fleet import CLASSES, FeatureSchema, SchemaError, validate_features
from dark_fleet.design import dates_to_days, flag_table, stacker_design, tree_matrix

SCHEMA = FeatureSchema.from_dict(
    {
        "columns": ["n", "sog_mean", "ok", "vessel_type", "flag"],
        "categorical_levels": {"vessel_type": ["cargo", "fishing", "tanker"], "flag": ["IN", "LK"]},
    }
)


def _table(**over):
    d = {
        "ship_id": ["A", "B", "C"],
        "n": [10, 20, 30],
        "sog_mean": [1.5, None, 9.0],
        "ok": [True, False, True],
        "vessel_type": ["cargo", "tanker", None],
        "flag": ["IN", "LK", "IN"],
    }
    d.update(over)
    return pl.DataFrame(d)


def test_schema_from_dict_rejects_bad_definitions():
    with pytest.raises(SchemaError):
        FeatureSchema.from_dict({"columns": []})
    with pytest.raises(SchemaError):
        FeatureSchema.from_dict({"columns": ["a", "a"]})
    with pytest.raises(SchemaError):
        FeatureSchema.from_dict({"columns": ["a"], "categorical_levels": {"b": ["x"]}})


def test_valid_table_passes_and_missing_numbers_are_allowed():
    df, rep = validate_features(_table(), SCHEMA)
    assert df.height == 3 and rep.warnings == [] and rep.extra_columns == []


def test_all_problems_are_reported_together():
    bad = _table(ship_id=["A", "A", None], sog_mean=["x", "y", "z"], flag=[1, 2, 3]).drop("n")
    with pytest.raises(SchemaError) as e:
        validate_features(bad, SCHEMA)
    msg = str(e.value)
    for part in ("missing values", "duplicate", "missing: ['n']", "'sog_mean' must be numeric", "'flag' must be strings"):
        assert part in msg
    assert len(e.value.problems) == 5


def test_empty_and_wrong_types_are_rejected():
    with pytest.raises(SchemaError, match="no rows"):
        validate_features(_table().head(0), SCHEMA)
    with pytest.raises(SchemaError, match="polars or pandas"):
        validate_features({"ship_id": ["A"]}, SCHEMA)
    with pytest.raises(SchemaError, match="ship_id"):
        validate_features(_table().drop("ship_id"), SCHEMA)


def test_unknown_levels_and_infinities_are_warnings():
    _, rep = validate_features(_table(flag=["IN", "XX", "IN"], sog_mean=[1.0, float("inf"), 2.0]), SCHEMA)
    assert rep.unknown_levels == {"flag": ["XX"]} and rep.non_finite == {"sog_mean": 1}
    assert len(rep.warnings) == 2


def test_pandas_input_including_categoricals():
    pdf = _table().to_pandas()
    pdf["vessel_type"] = pdf["vessel_type"].astype("category")
    df, _ = validate_features(pdf, SCHEMA)
    assert isinstance(df, pl.DataFrame) and df.schema["vessel_type"] == pl.String


def test_tree_matrix_uses_fixed_one_hot_columns():
    X = tree_matrix(_table(flag=["IN", "XX", "LK"], sog_mean=[1.0, float("inf"), None]), list(SCHEMA.columns), SCHEMA.categorical_levels)
    # numeric columns first (n, sog_mean, ok), then 3 vessel types, then 2 flags
    assert X.shape == (3, 3 + 3 + 2) and X.dtype == np.float64
    assert np.isnan(X[1, 1]) and np.isnan(X[2, 1])  # inf and null both become NaN
    assert list(X[:, 2]) == [1.0, 0.0, 1.0]  # booleans as 0/1
    assert list(X[0, 3:6]) == [1, 0, 0] and list(X[2, 3:6]) == [0, 0, 0]  # missing type -> all zero
    assert list(X[1, 6:8]) == [0, 0]  # unseen flag -> all zero
    # the same columns come out whatever levels a batch happens to contain
    X1 = tree_matrix(_table().head(1), list(SCHEMA.columns), SCHEMA.categorical_levels)
    assert X1.shape[1] == X.shape[1]


def test_flag_rules_and_vessel_type_indicators():
    f = pl.DataFrame(
        {
            "ship_id": ["A", "B", "C"],
            "vessel_type": ["cargo", "fishing", None],
            "idn_dim_and_jump": [1, 0, None],
            "kin_n_jump": [3, 2, 5],
            "f_nav2": [0.0, 0.1, None],
            "enc_t_n": [0, 2, 0],
            "gap_n24": [1, 0, 0],
            "idn_draught_jump": [0.0, 1.5, None],
            "lic2_mpa_fish_n": [0, 0, 4],
        }
    )
    ft = flag_table(f, ["f_swap", "f_jump3", "f_nav2", "f_enc", "f_gap24", "f_drjump", "f_mpa"])
    assert ft.columns[:8] == ["ship_id", "f_swap", "f_jump3", "f_nav2", "f_enc", "f_gap24", "f_drjump", "f_mpa"]
    assert ft.row(0)[1:8] == (1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
    assert ft.row(1)[1:8] == (0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0)
    assert ft.row(2)[1:8] == (0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0)  # missing sources count as 0
    assert ft.filter(pl.col("ship_id") == "B")["vt_fishing"].item() == 1.0
    assert ft.filter(pl.col("ship_id") == "C").select(pl.selectors.starts_with("vt_")).sum_horizontal().item() == 0


def test_stacker_design_logs_clipped_probabilities_and_keeps_order():
    p = np.full((2, 18), 1 / 18)
    p[0, 0], p[0, 1] = 0.0, 2 / 18
    probs = pl.DataFrame({"ship_id": ["B", "A"]}).hstack(pl.DataFrame(p, schema=[f"b0_{c}" for c in CLASSES]))
    flags = pl.DataFrame({"ship_id": ["A", "B"], "f_x": [1.0, None]})
    d, X = stacker_design(probs, flags)
    assert d["ship_id"].to_list() == ["B", "A"] and X.shape == (2, 19)
    assert X[0, 0] == pytest.approx(np.log(1e-5)) and X[0, 18] == 0.0 and X[1, 18] == 1.0


def test_dates_become_days_before_track_start():
    t0 = int(dt.datetime(2026, 10, 10, tzinfo=dt.timezone.utc).timestamp())
    d = pl.DataFrame({"ship_id": ["A"], "ts_start": [t0], "lic": [dt.date(2026, 10, 1)]})
    out = dates_to_days(d)
    assert "lic" not in out.columns and out["lic_days"].item() == 9
