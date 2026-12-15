import json

import numpy as np
import polars as pl
import pytest

from dark_fleet.errors import MissingContextError, SchemaError
from dark_fleet.features import build_feature_tables, build_from_directory, load_context, model_input
from dark_fleet.features.context import ContextTables
from dark_fleet.synthetic import BEHAVIOURS, make_context, make_fleet, make_scenario


def test_scenario_builds_one_row_per_batch_ship(scenario, scenario_features):
    pings, _, _, behaviours = scenario
    ids = sorted(pings["test"]["ship_id"].unique().to_list())
    assert sorted(scenario_features["ship_id"].to_list()) == ids == sorted(behaviours)
    assert scenario_features["ship_id"].n_unique() == len(ids)
    assert not any(t == pl.Date for t in scenario_features.schema.values())


def test_engineered_signals_appear_in_the_features(scenario, scenario_features):
    _, _, _, beh = scenario
    f = {r["ship_id"]: r for r in scenario_features.iter_rows(named=True)}
    by = {b: [s for s, x in beh.items() if x == b] for b in BEHAVIOURS}
    assert all(f[s]["gap_n24"] == 1 for s in by["going_dark"])
    assert all(f[s]["kin_n_jump"] == 1 for s in by["position_jump"])
    assert all(f[s]["idn_single_jump"] == 1 for s in by["identity_swap"])
    assert all(f[s]["f_nav2"] == 1.0 for s in by["drifting"])
    assert all(f[s]["f_nav7"] == 1.0 for s in by["trawling"])
    assert all(f[s]["sog_mean"] > 10 for s in by["transit"])


def test_pool_ships_find_their_partners():
    pings, ctx, train_ids, _ = make_scenario()
    pool = build_feature_tables(pings, ctx, train_ids, ("unlab",))["unlab"]
    f = model_input(pool)
    swap = f.filter(pl.col("ship_id").str.starts_with("SYNP7"))
    assert (swap["idn_swap_pair"] == 1).all()
    rdv = f.filter(pl.col("ship_id").str.starts_with("SYNP6"))
    assert (rdv["enc_t_n"] >= 1).all()


def test_batch_ships_do_not_influence_each_other(scenario):
    pings, ctx, train_ids, _ = scenario
    full = model_input(build_feature_tables(pings, ctx, train_ids, ("test",))["test"]).sort("ship_id")
    keep = full["ship_id"].to_list()[::2]
    sub_pings = dict(pings, test=pings["test"].filter(pl.col("ship_id").is_in(keep)))
    sub = model_input(build_feature_tables(sub_pings, ctx, train_ids, ("test",))["test"]).sort("ship_id")
    a = full.filter(pl.col("ship_id").is_in(keep))
    for c in a.columns:
        x, y = a[c], sub[c]
        if x.dtype.is_float():
            assert np.array_equal(x.to_numpy(), y.to_numpy(), equal_nan=True), c
        else:
            assert x.equals(y), c


def test_reference_pool_and_ids_are_required(scenario):
    pings, ctx, train_ids, _ = scenario
    with pytest.raises(MissingContextError, match="reference pool"):
        build_feature_tables({"test": pings["test"]}, ctx, train_ids, ("test",))
    with pytest.raises(MissingContextError, match="train_ids"):
        build_feature_tables(pings, ctx, [], ("test",))
    with pytest.raises(ValueError, match="unknown splits"):
        build_feature_tables(pings, ctx, train_ids, ("val",))
    with pytest.raises(MissingContextError, match="pings\\['train'\\]"):
        build_feature_tables(pings, ctx, train_ids, ("train",))


def test_context_tables_are_validated(scenario):
    _, ctx, _, _ = scenario
    with pytest.raises(SchemaError, match="vessels: missing columns"):
        ContextTables(**{**ctx.__dict__, "vessels": ctx.vessels.drop("owner_id")})
    no_anchorage = ContextTables(**{**ctx.__dict__, "ports": ctx.ports.filter(pl.col("kind") != "offshore_anchorage")})
    with pytest.raises(MissingContextError, match="anchorage"):
        no_anchorage.check_region("BB")


def test_bad_pings_are_rejected(scenario):
    pings, ctx, train_ids, _ = scenario
    with pytest.raises(SchemaError, match="missing columns"):
        build_feature_tables(dict(pings, test=pings["test"].drop("rssi")), ctx, train_ids, ("test",))


def test_directory_build_matches_in_memory_build(tmp_path, scenario):
    pings, ctx, train_ids, _ = scenario
    pings["unlab"].write_parquet(tmp_path / "unlabelled_pings.parquet")
    pings["test"].write_parquet(tmp_path / "test_pings.parquet")
    pl.DataFrame({"ship_id": train_ids, "label": ["x"] * len(train_ids)}).write_csv(tmp_path / "train_labels.csv")
    for name in ("vessels", "registry_history", "port_calls", "ports", "protected_zones", "licences"):
        getattr(ctx, name).write_csv(tmp_path / f"{name}.csv")
    assert load_context(tmp_path).licences.schema["valid_from"] == pl.Date
    written = build_from_directory(tmp_path, tmp_path / "features", ("test",))
    assert sorted(p.name for p in written) == ["v0_test.parquet", "v1addnp_test.parquet", "v1bnp_test.parquet"]
    mem = build_feature_tables(pings, ctx, train_ids, ("test",))["test"]
    for name, t in mem.items():
        disk = pl.read_parquet(tmp_path / "features" / f"{name}_test.parquet")
        assert disk.sort("ship_id").equals(t.sort("ship_id")), name
    (tmp_path / "vessels.csv").unlink()
    with pytest.raises(MissingContextError, match="vessels.csv"):
        build_from_directory(tmp_path, tmp_path / "f2", ("test",))


def test_synthetic_generator_is_deterministic():
    a, b = make_fleet(1, "X", seed=3), make_fleet(1, "X", seed=3)
    assert all(x.pings.equals(y.pings) for x, y in zip(a, b))
    ctx = make_context(a)
    assert ctx.vessels.height == len(a) and json.dumps(sorted(ctx.ports["kind"].unique().to_list()))
