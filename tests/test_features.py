import numpy as np
import polars as pl
import pytest
from helpers import pings, zones_square

from dark_fleet.errors import SchemaError
from dark_fleet.features.behaviour import domain_norm, dt_p99, ping_derivs, run_max
from dark_fleet.features.encounters import encounter_features, pairs, slow_messages
from dark_fleet.features.identity import find_swap_pairs, owner_features, swapped_ships
from dark_fleet.features.tracks import in_poly, ping_level, sector_ids, track_features

# ---------------------------------------------------------------- geometry


def test_point_in_polygon_square_and_concave():
    plat, plon = np.array([0.0, 0.0, 2.0, 2.0]), np.array([0.0, 2.0, 2.0, 0.0])
    lat, lon = np.array([1.0, 3.0, 1.9, -0.1]), np.array([1.0, 1.0, 0.1, 1.0])
    assert in_poly(lat, lon, plat, plon).tolist() == [True, False, True, False]
    # concave "U": the notch (1, 1.5) is outside
    ulat = np.array([0, 0, 2, 2, 1, 1, 2, 2], float)
    ulon = np.array([0, 3, 3, 2, 2, 1, 1, 0], float)
    assert in_poly(np.array([1.5, 0.5]), np.array([1.5, 1.5]), ulat, ulon).tolist() == [False, True]


def test_sector_ids_follow_the_two_degree_grid():
    s = sector_ids(np.array([8.0, 9.99, 23.9, 7.9, 12.0]), np.array([80.0, 83.5, 93.9, 81.0, 94.1]), "BB")
    assert s.tolist() == ["BB0-0", "BB0-1", "BB7-6", None, None]
    assert sector_ids(np.array([10.0]), np.array([60.0]), "AS").tolist() == ["AS1-0"]


# ---------------------------------------------------------------- track features


def test_duplicates_are_removed_and_counted():
    p = pings("A", [0, 0, 600, 1200], [15.5, 15.5, 15.6, 15.7], [82.5] * 4)
    df, n_raw = ping_level(p, zones_square(), "BB")
    assert df.height == 3 and n_raw["n_raw"].item() == 4
    assert df["in_mpa"].to_list() == [True, True, True]


def test_distance_speed_and_gap_features():
    # due north, 0.1 degree latitude (11.12 km) every 30 minutes = 12.0 knots; one 2-hour gap
    ts = [0, 1800, 3600, 3600 + 7200]
    lat = [15.0, 15.1, 15.2, 15.6]
    f = track_features(ping_level(pings("A", ts, lat, [85.0] * 4, sog=12.0), zones_square(), "BB")[0])
    r = f.row(0, named=True)
    assert r["n"] == 4 and r["hours"] == pytest.approx(3.0)
    assert r["path_km"] == pytest.approx(0.6 * 111.19, rel=1e-3)
    assert r["impl_med"] == pytest.approx(12.0, rel=2e-3)
    assert r["n_gap_1h"] == 1 and r["n_gap_3h"] == 0 and r["gap_max_h"] == pytest.approx(2.0)
    assert r["straightness"] == pytest.approx(1.0, abs=1e-6)
    assert r["n_jump30"] == 0 and r["f_in_mpa"] == 0


def test_position_jump_and_heading_unavailable():
    ts = [0, 600, 1200, 1800]
    lat = [15.0, 15.01, 16.0, 16.01]  # ~110 km in 10 minutes: ~357 knots implied
    f = track_features(ping_level(pings("A", ts, lat, [85.0] * 4, heading=[511, 511, 0, 0]), zones_square(), "BB")[0])
    r = f.row(0, named=True)
    assert r["n_jump30"] == 1 and r["n_jump60"] == 1 and r["impl_max"] > 300
    assert r["f_hdg511"] == pytest.approx(0.5)


def test_irregular_reporting_statistics():
    ts = [0, 60, 120, 3720, 3800, 30000]  # intervals 60, 60, 3600 (not > 1 h), 80, 26200
    f = track_features(ping_level(pings("A", ts, [15.0] * 6, [85.0] * 6, sog=0.0), zones_square(), "BB")[0]).row(0, named=True)
    assert f["dt_med"] == pytest.approx(80.0)
    assert f["n_gap_1h"] == 1 and f["n_gap_6h"] == 1 and f["gap_max_h"] == pytest.approx(26200 / 3600)
    assert f["gap_time_frac"] == pytest.approx(26200 / 30001)
    assert f["f_sog_lt05"] == 1.0


def test_pings_validation():
    with pytest.raises(SchemaError, match="missing columns"):
        ping_level(pings("A", [0], [15.0], [85.0]).drop("sog"), zones_square(), "BB")
    with pytest.raises(SchemaError, match="no rows"):
        ping_level(pings("A", [0], [15.0], [85.0]).head(0), zones_square(), "BB")
    with pytest.raises(SchemaError, match="key columns"):
        ping_level(pings("A", [0, 60], [15.0, None], [85.0, 85.0]), zones_square(), "BB")


# ---------------------------------------------------------------- behaviour features


def test_gap_threshold_and_runs():
    p = pl.concat([pings("A", [0, 100, 200, 300], [15.0] * 4, [85.0] * 4), pings("B", [0, 100, 5000], [15.0] * 3, [85.0] * 3)])
    assert dt_p99(p) == 4900  # intervals 100 x4 and 4900; nearest-rank 99th percentile
    df = ping_level(p, zones_square(), "BB")[0].with_columns(d_mpa=pl.lit(0.0), cog_c=pl.lit(0.0))
    d = ping_derivs(df, 1000.0)
    assert d.filter(pl.col("ship_id") == "B")["is_gap"].to_list() == [None, False, True]
    r = run_max(d.with_columns(f=pl.col("ship_id") == "A"), "f", "run")
    assert r.filter(pl.col("ship_id") == "A")["run"].item() == 4


def test_domain_norm_ranks_against_reference_only():
    ref = pl.DataFrame(
        {"ship_id": [f"R{i}" for i in range(40)], "vessel_type": ["cargo"] * 40, **{c: np.arange(40, dtype=float) for c in _dn_cols()}}
    )
    batch = pl.DataFrame(
        {"ship_id": ["X", "Y", "Z"], "vessel_type": ["cargo", "cargo", "tug"], **{c: [-1.0, 19.5, 5.0] for c in _dn_cols()}}
    )
    out = domain_norm({"pool": ref, "batch": batch}, {"pool": "pool", "batch": "pool"})["batch"]
    assert out["dn_sog_mean"].to_list()[:2] == [0.0, 0.5]
    assert np.isnan(out["dn_sog_mean"].to_list()[2])  # no reference ships of type tug


def _dn_cols():
    from dark_fleet.features.behaviour import DN_COLUMNS

    return DN_COLUMNS


# ---------------------------------------------------------------- encounters and identity


def _pair_pings(dist_deg, hours=2.0):
    ts = np.arange(0, hours * 3600, 300)
    a = pings("A", ts, [15.0] * len(ts), [85.0] * len(ts), sog=0.5)
    b = pings("B", ts + 30, [15.0 + dist_deg] * len(ts), [85.0] * len(ts), sog=0.5)
    return pl.concat([a, b])


def test_encounter_pairs_close_versus_far():
    close = pairs(slow_messages(_pair_pings(0.005)), dist_km=1.0, tbin=900)
    assert close.height == 1 and close["n_bins"].item() == 8 and close["d_min"].item() == pytest.approx(0.556, abs=0.01)
    assert pairs(slow_messages(_pair_pings(0.05)), dist_km=1.0, tbin=900).height == 0


def test_fast_ships_do_not_meet():
    p = _pair_pings(0.005).with_columns(sog=pl.lit(10.0))
    assert slow_messages(p).height == 0


def test_encounter_features_and_partner_restriction():
    vessels = pl.DataFrame({"ship_id": ["A", "B"], "vessel_type": ["tanker", "bunker"], "length_m": [200.0, 80.0]})
    e = encounter_features(slow_messages(_pair_pings(0.005)), vessels)
    a = e.filter(pl.col("ship_id") == "A").row(0, named=True)
    assert a["enc_t_n"] == 1 and a["enc_t_ptype"] == "bunker" and a["enc_t_plen"] == 80.0
    only_b = encounter_features(slow_messages(_pair_pings(0.005)), vessels, partners=["B"])
    assert only_b["ship_id"].to_list() == ["A"]  # B's partner A is not an allowed partner


def test_identity_swap_detection():
    from dark_fleet.synthetic import make_tracks

    p = pl.concat([t.pings for t in make_tracks("identity_swap", "S") + make_tracks("transit", "T", seed=1)])
    sp = find_swap_pairs(p)
    assert sp.select("ship_id", "ship_id_b").rows() == [("S", "SB")]
    assert swapped_ships(sp) == {"S", "SB"} and swapped_ships(sp, partners=["SB"]) == {"S"}


def test_owner_features_pool_and_self():
    from dark_fleet.features.context import ContextTables

    v = pl.DataFrame(
        {
            "ship_id": ["P1", "P2", "T1"],
            "vessel_type": ["tanker", "cargo", "tanker"],
            "flag": ["IN", "LK", "PA"],
            "length_m": [1.0] * 3,
            "gross_tonnage": [1] * 3,
            "year_built": [2000] * 3,
            "owner_id": ["O"] * 3,
            "has_imo": [1, 0, 1],
        }
    )
    empty = {
        "registry_history": pl.DataFrame(
            schema={"ship_id": pl.String, "date": pl.Date, "field": pl.String, "old_value": pl.String, "new_value": pl.String}
        ),
        "port_calls": pl.DataFrame(schema={k: pl.String for k in ("ship_id", "port_id", "arrival", "departure")}),
        "ports": pl.DataFrame(schema={"port_id": pl.String, "region": pl.String, "lat": pl.Float64, "lon": pl.Float64, "kind": pl.String}),
        "protected_zones": zones_square(),
        "licences": pl.DataFrame(
            schema={"ship_id": pl.String, "sector_id": pl.String, "gear": pl.String, "valid_from": pl.Date, "valid_to": pl.Date}
        ),
    }
    ctx = ContextTables(vessels=v, **empty)
    out = owner_features(ctx, ["T1"], pool=["P1", "P2"], add_self=True).row(0, named=True)
    assert out["reg_owner_fleet"] == 3 and out["reg_owner_tanker_frac"] == pytest.approx(2 / 3)
    assert out["reg_owner_n_flags"] == 3 and out["reg_owner_imo_frac"] == pytest.approx(2 / 3)
    out = owner_features(ctx, ["T1"], pool=["P1", "P2"], add_self=False).row(0, named=True)
    assert out["reg_owner_fleet"] == 2 and out["reg_owner_tanker_frac"] == pytest.approx(0.5)
