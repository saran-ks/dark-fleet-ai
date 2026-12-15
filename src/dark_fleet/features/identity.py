"""Identity features: AIS identity swaps and owner-fleet aggregates."""

from __future__ import annotations

import polars as pl

from .context import ContextTables

JUMP_KN = 30.0  # implied speed above which consecutive positions count as a jump
SWAP_DT_S = 3 * 3600  # the two ships' jumps must happen within this time of each other
SWAP_KM = 30.0  # after the swap each ship is within this distance of the other's previous position


def find_swap_pairs(pings: pl.DataFrame) -> pl.DataFrame:
    """Exchange-matched identity-swap pairs.

    Candidates are ships with exactly one position jump (> 30 knots implied). Two candidates form a pair
    when their jumps are within 3 hours of each other and their positions are exchanged: each ship's new
    position lies within 30 km of the other ship's position before the jump.
    Returns ``ship_id, ship_id_b, ts, e1, e2`` with ``ship_id < ship_id_b``.
    """
    s = pl.col("ship_id")
    p = (
        pings.lazy()
        .select("ship_id", "ts", "lat", "lon", "sog", "dim_bow", "draught")
        .unique(["ship_id", "ts"])
        .sort("ship_id", "ts")
        .collect()
    )
    p = p.with_columns(
        lat_p=pl.col("lat").shift().over(s),
        lon_p=pl.col("lon").shift().over(s),
        ts_p=pl.col("ts").shift().over(s),
        bow_p=pl.col("dim_bow").shift().over(s),
        dr_p=pl.col("draught").shift().over(s),
    )
    p = p.with_columns(
        dkm=(
            ((pl.col("lat") - pl.col("lat_p")) * 111.2) ** 2
            + ((pl.col("lon") - pl.col("lon_p")) * 111.2 * (pl.col("lat") * 0.01745).cos()) ** 2
        ).sqrt(),
        dt=pl.col("ts") - pl.col("ts_p"),
    )
    j = p.filter((pl.col("dt") > 0) & (pl.col("dkm") / (pl.col("dt") / 3600) / 1.852 > JUMP_KN))
    nj = j.group_by("ship_id").len()
    one = j.join(nj.filter(pl.col("len") == 1), on="ship_id").select("ship_id", "ts", "lat", "lon", "lat_p", "lon_p", "dkm")
    a = one.join(one, how="cross", suffix="_b").filter(pl.col("ship_id") < pl.col("ship_id_b"))
    a = a.filter((pl.col("ts") - pl.col("ts_b")).abs() < SWAP_DT_S).with_columns(
        e1=(((pl.col("lat") - pl.col("lat_p_b")) * 111) ** 2 + ((pl.col("lon") - pl.col("lon_p_b")) * 111) ** 2).sqrt(),
        e2=(((pl.col("lat_b") - pl.col("lat_p")) * 111) ** 2 + ((pl.col("lon_b") - pl.col("lon_p")) * 111) ** 2).sqrt(),
    )
    m = a.filter((pl.col("e1") < SWAP_KM) & (pl.col("e2") < SWAP_KM))
    return m.select("ship_id", "ship_id_b", "ts", "e1", "e2")


def swapped_ships(swap_pairs: pl.DataFrame, partners: list[str] | None = None) -> set[str]:
    """Ships with a swap partner; ``partners`` restricts which ships may count as the partner."""
    both = pl.concat(
        [
            swap_pairs.select("ship_id", "ship_id_b"),
            swap_pairs.select(pl.col("ship_id_b").alias("ship_id"), pl.col("ship_id").alias("ship_id_b")),
        ]
    )
    if partners is not None:
        both = both.filter(pl.col("ship_id_b").is_in(partners))
    return set(both["ship_id"].to_list())


def owner_features(ctx: ContextTables, ships: list[str], pool: list[str], add_self: bool) -> pl.DataFrame:
    """Owner-fleet aggregates computed over a reference ``pool`` of ships.

    ``add_self=True`` adds each ship to its own owner's pool, using only its own registry data; it is used
    for ships outside the pool so that no such ship influences another ship's features.
    """
    v = ctx.vessels
    nrh = ctx.registry_history.group_by("ship_id").len().rename({"len": "nrh"})
    v = v.join(nrh, on="ship_id", how="left").with_columns(
        pl.col("nrh").fill_null(0), tk=(pl.col("vessel_type") == "tanker").cast(pl.Float64), imo=pl.col("has_imo").cast(pl.Float64)
    )
    agg = (
        v.filter(pl.col("ship_id").is_in(pool))
        .group_by("owner_id")
        .agg(n=pl.len(), tk=pl.col("tk").sum(), imo=pl.col("imo").sum(), nrh=pl.col("nrh").sum(), flags=pl.col("flag").unique())
    )
    x = (
        v.filter(pl.col("ship_id").is_in(ships))
        .select("ship_id", "owner_id", "flag", s_tk="tk", s_imo="imo", s_nrh="nrh")
        .join(agg, on="owner_id", how="left")
    )
    x = x.with_columns(pl.col("n", "tk", "imo", "nrh").fill_null(0), pl.col("flags").fill_null(pl.lit([], dtype=pl.List(pl.String))))
    a = 1 if add_self else 0
    n = pl.col("n") + a
    return x.select(
        "ship_id",
        reg_owner_fleet=n.cast(pl.UInt32),
        reg_owner_tanker_frac=(pl.col("tk") + a * pl.col("s_tk")) / n,
        reg_owner_n_flags=(
            pl.col("flags")
            .list.concat(pl.concat_list("flag") if add_self else pl.lit([], dtype=pl.List(pl.String)))
            .list.unique()
            .list.len()
        ).cast(pl.UInt32),
        reg_owner_imo_frac=(pl.col("imo") + a * pl.col("s_imo")) / n,
        reg_owner_chg_rate=(pl.col("nrh") + a * pl.col("s_nrh")) / n,
    )
