"""Ship-to-ship encounters: two slow ships close together at the same time.

Slow messages are keyed by (time bin, 0.05-degree cell) on two half-cell-offset grids, so pairs straddling a
cell boundary are not missed. Messages sharing a key are paired when they are under ``dist_km`` apart and
under 20 minutes apart in time. A pair's duration is the number of distinct time bins it was together.
"""

from __future__ import annotations

import polars as pl

CELL = 0.05  # degrees
MAX_DT_S = 1200  # seconds between the two messages of a matched pair
PREFILTER_SOG = 4.0  # knots: only messages slower than this enter the matching

#: Encounter definitions used by the model: name -> (distance km, time bin s, minimum bins together).
#: (The development code also listed a 6-knot limit for "l"; messages were already filtered at
#: ``PREFILTER_SOG`` = 4 knots before matching, so it had no effect on the features the model uses.)
ENCOUNTER_DEFS: dict[str, tuple[float, int, int]] = {"t": (1.0, 900, 3), "m": (2.0, 900, 3), "l": (3.0, 1800, 2)}


def slow_messages(pings: pl.DataFrame, sog_max: float = PREFILTER_SOG) -> pl.DataFrame:
    """Distinct (ship, time) messages slower than ``sog_max``: ``ship_id, ts, lat, lon, sog``."""
    return pings.lazy().select("ship_id", "ts", "lat", "lon", "sog").filter(pl.col("sog") < sog_max).unique(["ship_id", "ts"]).collect()


def pairs(p: pl.DataFrame, dist_km: float = 2.0, tbin: int = 900, cell: float = CELL) -> pl.DataFrame:
    """Candidate encounter pairs with ``ship_id < ship_id_b``: bins together, closest and median distance,
    first and last bin."""
    out = []
    for off in (0.0, cell / 2):
        k = p.with_columns(
            tb=(pl.col("ts") // tbin),
            ci=((pl.col("lat") + off) / cell).floor().cast(pl.Int32),
            cj=((pl.col("lon") + off) / cell).floor().cast(pl.Int32),
        )
        j = k.join(k, on=["tb", "ci", "cj"], suffix="_b").filter(pl.col("ship_id") < pl.col("ship_id_b"))
        j = (
            j.filter((pl.col("ts") - pl.col("ts_b")).abs() < MAX_DT_S)
            .with_columns(
                d_km=(
                    ((pl.col("lat") - pl.col("lat_b")) * 111.2) ** 2
                    + ((pl.col("lon") - pl.col("lon_b")) * 111.2 * (pl.col("lat") * 0.01745).cos()) ** 2
                ).sqrt()
            )
            .filter(pl.col("d_km") < dist_km)
            .select("ship_id", "ship_id_b", "tb", "d_km")
        )
        out.append(j)
    j = pl.concat(out)
    return j.group_by("ship_id", "ship_id_b").agg(
        n_bins=pl.col("tb").n_unique(),
        d_min=pl.col("d_km").min(),
        d_med=pl.col("d_km").median(),
        tb_first=pl.col("tb").min(),
        tb_last=pl.col("tb").max(),
    )


def encounter_features(slow: pl.DataFrame, vessels: pl.DataFrame, partners: list[str] | None = None) -> pl.DataFrame:
    """Per-ship encounter features for the three definitions in :data:`ENCOUNTER_DEFS`.

    For each definition: number of partners, longest encounter (bins), closest approach, and type and length
    of the main partner (longest, then closest, then lowest id). ``partners`` restricts which ships may
    count as partners (e.g. only the unlabelled reference pool); ``None`` allows every ship.
    """
    vt = vessels.select("ship_id", "vessel_type", "length_m")
    out = []
    for name, (dist, tb, mb) in ENCOUNTER_DEFS.items():
        e = pairs(slow, dist, tb).filter(pl.col("n_bins") >= mb)
        both = pl.concat([e, e.rename({"ship_id": "ship_id_b", "ship_id_b": "ship_id"}).select(e.columns)])
        if partners is not None:
            both = both.filter(pl.col("ship_id_b").is_in(partners))
        both = both.join(vt.rename({"ship_id": "ship_id_b", "vessel_type": "pt", "length_m": "pl"}), on="ship_id_b", how="left")
        out.append(
            both.sort(["n_bins", "d_min", "ship_id_b"], descending=[True, False, False])
            .group_by("ship_id")
            .agg(
                pl.len().alias(f"enc_{name}_n"),
                pl.col("n_bins").max().alias(f"enc_{name}_bins"),
                pl.col("d_min").min().alias(f"enc_{name}_dmin"),
                pl.col("pt").first().alias(f"enc_{name}_ptype"),
                pl.col("pl").first().alias(f"enc_{name}_plen"),
            )
        )
    res = out[0]
    for a in out[1:]:
        res = res.join(a, on="ship_id", how="full", coalesce=True)
    return res
