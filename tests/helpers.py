"""Hand-built AIS message tables for unit tests."""

import numpy as np
import polars as pl

from dark_fleet.constants import PING_COLUMNS

T0 = 1_791_158_400


def pings(ship_id, ts, lat, lon, **cols) -> pl.DataFrame:
    """Messages for one ship; any column not given gets a neutral default."""
    n = len(ts)
    d = {
        "ship_id": [ship_id] * n,
        "ts": [T0 + int(t) for t in ts],
        "lat": [None if x is None else float(x) for x in lat],
        "lon": [None if x is None else float(x) for x in lon],
        "sog": [10.0] * n,
        "cog": [0.0] * n,
        "heading": [0] * n,
        "rot": [-128] * n,
        "nav_status": [0] * n,
        "draught": [8.0] * n,
        "msg_type": [1] * n,
        "receiver": ["S"] * n,
        "rssi": [-100.0] * n,
        "ais_class": ["A"] * n,
        "dim_bow": [50.0] * n,
        "dim_stern": [10.0] * n,
        "destination": ["P1"] * n,
        "wind_speed": [5.0] * n,
        "wave_height": [1.0] * n,
        "current_speed": [0.0] * n,
        "current_dir": [0.0] * n,
        "depth_m": [100.0] * n,
        "dist_shore_km": [20.0] * n,
        "is_night": [0] * n,
        "firmware": ["v3.0"] * n,
    }
    for k, v in cols.items():
        d[k] = list(v) if np.ndim(v) else [v] * n
    return (
        pl.DataFrame(d)
        .with_columns(pl.col("heading", "rot").cast(pl.Int16), pl.col("nav_status", "msg_type", "is_night").cast(pl.Int8))
        .select(PING_COLUMNS)
    )


def zones_square(region="BB") -> pl.DataFrame:
    """A 1 x 1 degree square protected zone at 15-16 N, 82-83 E."""
    lat, lon = [15.0, 15.0, 16.0, 16.0], [82.0, 83.0, 83.0, 82.0]
    return pl.DataFrame({"zone_id": ["Z"] * 4, "region": [region] * 4, "vertex": list(range(4)), "lat": lat, "lon": lon})
