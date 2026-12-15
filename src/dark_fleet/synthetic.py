"""Independently generated synthetic AIS data for examples and tests.

Nothing here is derived from the competition data. Tracks are simple kinematic sketches of a few behaviours
(transit, trawling, anchoring, drifting, going dark, position jumps, rendezvous, identity swap) on an
invented coastline with invented ports, protected zone, registry and licences. They exercise the code
paths; they say nothing about how accurate the model is on real or competition data.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl

from .constants import PING_COLUMNS
from .features.context import ContextTables

T0 = 1_791_158_400  # 2026-10-05 00:00 UTC
KN_DEG_PER_S = 1.852 / 111.2 / 3600  # degrees of latitude per second at one knot

BEHAVIOURS = ("transit", "trawling", "at_anchor", "drifting", "going_dark", "position_jump", "rendezvous", "identity_swap")

#: Invented ports on an invented coast in the target sea's coordinate frame ("BB").
PORTS = [
    ("SYN_H1", "BB", 13.10, 80.30, "commercial"),
    ("SYN_H2", "BB", 17.70, 83.30, "fishing"),
    ("SYN_H3", "BB", 21.80, 88.00, "commercial"),
    ("SYN_A1", "BB", 13.40, 80.70, "offshore_anchorage"),
]
ZONE_CENTRE, ZONE_RADIUS = (15.6, 82.0), 0.3


@dataclass
class SyntheticTrack:
    ship_id: str
    behaviour: str
    vessel_type: str
    pings: pl.DataFrame


def _track(
    rng,
    ship_id,
    start,
    heading_deg,
    speed_kn,
    hours,
    *,
    nav=0,
    mean_dt=600.0,
    turn=None,
    jitter=0.0,
    gap=None,
    jump=None,
    current=(0.0, 0.0),
    vessel="cargo",
    dest="SYN_H3",
):
    """Dead-reckoning track with irregular reporting, optional zig-zag turns, gap and position jump."""
    n_max = int(hours * 3600 / mean_dt * 2) + 10
    dts = rng.exponential(mean_dt, n_max).clip(20, None)
    ts = np.cumsum(dts)
    ts = ts[ts < hours * 3600].astype(np.int64)
    if gap is not None:  # remove messages inside [gap_start, gap_start + gap_len) hours
        g0, gl = gap[0] * 3600, gap[1] * 3600
        ts = ts[(ts < g0) | (ts >= g0 + gl)]
    lat, lon = np.empty(len(ts)), np.empty(len(ts))
    cog = np.empty(len(ts))
    la, lo, t_prev = start[0], start[1], 0
    for i, t in enumerate(ts):
        h = heading_deg
        if turn is not None:  # back-and-forth tows: reverse heading every `turn` hours
            h = heading_deg if int(t // (turn * 3600)) % 2 == 0 else (heading_deg + 180) % 360
        d = t - t_prev
        la += speed_kn * KN_DEG_PER_S * d * np.cos(np.radians(h)) + current[0] * KN_DEG_PER_S * d
        lo += speed_kn * KN_DEG_PER_S * d * np.sin(np.radians(h)) / np.cos(np.radians(la)) + current[1] * KN_DEG_PER_S * d
        lat[i], lon[i], cog[i], t_prev = la, lo, h, t
    lat = lat + rng.normal(0, jitter + 1e-4, len(ts))
    lon = lon + rng.normal(0, jitter + 1e-4, len(ts))
    if jump is not None:  # spoofed segment: positions shifted by `jump` degrees after a time
        k = ts >= jump[0] * 3600
        lat[k] += jump[1]
        lon[k] += jump[2]
    n = len(ts)
    sog = np.clip(speed_kn + rng.normal(0, 0.3, n), 0, None)
    shore = np.clip((lon - 80.0) * 90 + 5, 1, None)
    return pl.DataFrame(
        {
            "ship_id": [ship_id] * n,
            "ts": T0 + ts,
            "lat": lat,
            "lon": lon,
            "sog": sog,
            "cog": (cog + rng.normal(0, 3, n)) % 360,
            "heading": ((cog + rng.normal(0, 4, n)) % 360).astype(np.int16),
            "rot": np.full(n, -128, np.int16),
            "nav_status": np.full(n, nav, np.int8),
            "draught": np.full(n, 9.5 if vessel in ("cargo", "tanker") else 4.0),
            "msg_type": np.full(n, 1, np.int8),
            "receiver": np.where(shore < 60, "T", "S"),
            "rssi": -60 - 0.35 * shore + rng.normal(0, 2, n),
            "ais_class": ["A"] * n,
            "dim_bow": np.full(n, 80.0 if vessel in ("cargo", "tanker") else 18.0),
            "dim_stern": np.full(n, 20.0 if vessel in ("cargo", "tanker") else 6.0),
            "destination": [dest] * n,
            "wind_speed": rng.uniform(3, 9, n),
            "wave_height": rng.uniform(0.5, 2, n),
            "current_speed": np.full(n, float(np.hypot(*current))),
            "current_dir": np.full(n, float(np.degrees(np.arctan2(current[1], current[0])) % 360)),
            "depth_m": np.clip(shore * 15, 20, 4000),
            "dist_shore_km": shore,
            "is_night": (((ts // 3600) % 24) >= 18).astype(np.int8),
            "firmware": ["v3.0"] * n,
        }
    ).select(PING_COLUMNS)


def make_tracks(behaviour: str, ship_id: str, seed: int = 0) -> list[SyntheticTrack]:
    """Synthetic track(s) of one behaviour; rendezvous and identity swap return two ships (``<id>`` and ``<id>B``)."""
    return _make(behaviour, ship_id, np.random.default_rng(seed))


def _make(behaviour, ship_id, rng):
    o = rng.uniform(-0.4, 0.4, 2)
    if behaviour == "transit":
        return [SyntheticTrack(ship_id, behaviour, "cargo", _track(rng, ship_id, (14.0 + o[0], 81.5 + o[1]), 40, 12, 36))]
    if behaviour == "trawling":
        return [
            SyntheticTrack(
                ship_id,
                behaviour,
                "fishing",
                _track(
                    rng,
                    ship_id,
                    (16.5 + o[0], 82.8 + o[1]),
                    70,
                    3.2,
                    30,
                    nav=7,
                    turn=2.5,
                    current=(0.25, -0.1),
                    vessel="fishing",
                    dest="SYN_H2",
                ),
            )
        ]
    if behaviour == "at_anchor":
        return [
            SyntheticTrack(
                ship_id,
                behaviour,
                "tanker",
                _track(
                    rng, ship_id, (13.40 + o[0] / 20, 80.70 + o[1] / 20), 0, 0.05, 30, nav=1, jitter=0.002, vessel="tanker", dest="SYN_H1"
                ),
            )
        ]
    if behaviour == "drifting":
        return [
            SyntheticTrack(
                ship_id,
                behaviour,
                "cargo",
                _track(rng, ship_id, (15.0 + o[0], 84.0 + o[1]), 0, 0.0, 30, nav=2, current=(0.6, 0.5), jitter=0.001),
            )
        ]
    if behaviour == "going_dark":
        return [
            SyntheticTrack(
                ship_id,
                behaviour,
                "fishing",
                _track(rng, ship_id, (16.0 + o[0], 83.0 + o[1]), 120, 6, 48, gap=(12, 26), vessel="fishing", dest="SYN_H2"),
            )
        ]
    if behaviour == "position_jump":
        return [
            SyntheticTrack(
                ship_id,
                behaviour,
                "tanker",
                _track(rng, ship_id, (14.5 + o[0], 82.0 + o[1]), 30, 11, 36, jump=(14, 0.9, 0.7), vessel="tanker"),
            )
        ]
    if behaviour == "rendezvous":
        c = (17.0 + o[0], 85.5 + o[1])
        a = _track(rng, ship_id, c, 0, 0.3, 24, jitter=0.0005, vessel="tanker")
        b = _track(rng, ship_id + "B", (c[0] + 0.003, c[1] + 0.003), 0, 0.3, 24, jitter=0.0005, vessel="tanker")
        return [SyntheticTrack(ship_id, behaviour, "tanker", a), SyntheticTrack(ship_id + "B", behaviour, "tanker", b)]
    if behaviour == "identity_swap":
        p1, p2 = (14.8 + o[0], 81.8 + o[1]), (15.6 + o[0], 81.0 + o[1])
        a = _track(rng, ship_id, p1, 45, 10, 24)
        b = _track(rng, ship_id + "B", p2, 225, 10, 24)
        k = 12 * 3600 + T0  # identities exchanged half-way: each id continues on the other's track
        a2 = pl.concat([a.filter(pl.col("ts") < k), b.filter(pl.col("ts") >= k).with_columns(ship_id=pl.lit(ship_id))])
        b2 = pl.concat([b.filter(pl.col("ts") < k), a.filter(pl.col("ts") >= k).with_columns(ship_id=pl.lit(ship_id + "B"))])
        return [SyntheticTrack(ship_id, behaviour, "cargo", a2), SyntheticTrack(ship_id + "B", behaviour, "cargo", b2)]
    raise ValueError(f"unknown behaviour {behaviour!r}; choose from {BEHAVIOURS}")


def make_fleet(n_per_behaviour: int, prefix: str, seed: int = 0) -> list[SyntheticTrack]:
    """``n_per_behaviour`` tracks of every behaviour (paired behaviours add a partner ship)."""
    rng = np.random.default_rng(seed)
    out = []
    for k, b in enumerate(BEHAVIOURS):
        for i in range(n_per_behaviour):
            out += _make(b, f"{prefix}{k}{i:03d}", rng)
    return out


def make_context(tracks: list[SyntheticTrack], seed: int = 0) -> ContextTables:
    """Invented registry, registry history, port calls, ports, one protected zone and licences."""
    rng = np.random.default_rng(seed)
    ids = [t.ship_id for t in tracks]
    vt = [t.vessel_type for t in tracks]
    n = len(ids)
    length = np.where(np.isin(vt, ["cargo", "tanker"]), rng.uniform(120, 250, n), rng.uniform(15, 40, n))
    vessels = pl.DataFrame(
        {
            "ship_id": ids,
            "vessel_type": vt,
            "flag": rng.choice(["IN", "LK", "BD", "PA"], n).tolist(),
            "length_m": length,
            "gross_tonnage": (length**2 * 1.5).astype(np.int64),
            "year_built": rng.integers(1990, 2024, n),
            "owner_id": [f"SYN_O{k:02d}" for k in rng.integers(0, max(2, n // 4), n)],
            "has_imo": (np.isin(vt, ["cargo", "tanker"])).astype(np.int64),
        }
    )
    rh = pl.DataFrame(
        {
            "ship_id": ids[::3],
            "date": ["2026-03-01"] * len(ids[::3]),
            "field": ["flag"] * len(ids[::3]),
            "old_value": ["PA"] * len(ids[::3]),
            "new_value": ["IN"] * len(ids[::3]),
        }
    ).with_columns(pl.col("date").str.to_date())
    pc = pl.DataFrame(
        {"ship_id": ids, "port_id": ["SYN_H1"] * n, "arrival": ["2026-09-20T06:00:00"] * n, "departure": ["2026-09-22T18:00:00"] * n}
    )
    ports = pl.DataFrame(PORTS, schema=["port_id", "region", "lat", "lon", "kind"], orient="row")
    ang = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    zones = pl.DataFrame(
        {
            "zone_id": ["SYN_Z1"] * 24,
            "region": ["BB"] * 24,
            "vertex": np.arange(24, dtype=np.int64),
            "lat": ZONE_CENTRE[0] + ZONE_RADIUS * np.cos(ang),
            "lon": ZONE_CENTRE[1] + ZONE_RADIUS * np.sin(ang),
        }
    )
    fishing = [i for i, v in zip(ids, vt) if v == "fishing"]
    lic = pl.DataFrame(
        {
            "ship_id": fishing[::2],
            "sector_id": ["BB4-1"] * len(fishing[::2]),
            "gear": ["trawl"] * len(fishing[::2]),
            "valid_from": ["2026-06-01"] * len(fishing[::2]),
            "valid_to": ["2027-05-31"] * len(fishing[::2]),
        }
    ).with_columns(pl.col("valid_from", "valid_to").str.to_date())
    return ContextTables(vessels=vessels, registry_history=rh, port_calls=pc, ports=ports, protected_zones=zones, licences=lic)


def make_scenario(n_pool_per_behaviour: int = 4, n_batch_per_behaviour: int = 1, seed: int = 7):
    """A synthetic target-sea scenario: a reference pool, a batch to score, context tables and labelled ids.

    Returns ``(pings, context, train_ids, behaviours)`` where ``pings`` has ``unlab`` (pool) and ``test``
    (batch) message tables and ``behaviours`` maps batch ship ids to the behaviour they were drawn from.
    """
    pool = make_fleet(n_pool_per_behaviour, "SYNP", seed)
    batch = make_fleet(n_batch_per_behaviour, "SYNT", seed + 1)
    ctx = make_context(pool + batch, seed)
    pings = {"unlab": pl.concat([t.pings for t in pool]), "test": pl.concat([t.pings for t in batch])}
    return pings, ctx, [f"SYNL{i:04d}" for i in range(50)], {t.ship_id: t.behaviour for t in batch}
