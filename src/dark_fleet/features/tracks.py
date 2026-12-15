"""Per-ship track features: reporting, kinematics, navigation status, environment, licences and registry.

One row per ship. Columns prefixed ``geo_`` hold absolute positions and are not used by the model.
"""

from __future__ import annotations

import numpy as np
import polars as pl

from .context import ContextTables, check_pings

R_KM = 6371.0088
KN = 1.852  # km/h per knot

#: Fishing-sector grid: 2 x 2 degree cells from 8 N, 8 rows x 7 columns, west edge per sea.
SECTOR_LON0 = {"AS": 60.0, "BB": 80.0}


def zone_polygons(zones: pl.DataFrame) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Protected-zone polygons as (lat, lon) vertex arrays, vertices in their listed order."""
    z = zones.sort("zone_id", "vertex")
    return {k: (g["lat"].to_numpy(), g["lon"].to_numpy()) for (k,), g in z.group_by("zone_id", maintain_order=True)}


def in_poly(lat: np.ndarray, lon: np.ndarray, plat: np.ndarray, plon: np.ndarray) -> np.ndarray:
    """Point-in-polygon by ray casting, vectorised over points, with a bounding-box prefilter."""
    out = np.zeros(lat.shape[0], bool)
    m = (lat >= plat.min()) & (lat <= plat.max()) & (lon >= plon.min()) & (lon <= plon.max())
    if not m.any():
        return out
    y, x = lat[m], lon[m]
    inside = np.zeros(y.shape[0], bool)
    n = len(plat)
    j = n - 1
    for i in range(n):
        yi, xi, yj, xj = plat[i], plon[i], plat[j], plon[j]
        c = ((yi > y) != (yj > y)) & (x < (xj - xi) * (y - yi) / (yj - yi + 1e-12) + xi)
        inside ^= c
        j = i
    out[m] = inside
    return out


def sector_ids(lat: np.ndarray, lon: np.ndarray, region: str) -> np.ndarray:
    """Fishing-sector id ``<region><row>-<col>`` of each position, or None outside the grid."""
    lon0 = SECTOR_LON0[region]
    sec_i = np.floor((lat - 8) / 2).astype(int)
    sec_j = np.floor((lon - lon0) / 2).astype(int)
    valid = (sec_i >= 0) & (sec_i < 8) & (sec_j >= 0) & (sec_j < 7)
    return np.where(valid, np.char.add(np.char.add(f"{region}", sec_i.astype(str)), np.char.add("-", sec_j.astype(str))), None)


def ping_level(pings: pl.DataFrame, zones: pl.DataFrame, region: str) -> tuple[pl.DataFrame, pl.DataFrame]:
    """De-duplicate messages per (ship, time), sort them and tag protected-zone membership and sector.

    Returns the message table and the raw message count per ship (before de-duplication).
    """
    check_pings(pings)
    df = pings
    n_raw = df.group_by("ship_id").len().rename({"len": "n_raw"})
    df = df.unique(["ship_id", "ts"], keep="first").sort("ship_id", "ts")
    lat, lon = df["lat"].to_numpy(), df["lon"].to_numpy()
    inz = np.zeros(len(df), bool)
    for _, (pa, po) in zone_polygons(zones).items():
        inz |= in_poly(lat, lon, pa, po)
    df = df.with_columns(pl.Series("in_mpa", inz), pl.Series("sector_id", sector_ids(lat, lon, region), dtype=pl.String))
    return df, n_raw


def track_features(df: pl.DataFrame) -> pl.DataFrame:
    """Kinematic, reporting, navigation-status and environmental summaries per ship."""
    s = pl.col("ship_id")
    rad = np.pi / 180
    d = (
        df.with_columns(
            dt=pl.col("ts").diff().over(s),
            lat_p=pl.col("lat").shift().over(s),
            lon_p=pl.col("lon").shift().over(s),
            cog_p=pl.col("cog").shift().over(s),
            sog_p=pl.col("sog").shift().over(s),
            nav_p=pl.col("nav_status").shift().over(s),
            draught_p=pl.col("draught").shift().over(s),
        )
        .with_columns(
            dist_km=2
            * R_KM
            * (
                (
                    ((pl.col("lat") - pl.col("lat_p")) * rad / 2).sin() ** 2
                    + (pl.col("lat") * rad).cos()
                    * (pl.col("lat_p") * rad).cos()
                    * (((pl.col("lon") - pl.col("lon_p")) * rad / 2).sin() ** 2)
                )
                .sqrt()
                .arcsin()
            ),
            bearing=(
                pl.arctan2(
                    ((pl.col("lon") - pl.col("lon_p")) * rad).sin() * (pl.col("lat") * rad).cos(),
                    (pl.col("lat_p") * rad).cos() * (pl.col("lat") * rad).sin()
                    - (pl.col("lat_p") * rad).sin() * (pl.col("lat") * rad).cos() * ((pl.col("lon") - pl.col("lon_p")) * rad).cos(),
                )
                / rad
                + 360
            )
            % 360,
            dcog=(((pl.col("cog") - pl.col("cog_p") + 540) % 360) - 180).abs(),
            hdg_cog=pl.when(pl.col("heading") != 511).then((((pl.col("heading") - pl.col("cog") + 540) % 360) - 180).abs()),
            cur_cog=(((pl.col("current_dir") - pl.col("cog") + 540) % 360) - 180).abs(),
        )
        .with_columns(
            impl_kn=pl.when(pl.col("dt") > 0).then(pl.col("dist_km") / (pl.col("dt") / 3600) / KN),
            brg_cog=pl.when(pl.col("dist_km") > 0.2).then((((pl.col("bearing") - pl.col("cog") + 540) % 360) - 180).abs()),
            turn_rate=pl.when(pl.col("dt") > 0).then(pl.col("dcog") / (pl.col("dt") / 60)),
            accel=pl.when(pl.col("dt") > 0).then((pl.col("sog") - pl.col("sog_p")).abs() / (pl.col("dt") / 60)),
        )
    )
    slow = pl.col("sog") < 1
    f = d.group_by("ship_id").agg(
        n=pl.len(),
        hours=(pl.col("ts").max() - pl.col("ts").min()) / 3600,
        ts_start=pl.col("ts").min(),
        dt_med=pl.col("dt").median(),
        dt_p90=pl.col("dt").quantile(0.9),
        gap_max_h=pl.col("dt").max() / 3600,
        n_gap_1h=(pl.col("dt") > 3600).sum(),
        n_gap_3h=(pl.col("dt") > 3 * 3600).sum(),
        n_gap_6h=(pl.col("dt") > 6 * 3600).sum(),
        gap_time_frac=pl.col("dt").filter(pl.col("dt") > 3600).sum() / (pl.col("ts").max() - pl.col("ts").min() + 1),
        sog_mean=pl.col("sog").mean(),
        sog_std=pl.col("sog").std(),
        sog_p10=pl.col("sog").quantile(0.1),
        sog_p50=pl.col("sog").median(),
        sog_p90=pl.col("sog").quantile(0.9),
        sog_max=pl.col("sog").max(),
        f_sog_lt05=(pl.col("sog") < 0.5).mean(),
        f_sog_lt1=slow.mean(),
        f_sog_1_5=((pl.col("sog") >= 1) & (pl.col("sog") < 5)).mean(),
        f_sog_2_4=((pl.col("sog") >= 2) & (pl.col("sog") < 4.5)).mean(),
        f_sog_gt8=(pl.col("sog") > 8).mean(),
        impl_med=pl.col("impl_kn").median(),
        impl_p95=pl.col("impl_kn").quantile(0.95),
        impl_max=pl.col("impl_kn").max(),
        n_jump30=(pl.col("impl_kn") > 30).sum(),
        n_jump60=(pl.col("impl_kn") > 60).sum(),
        impl_minus_sog_med=(pl.col("impl_kn") - (pl.col("sog") + pl.col("sog_p")) / 2).median(),
        impl_minus_sog_absmean=(pl.col("impl_kn") - (pl.col("sog") + pl.col("sog_p")) / 2).abs().mean(),
        brg_cog_med=pl.col("brg_cog").median(),
        brg_cog_mean=pl.col("brg_cog").mean(),
        dcog_mean=pl.col("dcog").mean(),
        dcog_med=pl.col("dcog").median(),
        f_dcog_gt45=(pl.col("dcog") > 45).mean(),
        turn_rate_mean=pl.col("turn_rate").mean(),
        accel_mean=pl.col("accel").mean(),
        hdg_cog_mean=pl.col("hdg_cog").mean(),
        hdg_cog_slow=pl.col("hdg_cog").filter(slow).mean(),
        f_hdg511=(pl.col("heading") == 511).mean(),
        f_rot_na=(pl.col("rot") == -128).mean(),
        rot_absmean=pl.col("rot").filter(pl.col("rot") != -128).abs().mean(),
        cur_cog_slow=pl.col("cur_cog").filter(slow).mean(),
        cur_cog_drift=pl.col("cur_cog").filter((pl.col("sog") > 0.3) & (pl.col("sog") < 3)).mean(),
        sog_vs_cur=(pl.col("sog") - pl.col("current_speed")).filter(pl.col("sog") < 3).abs().mean(),
        path_km=pl.col("dist_km").sum(),
        net_km=pl.lit(0.0),  # filled below
        lat0=pl.col("lat").first(),
        lon0=pl.col("lon").first(),
        lat1=pl.col("lat").last(),
        lon1=pl.col("lon").last(),
        lat_std=pl.col("lat").std(),
        lon_std=pl.col("lon").std(),
        geo_lat_mean=pl.col("lat").mean(),
        geo_lon_mean=pl.col("lon").mean(),
        **{f"f_nav{k}": (pl.col("nav_status") == k).mean() for k in (0, 1, 2, 5, 7, 8, 15)},
        n_nav_change=(pl.col("nav_status") != pl.col("nav_p")).sum(),
        nav7_moving=((pl.col("nav_status") == 7) & (pl.col("sog") > 1)).mean(),
        nav1_moving=((pl.col("nav_status") == 1) & (pl.col("sog") > 2)).mean(),
        nav0_slow=((pl.col("nav_status") == 0) & slow).mean(),
        draught_mean=pl.col("draught").mean(),
        draught_std=pl.col("draught").std(),
        n_draught_change=(pl.col("draught") != pl.col("draught_p")).sum(),
        dim_bow=pl.col("dim_bow").first(),
        dim_stern=pl.col("dim_stern").first(),
        n_dim=pl.col("dim_bow").n_unique(),
        f_msg18=(pl.col("msg_type") == 18).mean(),
        f_msg3=(pl.col("msg_type") == 3).mean(),
        f_recv_T=(pl.col("receiver") == "T").mean(),
        rssi_mean=pl.col("rssi").mean(),
        rssi_std=pl.col("rssi").std(),
        rssi_T_mean=pl.col("rssi").filter(pl.col("receiver") == "T").mean(),
        wind_mean=pl.col("wind_speed").mean(),
        wave_mean=pl.col("wave_height").mean(),
        cur_speed_mean=pl.col("current_speed").mean(),
        depth_mean=pl.col("depth_m").mean(),
        depth_min=pl.col("depth_m").min(),
        depth_max=pl.col("depth_m").max(),
        shore_mean=pl.col("dist_shore_km").mean(),
        shore_min=pl.col("dist_shore_km").min(),
        shore_max=pl.col("dist_shore_km").max(),
        shore_std=pl.col("dist_shore_km").std(),
        f_night=pl.col("is_night").mean(),
        sog_night=pl.col("sog").filter(pl.col("is_night") == 1).mean(),
        sog_day=pl.col("sog").filter(pl.col("is_night") == 0).mean(),
        nav7_night=(pl.col("nav_status") == 7).filter(pl.col("is_night") == 1).mean(),
        firmware=pl.col("firmware").first(),
        ais_class=pl.col("ais_class").first(),
        destination=pl.col("destination").first(),
        f_in_mpa=pl.col("in_mpa").mean(),
        n_in_mpa=pl.col("in_mpa").sum(),
        f_in_mpa_slow=(pl.col("in_mpa") & (pl.col("sog") < 5)).mean(),
        n_sectors=pl.col("sector_id").n_unique(),
        main_sector=pl.col("sector_id").mode().min(),
    )
    f = (
        f.with_columns(
            net_km=2
            * R_KM
            * (
                (
                    ((pl.col("lat1") - pl.col("lat0")) * rad / 2).sin() ** 2
                    + (pl.col("lat1") * rad).cos()
                    * (pl.col("lat0") * rad).cos()
                    * (((pl.col("lon1") - pl.col("lon0")) * rad / 2).sin() ** 2)
                )
                .sqrt()
                .arcsin()
            ),
            rgyr_km=111.0 * (pl.col("lat_std") ** 2 + pl.col("lon_std") ** 2).sqrt(),
            sog_night_minus_day=pl.col("sog_night") - pl.col("sog_day"),
        )
        .with_columns(
            straightness=pl.col("net_km") / (pl.col("path_km") + 1e-6),
            path_per_h=pl.col("path_km") / (pl.col("hours") + 1e-6),
            msgs_per_h=pl.col("n") / (pl.col("hours") + 1e-6),
            ant_len=pl.col("dim_bow") + pl.col("dim_stern"),
        )
        .drop("lat0", "lon0", "lat1", "lon1")
    )
    return f


def licence_features(df: pl.DataFrame, licences: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Per-message licence validity (any licence valid that day; valid for that sector) and licence summaries."""
    li = licences
    p = df.select("ship_id", "ts", "sector_id", "sog", "nav_status").with_row_index("rid").with_columns(date=pl.from_epoch("ts").dt.date())
    j = p.join(li, on="ship_id", how="inner")
    j = j.with_columns(
        ok_any=(pl.col("date") >= pl.col("valid_from")) & (pl.col("date") <= pl.col("valid_to")),
    ).with_columns(ok_sec=pl.col("ok_any") & (pl.col("sector_id") == pl.col("sector_id_right")))
    perping = j.group_by("rid").agg(pl.col("ok_any").any(), pl.col("ok_sec").any())
    p = p.join(perping, on="rid", how="left").with_columns(pl.col("ok_any", "ok_sec").fill_null(False))
    fishing = (pl.col("nav_status") == 7) | ((pl.col("sog") > 1) & (pl.col("sog") < 5))
    lf = p.group_by("ship_id").agg(
        lic_ok_any_frac=pl.col("ok_any").mean(),
        lic_ok_sec_frac=pl.col("ok_sec").mean(),
        lic_ok_sec_fishing=pl.col("ok_sec").filter(fishing).mean(),
    )
    ls = li.group_by("ship_id").agg(
        n_lic=pl.len(),
        n_lic_gear=pl.col("gear").n_unique(),
        lic_trawl=(pl.col("gear") == "trawl").any(),
        lic_longline=(pl.col("gear") == "longline").any(),
        lic_purse=(pl.col("gear") == "purse_seine").any(),
        lic_days=(pl.col("valid_to") - pl.col("valid_from")).dt.total_days().mean(),
    )
    return lf, ls


def side_features(f: pl.DataFrame, ctx: ContextTables) -> pl.DataFrame:
    """Join vessel registry, registry-history and port-call summaries to the per-ship table."""
    v, rh, pc, ports = ctx.vessels, ctx.registry_history, ctx.port_calls, ctx.ports
    pc = pc.with_columns(pl.col("arrival", "departure").str.to_datetime(time_unit="us")).join(
        ports.select("port_id", "kind"), on="port_id", how="left"
    )
    rhf = rh.group_by("ship_id").agg(
        n_reg=pl.len(),
        n_flag_chg=(pl.col("field") == "flag").sum(),
        n_name_chg=(pl.col("field") == "name").sum(),
        last_reg_date=pl.col("date").max(),
        n_flags_seen=pl.col("new_value").filter(pl.col("field") == "flag").n_unique(),
    )
    t0 = f.select("ship_id", "ts_start").with_columns(t0=pl.from_epoch("ts_start"))
    pcf = (
        pc.join(t0, on="ship_id")
        .group_by("ship_id")
        .agg(
            n_pc=pl.len(),
            n_pc_fishing=(pl.col("kind") == "fishing").sum(),
            n_pc_comm=(pl.col("kind") == "commercial").sum(),
            n_pc_offshore=(pl.col("kind") == "offshore_anchorage").sum(),
            pc_days_since_last=((pl.col("t0") - pl.col("departure").max()).dt.total_hours() / 24).first(),
            pc_mean_stay_h=(pl.col("departure") - pl.col("arrival")).dt.total_hours().mean(),
            pc_after_start=(pl.col("arrival") > pl.col("t0")).sum(),
        )
    )
    out = f.join(v, on="ship_id", how="left").join(rhf, on="ship_id", how="left").join(pcf, on="ship_id", how="left")
    out = out.with_columns(
        pl.col("n_reg", "n_flag_chg", "n_name_chg", "n_pc", "n_pc_fishing", "n_pc_comm", "n_pc_offshore", "pc_after_start").fill_null(0),
        days_since_reg=(pl.from_epoch("ts_start").dt.date() - pl.col("last_reg_date")).dt.total_days(),
        age=2026 - pl.col("year_built"),
        ant_len_ratio=pl.col("ant_len") / pl.col("length_m"),
    ).drop("last_reg_date")
    return out


def dest_kind(f: pl.DataFrame, ports: pl.DataFrame) -> pl.DataFrame:
    """Kind of the declared destination port (commercial, fishing or offshore anchorage)."""
    return f.join(ports.select(pl.col("port_id").alias("destination"), pl.col("kind").alias("dest_kind")), on="destination", how="left")


def build_track_table(pings: pl.DataFrame, ctx: ContextTables, region: str) -> pl.DataFrame:
    """Complete per-ship track table (``v0``) for the messages of one sea."""
    df, n_raw = ping_level(pings, ctx.protected_zones, region)
    f = track_features(df).join(n_raw, on="ship_id")
    f = f.with_columns(n_dup=pl.col("n_raw") - pl.col("n"))
    lf, ls = licence_features(df, ctx.licences)
    del df
    f = (
        f.join(lf, on="ship_id", how="left")
        .join(ls, on="ship_id", how="left")
        .with_columns(pl.col("n_lic", "n_lic_gear").fill_null(0), pl.col("lic_trawl", "lic_longline", "lic_purse").fill_null(False))
    )
    return dest_kind(side_features(f, ctx), ctx.ports)
