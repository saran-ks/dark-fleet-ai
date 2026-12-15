"""Behavioural features: reporting gaps, kinematic consistency, identity change points, 2-hour regimes,
coast- and port-relative geometry, licence and protected-zone context, registry aggregates and
domain-normalised ranks.

Prefixes: ``gap_`` ``kin_`` ``idn_`` ``seg_`` ``geo2_`` ``lic2_`` ``reg_`` ``dn_``. Gap thresholds and
domain-normalised ranks are relative to a *reference pool* of the same sea, so these features describe a
ship relative to the fleet it was observed with.
"""

from __future__ import annotations

import numpy as np
import polars as pl

from .context import ContextTables

R_KM = 6371.0088
RAD = np.pi / 180
s = pl.col("ship_id")

#: Columns ranked within (sea, vessel type) by :func:`domain_norm`.
DN_COLUMNS = (
    "sog_mean",
    "sog_p50",
    "sog_p90",
    "sog_p10",
    "sog_std",
    "length_m",
    "gross_tonnage",
    "dt_med",
    "msgs_per_h",
    "rssi_mean",
    "impl_med",
    "path_per_h",
    "draught_mean",
    "depth_mean",
    "shore_mean",
    "wind_mean",
    "gap_max_h",
    "n_gap_1h",
    "f_recv_T",
    "dcog_mean",
    "rgyr_km",
    "seg_m_max",
    "geo2_dport_mean",
)
#: A reference group with fewer ships than this leaves its ranks missing.
DN_MIN_REFERENCE = 20


def hav(lat1, lon1, lat2, lon2):
    """Great-circle distance in km between two positions (polars expressions)."""
    return (
        2
        * R_KM
        * (
            (((lat2 - lat1) * RAD / 2).sin() ** 2 + (lat1 * RAD).cos() * (lat2 * RAD).cos() * (((lon2 - lon1) * RAD / 2).sin() ** 2))
            .sqrt()
            .arcsin()
        )
    )


def dt_p99(reference_pings: pl.DataFrame) -> float:
    """99th percentile of the time between consecutive messages of a ship, over a reference pool (seconds)."""
    return (
        reference_pings.lazy()
        .unique(["ship_id", "ts"])
        .sort("ship_id", "ts")
        .select(pl.col("ts").diff().over("ship_id").alias("dt"))
        .select(pl.col("dt").quantile(0.99))
        .collect()
        .item()
    )


def add_ping_context(df: pl.DataFrame, sea: str, ports: pl.DataFrame, zones: pl.DataFrame) -> pl.DataFrame:
    """Distances to the nearest harbour, the offshore anchorage, the declared destination and the nearest
    protected zone, plus course in a mirror-invariant frame (the open sea always lies to the west)."""
    ports = ports.filter(pl.col("region") == sea)
    harb = ports.filter(pl.col("kind") != "offshore_anchorage")
    anch = ports.filter(pl.col("kind") == "offshore_anchorage").row(0, named=True)
    d_ports = [hav(pl.col("lat"), pl.col("lon"), pl.lit(r["lat"]), pl.lit(r["lon"])) for r in harb.iter_rows(named=True)]
    df = df.join(
        ports.select(pl.col("port_id").alias("destination"), pl.col("lat").alias("dlat"), pl.col("lon").alias("dlon")),
        on="destination",
        how="left",
    )
    z = zones.filter(pl.col("region") == sea)
    zc = z.group_by("zone_id").agg(pl.col("lat").mean().alias("zl"), pl.col("lon").mean().alias("zo"), pl.col("lat"), pl.col("lon"))
    zexpr = []
    for r in zc.iter_rows(named=True):
        rad = float(
            np.mean([np.hypot((a - r["zl"]) * 111, (b - r["zo"]) * 111 * np.cos(r["zl"] * RAD)) for a, b in zip(r["lat"], r["lon"])])
        )
        zexpr.append(hav(pl.col("lat"), pl.col("lon"), pl.lit(r["zl"]), pl.lit(r["zo"])) - rad)
    mirror = 1 if sea == "AS" else -1
    df = df.with_columns(
        d_port=pl.min_horizontal(d_ports),
        d_anch=hav(pl.col("lat"), pl.col("lon"), pl.lit(anch["lat"]), pl.lit(anch["lon"])),
        d_dest=hav(pl.col("lat"), pl.col("lon"), pl.col("dlat"), pl.col("dlon")),
        d_mpa=pl.max_horizontal(pl.min_horizontal(zexpr), pl.lit(0.0)),
        cog_c=((mirror * pl.col("cog")) % 360),
    )
    return df


def ping_derivs(df: pl.DataFrame, p99: float) -> pl.DataFrame:
    """Per-message derived quantities: displacement, implied speed, gaps, speed mismatches, jumps,
    offshore velocity and the residual of received signal strength against distance from shore."""
    df = (
        df.with_columns(
            dt=pl.col("ts").diff().over(s).cast(pl.Float64),
            lat_p=pl.col("lat").shift().over(s),
            lon_p=pl.col("lon").shift().over(s),
            sog_p=pl.col("sog").shift().over(s),
            sog_n=pl.col("sog").shift(-1).over(s),
            shore_p=pl.col("dist_shore_km").shift().over(s),
            draught_p=pl.col("draught").shift().over(s),
            idx=pl.int_range(pl.len()).over(s),
            n=pl.len().over(s),
        )
        .with_columns(
            dkm=hav(pl.col("lat_p"), pl.col("lon_p"), pl.col("lat"), pl.col("lon")),
            dn_km=(pl.col("lat") - pl.col("lat_p")) * 111.2,
            de_km=(pl.col("lon") - pl.col("lon_p")) * 111.2 * (pl.col("lat") * RAD).cos(),
        )
        .with_columns(
            impl=pl.when(pl.col("dt") > 30).then(pl.col("dkm") / (pl.col("dt") / 3600) / 1.852),
            exp_km=(pl.col("sog") + pl.col("sog_p")) / 2 * 1.852 * pl.col("dt") / 3600,
            is_gap=pl.col("dt") > p99,
            is_gap6=pl.col("dt") > 6 * 3600,
        )
        .with_columns(
            mism=(pl.col("impl") - (pl.col("sog") + pl.col("sog_p")) / 2).abs() > pl.max_horizontal(pl.lit(3.0), 0.5 * pl.col("sog")),
            jump=pl.col("impl") > 30,
            v_off=pl.when(pl.col("dt") > 30).then((pl.col("dist_shore_km") - pl.col("shore_p")) / (pl.col("dt") / 3600)),
            res=pl.when(pl.col("receiver") == "T").then(pl.col("rssi") + 60.0 + 0.35 * pl.col("dist_shore_km")),
        )
    )
    return df


def run_max(df: pl.DataFrame, flag: str, name: str) -> pl.DataFrame:
    """Longest run of consecutive messages with boolean ``flag`` per ship."""
    r = df.select("ship_id", pl.col(flag).fill_null(False).alias("f")).with_columns(
        rid=(pl.col("f") != pl.col("f").shift()).fill_null(True).cum_sum().over(s)
    )
    return r.filter(pl.col("f")).group_by("ship_id", "rid").len().group_by("ship_id").agg(pl.col("len").max().alias(name))


def ship_feats(df: pl.DataFrame, licences: pl.DataFrame) -> pl.DataFrame:
    """Aggregate the per-message context into per-ship behavioural features."""
    moving = pl.col("sog") > 1
    fishing = (pl.col("nav_status") == 7) | ((pl.col("sog") > 1.5) & (pl.col("sog") < 5))
    hours = (pl.col("ts").max() - pl.col("ts").min()) / 3600
    g = df.group_by("ship_id").agg(
        gap_n_rel=pl.col("is_gap").sum(),
        gap_n4=(pl.col("dt") > 4 * 3600).sum(),
        gap_n6=pl.col("is_gap6").sum(),
        gap_n12=(pl.col("dt") > 12 * 3600).sum(),
        gap_n24=(pl.col("dt") > 24 * 3600).sum(),
        gap_h6_frac=pl.col("dt").filter(pl.col("is_gap6")).sum() / 3600 / (hours + 1e-3),
        gap_move_ratio=(pl.col("dkm") / (pl.col("exp_km") + 0.5)).filter(pl.col("dt") == pl.col("dt").max()).first(),
        gap_sog_before=pl.col("sog_p").filter(pl.col("dt") == pl.col("dt").max()).first(),
        gap_sog_after=pl.col("sog").filter(pl.col("dt") == pl.col("dt").max()).first(),
        gap_shore=pl.col("dist_shore_km").filter(pl.col("dt") == pl.col("dt").max()).first(),
        gap_dmpa=pl.col("d_mpa").filter(pl.col("dt") == pl.col("dt").max()).first(),
        gap_pos_frac=(pl.col("idx").filter(pl.col("dt") == pl.col("dt").max()).first() / pl.col("n").first()),
        gap_long_moving=(pl.col("is_gap6") & (pl.col("dkm") > 5)).sum(),
        kin_n_jump=pl.col("jump").sum(),
        kin_jump_km_max=pl.col("dkm").filter(pl.col("jump")).max(),
        kin_jump_vec_ratio=(
            (pl.col("dn_km").filter(pl.col("jump")).sum() ** 2 + pl.col("de_km").filter(pl.col("jump")).sum() ** 2).sqrt()
            / (pl.col("dkm").filter(pl.col("jump")).sum() + 1e-6)
        ),
        kin_mism_frac=pl.col("mism").mean(),
        kin_mism_n=pl.col("mism").sum(),
        kin_impl_sog_ratio=(pl.col("impl") / ((pl.col("sog") + pl.col("sog_p")) / 2 + 0.3)).filter(moving).median(),
        kin_impl_sog_ratio_p90=(pl.col("impl") / ((pl.col("sog") + pl.col("sog_p")) / 2 + 0.3)).filter(moving).quantile(0.9),
        kin_stopped_but_moving=((pl.col("sog") < 0.3) & (pl.col("impl") > 3)).sum(),
        kin_moving_but_stopped=((pl.col("sog") > 5) & (pl.col("impl") < 1) & (pl.col("dt") > 120)).sum(),
        kin_T_far_max=pl.col("dist_shore_km").filter(pl.col("receiver") == "T").max(),
        kin_T_far_n=((pl.col("receiver") == "T") & (pl.col("dist_shore_km") > 80)).sum(),
        kin_res_absmean=pl.col("res").abs().mean(),
        kin_res_mean=pl.col("res").mean(),
        idn_n_dim=pl.col("dim_bow").n_unique() + pl.col("dim_stern").n_unique() - 2,
        idn_draught_jump=(pl.col("draught") - pl.col("draught_p")).abs().max(),
        idn_dim_and_jump=((pl.col("dim_bow").n_unique() > 1) & (pl.col("jump").sum() > 0)).cast(pl.Int8),
        geo2_dport_mean=pl.col("d_port").mean(),
        geo2_dport_min=pl.col("d_port").min(),
        geo2_dport_start=pl.col("d_port").first(),
        geo2_dport_end=pl.col("d_port").last(),
        geo2_near_port_frac=(pl.col("d_port") < 20).mean(),
        geo2_danch_min=pl.col("d_anch").min(),
        geo2_danch_mean=pl.col("d_anch").mean(),
        geo2_ddest_start=pl.col("d_dest").first(),
        geo2_ddest_end=pl.col("d_dest").last(),
        geo2_ddest_min=pl.col("d_dest").min(),
        geo2_v_off_mean=pl.col("v_off").filter(moving).mean(),
        geo2_v_off_abs=pl.col("v_off").filter(moving).abs().mean(),
        geo2_offshore_cos=((pl.col("cog_c") - 270) * RAD).cos().filter(moving).mean(),
        geo2_alongshore_abs=((pl.col("cog_c") - 270) * RAD).sin().filter(moving).abs().mean(),
        geo2_shore_start=pl.col("dist_shore_km").first(),
        geo2_shore_end=pl.col("dist_shore_km").last(),
        lic2_mpa_dmin=pl.col("d_mpa").min(),
        lic2_mpa_near10=(pl.col("d_mpa") < 10).mean(),
        lic2_mpa_fish_n=(pl.col("in_mpa") & fishing).sum(),
        lic2_mpa_hours=(pl.col("dt").filter(pl.col("in_mpa")).sum() / 3600),
        lic2_fish_frac=fishing.mean(),
        seg_nav7_day=(pl.col("nav_status") == 7).filter(pl.col("is_night") == 0).mean(),
        seg_slow_night=(pl.col("sog") < 1).filter(pl.col("is_night") == 1).mean(),
    )
    for flag, name in [("mism", "kin_mism_run"), ("jump", "kin_jump_run"), ("is_gap", "gap_run")]:
        g = g.join(run_max(df, flag, name), on="ship_id", how="left")
    t = df.filter(pl.col("receiver") == "T").with_columns(rr=pl.col("res").rolling_mean(5).over(s))
    g = g.join(t.group_by("ship_id").agg(kin_res_roll_max=pl.col("rr").abs().max()), on="ship_id", how="left")
    # speed change point: CUSUM-style best single split of the speed series
    cp = (
        df.with_columns(i=pl.col("idx") + 1, S=pl.col("sog").cum_sum().over(s), T=pl.col("sog").sum().over(s))
        .with_columns(ml=pl.col("S") / pl.col("i"), mr=(pl.col("T") - pl.col("S")) / (pl.col("n") - pl.col("i")).clip(1))
        .with_columns(st=((pl.col("ml") - pl.col("mr")).abs() * (pl.col("i") * (pl.col("n") - pl.col("i")) / pl.col("n")).sqrt()))
    )
    cp = (
        cp.filter(pl.col("i") < pl.col("n"))
        .group_by("ship_id")
        .agg(
            idn_cp_stat=pl.col("st").max(),
            idn_cp_left=pl.col("ml").sort_by("st").last(),
            idn_cp_right=pl.col("mr").sort_by("st").last(),
            idn_cp_pos=(pl.col("i").sort_by("st").last() / pl.col("n").first()),
        )
    )
    g = g.join(cp, on="ship_id", how="left").with_columns(idn_cp_delta=pl.col("idn_cp_right") - pl.col("idn_cp_left"))
    # 2-hour windows classified as stopped / slow / fishing speed / transit
    w = (
        df.with_columns(win=((pl.col("ts") - pl.col("ts").min().over(s)) // 7200))
        .group_by("ship_id", "win")
        .agg(m=pl.col("sog").mean(), sd=pl.col("sog").std(), nav7=(pl.col("nav_status") == 7).mean(), c=pl.len())
        .sort("ship_id", "win")
    )
    w = w.with_columns(state=pl.when(pl.col("m") < 0.5).then(0).when(pl.col("m") < 2).then(1).when(pl.col("m") < 5.5).then(2).otherwise(3))
    w = w.with_columns(chg=(pl.col("state") != pl.col("state").shift().over(s)).cast(pl.Int8))
    seg = w.group_by("ship_id").agg(
        seg_n=pl.len(),
        seg_stop_frac=(pl.col("state") == 0).mean(),
        seg_slow_frac=(pl.col("state") == 1).mean(),
        seg_fish_frac=(pl.col("state") == 2).mean(),
        seg_transit_frac=(pl.col("state") == 3).mean(),
        seg_trans_rate=pl.col("chg").sum() / pl.len(),
        seg_m_max=pl.col("m").max(),
        seg_m_min=pl.col("m").min(),
        seg_m_std=pl.col("m").std(),
        seg_sd_mean=pl.col("sd").mean(),
        seg_sd_max=pl.col("sd").max(),
        seg_nav7_std=pl.col("nav7").std(),
    )
    w2 = w.with_columns(rid=(pl.col("state") != pl.col("state").shift()).fill_null(True).cum_sum().over(s))
    runs = (
        w2.group_by("ship_id", "rid")
        .agg(st=pl.col("state").first(), L=pl.len())
        .group_by("ship_id")
        .agg(
            seg_stop_run=pl.col("L").filter(pl.col("st") == 0).max(),
            seg_transit_run=pl.col("L").filter(pl.col("st") == 3).max(),
            seg_n_runs=pl.len(),
        )
    )
    g = g.join(seg, on="ship_id", how="left").join(runs, on="ship_id", how="left")
    # licences: fishing-speed messages in sectors without a valid licence, validity over the track dates
    li = licences
    p = df.filter(fishing).select("ship_id", "ts", "sector_id").with_columns(date=pl.from_epoch("ts").dt.date()).with_row_index("rid")
    j = (
        p.join(li, on="ship_id", how="inner")
        .with_columns(
            okd=(pl.col("date") >= pl.col("valid_from")) & (pl.col("date") <= pl.col("valid_to")),
            sec=pl.col("sector_id") == pl.col("sector_id_right"),
        )
        .with_columns(ok=pl.col("okd") & pl.col("sec"), exp=pl.col("sec") & ~pl.col("okd"))
    )
    pr = j.group_by("rid").agg(pl.col("ok").any(), pl.col("exp").any(), pl.col("sec").any())
    p = p.join(pr, on="rid", how="left").with_columns(pl.col("ok", "exp", "sec").fill_null(False))
    lf = p.group_by("ship_id").agg(
        lic2_fish_unlic_frac=(~pl.col("ok")).mean(),
        lic2_fish_expired_frac=(pl.col("exp") & ~pl.col("ok")).mean(),
        lic2_fish_nosector_frac=(~pl.col("sec")).mean(),
        lic2_fish_n=pl.len(),
    )
    t0 = df.group_by("ship_id").agg(d0=pl.from_epoch(pl.col("ts").min()).dt.date(), d1=pl.from_epoch(pl.col("ts").max()).dt.date())
    lv = (
        t0.join(li, on="ship_id")
        .group_by("ship_id")
        .agg(
            lic2_valid_any=((pl.col("valid_from") <= pl.col("d0")) & (pl.col("valid_to") >= pl.col("d1"))).any(),
            lic2_days_to_expiry=(pl.col("valid_to") - pl.col("d1")).dt.total_days().max(),
            lic2_days_since_start=(pl.col("d0") - pl.col("valid_from")).dt.total_days().min(),
        )
    )
    g = g.join(lf, on="ship_id", how="left").join(lv, on="ship_id", how="left")
    return g


def registry_feats(ctx: ContextTables) -> pl.DataFrame:
    """Owner-fleet composition and flag/name-change recency for every registered ship."""
    v, rh = ctx.vessels, ctx.registry_history
    own = v.group_by("owner_id").agg(
        reg_owner_fleet=pl.len(),
        reg_owner_tanker_frac=(pl.col("vessel_type") == "tanker").mean(),
        reg_owner_n_flags=pl.col("flag").n_unique(),
        reg_owner_imo_frac=pl.col("has_imo").mean(),
    )
    own_rh = (
        v.join(rh.group_by("ship_id").len(), on="ship_id", how="left")
        .fill_null(0)
        .group_by("owner_id")
        .agg(reg_owner_chg_rate=pl.col("len").mean())
    )
    r = rh.group_by("ship_id").agg(
        reg_last_flag_date=pl.col("date").filter(pl.col("field") == "flag").max(),
        reg_last_name_date=pl.col("date").filter(pl.col("field") == "name").max(),
        reg_n_flag_vals=pl.col("new_value")
        .filter(pl.col("field") == "flag")
        .append(pl.col("old_value").filter(pl.col("field") == "flag"))
        .n_unique(),
    )
    out = v.select("ship_id", "owner_id").join(own, on="owner_id").join(own_rh, on="owner_id").join(r, on="ship_id", how="left")
    return out.drop("owner_id")


def domain_norm(tables: dict[str, pl.DataFrame], reference: dict[str, str]) -> dict[str, pl.DataFrame]:
    """Mid-rank of selected features within (sea, vessel type), against a reference table of the same sea.

    ``reference`` maps each table name to the table whose empirical distribution it is ranked against
    (for the target sea: the unlabelled pool, so no test ship influences another ship's features).
    """
    res = {}
    for split, t in tables.items():
        r = tables[reference[split]]
        exprs = []
        for c in DN_COLUMNS:
            vals = np.full(t.height, np.nan)
            for vtype in t["vessel_type"].unique().to_list():
                ref_v = np.sort(r.filter(pl.col("vessel_type") == vtype)[c].drop_nulls().drop_nans().to_numpy())
                m = (t["vessel_type"] == vtype).to_numpy()
                x = t[c].to_numpy()[m].astype(float)
                if len(ref_v) < DN_MIN_REFERENCE:
                    continue
                q = (np.searchsorted(ref_v, x, side="left") + np.searchsorted(ref_v, x, side="right")) / 2 / len(ref_v)
                q[np.isnan(x)] = np.nan
                vals[m] = q
            exprs.append(pl.Series(f"dn_{c}", vals))
        res[split] = t.select("ship_id").with_columns(exprs)
    return res
