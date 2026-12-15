"""Constants shared by feature extraction, the core model and the decision layer."""

from __future__ import annotations

#: The 18 behaviour classes. Every probability matrix in this package uses this column order.
CLASSES: tuple[str, ...] = (
    "cargo_transit",
    "tanker_transit",
    "sanctions_tanker",
    "at_anchor",
    "rendezvous_wait",
    "drifting_breakdown",
    "trawling",
    "longlining",
    "purse_seining",
    "research_survey",
    "mpa_fishing",
    "unlicensed_fishing",
    "fuel_transfer",
    "catch_transshipment",
    "rescue_assist",
    "gps_spoofing",
    "identity_swap",
    "going_dark",
)
N_CLASSES = len(CLASSES)

#: Vessel types one-hot encoded for the stacker (fixed order).
VESSEL_TYPES: tuple[str, ...] = ("bunker", "cargo", "fishing", "reefer", "research", "tanker", "tug")

#: Mechanism flags used by the stacker: name -> (source column, comparison, threshold).
#: A flag is 1.0 when the comparison holds; a missing source value counts as 0.0.
FLAG_RULES: dict[str, tuple[str, str, float]] = {
    "f_swap": ("idn_dim_and_jump", "eq", 1),
    "f_pair": ("idn_swap_pair", "eq", 1),
    "f_jump3": ("kin_n_jump", "ge", 3),
    "f_nav2": ("f_nav2", "gt", 0),
    "f_enc": ("enc_t_n", "gt", 0),
    "f_gap24": ("gap_n24", "gt", 0),
    "f_drjump": ("idn_draught_jump", "gt", 0),
    "f_mpa": ("lic2_mpa_fish_n", "gt", 0),
}

#: Probabilities are clipped to this floor before the stacker takes their logarithm.
PROBA_FLOOR = 1e-5

#: Columns of the 25-column AIS message table (one row per received message).
PING_COLUMNS: tuple[str, ...] = (
    "ship_id",
    "ts",
    "lat",
    "lon",
    "sog",
    "cog",
    "heading",
    "rot",
    "nav_status",
    "draught",
    "msg_type",
    "receiver",
    "rssi",
    "ais_class",
    "dim_bow",
    "dim_stern",
    "destination",
    "wind_speed",
    "wave_height",
    "current_speed",
    "current_dir",
    "depth_m",
    "dist_shore_km",
    "is_night",
    "firmware",
)
