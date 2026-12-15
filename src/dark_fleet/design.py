"""Turn per-ship feature tables into the matrices the core model consumes.

These functions reproduce the competition inference path operation for operation: column selection,
categorical one-hot encoding with fixed level lists, the mechanism flags, the vessel-type indicators
and the log-probability design of the stacker. Changing them changes predictions.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import polars as pl

from .constants import CLASSES, FLAG_RULES, PROBA_FLOOR, VESSEL_TYPES


def load_feature_tables(feature_dir: str | Path, tables: Iterable[str] | str, split: str) -> pl.DataFrame:
    """Join per-ship feature tables ``<table>_<split>.parquet`` on ``ship_id``.

    The first table defines the rows; later tables add only the columns the result does not have yet.
    Date columns become ``<name>_days``: whole days between the date and the ship's track start
    (``ts_start``), and the original date columns are dropped.
    """
    feature_dir = Path(feature_dir)
    parts = tables.split(",") if isinstance(tables, str) else list(tables)
    d = pl.read_parquet(feature_dir / f"{parts[0]}_{split}.parquet")
    for p in parts[1:]:
        e = pl.read_parquet(feature_dir / f"{p}_{split}.parquet")
        d = d.join(e.drop([c for c in e.columns if c in d.columns and c != "ship_id"]), on="ship_id", how="left")
    return dates_to_days(d)


def dates_to_days(d: pl.DataFrame) -> pl.DataFrame:
    """Replace every Date column ``c`` by ``c_days`` = days from the date to the track start."""
    t0 = pl.from_epoch("ts_start").dt.date()
    d = d.with_columns([(t0 - pl.col(c)).dt.total_days().alias(c + "_days") for c, t in d.schema.items() if t == pl.Date])
    return d.drop([c for c, t in d.schema.items() if t == pl.Date])


def to_pandas(df: pl.DataFrame, cols: list[str], cats: dict[str, list[str]]) -> pd.DataFrame:
    """Select ``cols``, cast booleans to Int8 and give categorical columns their fixed level lists."""
    d = df.select(cols).with_columns(pl.col(pl.Boolean).cast(pl.Int8)).to_pandas()
    for c, levels in cats.items():
        if c in d:  # values outside the level list become missing (encoded as all zeros), as in training
            d[c] = pd.Categorical(d[c].where(d[c].isin(levels)), categories=levels)
    return d


def tree_matrix(df: pl.DataFrame, cols: list[str], cats: dict[str, list[str]]) -> np.ndarray:
    """Float64 design matrix of the tree model.

    Categoricals are one-hot encoded with their fixed level lists, so every input produces the same
    columns in the same order; values outside a level list encode as all zeros. Infinite values become
    NaN, which the fitted pipeline imputes with the constant -999.
    """
    X = to_pandas(df, cols, cats)
    X = pd.get_dummies(X, columns=[c for c in cats if c in X], dummy_na=False).astype(float).replace([np.inf, -np.inf], np.nan)
    return X.to_numpy(np.float64)


def flag_expr(name: str) -> pl.Expr:
    """Polars expression for one mechanism flag (1.0 / 0.0; a missing source value gives 0.0)."""
    col, op, value = FLAG_RULES[name]
    c = pl.col(col)
    cond = {"eq": c == value, "ge": c >= value, "gt": c > value}[op]
    return cond.fill_null(False).cast(pl.Float64).alias(name)


def flag_table(features: pl.DataFrame, flags: list[str]) -> pl.DataFrame:
    """Mechanism flags plus vessel-type indicators, one row per ship: ``ship_id, <flags>, vt_<type>``."""
    need = ["ship_id", "vessel_type"] + sorted({FLAG_RULES[f][0] for f in FLAG_RULES})
    f = features.select([c for c in need if c in features.columns])
    return f.with_columns(
        [flag_expr(k) for k in flags] + [(pl.col("vessel_type") == v).cast(pl.Float64).alias("vt_" + v) for v in VESSEL_TYPES]
    ).select(["ship_id"] + list(flags) + ["vt_" + v for v in VESSEL_TYPES])


def base_proba_frame(ship_ids: pl.Series, proba: np.ndarray, base_index: int = 0) -> pl.DataFrame:
    """Wrap a base model's (n, 18) probability matrix as ``ship_id, b<i>_<class>`` columns."""
    return pl.DataFrame({"ship_id": ship_ids}).hstack(pl.DataFrame(proba, schema=[f"b{base_index}_{c}" for c in CLASSES]))


def stacker_design(probs: pl.DataFrame, flags: pl.DataFrame, n_bases: int = 1) -> tuple[pl.DataFrame, np.ndarray]:
    """Stacker input: log of clipped base probabilities, then flags and vessel-type indicators (missing = 0).

    Returns the joined frame (its ``ship_id`` column gives the row order) and the matrix.
    """
    d = probs.join(flags, on="ship_id", how="left")
    pc = [f"b{i}_{c}" for i in range(n_bases) for c in CLASSES]
    X = np.hstack(
        [
            np.log(np.clip(d.select(pc).to_numpy(), PROBA_FLOOR, 1)),
            d.select([c for c in flags.columns if c != "ship_id"]).fill_null(0).to_numpy(),
        ]
    )
    return d, X
