"""Validation of per-ship feature tables against the core model's feature schema."""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd
import polars as pl

from .errors import SchemaError

_NUMERIC = (
    pl.Float64,
    pl.Float32,
    pl.Int64,
    pl.Int32,
    pl.Int16,
    pl.Int8,
    pl.UInt64,
    pl.UInt32,
    pl.UInt16,
    pl.UInt8,
    pl.Boolean,
    pl.Null,
)


@dataclass(frozen=True)
class FeatureSchema:
    """Columns the tree model reads, in order, and the fixed level lists of its categorical columns."""

    columns: tuple[str, ...]
    categorical_levels: dict[str, list[str]] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, d: dict) -> "FeatureSchema":
        cols = d.get("columns")
        cats = d.get("categorical_levels", {})
        if not isinstance(cols, list) or not cols or len(set(cols)) != len(cols):
            raise SchemaError("feature schema needs a non-empty list of unique 'columns'")
        missing = [c for c in cats if c not in cols]
        if missing:
            raise SchemaError("categorical columns missing from 'columns'", missing)
        return cls(tuple(cols), {k: list(v) for k, v in cats.items()})

    @property
    def numeric_columns(self) -> list[str]:
        return [c for c in self.columns if c not in self.categorical_levels]


@dataclass
class ValidationReport:
    """Non-fatal findings of :func:`validate_features`."""

    n_rows: int
    unknown_levels: dict[str, list[str]] = field(default_factory=dict)
    non_finite: dict[str, int] = field(default_factory=dict)
    extra_columns: list[str] = field(default_factory=list)

    @property
    def warnings(self) -> list[str]:
        out = [f"{c}: values outside the trained levels encode as all-zero: {v[:5]}" for c, v in self.unknown_levels.items()]
        out += [f"{c}: {n} infinite values are treated as missing" for c, n in self.non_finite.items()]
        return out


def as_polars(table: pl.DataFrame | pd.DataFrame) -> pl.DataFrame:
    """Accept a polars or pandas DataFrame and return a polars DataFrame."""
    if isinstance(table, pl.DataFrame):
        return table
    if isinstance(table, pd.DataFrame):
        t = table.reset_index(drop=True)
        for c in t.columns:
            if isinstance(t[c].dtype, pd.CategoricalDtype):
                t[c] = t[c].astype(object)
        return pl.from_pandas(t)
    raise SchemaError(f"expected a polars or pandas DataFrame, got {type(table).__name__}")


def validate_features(table: pl.DataFrame | pd.DataFrame, schema: FeatureSchema) -> tuple[pl.DataFrame, ValidationReport]:
    """Check a feature table before inference.

    Errors (raised together as one :class:`SchemaError`): no rows, missing or duplicate ``ship_id``,
    missing feature columns, numeric columns of a non-numeric type, categorical columns that are not
    strings. Warnings (in the report): categorical values outside the trained levels and infinite values.
    Missing numeric values are allowed; the model was trained with them.
    """
    df = as_polars(table)
    problems: list[str] = []
    if df.height == 0:
        raise SchemaError("feature table has no rows")
    if "ship_id" not in df.columns:
        problems.append("missing column 'ship_id'")
    else:
        sid = df["ship_id"]
        if sid.dtype != pl.String:
            problems.append(f"'ship_id' must be strings, got {sid.dtype}")
        if sid.null_count():
            problems.append(f"'ship_id' has {sid.null_count()} missing values")
        if sid.n_unique() != df.height:
            problems.append(f"'ship_id' has {df.height - sid.n_unique()} duplicate values")
    missing = [c for c in schema.columns if c not in df.columns]
    if missing:
        problems.append(f"{len(missing)} required feature columns are missing: {missing[:10]}")
    report = ValidationReport(n_rows=df.height, extra_columns=[c for c in df.columns if c not in schema.columns and c != "ship_id"])
    for c in schema.numeric_columns:
        if c not in df.columns:
            continue
        dt = df.schema[c]
        if dt not in _NUMERIC:
            problems.append(f"column '{c}' must be numeric or boolean, got {dt}")
        elif dt in (pl.Float64, pl.Float32):
            n_inf = int(df[c].is_infinite().sum())
            if n_inf:
                report.non_finite[c] = n_inf
    for c, levels in schema.categorical_levels.items():
        if c not in df.columns:
            continue
        dt = df.schema[c]
        if dt not in (pl.String, pl.Null):
            problems.append(f"categorical column '{c}' must be strings, got {dt}")
            continue
        unknown = sorted(set(df[c].drop_nulls().unique().to_list()) - set(levels))
        if unknown:
            report.unknown_levels[c] = unknown
    if problems:
        raise SchemaError("feature table failed validation", problems)
    return df, report
