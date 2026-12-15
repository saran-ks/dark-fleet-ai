"""Context tables that feature extraction joins to the AIS messages.

The tables follow the layout of the competition files; :func:`load_context` reads them from a directory
with the same parsing options the features were developed with. None of these tables is distributed
with this repository.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import polars as pl

from ..constants import PING_COLUMNS
from ..errors import MissingContextError, SchemaError

#: Required columns of every context table.
CONTEXT_COLUMNS: dict[str, tuple[str, ...]] = {
    "vessels": ("ship_id", "vessel_type", "flag", "length_m", "gross_tonnage", "year_built", "owner_id", "has_imo"),
    "registry_history": ("ship_id", "date", "field", "old_value", "new_value"),
    "port_calls": ("ship_id", "port_id", "arrival", "departure"),
    "ports": ("port_id", "region", "lat", "lon", "kind"),
    "protected_zones": ("zone_id", "region", "vertex", "lat", "lon"),
    "licences": ("ship_id", "sector_id", "gear", "valid_from", "valid_to"),
}

#: CSV files with parsed date columns (``try_parse_dates``).
_PARSE_DATES = {"registry_history", "licences"}


@dataclass
class ContextTables:
    """Side tables: vessel registry, registry history, port calls, ports, protected zones, licences."""

    vessels: pl.DataFrame
    registry_history: pl.DataFrame
    port_calls: pl.DataFrame
    ports: pl.DataFrame
    protected_zones: pl.DataFrame
    licences: pl.DataFrame

    def __post_init__(self) -> None:
        problems = []
        for name, cols in CONTEXT_COLUMNS.items():
            t = getattr(self, name)
            if not isinstance(t, pl.DataFrame):
                problems.append(f"{name}: expected a polars DataFrame")
                continue
            miss = [c for c in cols if c not in t.columns]
            if miss:
                problems.append(f"{name}: missing columns {miss}")
        if problems:
            raise SchemaError("context tables are incomplete", problems)

    def check_region(self, region: str) -> None:
        """Feature extraction for a sea needs at least one harbour and one offshore anchorage there."""
        p = self.ports.filter(pl.col("region") == region)
        if p.filter(pl.col("kind") == "offshore_anchorage").height == 0 or p.filter(pl.col("kind") != "offshore_anchorage").height == 0:
            raise MissingContextError(f"ports has no harbour or no offshore anchorage in region {region!r}")


def load_context(raw_dir: str | Path) -> ContextTables:
    """Read the six context CSV files (``vessels.csv`` ... ``licences.csv``) from ``raw_dir``."""
    raw_dir = Path(raw_dir)
    tables = {}
    for name in CONTEXT_COLUMNS:
        path = raw_dir / f"{name}.csv"
        if not path.is_file():
            raise MissingContextError(f"context table not found: {path.name} in {raw_dir}")
        tables[name] = pl.read_csv(path, try_parse_dates=name in _PARSE_DATES)
    return ContextTables(**tables)


def check_pings(pings: pl.DataFrame, name: str = "pings") -> None:
    """Raise :class:`SchemaError` unless ``pings`` has the 25 AIS message columns and is non-empty."""
    if not isinstance(pings, pl.DataFrame):
        raise SchemaError(f"{name}: expected a polars DataFrame, got {type(pings).__name__}")
    miss = [c for c in PING_COLUMNS if c not in pings.columns]
    problems = [f"missing columns {miss}"] if miss else []
    if pings.height == 0:
        problems.append("no rows")
    if not miss:
        for c in ("ts", "lat", "lon", "sog", "cog"):
            if not pings.schema[c].is_numeric():
                problems.append(f"column '{c}' must be numeric, got {pings.schema[c]}")
        nulls = [c for c in ("ship_id", "ts", "lat", "lon") if pings[c].null_count()]
        if nulls:
            problems.append(f"missing values in key columns {nulls}")
    if problems:
        raise SchemaError(f"{name} failed validation", problems)
