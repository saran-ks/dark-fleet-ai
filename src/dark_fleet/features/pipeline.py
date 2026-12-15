"""Build the model's three per-ship feature tables from AIS messages and context tables.

The feature set is **pool-relative**. Several features describe a ship relative to the other ships of the
same sea observed in the same period:

* gap thresholds (99th percentile of message intervals) and domain-normalised ranks are fitted on a
  reference pool: the labelled ships for the source sea, the *unlabelled* ships for the target sea;
* encounter and identity-swap partners of target-sea ships must belong to the unlabelled pool;
* owner-fleet aggregates are computed over labelled + unlabelled ships.

So scoring a batch of target-sea ships requires the unlabelled reference pool of that sea and the labelled
ship ids, not only the batch's own messages. Features of a batch ship never depend on another batch ship.

Table names follow the model's feature schema: ``v0`` (track), ``v1addnp`` (behaviour), ``v1bnp`` (identity).
"""

from __future__ import annotations

from pathlib import Path

import polars as pl

from ..design import dates_to_days
from ..errors import MissingContextError
from .behaviour import add_ping_context, domain_norm, dt_p99, ping_derivs, registry_feats, ship_feats
from .context import ContextTables, check_pings, load_context
from .encounters import encounter_features, slow_messages
from .identity import find_swap_pairs, owner_features, swapped_ships
from .tracks import build_track_table, ping_level

SEA = {"train": "AS", "unlab": "BB", "test": "BB"}
REFERENCE = {"train": "train", "unlab": "unlab", "test": "unlab"}
TABLES = ("v0", "v1addnp", "v1bnp")
PING_FILES = {"train": "train_pings.parquet", "unlab": "unlabelled_pings.parquet", "test": "test_pings.parquet"}


def _bb(pings: dict[str, pl.DataFrame], cols: list[str] | None = None) -> pl.DataFrame:
    parts = [pings[k] for k in ("unlab", "test") if k in pings]
    if cols is not None:
        parts = [p.select(cols) for p in parts]
    return pl.concat(parts)


def build_feature_tables(
    pings: dict[str, pl.DataFrame],
    ctx: ContextTables,
    train_ids: list[str],
    splits: tuple[str, ...] = ("test",),
) -> dict[str, dict[str, pl.DataFrame]]:
    """Compute ``v0``, ``v1addnp`` and ``v1bnp`` for each requested split.

    ``pings`` maps split names (``train``, ``unlab``, ``test``) to message tables. Target-sea splits need
    ``pings["unlab"]`` as the reference pool; ``train`` needs ``pings["train"]``. ``train_ids`` are the
    labelled ship ids (labels are not used). Returns ``{split: {table: DataFrame}}``.
    """
    unknown = [s for s in splits if s not in SEA]
    if unknown:
        raise ValueError(f"unknown splits {unknown}; use train, unlab or test")
    need = set(splits) | {REFERENCE[s] for s in splits}
    for s in sorted(need):
        if s not in pings:
            role = "reference pool" if s not in splits else "messages"
            raise MissingContextError(f"split '{s}' ({role}) needs pings['{s}']")
        check_pings(pings[s], f"pings['{s}']")
    if not train_ids:
        raise MissingContextError("train_ids (labelled ship ids) are required for the owner-fleet pool")
    for sea in sorted({SEA[s] for s in need}):
        ctx.check_region(sea)
    build = [s for s in ("train", "unlab", "test") if s in need]

    unlab_ids = pings["unlab"]["ship_id"].unique().to_list() if "unlab" in pings else []
    reg = registry_feats(ctx)
    enc, swaps = {}, {}
    if "train" in build:
        enc["AS"] = encounter_features(slow_messages(pings["train"]), ctx.vessels)
        swaps["AS"] = swapped_ships(find_swap_pairs(pings["train"]))
    if any(SEA[s] == "BB" for s in build):
        enc["BB"] = encounter_features(slow_messages(_bb(pings, ["ship_id", "ts", "lat", "lon", "sog"])), ctx.vessels, partners=unlab_ids)
        swaps["BB"] = swapped_ships(
            find_swap_pairs(_bb(pings, ["ship_id", "ts", "lat", "lon", "sog", "dim_bow", "draught"])), partners=unlab_ids
        )

    v0, adds = {}, {}
    for split in build:
        sea = SEA[split]
        v0[split] = build_track_table(pings[split], ctx, sea)
        p99 = dt_p99(pings[REFERENCE[split]])
        df, _ = ping_level(pings[split], ctx.protected_zones, sea)
        df = ping_derivs(add_ping_context(df, sea, ctx.ports, ctx.protected_zones), p99)
        g = ship_feats(df, ctx.licences)
        del df
        g = g.with_columns(gap_p99_s=pl.lit(p99)).join(reg, on="ship_id", how="left").join(enc[sea], on="ship_id", how="left")
        g = g.with_columns([pl.col(c).fill_null(0) for c in g.columns if c.startswith("enc_") and c.endswith("_n")])
        adds[split] = g

    base = {k: v0[k].join(adds[k], on="ship_id") for k in build}
    dn = domain_norm(base, {k: REFERENCE[k] for k in build})
    pool = list(train_ids) + unlab_ids
    out = {}
    for split in splits:
        v1add = adds[split].join(dn[split], on="ship_id")
        regc = [c for c in v1add.columns if c.startswith("reg_owner_")]
        g = v1add.drop(regc).join(
            owner_features(ctx, v1add["ship_id"].to_list(), pool, add_self=(split == "test")), on="ship_id", how="left"
        )
        g = g.select(v1add.columns).with_columns([pl.col(c).cast(v1add.schema[c]) for c in v1add.columns])
        b = v1add.select(
            "ship_id",
            idn_swap_pair=pl.col("ship_id").is_in(list(swaps[SEA[split]])).cast(pl.Int8),
            idn_single_jump=(pl.col("kin_n_jump") == 1).cast(pl.Int8),
        )
        out[split] = {"v0": v0[split], "v1addnp": g, "v1bnp": b}
    return out


def model_input(tables: dict[str, pl.DataFrame]) -> pl.DataFrame:
    """Join one split's three tables into the model input (dates become day offsets)."""
    d = tables["v0"]
    for name in TABLES[1:]:
        e = tables[name]
        d = d.join(e.drop([c for c in e.columns if c in d.columns and c != "ship_id"]), on="ship_id", how="left")
    return dates_to_days(d)


def build_from_directory(raw_dir: str | Path, out_dir: str | Path, splits: tuple[str, ...] = ("test",)) -> list[Path]:
    """Read the competition-layout files from ``raw_dir`` and write ``<table>_<split>.parquet`` to ``out_dir``.

    Expects ``train_labels.csv`` (only its ``ship_id`` column is read), the six context CSV files and the
    message files the requested splits need.
    """
    raw_dir, out_dir = Path(raw_dir), Path(out_dir)
    ctx = load_context(raw_dir)
    need = set(splits) | {REFERENCE[s] for s in splits}
    pings = {}
    for s in need:
        path = raw_dir / PING_FILES[s]
        if not path.is_file():
            raise MissingContextError(f"{path.name} not found in {raw_dir}")
        pings[s] = pl.read_parquet(path)
    labels = raw_dir / "train_labels.csv"
    if not labels.is_file():
        raise MissingContextError(f"train_labels.csv not found in {raw_dir} (only ship ids are used)")
    train_ids = pl.read_csv(labels, columns=["ship_id"])["ship_id"].to_list()
    res = build_feature_tables(pings, ctx, train_ids, tuple(splits))
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for split, tables in res.items():
        for name, t in tables.items():
            path = out_dir / f"{name}_{split}.parquet"
            t.write_parquet(path)
            written.append(path)
    return written
