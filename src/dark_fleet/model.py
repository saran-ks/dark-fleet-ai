"""The core model: ExtraTrees base, logistic-regression stacker and Macro-F1 decision layer.

Loading a bundle first checks every file against SHA-256 checksums pinned inside this package, and only then
unpickles it. The bundle files are pickled scikit-learn objects: unpickling can execute arbitrary code. A matching
checksum shows a file is the published one, not that an arbitrary pickle is safe.
"""

from __future__ import annotations

import json
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import polars as pl

from .constants import CLASSES, N_CLASSES, VESSEL_TYPES
from .decision import decide, decided_proba, labels_from_indices
from .design import base_proba_frame, flag_table, stacker_design, tree_matrix
from .errors import DarkFleetError, ModelIntegrityError
from .integrity import read_manifest, verify_bundle, verify_pinned
from .schema import FeatureSchema, validate_features

SUPPORTED_FORMAT = 1

UNSAFE_LOAD_WARNING = (
    "Loading a model bundle that is not pinned by this package. Its files are pickles and unpickling them can "
    "execute arbitrary code: this is unsafe unless you trust the source of every file in {path}."
)


@dataclass
class Prediction:
    """Output of :meth:`CoreModel.predict`. Rows follow ``ship_id``."""

    ship_id: list[str]
    labels: np.ndarray
    base_proba: np.ndarray
    stacker_proba: np.ndarray
    decided_proba: np.ndarray
    warnings: list[str] = field(default_factory=list)

    def to_frame(self) -> pd.DataFrame:
        """``ship_id, label`` plus the decided score of every class."""
        out = pd.DataFrame({"ship_id": self.ship_id, "label": self.labels})
        scores = pd.DataFrame(self.decided_proba, columns=[f"score_{c}" for c in CLASSES])
        return pd.concat([out, scores], axis=1)


class CoreModel:
    """Inference for the core configuration from schema-valid per-ship feature tables."""

    def __init__(self, base, stacker: dict, schema: FeatureSchema, manifest: dict, bundle_dir: Path):
        self.base = base
        self._stage = stacker
        self.schema = schema
        self.manifest = manifest
        self.bundle_dir = bundle_dir
        self.flags: list[str] = list(stacker["flags"])
        self.decision_rule: str = manifest.get("decision_rule", "bag")
        self.decision_weights = np.asarray(stacker["weights"][self.decision_rule], dtype=np.float64)
        self._check_consistency()

    # ------------------------------------------------------------------ loading
    @classmethod
    def load(cls, bundle_dir: str | Path, verify: bool = True, allow_unpinned: bool = False) -> "CoreModel":
        """Load a core bundle.

        With ``verify=True`` (default) every file is checked against the checksums pinned in this package before
        anything is unpickled. A bundle that is not pinned is refused unless ``allow_unpinned=True``, in which case
        it is checked against its own manifest only and a warning is issued: unpickling an untrusted file can execute
        arbitrary code. ``verify=False`` skips all checks and is equally unsafe.
        """
        bundle_dir = Path(bundle_dir)
        manifest = read_manifest(bundle_dir)
        if manifest.get("format") != SUPPORTED_FORMAT:
            raise ModelIntegrityError(f"unsupported bundle format {manifest.get('format')!r}; expected {SUPPORTED_FORMAT}")
        if not verify:
            warnings.warn(UNSAFE_LOAD_WARNING.format(path=bundle_dir) + " (verification disabled)", UserWarning, stacklevel=2)
        elif allow_unpinned:
            warnings.warn(UNSAFE_LOAD_WARNING.format(path=bundle_dir), UserWarning, stacklevel=2)
            verify_bundle(bundle_dir, manifest)
        else:
            verify_pinned(bundle_dir)
        roles = {meta.get("role"): name for name, meta in manifest["files"].items()}
        for role in ("feature_schema", "base_model", "stacker"):
            if role not in roles:
                raise ModelIntegrityError(f"manifest has no file with role '{role}'")
        with open(bundle_dir / roles["feature_schema"], encoding="utf-8") as fh:
            schema = FeatureSchema.from_dict(json.load(fh))
        base = joblib.load(bundle_dir / roles["base_model"])
        stacker = joblib.load(bundle_dir / roles["stacker"])
        return cls(base, stacker, schema, manifest, bundle_dir)

    def _check_consistency(self) -> None:
        problems = []
        if list(self._stage.get("classes", CLASSES)) != list(CLASSES):
            problems.append("stacker class order differs from dark_fleet.CLASSES")
        for name, est in (("base model", self.base), ("stacker", self._stage["stacker"])):
            classes = getattr(est, "classes_", None)
            if classes is None or list(classes) != list(range(N_CLASSES)):
                problems.append(f"{name} must predict class indices 0..{N_CLASSES - 1}")
        n_tree = len(self.schema.numeric_columns) + sum(len(v) for v in self.schema.categorical_levels.values())
        if getattr(self.base, "n_features_in_", n_tree) != n_tree:
            problems.append(f"base model expects {self.base.n_features_in_} inputs, schema gives {n_tree}")
        n_stack = N_CLASSES + len(self.flags) + len(VESSEL_TYPES)
        if getattr(self._stage["stacker"], "n_features_in_", n_stack) != n_stack:
            problems.append(f"stacker expects {self._stage['stacker'].n_features_in_} inputs, design gives {n_stack}")
        if self.decision_weights.shape != (N_CLASSES,) or (self.decision_weights <= 0).any():
            problems.append("decision weights must be 18 positive numbers")
        if problems:
            raise ModelIntegrityError("bundle contents are inconsistent:\n  - " + "\n  - ".join(problems))

    # ---------------------------------------------------------------- inference
    def set_n_jobs(self, n_jobs: int) -> None:
        """Threads used by the tree ensemble. Predictions do not depend on it."""
        est = self.base.steps[-1][1] if hasattr(self.base, "steps") else self.base
        est.n_jobs = n_jobs

    def predict_base(self, features: pl.DataFrame) -> np.ndarray:
        """ExtraTrees class probabilities, shape (n, 18), for an already validated table."""
        X = tree_matrix(features, list(self.schema.columns), self.schema.categorical_levels)
        return self.base.predict_proba(X)

    def predict(self, features: pl.DataFrame | pd.DataFrame) -> Prediction:
        """Validate a per-ship feature table and classify every row.

        ``features`` needs ``ship_id`` and every column of the feature schema (``self.schema.columns``).
        """
        df, report = validate_features(features, self.schema)
        base = self.predict_base(df)
        probs = base_proba_frame(df["ship_id"], base)
        joined, X = stacker_design(probs, flag_table(df, self.flags), 1)
        stacked = self._stage["stacker"].predict_proba(X)
        idx = decide(stacked, self.decision_weights)
        order = joined["ship_id"].to_list()
        if order != df["ship_id"].to_list():  # the left join keeps input order; guard against silent reordering
            raise DarkFleetError("internal error: row order changed during stacking")
        return Prediction(
            ship_id=order,
            labels=labels_from_indices(idx),
            base_proba=base,
            stacker_proba=stacked,
            decided_proba=decided_proba(stacked, self.decision_weights),
            warnings=report.warnings,
        )

    def __repr__(self) -> str:
        m = self.manifest
        return f"CoreModel(name={m.get('name')!r}, version={m.get('version')!r}, features={len(self.schema.columns)})"
