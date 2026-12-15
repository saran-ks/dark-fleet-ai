# Reproducibility

"Reproducible" covers several different claims. This page keeps them apart and states, for each, what was checked,
where, and what was not.

All agreement figures on this page compare predictions with the original competition submission. They measure
reproduction, not classification accuracy.

| Level | Meaning |
|---|---|
| Saved-weight inference | the distributed model files, applied to the frozen competition feature tables, give the original submission |
| Raw-feature reconstruction | this package's feature code, run on the raw competition files, gives the same features and labels |
| Refactor equivalence | this package's feature code gives the same tables as the original competition scripts |
| Submission regeneration | a submission is rebuilt from saved intermediate outputs (probabilities, weights) |
| Retraining | refitting the models from the labelled data gives the same models |

## Core model

| Level | Status | Evidence |
|---|---|---|
| Saved-weight inference | **exact** on macOS arm64 (Python 3.11.11) and Linux x86_64 (Python 3.11.15, fresh virtual environment from PyPI with the pinned versions) | 15,000 / 15,000 labels; CSV byte-identical to the original submission; largest difference from the stored probabilities 3.3e-16 (base) and 5.6e-16 (stacker) |
| Bundle build | **exact** across the same two platforms | the four bundle files built independently on both have identical SHA-256 |
| Refactor equivalence | **identical** on a 3,598-ship subset (600 labelled, 2,085 unlabelled, 913 test) | all nine tables (3 tables × 3 splits): same columns, types and values as the original scripts |
| Raw-feature reconstruction | **statistical**: 14,994 / 15,000 labels agree with the original submission (99.96%) | differences in five tie-dependent columns, below |
| Retraining | **not verified** | the models were not refitted for this repository |

**Why raw reconstruction is not exact.** The frozen feature tables were built during the competition. Afterwards two
tie-breaks were made order-independent: the most frequent sector of a ship (`main_sector`, 119 of 15,000 cells
differ) and the main encounter partner when several are equally long and close (`enc_*_ptype` / `enc_*_plen`,
up to 96 cells). One fleet-rank column (`dn_sog_std`, 47 cells) differs through floating-point ordering of tied
values. The package implements the corrected, order-independent behaviour. Rebuilding the target-sea features from raw
files takes about 90 seconds and 4.6 GB of memory on a 4-vCPU Linux machine.

**What is distributed.** Only the trained bundle (when its release is approved, see
[models/README.md](../models/README.md)). The frozen feature tables are derived from the competition data and are
not distributed, so saved-weight inference on them can only be repeated by someone who has the competition data
and builds the tables with this package. They will then get the statistical, not the exact, result above.

### Regenerating predictions from feature tables (mode C)

```python
from dark_fleet import CoreModel
from dark_fleet.design import load_feature_tables

model = CoreModel.load("models/dark-fleet-core-v1")
X = load_feature_tables("path/to/features", "v0,v1addnp,v1bnp", "test")   # v0_test.parquet, ...
result = model.predict(X)
result.to_frame()[["ship_id", "label"]].rename(columns={"ship_id": "id"}).to_csv("submission.csv", index=False)
```

`dark-fleet build-features --raw-dir <competition files> --out-dir path/to/features` writes those tables from
the raw competition files.

### Platform and versions

- Inference was verified only on the two platforms above, with exactly the pinned versions in `pyproject.toml`
  (scikit-learn 1.9.1, numpy 2.4.6, joblib 1.6.0, polars 2.2.0, pandas 3.1.2). Other versions or platforms may
  load the pickles differently or not at all; that has not been tested.
- ExtraTrees uses `random_state=42`, but deterministic retraining has not been checked on any platform.

### Model files are pickles

`extratrees.joblib.gz` and `stacker.joblib` are joblib (pickle) files. Loading a pickle can execute arbitrary code.
`CoreModel.load` therefore checks every file against SHA-256 checksums **pinned in the installed package**
(`src/dark_fleet/bundles.json`) before unpickling anything; a bundle whose manifest was rewritten is refused. A bundle
that this package version does not pin is refused unless the caller passes `allow_unpinned=True`
(`--allow-unpinned` on the command line), which falls back to the bundle's own manifest and emits an explicit
warning: whoever can change the files can also change that manifest, so this is unsafe for files of unknown origin.
`verify=False` skips all checks and warns likewise. Checksums establish that the
files are the published ones; they do not make an untrusted pickle safe.

## Full ensemble

| Level | Status | Evidence |
|---|---|---|
| Package integrity | **verified** | the competition package's 598 checksummed files match (re-checked on Linux x86_64) |
| Submission regeneration | **exact** | rebuilding the submission from the saved per-family decided probabilities gives a byte-identical file |
| Saved-weight inference | **checked during the competition only**; not repeated for this repository | the neural members reproduce bit-exactly only on the GPU type they ran on; on CPU a few labels change (an earlier two-family blend kept 14,996–14,999 of 15,000) |
| Raw-feature reconstruction | **not attempted** | the sequence models need the raw message tensors, not the feature tables |
| Retraining | **not verified** | |

The full ensemble is **not** packaged here:

- It is 897 MB in its competition form, mostly data-derived intermediate outputs. The model files alone are about
  160 MB (one ExtraTrees model stored three times, three LightGBM models, 20 neural checkpoints of 13.7 MB in total,
  and the stackers).
- Six of the nine families include neural networks over raw message sequences, so running the ensemble from a
  feature table would mean rebuilding the sequence-tensor pipeline and the GPU-dependent inference path.
- Not every family's fitted models are in the competition package. For the specialist family (and possibly some
  checkpoints of the contrastive family) only the saved probabilities are present, so that family can be
  regenerated but not re-inferred from the package.

The aggregation step itself is available as `dark_fleet.decision.decision_level_ensemble`.
