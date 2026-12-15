# Dark Fleet AI

**Classifying ship behaviour from irregular AIS tracks, across a change of sea.** Dark Fleet turns each ship's
position messages and registry records into relational and kinematic features. Stacked tree models and a Macro-F1
decision layer then assign one of 18 behaviours, from trawling and anchoring to rendezvous at sea, GPS spoofing,
identity swaps and going dark. Models are trained on one sea and applied to another. All results come from the
synthetic data of a machine-learning competition; nothing here has been validated on real-world AIS traffic.

Python 3.11 · Polars · NumPy · scikit-learn · pytest

| Configuration | Internal validation: nested CV Macro-F1, source sea | Public test: leaderboard Macro-F1, target sea |
|---|---:|---:|
| **Core**: ExtraTrees → logistic stacker → Macro-F1 decision layer (this package) | **0.370** | **0.408** |
| Full: nine-family research ensemble (documented, not packaged) | 0.378 | 0.423 |

CV is out-of-fold on 25,000 labelled ships, about 10% of whose labels are wrong. The public leaderboard scores
about 30% of 15,000 target-sea ships; private-leaderboard results are not reported. The two columns measure
different seas and label sets and are not comparable with each other
([evaluation](docs/EVALUATION.md)).

## The problem

AIS transponders report position, speed, course and status, but irregularly: in this data a typical ship is heard
every 13–15 minutes, with gaps of hours, duplicated messages and GPS noise. Many behaviours have no single
tell-tale message. A rendezvous involves two slow ships close together; an identity swap is two ships exchanging
positions; spoofing is movement that is physically impossible; illegal fishing depends on licences and protected
zones.

The labelled ships come from the Arabian Sea (June–August); the ships to classify come from the Bay of Bengal
(October–November), with a different fleet, weather and class mix, and sparser reporting.

![Synthetic tracks for eight behaviours](docs/figures/synthetic_tracks.png)

## The approach

![Architecture](docs/figures/architecture.png)

1. **Features from tracks and relations.** For each ship, 259 features: kinematics and implied speeds, reporting gaps,
   navigation-status regimes, encounters with other ships, exchanged positions, licence and protected-zone joins,
   and ranks relative to the ship's own sea and fleet ([methodology](docs/METHODOLOGY.md)).
2. **Stacking with mechanism flags.** An ExtraTrees model gives 18 class probabilities; a logistic regression
   combines their logarithms with seven rule-based flags (for example "position jumps", "slow encounter").
3. **A decision layer for Macro-F1.** Per-class weights, fitted by bootstrap-bagged coordinate ascent, turn
   probabilities into labels.
4. **Strictly nested validation.** Stacker and decision weights are fitted inside each fold on inner out-of-fold
   predictions; folds keep ships that meet each other together. Month and latitude splits test robustness.

The full ensemble extends this to nine model families, including sequence models over the raw messages,
combined at decision level ([methodology](docs/METHODOLOGY.md#full-ensemble-documented-not-distributed)).

## What mattered

- **The decision layer.** Under argmax, the stacker scores 0.266 out of fold: it predicts identity swaps 475 times
  for 78 true cases. Per-class decision weights raise it to 0.370, and they keep most of that gain under simulated
  class-prior shift.

  ![Decision layer ablation](docs/figures/decision_layer.png)

- **Reporting cadence.** The target sea is heard less often (median 116 messages per ship against 165). A
  trajectory-based correction improved all three source-sea validation splits but lowered the public target-sea
  score. The supported explanation is that sampling-dependent features shifted with the cadence; it is documented
  as a failure case ([limitations](docs/LIMITATIONS.md#raw-trajectory-features-and-reporting-cadence)).

  ![Cadence shift](docs/figures/cadence_shift.png)

More: [experiments](docs/EXPERIMENTS.md), including what was tried and rejected.

## Install

Requires Python 3.11. Dependencies are pinned to the versions the model was verified with; inference was tested on
macOS (Apple Silicon) and Linux x86_64.

```bash
git clone https://github.com/saran-ks/dark-fleet-ai.git
cd dark-fleet-ai
python3.11 -m venv .venv
source .venv/bin/activate
pip install ".[dev]"
```

**Trained model artifacts are not currently distributed**: neither this repository nor a release contains the
trained weights (see [models/README.md](models/README.md)). Feature extraction, the synthetic example and all tests
except the 9 model tests work without them.

## Use

Synthetic tracks, no model needed: messages → context → 259 features.

```bash
python examples/synthetic_inference.py
```

With a model bundle:

```python
from dark_fleet import CoreModel

model = CoreModel.load("models/dark-fleet-core-v1")   # checks pinned SHA-256 checksums before loading
result = model.predict(features)                       # polars or pandas, one row per ship
result.to_frame()                                      # ship_id, label, decided score per class
```

```bash
dark-fleet verify  --model models/dark-fleet-core-v1
dark-fleet predict --model models/dark-fleet-core-v1 --features features.parquet --out predictions.csv
dark-fleet build-features --raw-dir <competition files> --out-dir features/
```

- Invalid input raises `SchemaError`, listing every problem at once. Missing values are allowed; unseen category
  levels and infinite values produce warnings.
- Raw-message input needs context tables and an **unlabelled pool from the same sea**. Gap thresholds,
  fleet-relative ranks and encounter partners are defined against that pool, and ships scored together do not
  affect each other's features.
- Speed: 15,000 ships take about 3.5 s on an 8 GB M1 with two threads, including model loading. Building target-sea
  features from raw messages took 90 s and 4.6 GB of memory on a 4-vCPU Linux machine.
- The synthetic example shows that the code runs. Its labels say nothing about accuracy.

> The model files are pickles, which can run code when loaded. `CoreModel.load` refuses any bundle whose files do
> not match checksums pinned in the package. `--allow-unpinned` / `allow_unpinned=True` bypasses that check and
> is unsafe unless you trust the files' source.

## Reproducibility

| Check | Result |
|---|---|
| Saved model on the frozen competition features vs the original submission (macOS arm64 and Linux x86_64) | 15,000 / 15,000 identical predictions; byte-identical file |
| Features rebuilt from the raw data with this package, then the saved model | 14,994 / 15,000 identical predictions (99.96%) |
| Retraining | not verified |

Both rows measure agreement with the original submission, not accuracy. The six differences trace to features that
depend on ties: tie-breaks made order-independent after the competition, and the floating-point order of tied
values ([reproducibility](docs/REPRODUCIBILITY.md)).

## Test

```bash
pytest                                                    # 68 tests on synthetic inputs
export DARK_FLEET_MODEL_DIR=models/dark-fleet-core-v1
pytest --require-model                                    # adds 9 tests that need the trained model
python scripts/make_figures.py                            # needs pip install ".[figures]"
```

## Limitations

- Research software on synthetic competition data; not validated on real AIS traffic or for operational use.
- Domain adaptation was not shown to work. Apart from features ranked within the target sea's own unlabelled pool, the
  core model is trained on the source sea and applied unchanged.
- Longlining, research surveys, identity swaps and licence-dependent fishing stay below 0.3 F1 out of fold.
- Only the core configuration is packaged; the full ensemble needs GPU-dependent sequence models.
- Training code is not included.

More in [limitations](docs/LIMITATIONS.md).

## Repository

```
src/dark_fleet/      inference package: feature pipeline, validation, model loading, decision rules
  features/          raw AIS messages and context tables -> per-ship feature tables
tests/               77 tests on synthetic inputs, 9 of them using the trained model
examples/            synthetic end-to-end example
scripts/             figure generation
docs/                methodology, evaluation, experiments, reproducibility, limitations, aggregate results
models/              how to obtain and verify the model bundle (no weights in Git)
```

## Author and data

Developed by saran-ks.

The models were developed for the *Dark Fleet* machine-learning challenge by Hack4Hack (Round 2, December 2026).
The dataset is synthetic, belongs to its organisers and is not included here.

## License

The source code and documentation are released under the [MIT License](LICENSE). Trained models and other
artifacts derived from the competition data are not covered by it; see [NOTICE](NOTICE.md).
