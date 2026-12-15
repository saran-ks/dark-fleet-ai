# Notice

## What the MIT licence covers

The MIT licence in [LICENSE](LICENSE) covers the original source code, tests, scripts and documentation in this
repository, including the figures in `docs/figures`, which are drawn from aggregate results and synthetic data.

## What it does not cover

- **Competition data.** The AIS messages, labels and side tables of the Hack4Hack Round 2 "Dark Fleet" challenge
  belong to the organisers and are not included. Nothing in this repository grants rights to them.
- **Trained model files and other data-derived artifacts.** The model bundle (`dark-fleet-core-v1`) and any feature
  tables, predictions or probabilities were produced from the competition data. They are not part of this
  repository's Git history, and the MIT licence does not apply to them. Whether and under which terms they may be
  distributed is stated in [models/README.md](models/README.md).
- **Aggregate scores.** `docs/results.json` and the documentation report aggregate metrics (Macro-F1, counts,
  medians) obtained on the competition data. They contain no per-ship records.

## Third-party software

This package depends on, but does not include, the following open-source libraries, each under its own licence:
NumPy, pandas, Polars, PyArrow, scikit-learn, SciPy and joblib (BSD-3-Clause or similar), Matplotlib (Matplotlib
licence, optional, for figures), pytest and Ruff (MIT, development only). Parts of the full ensemble described in
the documentation used LightGBM (MIT), PyTorch (BSD-3-Clause) and TabPFN-v2 (its own licence); none of them is
needed to run this repository.
