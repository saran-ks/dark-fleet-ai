# Model bundles

Trained weights are **not** stored in this Git repository.

| Bundle | Contents | Size | Status |
|---|---|---|---|
| `dark-fleet-core-v1` | `extratrees.joblib.gz`, `stacker.joblib`, `feature_schema.json`, `manifest.json` | 112 MB | **not currently distributed** |

While no release is published, the code, tests (except those marked `model`) and the synthetic feature example run
without a model.

## If a release is published

The bundle files would be attached as assets of a GitHub release. The release page gives the exact URL.

```bash
dark-fleet download --base-url <release asset base URL> --dest models
dark-fleet verify   --model models/dark-fleet-core-v1
```

`download` writes each file as `<name>.part`, checks its size and SHA-256 against the values pinned in the
installed package (`src/dark_fleet/bundles.json`) and only then renames it. Files downloaded by hand can be checked
with `dark-fleet verify` or `sha256sum`:

| File | Bytes | SHA-256 |
|---|---|---|
| `extratrees.joblib.gz` | 112,008,316 | `6e63253e4d46049efd8786c400556d79db149e5e5cb45df33e8f19f80e210faa` |
| `stacker.joblib` | 6,166 | `3b44ffcd1b45d8a780dcc2dc0402dbd4d10d9aa008ad25ce597aa2ba656b18d4` |
| `feature_schema.json` | 5,382 | `70342e0c8bd21dde8ad9d6bd2ba2330db826f51b87051de70554dd616a8bb455` |
| `manifest.json` | 1,703 | `2536f0899b486a42399a280860a078f966398cb1e6b005a9bfa937776005f6ae` |

The model files are joblib pickles; loading a pickle can run code. `CoreModel.load` refuses any bundle whose files
do not match these pinned checksums unless told otherwise (see
[docs/REPRODUCIBILITY.md](../docs/REPRODUCIBILITY.md#model-files-are-pickles)). Nothing in this package downloads a
model automatically.

The bundle was verified with Python 3.11 and the exact library versions pinned in `pyproject.toml`.
