# Limitations

## Raw-trajectory features and reporting cadence

![Cadence shift](figures/cadence_shift.png)

**What was tried.** Drifting ships were the class with the clearest room for improvement. A set of new
trajectory features computed directly from the message stream (speed-state transitions, dwell runs, abrupt
stops and starts, loops, movement with the current, day/night stopping) fed a small model. Its output corrected
only the drifting score of the full ensemble, cross-fitted on out-of-fold predictions so that nothing was tuned on
the rows it was scored on.

**What happened.**

| | Grouped CV | By month | Latitude | Public (target sea) | Test ships predicted drifting |
|---|---|---|---|---|---|
| Reference ensemble, no correction | 0.3782 | 0.3693 | 0.3760 | 0.4226 | 540 |
| + correction, all trajectory features | +0.0054 | +0.0024 | +0.0031 | 0.4136 (−0.0090) | 713 |
| + correction, 30 cadence-stable features only | +0.0045 | +0.0017 | +0.0022 | 0.4178 (−0.0048) | 553 |

The reference is a ten-family variant of the full ensemble (public 0.4226; the nine-family version scored 0.4229).
All three source-sea protocols improved, the drifting class itself by 0.05–0.07 F1, and the public target-sea score
fell.

**Why: reporting cadence is the supported explanation.**

- Ships in the target sea are heard less often: median 116 messages per ship against 165, median interval
  927 s against 769 s. A classifier separates the two seas almost perfectly from interval-dependent kinematics
  alone.
- Features such as dwell-run length, stop/start counts and turn statistics depend on how densely a track is
  sampled. With sparser sampling, normal ships look more like drifting ones, and the predicted drifting count
  rose by a third (540 → 713).
- None of the three validation protocols changes the cadence: they all split ships of the source sea. They could
  not detect this failure.
- Keeping only features whose values are stable when source tracks are thinned to target cadence (rank
  correlation ≥ 0.8 between full and thinned versions, pre-declared) kept the predicted drifting count near the
  original (553) and halved the public loss.

**What remains uncertain.** Halving is not removing: even the cadence-stable version scored below the uncorrected
ensemble on the public set, so cadence is probably not the only cause; differences in the target sea's drifting
behaviour or class mix may contribute. Each public number is a single comparison on about 4,500 ships, and no
confidence interval is available for it.

**Lesson.** When the deployment domain is known to differ in a measurable way (here, sampling rate), validation
should simulate that difference, for example by thinning source tracks to the target cadence, and a feature
should be trusted only if its value survives that simulation. Thinned-cadence evaluation existed in this project
but was not used as a gate for this change.

## Other limitations

- **No validated target-sea estimate.** Every CV number is on the source sea. The public leaderboard is the only
  target-sea measurement, it covers about 30% of the test ships, and it was consulted repeatedly while choosing
  submissions, so it is optimistically biased as an estimate. Private-leaderboard results are not reported here.
- **Noisy labels.** About 10% of training labels are wrong. CV scores are measured against these labels;
  confident-learning diagnostics could not identify the wrong ones reliably, so no cleaning was applied.
- **Domain adaptation was not shown to work.** Class-prior estimation, prior re-targeting, self-training on target
  pseudo-labels and training the tree base on thinned tracks were all neutral or harmful on validation. The core
  model uses no adaptation beyond features ranked within the target sea's own unlabelled pool. Two members of the
  full ensemble use target-sea information indirectly (contrastive pre-training on unlabelled tracks of both seas;
  attention trained on cadence-thinned tracks); each changed scores by 0.002 or less, which is not evidence that
  adaptation succeeded.
- **Hard classes.** Longlining, research surveys, identity swaps and licence-dependent fishing classes stay below
  0.3 F1 out of fold.
- **Transductive features.** Several features are defined relative to an unlabelled pool from the same sea.
  Scoring raw messages from a new region needs a comparable pool; scoring a handful of ships without one leaves
  those features undefined or unrepresentative.
- **Synthetic data.** The competition data is synthetic. Nothing here has been validated on real AIS traffic.
- **Scope of the distributed model.** Only the core configuration is packaged. The full ensemble, which scored
  higher on the public set, is documented but cannot be run from this repository
  ([REPRODUCIBILITY.md](REPRODUCIBILITY.md#full-ensemble)).
- **Platform coverage.** Saved-weight inference was verified on macOS arm64 and Linux x86_64 with pinned library
  versions only; retraining was not verified.
