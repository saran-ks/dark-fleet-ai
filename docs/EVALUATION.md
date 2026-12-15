# Evaluation

All numbers here are aggregates; the machine-readable source is [results.json](results.json), from which
`scripts/make_figures.py` draws the figures.

## Protocols

The labelled ships come from one sea, the test ships from another. No protocol on the labelled sea measures that
shift directly, so three splits of the labelled sea are used as complementary views, and target-sea prediction
distributions were inspected alongside them.

| Protocol | Split | Guards against |
|---|---|---|
| Grouped (`sg5`, primary) | 5-fold stratified, ships linked by sustained encounters kept in the same fold | leakage through ship pairs (rendezvous, transfers, swaps) |
| By month (`time3`) | 3 folds, one per month | temporal drift |
| Latitude blocks (`lat5`) | 5 latitude bands | spatial drift |

**Strict nesting.** A stacker trained on out-of-fold base predictions and then scored on the same rows overstates
performance; so does a decision layer tuned on the rows it is scored on. Every reported CV number is fully nested.
For each outer fold, the base models produce inner out-of-fold predictions on the training part, the stacker and
the decision weights are fitted on those, and the outer fold is scored once.

The metric is Macro-F1 over the 18 classes. Labels contain about 10% errors, so CV scores are computed against
noisy targets and are lower than scores against clean labels would be.

## Results

| | Grouped | By month | Latitude | Public leaderboard |
|---|---|---|---|---|
| Core (ExtraTrees → stacker → bagged decision) | 0.3701 | 0.3627 | 0.3699 | 0.4083 |
| Full ensemble (nine families) | 0.3776 | 0.3680 | 0.3748 | 0.4229 |

The public leaderboard scores about 30% of the 15,000 test ships. The final ranking used the remaining 70% (the
private leaderboard); those results are not reported here. Public and CV scores are on different label sets and
different seas, so their levels are not comparable; only orderings within one column are.

![Progression](figures/performance_progression.png)

The progression shows each step that changed the public-best configuration. Some intermediate stages were
evaluated on CV only as paired differences against another configuration; those points are left out rather than
reconstructed. Differences of a few thousandths on the public set are within its sampling noise (about 4,500
ships, 18 classes, several of them rare); no confidence interval for public scores is claimed.

## Decision layer

![Decision layer](figures/decision_layer.png)

On grouped CV for the core model:

| Decision | Macro-F1 |
|---|---|
| ExtraTrees probabilities, argmax | 0.338 |
| Stacker, argmax | 0.266 |
| Stacker, per-class weights, single fit | 0.368 |
| Stacker, per-class weights, shrunk | 0.360 |
| Stacker, per-class weights, robust fit | 0.368 |
| Stacker, per-class weights, by behaviour family | 0.367 |
| Stacker, per-class weights, bagged (used) | 0.370 |

The stacker on its own decides worse than the base model: balanced class weights make it over-predict rare classes
(out of fold, 475 ships predicted as identity swaps against 78 labelled; 2,990 as sanctions tankers against 438).
Its value appears once a decision layer turns its probabilities into labels. Bagging the weights adds little
on average, but it was chosen for stability across resamples.

**Prior-shift stress test.** The target sea has a different class mix. Re-weighting the out-of-fold rows to
simulate shifted priors (random log-normal shifts, or rare classes ×3 / ÷3) shows the decision weights keep most
of their advantage. Under σ = 1.0 shifts the mean is 0.337, against 0.242 for argmax.

## Per-class F1 (core model, grouped CV)

| Class | Stacker argmax | With decision layer |
|---|---|---|
| `cargo_transit` | 0.318 | 0.597 |
| `tanker_transit` | 0.182 | 0.519 |
| `sanctions_tanker` | 0.174 | 0.325 |
| `at_anchor` | 0.168 | 0.560 |
| `rendezvous_wait` | 0.429 | 0.388 |
| `drifting_breakdown` | 0.252 | 0.226 |
| `trawling` | 0.656 | 0.657 |
| `longlining` | 0.049 | 0.281 |
| `purse_seining` | 0.758 | 0.735 |
| `research_survey` | 0.051 | 0.173 |
| `mpa_fishing` | 0.200 | 0.229 |
| `unlicensed_fishing` | 0.208 | 0.188 |
| `fuel_transfer` | 0.313 | 0.326 |
| `catch_transshipment` | 0.254 | 0.306 |
| `rescue_assist` | 0.342 | 0.343 |
| `gps_spoofing` | 0.188 | 0.332 |
| `identity_swap` | 0.033 | 0.186 |
| `going_dark` | 0.221 | 0.293 |

Purse seining and trawling have distinctive movement and are easy. Longlining, research surveys, identity swaps and
licence-dependent fishing classes remain hard: they share kinematics with other classes, and part of their signal
depends on relations or tables the features capture only partially. The decision layer trades a little F1 on a few
classes (rendezvous waiting, purse seining) for large gains on the classes argmax nearly never predicts.
