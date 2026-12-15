# Methodology

## Problem

Each ship broadcasts AIS messages (position, speed, course, heading, navigation status, draught, receiver, signal
strength and a few environment fields; 25 columns). Side tables give the ship's registry entry, registry history,
port calls and fishing licences, plus ports, protected zones and a 2° sector grid. The task is to assign each ship
one of 18 behaviours; the metric is Macro-F1, so a rare class counts as much as a common one.

| Group | Classes |
|---|---|
| Transit | `cargo_transit`, `tanker_transit`, `sanctions_tanker` |
| Stationary / slow | `at_anchor`, `rendezvous_wait`, `drifting_breakdown` |
| Fishing | `trawling`, `longlining`, `purse_seining`, `mpa_fishing`, `unlicensed_fishing` |
| Other operations | `research_survey`, `fuel_transfer`, `catch_transshipment`, `rescue_assist` |
| Deception | `gps_spoofing`, `identity_swap`, `going_dark` |

| Split | Sea, period | Ships | Messages |
|---|---|---|---|
| Labelled | Arabian Sea, Jun–Aug 2026 | 25,000 | ~4.4 M |
| Unlabelled | Bay of Bengal, Oct–Nov 2026 | 25,000 | ~3.0 M |
| Test | Bay of Bengal, Oct–Nov 2026 | 15,000 | ~1.8 M |

The data is synthetic. About 1 in 10 training labels is wrong (organiser statement). The test sea differs in fleet,
weather, class mix and reporting: the median ship is heard 116 times instead of 165.

## Features (259 per ship)

![Feature groups](figures/feature_groups.png)

Features are computed per ship from its messages and joined tables, in three tables (`v0`, `v1addnp`, `v1bnp`)
that the model concatenates. Groups:

- **Kinematics.** Speed distribution and fractions in speed bands; course changes and turn rate; implied speed
  between consecutive fixes and its disagreement with reported speed; heading–course offset; path length,
  straightness, radius of gyration; behaviour relative to the sea current (drifting ships move with it).
- **Reporting and gaps.** Interval statistics, gaps longer than 1/3/6/12/24 hours, gaps relative to the sea's
  99th-percentile interval, message types, terrestrial vs satellite reception, signal strength.
- **Navigation status and 2-hour regimes.** Status fractions and changes; status contradicting motion (moored but
  moving); per-2-hour segment speed/turn regimes and their switches.
- **Environment and coast geometry.** Wind, waves, depth, distance to shore and to ports; day/night speed contrast.
- **Licences and protected zones.** Messages inside protected-zone polygons (ray casting), slow fishing-speed
  messages inside them; whether fishing activity falls in a licensed sector, gear and date window.
- **Identity, registry and port calls.** Registry attributes, flag and name changes, draught and antenna-dimension
  changes, port-call types, owner-fleet aggregates.
- **Encounters with other ships.** Slow (< 4 kn) messages binned in time and space; pairs of ships within 1, 2 or
  3 km for at least 3, 3 or 2 time bins (15, 15 or 30 minutes): tight, medium and loose definitions. Partner count,
  duration, closest approach, partner type and length.
- **Fleet-relative ranks.** 23 features re-expressed as their rank within the same sea and vessel type, so a
  "slow" ship is slow relative to its own fleet and reporting regime.

### Mechanism signals

Some behaviours have a direct signature. These are computed explicitly and also passed to the stacker as flags:

| Flag | Rule | Targets |
|---|---|---|
| `f_swap` | antenna dimensions change together with a position jump | identity swap |
| `f_jump3` | three or more position jumps (implied speed > 30 kn) | GPS spoofing |
| `f_nav2` | any "not under command" status | drifting / breakdown |
| `f_enc` | at least one tight encounter | rendezvous, transfers |
| `f_gap24` | a reporting gap longer than 24 hours | going dark |
| `f_drjump` | any change in reported draught | loading or unloading at sea |
| `f_mpa` | messages inside a protected zone while fishing (status "engaged in fishing" or 1.5–5 kn) | MPA fishing |

Identity swaps are matched across ships: two ships with a single position jump within three hours whose new
positions are each other's old positions form an exchange pair.

### The reference pool

Several features are relative to a population: the 99th-percentile interval, the fleet-relative ranks, encounter
and swap partners, and owner-fleet aggregates. For target-sea ships the population is the **unlabelled pool** of
that sea. Test ships may only take partners from the pool, and each test ship is added to its own owner's fleet
alone, so ships scored in the same batch never influence each other's features. Consequently raw-message
inference (mode A) needs an unlabelled pool from the same sea.

## Core model

1. **Base: ExtraTrees** (scikit-learn; 400 trees, minimum leaf 3, 30% of features per split, seed 42). Missing
   values are imputed with −999; categorical columns (firmware, AIS class, vessel type, flag, destination kind and
   encounter-partner type) are one-hot encoded with levels fixed at training time.
2. **Stacker: logistic regression** (C = 0.3, balanced class weights) on the logarithm of the 18 base probabilities
   (floored at 1e-5), the seven mechanism flags and a one-hot vessel type: 32 inputs.
3. **Decision layer.** Labels are `argmax(p · w)` with one weight per class chosen to maximise Macro-F1 on
   out-of-fold predictions. Coordinate ascent is run on 8 bootstrap resamples and the weights are combined by
   geometric mean ("bagged"), which makes them less sensitive to the particular sample.

All three stages are fitted inside the cross-validation folds (see [EVALUATION.md](EVALUATION.md)); the
distributed model is the same recipe refitted on all labelled ships.

## Full ensemble (documented, not distributed)

The best public-leaderboard submission (0.4229) averages nine model families at decision level. Each family is a
complete pipeline with its own nested stacker and decision weights; its decided scores `rownorm(p · w)` are averaged
with equal weights and the label is the argmax. The function `dark_fleet.decision.decision_level_ensemble`
implements this aggregation.

"Trees" below means the averaged probabilities of LightGBM (1/3) and ExtraTrees (2/3).

| Family | Base model(s) |
|---|---|
| ExtraTrees | the core model |
| LightGBM + ExtraTrees | probabilities averaged 2:1 |
| Trees + tabular/CNN network | trees averaged with a network that reads the features and a 1-D CNN over the message sequence |
| Trees + contrastive network | trees averaged with a sequence encoder pre-trained contrastively on unlabelled tracks |
| Trees with a network flag | trees; the network's output enters the stacker as an extra input |
| Family specialists | soft specialist models for groups of related behaviours |
| Attention, thinned cadence | attention over elapsed time, trained with tracks thinned towards the target cadence |
| Attention, GCE loss | the attention model trained with a noise-robust (generalised cross-entropy) loss |
| Attention–tabular hybrid | trees (1/2), tabular/CNN network (1/4) and elapsed-time attention (1/4) |

The sequence models read the raw message stream (256 steps, 27 channels) rather than the 259 features, so the full
ensemble cannot be driven from a feature table. Why it is not packaged here: [REPRODUCIBILITY.md](REPRODUCIBILITY.md#full-ensemble).
