# Experiments

About a hundred hypotheses were tested in 48 hours. Each was screened on grouped CV with paired bootstrap
confidence intervals against the current reference, and promising ones were rerun on the month and latitude
protocols. This page summarises what was kept, what was rejected and why. Scores are nested grouped-CV Macro-F1
unless stated otherwise; "CI" is a 95% paired bootstrap interval of the difference.

## Kept

| Change | Evidence | Note |
|---|---|---|
| Relational and mechanism features (encounters, swap pairs, licence/zone joins, fleet ranks) | starter baseline 0.320 → 0.341 (base LightGBM, before stacking) | most of the base-model gain |
| Stacker + mechanism flags + Macro-F1 decision weights | +0.040 over the base model (CI +0.030/+0.048) | the largest single step |
| Full nesting of stacker and decision layer | an audit found the first stacker's inputs came from models that had seen the outer fold; the measured inflation was small (0.3646 vs 0.3643) | all reported scores are fully nested |
| Bagged decision weights (8 bootstraps, geometric mean) | equal or better on all three protocols than a single coordinate-ascent fit; much more stable test-time weights | used in the core model |
| ExtraTrees base instead of LightGBM | 0.3701 vs 0.3664 stacked; base log-loss 1.23 vs 1.37; calibration error 0.02 vs 0.14 | the core model |
| No pooling of test ships in relational features | equal CV (+0.002, CI −0.004/+0.008) and no ship in a scored batch can influence another | used throughout this repository |
| Averaging LightGBM and ExtraTrees into one base (1:2) | 0.3751 / 0.3641 / 0.3717 vs core 0.3701 / 0.3627 / 0.3699 | a member of the full ensemble |
| Decision-level ensembling of independently optimised pipelines | each pipeline keeps its own stacker and decision weights; equal weights, nothing fitted on the blend | basis of the full ensemble |

## Rejected

| Hypothesis | Result |
|---|---|
| A second base model (CatBoost, MLP, linear, naive Bayes) as a separate stacker input | CatBoost alone 0.317; MLP blend lost 0.019 on the month split; linear/Bayes models 0.25–0.35 |
| Tuning ExtraTrees (leaf 2, 50% features) | base improved but the stacked pipeline did not (0.3695 vs 0.3701) |
| Neural bases as separate stacker inputs | −0.007 (CI < 0) on grouped CV; usable only when averaged into the base or ensembled at decision level |
| Family specialists (slow / fishing / transit) | −0.006 to +0.005 per family; neutral in the ensemble |
| Lawnmower-survey geometry, partner-approach, reception-conditioned gap features | increments of −0.009 to +0.005 on targeted class pairs |
| MiniRocket sequence features as tabular add-ons | unstable gains on one class pair; rejected as features |
| Signature-only decision rules (predict a class only when its mechanism is visible) | −0.015 to −0.018 on all protocols; most members of event classes show no visible signature |
| Estimating the target-sea class prior and re-targeting decisions | estimators disagreed and were poorly conditioned (confusion matrix condition number ~3.5e4); kept unadapted |
| Self-training on target-sea pseudo-labels | −0.002 to +0.001 |
| Training on tracks thinned to the target cadence | equal on CV and on thinned evaluation |
| Standalone ExtraTrees without a stacker | equal on CV (0.3736) but 0.388 public against 0.416 for the comparable stacked blend |
| Raw-trajectory drift correction | better on all three protocols, worse on the public target set; see [LIMITATIONS.md](LIMITATIONS.md) |

## Diagnostics

- **Relational leakage audit.** Tight and medium encounters never cross grouped folds. Loose encounters do (58%), but
  label agreement across those pairs equals chance (0.109 vs 0.104).
- **Label noise.** Confident learning flagged 49% of ships (the organisers state about 10% are wrong); the flags
  concentrate in inseparable pairs (cargo/tanker transit, anchor/rendezvous waiting). Used as a diagnostic only.
- **Sea separability.** A classifier separates source from target sea almost perfectly from reporting-interval
  dependent kinematics alone: the shift is dominated by how often ships are heard, not only by what they do.
- **Prediction-share shifts.** Large changes in predicted class shares on the target sea (for example unlicensed
  fishing) decompose into the decision policy (also present out of fold on the source sea) and a smaller genuine
  shift in the base probabilities.

## Full ensemble additions (public leaderboard, target sea)

| Step | Public |
|---|---|
| Core model | 0.4083 |
| Average with a tree+network pipeline (two families) | 0.4159 |
| Six families | 0.4197 |
| + a TabPFN-v2 family (not kept) | 0.4208 |
| Six families + elapsed-time attention hybrid | 0.4215 |
| + cadence-thinned attention | 0.4217 |
| + noise-robust (GCE) attention, nine families | 0.4229 |

Steps after the six-family ensemble each changed the public score by about 0.001 or less, and grouped CV by less
than 0.002 per step. On a public subset of about 4,500 ships such differences are within noise.
