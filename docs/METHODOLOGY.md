# FilterGuard — Methodology Notes

These notes record *why* the system is built the way it is, so the design
choices can be defended in a viva or written up in a paper without
reconstructing them from code. Everything here describes a **simulated
prototype on synthetic data**; no real purifier hardware or field data
was used at any point.

## 1. Problem framing

Household purifiers normally react only after the filter has failed
(TDS crossing a threshold). FilterGuard reframes this as a supervised
binary problem: given the telemetry available *today*, estimate
P(filter failure within the next 7 days). A probability over a fixed
horizon was chosen over an exact days-to-failure regression because the
user action is binary (plan a cartridge replacement or not) and because
a probability can be thresholded differently for safety-first or
cost-first operation without retraining.

The 100 ppm TDS value is this experiment's chosen failure threshold for
the synthetic generator. It is **not** a drinking-water safety standard
and not a universal filter-replacement rule.

## 2. Synthetic data

200 virtual units, 120–180 day lifecycles, ~30,335 daily rows. TDS rises
on an exponential curve toward a ~150 ppm ceiling, flow falls as the
filter clogs, pressure differential rises as flow falls; Gaussian noise
is added to each channel and each unit's degradation rate is randomised
±20%. The label `failed_within_7d` is 1 exactly on the failure day and
the 7 days before it; post-failure days are negatives, so the model
learns *warning*, not *detection after the fact*.

Why synthetic: no labelled real purifier telemetry was available to the
team. The cost of this choice is real — every number in this project is
conditional on the generator's assumptions, and field performance is
unknown. That limitation is stated wherever results are reported.

## 3. Features (all trailing-only)

24 features, every one computed from the current and past readings of
the same unit only:

- **Current readings + age** (TDS, flow, pressure, day): where the
  filter is now.
- **Slopes over 5/10/15 days**: how fast each channel is moving, at
  three time scales. Short slopes react quickly but are noisy; long
  slopes are stable but lag.
- **TDS acceleration**: change in the 5-day slope versus 5 days ago —
  degradation that is itself speeding up.
- **7-day rolling statistics** (mean/std/max/min of TDS, mean flow,
  mean pressure): the recent *level* of the signal with day-to-day
  noise averaged out. Ablation showed this group carries most of the
  improvement (removing it drops validation PR-AUC from 0.8101 to
  0.5662 in round 1), which makes sense: a smoothed level near the
  threshold is more informative than any single noisy reading.
- **Threshold proximity** (distance to 100 ppm, amount above 90 ppm,
  cumulative days above 90 ppm): how long the filter has been living
  in the danger zone, not just whether it is there today.
- **Pressure/flow ratio**: a combined clogging indicator — pressure
  rising while flow falls moves this ratio faster than either channel
  alone.

No future row of a unit is ever used; a unit test truncates a unit's
history and checks earlier feature values do not change.

## 4. Splitting and leakage control

Rows from one purifier are highly correlated, so splitting by row would
leak. The split is **by unit**: 128 train / 32 validation / 40 test
units (64/16/20), stratified by each unit's positive-rate quartile,
seed 42. The test set is touched once, for final reporting.
Configuration choice, calibration choice and threshold choice all use
validation only. Calibration folds and cross-validation folds are also
unit-grouped (GroupKFold).

## 5. Model and operating point

Gradient-boosted trees suit this data: tabular, non-linear interactions
(level × slope), no scaling needed, fast inference on weak hardware.
Round 2 found shallower trees (max_depth=2, 200 trees, lr=0.1)
generalise slightly better than the defaults on validation, and
isotonic calibration (fit by unit-grouped CV inside the training set)
improves probability quality (ECE/log-loss) without hurting the
operating point. Balanced class weighting was tried repeatedly and did
not help once the extended features were present — the features, not
the weighting, fixed the recall problem.

The alert threshold is chosen on validation with a safety-first rule:
among thresholds with recall ≥ 80% and false-positive rate ≤ 15%, take
the one with the best F1. Missing a failure (false negative) is treated
as costlier than a false alarm, but unbounded false alarms would make
users ignore the system, hence the FPR cap.

## 6. Evaluation beyond accuracy

Only ~5.3% of rows are positive, so accuracy flatters every model.
The project therefore reports precision/recall/F1 at the operating
point, ROC-AUC, PR-AUC (more informative under imbalance), Brier score
and ECE with reliability bins (are the probabilities honest?), unit
level GroupKFold CV (is the result stable across units?), feature
group ablation (what actually drives it?) and a lead-time analysis
(how many days before failure does the first alert fire, and how often
is it early?). The lead-time caveat matters: some first alerts fire
before the 7-day window, which is early/false alerting and is reported
as such, not hidden inside a "days of warning" headline.

## 7. Limitations

- Synthetic data only; generator assumptions (exponential TDS rise,
  fixed noise levels, single failure mode) may not match real filters,
  real water chemistry, or real usage patterns.
- One failure definition (TDS threshold crossing). Real cartridges
  also fail by flow collapse, taste/odour, or microbial growth, none
  of which are modelled.
- Daily granularity; intra-day usage spikes are invisible.
- Probabilities are calibrated on synthetic validation behaviour;
  calibration must be redone on real data before any deployment claim.
- The dashboard is a playback demo over generated data, not live
  telemetry, and the fail-safe panel is simulated — no valve or relay
  is actuated.

## 8. Future work

1. Collect real purifier telemetry (even a small labelled set) and
   re-validate; recalibrate on real data.
2. Survival-analysis framing (time-to-failure with censoring) once
   real replacement logs exist.
3. Per-household adaptation: inlet TDS varies by city/season, so
   normalising by inlet quality should help.
4. Edge deployment study: model size and inference cost on a
   microcontroller-class device.
5. Alert-policy study: cost-sensitive thresholding with real cartridge
   prices and user response behaviour.
