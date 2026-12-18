# FilterGuard Improvement Report — 2026-12-18

**Goal:** make FilterGuard research-paper grade (candidate second / 8th-semester
paper) by implementing the three pending experiments from
`ML_IMPROVEMENT_AUDIT.md` (2026-11-04) and adding paper-grade evaluation.
All work was done locally in a clone; nothing was pushed to GitHub.

**All data is synthetic** (200 virtual units, 30,335 rows, seed 42). No real
purifier hardware or field data was used. Every number below comes from an
actual run on 2026-12-18 (Python 3.12, scikit-learn 1.10.0).

## Backup / restore point

- Pre-improvement HEAD commit: `75539f0aefa1c1f90a683633c031b59e99c8d663`
- Local branch and tag: `backup-before-improvement-2026-12-18`
- Original `model/filterguard_model.pkl` and `model/training_metrics.json`
  were copied outside the repo before any change.
- Restore: `git checkout backup-before-improvement-2026-12-18` (or
  `git reset --hard 75539f0aefa1c1f90a683633c031b59e99c8d663` on a working
  branch), then copy the saved model/metrics back if needed.
- The GitHub remote was never touched, so the published working version is
  unchanged regardless of local experiments.

## Baseline reproduction (before changes)

Existing pipeline re-run end to end (data generation seed 42 → training →
tests). Reproduced exactly: GradientBoosting, threshold 0.30, test AUC
0.9635, accuracy 94.00%, precision 45.78%, recall 71.25%, F1 55.75%,
FPR 4.73%, confusion (5441, 270, 92, 228); 42 tests passed. (Regenerated
CSV differed only in float formatting; metrics were identical, and the
original CSV was restored so the dataset is byte-identical to the repo's.)

## What changed

1. **Richer trailing features (7 → 24).** Added 10/15-day slopes for all
   three sensors, TDS acceleration (change in 5-day slope vs 5 days ago),
   7-day rolling mean/std/max/min statistics, threshold-proximity features
   (`tds_to_threshold`, `tds_above_90`, `days_above_90_cum`) and
   `pressure_flow_ratio`. All features are trailing-only; a unit test
   verifies that mutating future readings does not change earlier rows'
   features (no leakage). The evaluated row set is unchanged (30,135 rows
   after dropping each unit's first day, same as baseline).
2. **Class-imbalance variants.** GradientBoosting with balanced
   `sample_weight`, HistGradientBoosting with/without
   `class_weight="balanced"`, alongside the original three models.
3. **Safety-first threshold selection.** Fine grid 0.05–0.95 on validation
   only; among thresholds with validation recall ≥ 0.80 and FPR ≤ 0.15,
   maximise F1 (audit targets). Configuration selection also used
   validation only; the test set was evaluated once, at the end.
4. **Paper-grade evaluation** saved in `model/training_metrics.json`:
   PR-AUC, unit-level 5-fold GroupKFold CV (train+validation units),
   calibration bins + Brier score, feature-group ablation, and per-unit
   lead-time analysis.
5. Dashboard and health check now share the exact feature engineering from
   `model/train_model.py` (previously duplicated 7-feature code);
   `app/config.py` alert threshold updated 0.20 → 0.25 to match the
   validation-selected operating point.

## Experiment results (validation set, operating point per config)

| Configuration | AUC | PR-AUC | Thr | Recall | Precision | F1 | FPR |
|---|---|---|---|---|---|---|---|
| base:GradientBoosting | 0.9673 | 0.5462 | 0.25 | 0.8047 | 0.4547 | 0.5811 | 0.0538 |
| base:GradientBoosting_balanced | 0.9658 | 0.5718 | 0.80 | 0.8281 | 0.4206 | 0.5579 | 0.0636 |
| base:HistGradientBoosting | 0.9615 | 0.4875 | 0.20 | 0.8008 | 0.4343 | 0.5632 | 0.0581 |
| base:HistGradientBoosting_balanced | 0.9643 | 0.5078 | 0.65 | 0.8516 | 0.4090 | 0.5526 | 0.0686 |
| base:RandomForest | 0.9645 | 0.5162 | 0.40 | 0.8086 | 0.4386 | 0.5687 | 0.0577 |
| base:LogisticRegression | 0.7183 | 0.0831 | 0.50 | 0.9805 | 0.1278 | 0.2261 | 0.3730 |
| **extended:GradientBoosting (selected)** | **0.9869** | **0.8101** | **0.25** | **0.8555** | **0.7042** | **0.7725** | **0.0200** |
| extended:GradientBoosting_balanced | 0.9877 | 0.8120 | 0.80 | 0.8320 | 0.6636 | 0.7383 | 0.0235 |
| extended:HistGradientBoosting | 0.9886 | 0.8258 | 0.15 | 0.8594 | 0.6875 | 0.7639 | 0.0218 |
| extended:HistGradientBoosting_balanced | 0.9846 | 0.8136 | 0.65 | 0.8164 | 0.7037 | 0.7559 | 0.0192 |
| extended:RandomForest | 0.9851 | 0.8138 | 0.45 | 0.8320 | 0.6961 | 0.7580 | 0.0203 |
| extended:LogisticRegression | 0.9236 | 0.2552 | 0.70 | 0.8789 | 0.2644 | 0.4065 | 0.1363 |

Findings, honestly:

- **Threshold experiment alone** (base features, 0.30 → 0.25) lifts
  validation recall 74.61% → 80.47% at FPR 5.38% — meets the audit target,
  as predicted.
- **Balanced weighting does not help** once features are extended
  (F1 0.7383 vs 0.7725); on base features it trades precision for recall.
  It was not selected.
- **Extended features are the real gain.** Validation PR-AUC jumps
  0.5462 → 0.8101. Ablation shows the 7-day rolling-statistics group
  carries almost all of it: removing it drops PR-AUC to 0.5662
  (−0.2439), while removing any other group changes PR-AUC by ≤ 0.0074
  (long slopes/proximity/current readings are largely redundant given
  rolling statistics — a useful, honest paper finding; a leaner feature
  set is possible future work).

## Final test results (selected configuration, threshold 0.25)

| Metric | New | Baseline |
|---|---|---|
| Accuracy | 97.16% | 94.00% |
| Precision | 68.49% | 45.78% |
| Recall | 86.25% | 71.25% |
| F1 | 76.35% | 55.75% |
| FNR | 13.75% | 28.75% |
| FPR | 2.22% | 4.73% |
| ROC-AUC | 0.9872 | 0.9635 |
| PR-AUC | 0.8004 | — |
| Brier score | 0.0194 | — |
| Confusion (tn, fp, fn, tp) | (5584, 127, 44, 276) | (5441, 270, 92, 228) |

**Cross-validation** (5-fold GroupKFold by unit, train+validation):
selected AUC 0.9890 ± 0.0014, PR-AUC 0.8262 ± 0.0249; baseline AUC
0.9667 ± 0.0025, PR-AUC 0.5405 ± 0.0258. The improvement is consistent
across unit folds, not a lucky split.

**Lead time (40 test units):** 40/40 warned on or before failure day,
0 missed; median first-alert lead 8.5 days (mean 8.7, range 1–17);
37/40 warned ≥ 3 days before, 32/40 ≥ 5 days before. Caveat: 23/40
first alerts fired > 7 days before failure, i.e. before the labelled
window — early alerting that counts as false positives in row-level
metrics and must be discussed as such in a paper.

**Calibration:** Brier 0.0194. Reliability bins are close at the extremes
(e.g. predicted 0.003 vs observed 0.004 in the 0–0.1 bin; 0.925 vs 0.911
in 0.9–1.0) but mid-range bins understate risk (0.2–0.3: predicted 0.251
vs observed 0.400; 0.3–0.4: 0.344 vs 0.444). Probability calibration
(Platt/isotonic) is future work, ideally on real data.

## Tests

48 tests pass (42 before; 6 added: no-future-leakage, single-unit feature
engineering, operating-threshold recall target, balanced weights,
lead-time counts, calibration-bin coverage). `health_check.py` passes
with the new 24-feature model.

## Limitations (unchanged, must stay in any paper)

- Synthetic data only; degradation curves are smooth exponentials with
  Gaussian noise, so rolling statistics denoise an already-clean signal.
  Real sensor drift, usage patterns and water-quality variation will
  degrade performance by an unknown amount.
- 100 ppm is this experiment's synthetic threshold, not a drinking-water
  or filter-replacement standard.
- Early alerts (> 7 days before failure) are frequent; the operating
  point favours recall over precision by design.
- Mid-range probabilities are miscalibrated (understate risk).
- No hardware, fleet telemetry, or field validation exists.

## Files changed (local clone only, not pushed)

- `model/train_model.py` — extended features, experiments, selection rule,
  CV/calibration/ablation/lead-time evaluation
- `model/filterguard_model.pkl`, `model/training_metrics.json` — retrained
  model and full metrics
- `app/dashboard.py`, `health_check.py` — shared feature engineering
- `app/config.py` — alert threshold 0.20 → 0.25
- `tests/test_model_training.py`, `tests/test_dashboard_logic.py` — updated
  + new tests
- `README.md` — metrics, methods, limitations updated
- `docs/reports/IMPROVEMENT_REPORT_2026-12-18.md` — this report
