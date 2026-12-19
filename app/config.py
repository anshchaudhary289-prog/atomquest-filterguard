"""Shared configuration constants for AtomQuest FilterGuard.

This module holds configuration values that must be consistent across
the application code and its tests, so there is a single source of
truth for each threshold.
"""

# Probability threshold at or above which the dashboard triggers an
# imminent-failure alert and the simulated fail-safe panel.
# Selected on the validation set only (recall >= 0.80, FPR <= 0.15,
# then max F1) for the extended-feature model; see
# docs/reports/IMPROVEMENT_REPORT_2026-12-19.md (round 2: tuned
# shallow GradientBoosting + isotonic calibration).
FAIL_PROB_THRESHOLD = 0.30

# TDS failure threshold (ppm) used to determine the reactive alert day.
# This is the synthetic experiment's chosen threshold, not a universal
# drinking-water safety or filter-replacement standard.
TDS_FAILURE_THRESHOLD = 100.0
