"""Module 2 — Model training for AtomQuest FilterGuard.

Predicts P(filter failure within 7 days) from trailing purifier telemetry
(TDS, flow rate, pressure differential). All features use current and past
readings only — no future information (no leakage).

Feature sets
------------
BASE_FEATURE_COLS (original 7): 5-day slopes + current readings + filter age.
FEATURE_COLS (extended, default): base + 10/15-day slopes, TDS acceleration,
7-day rolling statistics, threshold-proximity features and a pressure/flow
ratio. Every extended feature is trailing-only.

Experiments compared on the validation set (never the test set):
  * feature set: base vs extended
  * class-imbalance handling: none vs balanced sample/class weights
    (GradientBoosting + sample_weight, HistGradientBoosting + class_weight,
    RandomForest/LogisticRegression with class_weight="balanced")
  * operating threshold: fine grid 0.05-0.95

Operating-point selection (safety-first, from the ML improvement audit):
among thresholds with validation recall >= 0.80 and FPR <= 0.15, pick the
one with the highest validation F1 (ties: higher recall). If none is
feasible, fall back to the threshold maximising validation F2. The
F1-maximising threshold is also reported for comparison. The test set is
used once, for final evaluation of the selected configuration.

Paper-grade evaluation saved to model/training_metrics.json:
  * PR-AUC (average precision) on validation and test
  * unit-level GroupKFold cross-validation on train+validation units
    (selected configuration vs original baseline configuration)
  * calibration on test: Brier score, ECE + reliability-curve bins
  * round 2: tuned shallow GradientBoosting + isotonic calibration
    (unit-grouped CV) added to the experiment zoo, selected on
    validation only like every other configuration
  * feature-group ablation on validation
  * lead-time analysis on test units: first alert day vs failure day

Split: 64/16/20 train/validation/test at unit level, stratified by
unit-level positive-rate quartile, seed 42 (unchanged from baseline).
"""

import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "synthetic_filter_data.csv")
MODEL_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__)))
MODEL_PATH = os.path.join(MODEL_DIR, "filterguard_model.pkl")
METRICS_PATH = os.path.join(MODEL_DIR, "training_metrics.json")

BASE_FEATURE_COLS = [
    "tds_slope_5d",
    "flow_slope_5d",
    "pressure_slope_5d",
    "tds_ppm",
    "flow_rate_lpm",
    "pressure_diff_psi",
    "day",
]

EXTENDED_FEATURE_COLS = [
    "tds_slope_10d",
    "flow_slope_10d",
    "pressure_slope_10d",
    "tds_slope_15d",
    "flow_slope_15d",
    "pressure_slope_15d",
    "tds_accel_5d",
    "tds_mean_7d",
    "tds_std_7d",
    "tds_max_7d",
    "tds_min_7d",
    "flow_mean_7d",
    "pressure_mean_7d",
    "tds_to_threshold",
    "tds_above_90",
    "days_above_90_cum",
    "pressure_flow_ratio",
]

FEATURE_COLS = BASE_FEATURE_COLS + EXTENDED_FEATURE_COLS

# Feature groups for ablation (extended set).
FEATURE_GROUPS = {
    "slopes_5d": ["tds_slope_5d", "flow_slope_5d", "pressure_slope_5d"],
    "slopes_long": [
        "tds_slope_10d", "flow_slope_10d", "pressure_slope_10d",
        "tds_slope_15d", "flow_slope_15d", "pressure_slope_15d",
    ],
    "acceleration": ["tds_accel_5d"],
    "rolling_stats_7d": [
        "tds_mean_7d", "tds_std_7d", "tds_max_7d", "tds_min_7d",
        "flow_mean_7d", "pressure_mean_7d",
    ],
    "proximity": ["tds_to_threshold", "tds_above_90", "days_above_90_cum"],
    "current_readings": ["tds_ppm", "flow_rate_lpm", "pressure_diff_psi"],
    "age_and_ratio": ["day", "pressure_flow_ratio"],
}

TARGET_COL = "failed_within_7d"
WINDOW = 5
TEST_SIZE = 0.20
VAL_SIZE = 0.20  # fraction of remaining data after test split
RANDOM_SEED = 42
TDS_FAILURE_THRESHOLD = 100.0

# Fine threshold grid evaluated on validation only.
THRESHOLD_CANDIDATES = [round(0.05 * i, 2) for i in range(1, 20)]  # 0.05..0.95

# Safety-first operating-point targets (ML improvement audit, 2026-11-04).
RECALL_TARGET = 0.80
FPR_TARGET = 0.15


# ---------------------------------------------------------------------------
# Feature engineering (trailing only)
# ---------------------------------------------------------------------------
def _slope(series):
    """Linear regression slope of a short series; x = 0..n-1 within the window."""
    if len(series) < 2:
        return np.nan
    x = np.arange(len(series), dtype=float)
    return float(np.polyfit(x, series.values, 1)[0])


def _trailing_slope(days, values, window):
    """Least-squares slope over the trailing `window` rows (incl. current).

    Vectorised via cumulative sums. Uses the actual number of available
    rows near the start of a unit's life (minimum 2, else NaN), matching
    the original min_periods=2 behaviour so the evaluated row set is
    unchanged. Slope is invariant to the x offset, so raw `day` is used.
    """
    days = np.asarray(days, dtype=float)
    values = np.asarray(values, dtype=float)
    n = len(values)
    idx = np.arange(n)
    start = np.maximum(0, idx - window + 1)
    count = idx - start + 1

    def window_sum(a):
        c = np.concatenate([[0.0], np.cumsum(a)])
        return c[idx + 1] - c[start]

    sx = window_sum(days)
    sy = window_sum(values)
    sxx = window_sum(days * days)
    sxy = window_sum(days * values)
    denom = count * sxx - sx * sx
    with np.errstate(invalid="ignore", divide="ignore"):
        slope = np.where((count >= 2) & (denom > 0), (count * sxy - sx * sy) / denom, np.nan)
    return slope


def add_features(data):
    """Add all trailing features per unit. No future rows are used."""
    data = data.sort_values(["unit_id", "day"]).reset_index(drop=True)
    sensor_map = {
        "tds_ppm": "tds",
        "flow_rate_lpm": "flow",
        "pressure_diff_psi": "pressure",
    }
    for col, prefix in sensor_map.items():
        for window in (5, 10, 15):
            slope_col = f"{prefix}_slope_{window}d"
            data[slope_col] = np.nan
            for _, g in data.groupby("unit_id", sort=False):
                data.loc[g.index, slope_col] = _trailing_slope(
                    g["day"].values, g[col].values, window
                )

    grouped = data.groupby("unit_id")
    # TDS acceleration: change in 5-day slope vs 5 days ago (trailing).
    data["tds_accel_5d"] = grouped["tds_slope_5d"].diff(5)
    # 7-day rolling statistics (trailing, min 1 row).
    for col, prefix in sensor_map.items():
        roll = grouped[col].rolling(window=7, min_periods=1)
        data[f"{prefix}_mean_7d"] = roll.mean().reset_index(level=0, drop=True)
    tds_roll = grouped["tds_ppm"].rolling(window=7, min_periods=1)
    data["tds_std_7d"] = tds_roll.std().reset_index(level=0, drop=True)
    data["tds_max_7d"] = tds_roll.max().reset_index(level=0, drop=True)
    data["tds_min_7d"] = tds_roll.min().reset_index(level=0, drop=True)
    # Threshold-proximity features (current/past readings only).
    data["tds_to_threshold"] = TDS_FAILURE_THRESHOLD - data["tds_ppm"]
    data["tds_above_90"] = np.maximum(0.0, data["tds_ppm"] - 90.0)
    data["days_above_90_cum"] = (
        (data["tds_ppm"] >= 90.0).astype(int).groupby(data["unit_id"]).cumsum()
    )
    data["pressure_flow_ratio"] = data["pressure_diff_psi"] / data["flow_rate_lpm"].clip(lower=0.05)

    # Early-lifecycle rows lack a 5-day acceleration / std; fill with 0 so
    # the evaluated row set stays identical to the baseline pipeline
    # (rows are dropped only where the original 5-day slopes are NaN).
    data["tds_accel_5d"] = data["tds_accel_5d"].fillna(0.0)
    data["tds_std_7d"] = data["tds_std_7d"].fillna(0.0)
    return data


def add_slope_features(data):
    """Backward-compatible alias: adds slopes and all extended features."""
    return add_features(data)


# ---------------------------------------------------------------------------
# Metrics / threshold selection
# ---------------------------------------------------------------------------
def evaluate_threshold(y_true, y_prob, threshold):
    """Compute metrics for a given probability threshold."""
    y_true = np.asarray(y_true)
    y_pred = (np.asarray(y_prob) >= threshold).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    f2 = (5 * precision * recall / (4 * precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "f2": float(f2),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "false_negative_rate": float(fnr),
        "false_positive_rate": float(fpr),
    }


def select_threshold(y_val, y_val_prob, candidates=THRESHOLD_CANDIDATES):
    """F1-maximising threshold on validation (original behaviour)."""
    results = [evaluate_threshold(y_val, y_val_prob, t) for t in candidates]
    ranked = sorted(results, key=lambda m: (-m["f1"], m["false_negative_rate"]))
    return ranked[0], results


def select_operating_threshold(y_val, y_val_prob, candidates=THRESHOLD_CANDIDATES,
                               recall_target=RECALL_TARGET, fpr_target=FPR_TARGET):
    """Safety-first operating point on validation only.

    Among thresholds meeting recall >= target and FPR <= target, maximise
    F1 (ties: higher recall, then lower FPR). If none is feasible,
    maximise F2 (recall-weighted) instead.
    """
    results = [evaluate_threshold(y_val, y_val_prob, t) for t in candidates]
    feasible = [
        m for m in results
        if m["recall"] >= recall_target and m["false_positive_rate"] <= fpr_target
    ]
    if feasible:
        best = sorted(
            feasible,
            key=lambda m: (-m["f1"], -m["recall"], m["false_positive_rate"]),
        )[0]
        best = {**best, "selection_rule": "recall>=0.80 & fpr<=0.15, max F1"}
    else:
        best = sorted(results, key=lambda m: (-m["f2"], m["false_positive_rate"]))[0]
        best = {**best, "selection_rule": "no feasible threshold; max F2"}
    return best, results


def balanced_sample_weight(y):
    """Per-row weights so positive and negative classes contribute equally."""
    y = np.asarray(y)
    n_pos = max(int((y == 1).sum()), 1)
    n_neg = max(int((y == 0).sum()), 1)
    return np.where(y == 1, len(y) / (2 * n_pos), len(y) / (2 * n_neg))


# ---------------------------------------------------------------------------
# Model zoo
# ---------------------------------------------------------------------------
def make_models():
    """Return {name: (estimator, use_sample_weight)} experiment variants."""
    return {
        "GradientBoosting": (GradientBoostingClassifier(random_state=RANDOM_SEED), False),
        "GradientBoosting_balanced": (
            GradientBoostingClassifier(random_state=RANDOM_SEED), True,
        ),
        "HistGradientBoosting": (
            HistGradientBoostingClassifier(random_state=RANDOM_SEED), False,
        ),
        "HistGradientBoosting_balanced": (
            HistGradientBoostingClassifier(
                random_state=RANDOM_SEED, class_weight="balanced"
            ),
            False,
        ),
        "RandomForest": (
            RandomForestClassifier(
                n_estimators=100, random_state=RANDOM_SEED, class_weight="balanced"
            ),
            False,
        ),
        # Round 2 (2026-12-19): shallower trees generalised better on
        # validation (PR-AUC 0.8274 vs 0.8101); isotonic calibration
        # (unit-grouped CV inside the training set) then improved
        # probability quality (validation ECE 0.0048 -> 0.0046,
        # log-loss 0.0608 -> 0.0600) at the same operating F1.
        "GradientBoosting_tuned": (
            GradientBoostingClassifier(
                random_state=RANDOM_SEED, learning_rate=0.1,
                n_estimators=200, max_depth=2,
            ),
            False,
        ),
        "GradientBoosting_tuned_isotonic": (
            CalibratedClassifierCV(
                GradientBoostingClassifier(
                    random_state=RANDOM_SEED, learning_rate=0.1,
                    n_estimators=200, max_depth=2,
                ),
                method="isotonic",
            ),
            False,
        ),
        "LogisticRegression": (
            Pipeline([
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(
                    random_state=RANDOM_SEED, class_weight="balanced", max_iter=1000
                )),
            ]),
            False,
        ),
    }


def fit_model(model, use_sample_weight, X, y, groups=None):
    if isinstance(model, CalibratedClassifierCV):
        # Calibrate with unit-grouped folds so no purifier unit appears
        # on both sides of a calibration fold (same anti-leakage rule
        # as the main split). Precomputed splits are used because
        # CalibratedClassifierCV does not forward `groups` to the
        # splitter in all scikit-learn versions.
        if groups is not None:
            model.cv = list(GroupKFold(n_splits=5).split(X, y, groups))
        model.fit(X, y)
    elif use_sample_weight:
        model.fit(X, y, sample_weight=balanced_sample_weight(y))
    else:
        model.fit(X, y)
    return model


# ---------------------------------------------------------------------------
# Paper-grade evaluation helpers
# ---------------------------------------------------------------------------
def calibration_bins(y_true, y_prob, n_bins=10):
    """Reliability-curve data: mean predicted vs observed rate per bin."""
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (y_prob >= lo) & (y_prob < hi if i < n_bins - 1 else y_prob <= hi)
        if mask.sum() == 0:
            bins.append({"bin_lo": float(lo), "bin_hi": float(hi), "count": 0,
                         "mean_predicted": None, "observed_rate": None})
        else:
            bins.append({
                "bin_lo": float(lo), "bin_hi": float(hi),
                "count": int(mask.sum()),
                "mean_predicted": float(y_prob[mask].mean()),
                "observed_rate": float(y_true[mask].mean()),
            })
    return bins


def expected_calibration_error(y_true, y_prob, n_bins=10):
    """ECE: count-weighted |mean predicted - observed rate| over bins."""
    bins = calibration_bins(y_true, y_prob, n_bins=n_bins)
    total = sum(b["count"] for b in bins)
    if total == 0:
        return 0.0
    return float(sum(
        b["count"] / total * abs(b["mean_predicted"] - b["observed_rate"])
        for b in bins if b["count"]
    ))


def lead_time_analysis(df_with_prob, threshold):
    """First-alert lead time per unit vs the actual failure day.

    df_with_prob needs unit_id, day, days_to_failure and fail_prob.
    Lead = days_to_failure on the first alert day (positive = warned
    before failure). Alerts earlier than the 7-day window count as
    early/false alerts; units with no alert on/before failure day are
    missed. Post-failure alerts do not count as warnings.
    """
    leads = []
    missed = 0
    early = 0
    n_units = 0
    for _, g in df_with_prob.groupby("unit_id"):
        n_units += 1
        g = g.sort_values("day")
        alerts = g[(g["fail_prob"] >= threshold) & (g["days_to_failure"] >= 0)]
        if len(alerts) == 0:
            missed += 1
            continue
        lead = int(alerts.iloc[0]["days_to_failure"])
        leads.append(lead)
        if lead > 7:
            early += 1
    leads_arr = np.array(leads, dtype=float)
    warned = len(leads)
    return {
        "threshold": float(threshold),
        "n_units": int(n_units),
        "units_warned_on_or_before_failure": int(warned),
        "units_missed_no_alert": int(missed),
        "warned_rate": float(warned / n_units) if n_units else 0.0,
        "early_alerts_gt7d_before_failure": int(early),
        "lead_days_median_warned": float(np.median(leads_arr)) if warned else None,
        "lead_days_mean_warned": float(np.mean(leads_arr)) if warned else None,
        "lead_days_min_warned": int(np.min(leads_arr)) if warned else None,
        "lead_days_max_warned": int(np.max(leads_arr)) if warned else None,
        "units_warned_at_least_3d_before": int((leads_arr >= 3).sum()) if warned else 0,
        "units_warned_at_least_5d_before": int((leads_arr >= 5).sum()) if warned else 0,
        "lead_days_all_warned_sorted": [int(x) for x in sorted(leads)],
    }


def group_cv_evaluation(data, feature_cols, model_name, n_splits=5):
    """Unit-level GroupKFold CV (threshold re-selected per fold on the
    fold's validation part is not possible inside CV, so threshold-free
    metrics — AUC and PR-AUC — are reported per fold)."""
    X = data[feature_cols]
    y = data[TARGET_COL].values
    groups = data["unit_id"].values
    aucs, pr_aucs = [], []
    for train_idx, val_idx in GroupKFold(n_splits=n_splits).split(X, y, groups):
        model, use_sw = make_models()[model_name]
        fit_model(model, use_sw, X.iloc[train_idx], y[train_idx], groups=groups[train_idx])
        prob = model.predict_proba(X.iloc[val_idx])[:, 1]
        aucs.append(roc_auc_score(y[val_idx], prob))
        pr_aucs.append(average_precision_score(y[val_idx], prob))
    return {
        "n_splits": n_splits,
        "auc_mean": float(np.mean(aucs)), "auc_std": float(np.std(aucs)),
        "auc_folds": [float(a) for a in aucs],
        "pr_auc_mean": float(np.mean(pr_aucs)), "pr_auc_std": float(np.std(pr_aucs)),
        "pr_auc_folds": [float(a) for a in pr_aucs],
    }


def split_units(data):
    """Original 64/16/20 unit-level split (seed 42, stratified)."""
    units = data[["unit_id"]].drop_duplicates().sort_values("unit_id")
    unit_pos_rate = data.groupby("unit_id")[TARGET_COL].mean().reindex(units["unit_id"])
    try:
        stratify = pd.qcut(unit_pos_rate, q=4, labels=False, duplicates="drop")
    except ValueError:
        stratify = None
    trainval_units, test_units = train_test_split(
        units["unit_id"].values, test_size=TEST_SIZE,
        random_state=RANDOM_SEED, stratify=stratify,
    )
    trainval_data = data[data["unit_id"].isin(trainval_units)]
    tv_units = trainval_data[["unit_id"]].drop_duplicates().sort_values("unit_id")
    tv_rate = trainval_data.groupby("unit_id")[TARGET_COL].mean().reindex(tv_units["unit_id"])
    try:
        stratify_v = pd.qcut(tv_rate, q=4, labels=False, duplicates="drop")
    except ValueError:
        stratify_v = None
    train_units, val_units = train_test_split(
        tv_units["unit_id"].values, test_size=VAL_SIZE,
        random_state=RANDOM_SEED, stratify=stratify_v,
    )
    return train_units, val_units, test_units


def main():
    data = pd.read_csv(DATA_PATH)
    data = add_features(data)
    # Same row set as baseline: drop only where original 5-day slopes NaN.
    data = data.dropna(subset=["tds_slope_5d", "flow_slope_5d", "pressure_slope_5d"]).copy()

    train_units, val_units, test_units = split_units(data)
    train = data[data["unit_id"].isin(train_units)].copy()
    val = data[data["unit_id"].isin(val_units)].copy()
    test = data[data["unit_id"].isin(test_units)].copy()
    y_train, y_val, y_test = train[TARGET_COL], val[TARGET_COL], test[TARGET_COL]

    print(f"Train units: {len(train_units)}, val units: {len(val_units)}, test units: {len(test_units)}")
    print(f"Train rows: {len(train)}, val rows: {len(val)}, test rows: {len(test)}")
    neg_count, pos_count = int((y_train == 0).sum()), int((y_train == 1).sum())
    imbalance_ratio = neg_count / max(pos_count, 1)
    print(f"Class imbalance ratio (neg:pos) in training: {imbalance_ratio:.1f}:1")

    # --- Experiments: feature set x model variant, judged on validation ---
    feature_sets = {"base": BASE_FEATURE_COLS, "extended": FEATURE_COLS}
    experiments = {}
    fitted = {}
    print("\n===== Experiments (validation set) =====")
    for fs_name, cols in feature_sets.items():
        for model_name in make_models():
            model, use_sw = make_models()[model_name]
            fit_model(model, use_sw, train[cols], y_train, groups=train["unit_id"].values)
            val_prob = model.predict_proba(val[cols])[:, 1]
            op, _ = select_operating_threshold(y_val, val_prob)
            f1_best, _ = select_threshold(y_val, val_prob)
            key = f"{fs_name}:{model_name}"
            experiments[key] = {
                "feature_set": fs_name,
                "model": model_name,
                "n_features": len(cols),
                "val_auc": float(roc_auc_score(y_val, val_prob)),
                "val_pr_auc": float(average_precision_score(y_val, val_prob)),
                "val_brier": float(brier_score_loss(y_val, val_prob)),
                "val_ece": float(expected_calibration_error(y_val, val_prob)),
                "operating_threshold": op["threshold"],
                "val_recall_at_operating": op["recall"],
                "val_precision_at_operating": op["precision"],
                "val_f1_at_operating": op["f1"],
                "val_fpr_at_operating": op["false_positive_rate"],
                "f1_max_threshold": f1_best["threshold"],
                "val_f1_max": f1_best["f1"],
                "val_recall_at_f1_max": f1_best["recall"],
            }
            fitted[key] = (model, cols, op)
            e = experiments[key]
            print(
                f"{key:42s} AUC={e['val_auc']:.4f} PR-AUC={e['val_pr_auc']:.4f} "
                f"thr={op['threshold']:.2f} recall={op['recall']:.4f} "
                f"prec={op['precision']:.4f} F1={op['f1']:.4f} FPR={op['false_positive_rate']:.4f}"
            )

    # --- Select configuration on validation only ---
    # Feasible = meets recall/FPR targets at its operating point; among
    # feasible configs maximise validation F1 at the operating point,
    # tie-break PR-AUC. (Operating threshold selection already enforces
    # feasibility per config when possible.)
    def config_rank(item):
        e = item[1]
        feasible = (
            e["val_recall_at_operating"] >= RECALL_TARGET
            and e["val_fpr_at_operating"] <= FPR_TARGET
        )
        return (feasible, e["val_f1_at_operating"], e["val_pr_auc"])

    best_key, best_exp = max(experiments.items(), key=config_rank)
    best_model, best_cols, best_op = fitted[best_key]
    best_threshold = best_op["threshold"]
    print(f"\nSelected configuration: {best_key} (threshold={best_threshold:.2f}, "
          f"rule: {best_op['selection_rule']})")

    # --- Final evaluation on test (once) ---
    test_prob = best_model.predict_proba(test[best_cols])[:, 1]
    test_metrics = evaluate_threshold(y_test, test_prob, best_threshold)
    test_auc = roc_auc_score(y_test, test_prob)
    test_pr_auc = average_precision_score(y_test, test_prob)
    precision_curve, recall_curve, pr_thresholds = precision_recall_curve(y_test, test_prob)
    print("\n===== Test-set evaluation (selected configuration) =====")
    print(f"Configuration: {best_key}  Threshold: {best_threshold:.2f}")
    print(f"Test AUC={test_auc:.4f} PR-AUC={test_pr_auc:.4f} Acc={test_metrics['accuracy']:.4f} "
          f"Prec={test_metrics['precision']:.4f} Recall={test_metrics['recall']:.4f} "
          f"F1={test_metrics['f1']:.4f} FPR={test_metrics['false_positive_rate']:.4f}")
    print(f"Confusion (tn, fp, fn, tp): ({test_metrics['tn']}, {test_metrics['fp']}, "
          f"{test_metrics['fn']}, {test_metrics['tp']})")

    # --- Lead-time analysis on test units ---
    test_lead = test[["unit_id", "day", "days_to_failure"]].copy()
    test_lead["fail_prob"] = test_prob
    lead = lead_time_analysis(test_lead, best_threshold)
    print(f"Lead time: warned {lead['units_warned_on_or_before_failure']}/{lead['n_units']} units, "
          f"median lead {lead['lead_days_median_warned']}d, missed {lead['units_missed_no_alert']}, "
          f"early(>7d) {lead['early_alerts_gt7d_before_failure']}")

    # --- Calibration on test ---
    brier = float(brier_score_loss(y_test, test_prob))
    calib = calibration_bins(y_test, test_prob)
    print(f"Brier score (test): {brier:.4f}")

    # --- Unit-level CV on train+validation (selected vs original baseline) ---
    trainval = data[data["unit_id"].isin(np.concatenate([train_units, val_units]))].copy()
    print("\nRunning GroupKFold CV (train+val units)...")
    cv_selected = group_cv_evaluation(trainval, best_cols, best_exp["model"])
    cv_baseline = group_cv_evaluation(trainval, BASE_FEATURE_COLS, "GradientBoosting")
    print(f"CV selected ({best_key}): AUC {cv_selected['auc_mean']:.4f}±{cv_selected['auc_std']:.4f} "
          f"PR-AUC {cv_selected['pr_auc_mean']:.4f}±{cv_selected['pr_auc_std']:.4f}")
    print(f"CV baseline (base:GradientBoosting): AUC {cv_baseline['auc_mean']:.4f}±{cv_baseline['auc_std']:.4f} "
          f"PR-AUC {cv_baseline['pr_auc_mean']:.4f}±{cv_baseline['pr_auc_std']:.4f}")

    # --- Feature-group ablation on validation (selected model type) ---
    ablation = {}
    if best_exp["feature_set"] == "extended":
        print("\nFeature-group ablation (validation, selected model type):")
        for group, group_cols in FEATURE_GROUPS.items():
            cols = [c for c in FEATURE_COLS if c not in group_cols]
            model, use_sw = make_models()[best_exp["model"]]
            fit_model(model, use_sw, train[cols], y_train, groups=train["unit_id"].values)
            val_prob = model.predict_proba(val[cols])[:, 1]
            op, _ = select_operating_threshold(y_val, val_prob)
            ablation[group] = {
                "removed_features": group_cols,
                "val_auc": float(roc_auc_score(y_val, val_prob)),
                "val_pr_auc": float(average_precision_score(y_val, val_prob)),
                "val_brier": float(brier_score_loss(y_val, val_prob)),
                "val_ece": float(expected_calibration_error(y_val, val_prob)),
                "val_pr_auc_delta_vs_full": float(
                    average_precision_score(y_val, val_prob) - best_exp["val_pr_auc"]
                ),
                "operating_threshold": op["threshold"],
                "val_recall_at_operating": op["recall"],
                "val_f1_at_operating": op["f1"],
            }
            a = ablation[group]
            print(f"  -{group:18s} PR-AUC={a['val_pr_auc']:.4f} "
                  f"(delta {a['val_pr_auc_delta_vs_full']:+.4f}) recall={a['val_recall_at_operating']:.4f}")

    # --- Save model + metrics ---
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(best_model, MODEL_PATH)
    print(f"\nSaved model to {MODEL_PATH}")

    # Legacy model_comparison block (base feature set, original 3 models)
    legacy = {}
    for name in ("GradientBoosting", "RandomForest", "LogisticRegression"):
        e = experiments[f"base:{name}"]
        legacy[name] = {
            "val_auc": e["val_auc"],
            "val_best_threshold": e["f1_max_threshold"],
            "val_best_f1": e["val_f1_max"],
            "val_best_recall": e["val_recall_at_f1_max"],
        }

    _, threshold_results = select_operating_threshold(
        y_val, best_model.predict_proba(val[best_cols])[:, 1]
    )
    metrics = {
        "model_name": best_exp["model"],
        "configuration": best_key,
        "feature_set": best_exp["feature_set"],
        "feature_cols": best_cols,
        "threshold": float(best_threshold),
        "threshold_selection_rule": best_op["selection_rule"],
        "test_auc": float(test_auc),
        "test_pr_auc": float(test_pr_auc),
        "test_accuracy": float(test_metrics["accuracy"]),
        "test_precision": float(test_metrics["precision"]),
        "test_recall": float(test_metrics["recall"]),
        "test_f1": float(test_metrics["f1"]),
        "test_f2": float(test_metrics["f2"]),
        "test_tn": int(test_metrics["tn"]),
        "test_fp": int(test_metrics["fp"]),
        "test_fn": int(test_metrics["fn"]),
        "test_tp": int(test_metrics["tp"]),
        "test_false_negative_rate": float(test_metrics["false_negative_rate"]),
        "test_false_positive_rate": float(test_metrics["false_positive_rate"]),
        "test_brier_score": brier,
        "test_ece": float(expected_calibration_error(y_test, test_prob)),
        "calibration_bins_test": calib,
        "lead_time_test": lead,
        "train_units": int(len(train_units)),
        "val_units": int(len(val_units)),
        "test_units": int(len(test_units)),
        "train_rows": int(len(train)),
        "val_rows": int(len(val)),
        "test_rows": int(len(test)),
        "train_positive_rate": float(y_train.mean()),
        "val_positive_rate": float(y_val.mean()),
        "test_positive_rate": float(y_test.mean()),
        "class_imbalance_ratio": float(imbalance_ratio),
        "experiments_validation": experiments,
        "cross_validation_trainval": {
            "selected_configuration": {"configuration": best_key, **cv_selected},
            "baseline_base_gradientboosting": cv_baseline,
        },
        "feature_ablation_validation": ablation,
        "model_comparison": legacy,
        "threshold_evaluation": threshold_results,
        "precision_recall_curve": {
            "precision": [float(p) for p in precision_curve],
            "recall": [float(r) for r in recall_curve],
            "thresholds": [float(t) for t in pr_thresholds],
        },
    }
    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Saved metrics to {METRICS_PATH}")


if __name__ == "__main__":
    main()
