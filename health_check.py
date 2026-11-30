"""Health check for AtomQuest FilterGuard artifacts.

Verifies that required data and model artifacts exist and are loadable.
Run with:  python health_check.py
"""

import json
import os
import sys

import joblib
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "synthetic_filter_data.csv")
MODEL_PATH = os.path.join(BASE_DIR, "model", "filterguard_model.pkl")
METRICS_PATH = os.path.join(BASE_DIR, "model", "training_metrics.json")

FEATURE_COLS = [
    "tds_slope_5d",
    "flow_slope_5d",
    "pressure_slope_5d",
    "tds_ppm",
    "flow_rate_lpm",
    "pressure_diff_psi",
    "day",
]


def check_file_exists(path, label):
    """Check that a file exists."""
    if not os.path.exists(path):
        print(f"FAIL: {label} not found at {path}")
        return False
    print(f"OK: {label} found at {path}")
    return True


def check_data_loadable():
    """Check that synthetic data can be loaded. Returns the DataFrame or None."""
    try:
        df = pd.read_csv(DATA_PATH)
        required_cols = {
            "unit_id", "day", "tds_ppm", "flow_rate_lpm",
            "pressure_diff_psi", "days_to_failure", "failed_within_7d",
        }
        missing = required_cols - set(df.columns)
        if missing:
            print(f"FAIL: Data missing columns: {missing}")
            return None
        print(f"OK: Data loadable — {len(df)} rows, {df['unit_id'].nunique()} units")
        return df
    except Exception as e:
        print(f"FAIL: Could not load data: {e}")
        return None


def check_model_loadable():
    """Check that the trained model can be loaded."""
    try:
        model = joblib.load(MODEL_PATH)
        print(f"OK: Model loadable — {type(model).__name__}")
        return model
    except Exception as e:
        print(f"FAIL: Could not load model: {e}")
        return None


def _slope(values):
    """Least-squares slope of a short series; x = 0..n-1 within the window.

    Same math as model/train_model.py:_slope, reimplemented here in plain
    Python so the health check needs no numpy.
    """
    n = len(values)
    if n < 2:
        return 0.0
    mean_x = (n - 1) / 2.0
    mean_y = sum(values) / n
    num = sum((i - mean_x) * (y - mean_y) for i, y in enumerate(values))
    den = sum((i - mean_x) ** 2 for i in range(n))
    return num / den if den else 0.0


def check_model_predicts(model, df):
    """Smoke-test inference on one real feature row.

    Loading a pickle only proves it deserializes — a stale model trained on
    a different feature set would still load and then fail at predict time
    in the dashboard. So build one FEATURE_COLS row from real data (last
    day of the first unit, trailing 5-day slopes like train_model.py) and
    run predict/predict_proba on it.
    """
    try:
        if hasattr(model, "n_features_in_") and model.n_features_in_ != len(FEATURE_COLS):
            print(
                f"FAIL: Model expects {model.n_features_in_} features, "
                f"FEATURE_COLS has {len(FEATURE_COLS)}"
            )
            return False
        first_unit = df["unit_id"].iloc[0]
        unit_df = df[df["unit_id"] == first_unit].sort_values("day").tail(5)
        last = unit_df.iloc[-1]
        features = {
            "tds_slope_5d": _slope(unit_df["tds_ppm"].tolist()),
            "flow_slope_5d": _slope(unit_df["flow_rate_lpm"].tolist()),
            "pressure_slope_5d": _slope(unit_df["pressure_diff_psi"].tolist()),
            "tds_ppm": float(last["tds_ppm"]),
            "flow_rate_lpm": float(last["flow_rate_lpm"]),
            "pressure_diff_psi": float(last["pressure_diff_psi"]),
            "day": float(last["day"]),
        }
        row = pd.DataFrame([features], columns=FEATURE_COLS)
        pred = int(model.predict(row)[0])
        if pred not in (0, 1):
            print(f"FAIL: Model predicted unexpected class: {pred}")
            return False
        if hasattr(model, "predict_proba"):
            prob = float(model.predict_proba(row)[0][1])
            if not 0.0 <= prob <= 1.0:
                print(f"FAIL: Model predicted probability out of range: {prob}")
                return False
            print(
                f"OK: Model predicts — unit {first_unit} day {int(last['day'])}: "
                f"P(fail)={prob:.4f}, class={pred}"
            )
        else:
            print(
                f"OK: Model predicts — unit {first_unit} day {int(last['day'])}: "
                f"class={pred} (no predict_proba)"
            )
        return True
    except Exception as e:
        print(f"FAIL: Model smoke prediction failed: {e}")
        return False


def check_metrics_loadable():
    """Check that training metrics can be loaded."""
    try:
        with open(METRICS_PATH) as f:
            metrics = json.load(f)
        required_keys = {
            "test_accuracy", "test_precision", "test_recall",
            "test_f1", "test_false_negative_rate", "threshold",
        }
        missing = required_keys - set(metrics.keys())
        if missing:
            print(f"FAIL: Metrics missing keys: {missing}")
            return None
        print(
            f"OK: Metrics loadable — accuracy={metrics['test_accuracy']:.4f}, "
            f"recall={metrics['test_recall']:.4f}, "
            f"FNR={metrics['test_false_negative_rate']:.4f}"
        )
        return metrics
    except Exception as e:
        print(f"FAIL: Could not load metrics: {e}")
        return None


def main():
    print("=" * 60)
    print("AtomQuest FilterGuard — Health Check")
    print("=" * 60)

    all_ok = True

    # Check files exist
    all_ok &= check_file_exists(DATA_PATH, "Synthetic data CSV")
    all_ok &= check_file_exists(MODEL_PATH, "Trained model pickle")
    all_ok &= check_file_exists(METRICS_PATH, "Training metrics JSON")

    # Check data loadable
    df = check_data_loadable()
    all_ok &= df is not None

    # Check model loadable
    model = check_model_loadable()
    all_ok &= model is not None

    # Smoke-test inference on one real feature row
    if model is not None and df is not None:
        all_ok &= check_model_predicts(model, df)
    else:
        print("SKIP: Model smoke prediction needs a loaded model and data")
        all_ok = False

    # Check metrics loadable
    metrics = check_metrics_loadable()
    all_ok &= metrics is not None

    print("=" * 60)
    if all_ok:
        print("All checks passed. Project is ready to run.")
        print("  Next: streamlit run app/dashboard.py")
    else:
        print("Some checks failed. See errors above.")
        sys.exit(1)


if __name__ == "__main__":
    main()
