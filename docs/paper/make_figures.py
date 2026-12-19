"""Generate paper figures from real project artifacts only.

Sources: model/training_metrics.json (round-2 run), the round-1 numbers
recorded in docs/reports/IMPROVEMENT_REPORT_2026-12-18.md, and the
synthetic CSV for one example unit trajectory. No invented data.

Run from repo root:  python docs/paper/make_figures.py
Outputs PNGs next to this script in docs/paper/figures/.
"""

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(OUT, exist_ok=True)

with open(os.path.join(ROOT, "model", "training_metrics.json")) as f:
    m = json.load(f)

# Round-1 / original baseline test numbers (verified 2026-12-18 report).
BASELINE = {"precision": 0.4578, "recall": 0.7125, "f1": 0.5575, "fpr": 0.0473}
ROUND1 = {"precision": 0.6849, "recall": 0.8625, "f1": 0.7635, "fpr": 0.0222}
ROUND2 = {
    "precision": m["test_precision"], "recall": m["test_recall"],
    "f1": m["test_f1"], "fpr": m["test_false_positive_rate"],
}

plt.rcParams.update({"font.family": "serif", "font.size": 10})


def save(fig, name):
    path = os.path.join(OUT, name)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print("wrote", path)


# Fig 1 — metric comparison across rounds
labels = ["Precision", "Recall", "F1-score"]
x = np.arange(len(labels)); w = 0.26
fig, ax = plt.subplots(figsize=(6.2, 3.6))
for i, (name, d) in enumerate([("Baseline (7 feat.)", BASELINE),
                               ("Round 1 (24 feat.)", ROUND1),
                               ("Round 2 (+ calibration)", ROUND2)]):
    vals = [d["precision"], d["recall"], d["f1"]]
    bars = ax.bar(x + (i - 1) * w, vals, w, label=name)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}",
                ha="center", fontsize=8)
ax.set_xticks(x, labels); ax.set_ylim(0, 1.05)
ax.set_ylabel("Test-set value"); ax.legend(frameon=False, fontsize=8)
ax.set_title("Test metrics: baseline vs round 1 vs round 2")
save(fig, "fig1_metric_comparison.png")

# Fig 2 — lead-time distribution (test units)
leads = m["lead_time_test"]["lead_days_all_warned_sorted"]
fig, ax = plt.subplots(figsize=(6.2, 3.4))
ax.hist(leads, bins=np.arange(-0.5, max(leads) + 1.5, 1), edgecolor="white")
ax.axvline(7, color="crimson", linestyle="--", label="7-day prediction window")
ax.axvline(np.median(leads), color="black", linestyle=":",
           label=f"Median lead ({np.median(leads):.1f} days)")
ax.set_xlabel("First-alert lead time before failure (days)")
ax.set_ylabel("Test units")
ax.set_title("First-alert lead time across 40 held-out test units")
ax.legend(frameon=False, fontsize=8)
save(fig, "fig2_lead_time.png")

# Fig 3 — calibration (reliability) on test
bins = [b for b in m["calibration_bins_test"] if b["count"] > 0]
fig, ax = plt.subplots(figsize=(5.2, 4.2))
ax.plot([0, 1], [0, 1], "--", color="grey", label="Perfect calibration")
ax.plot([b["mean_predicted"] for b in bins], [b["observed_rate"] for b in bins],
        "o-", label="FilterGuard (test)")
for b in bins:
    ax.annotate(str(b["count"]), (b["mean_predicted"], b["observed_rate"]),
                fontsize=7, textcoords="offset points", xytext=(4, 4))
ax.set_xlabel("Mean predicted probability"); ax.set_ylabel("Observed failure rate")
ax.set_title("Reliability curve on test set (labels = rows per bin)")
ax.legend(frameon=False, fontsize=8)
save(fig, "fig3_calibration.png")

# Fig 4 — feature-group ablation (validation PR-AUC delta)
abl = m["feature_ablation_validation"]
names = list(abl.keys()); deltas = [abl[k]["val_pr_auc_delta_vs_full"] for k in names]
order = np.argsort(deltas)
fig, ax = plt.subplots(figsize=(6.2, 3.6))
ax.barh([names[i] for i in order], [deltas[i] for i in order])
ax.set_xlabel("Change in validation PR-AUC when group is removed")
ax.set_title("Feature-group ablation (validation)")
save(fig, "fig4_ablation.png")

# Fig 5 — example unit trajectory with alert vs reactive day
from model.train_model import FEATURE_COLS, add_features
import joblib
df = pd.read_csv(os.path.join(ROOT, "data", "synthetic_filter_data.csv"))
model = joblib.load(os.path.join(ROOT, "model", "filterguard_model.pkl"))
thr = m["threshold"]
# Pick a test unit whose alert precedes reactive day by 3-10 days (typical case)
test_units = sorted(df.unit_id.unique())  # illustrative example from full data
chosen = None
enriched = add_features(df.copy())
rows = enriched.dropna(subset=["tds_slope_5d"]).copy()
rows["fail_prob"] = model.predict_proba(rows[FEATURE_COLS])[:, 1]
for uid, g in rows.groupby("unit_id"):
    reactive = g.loc[g.tds_ppm >= 100, "day"]
    alerts = g.loc[g.fail_prob >= thr, "day"]
    if len(reactive) and len(alerts):
        adv = int(reactive.iloc[0] - alerts.iloc[0])
        if 3 <= adv <= 10:
            chosen = (uid, g, int(alerts.iloc[0]), int(reactive.iloc[0]))
            break
uid, g, alert_day, reactive_day = chosen
fig, axes = plt.subplots(2, 1, figsize=(6.2, 4.6), sharex=True)
axes[0].plot(g.day, g.tds_ppm, color="#c0392b", label="TDS (ppm)")
axes[0].axhline(100, linestyle="--", color="grey", label="Failure threshold (100 ppm)")
axes[0].axvline(alert_day, color="darkorange", linestyle=":", label=f"FilterGuard alert (day {alert_day})")
axes[0].axvline(reactive_day, color="black", linestyle=":", label=f"Reactive alert (day {reactive_day})")
axes[0].set_ylabel("TDS (ppm)"); axes[0].legend(frameon=False, fontsize=8)
axes[0].set_title(f"Example simulated unit {uid}: sensor trend and failure risk")
axes[1].plot(g.day, g.fail_prob, color="#2471a3", label="P(failure within 7 days)")
axes[1].axhline(thr, linestyle="--", color="darkorange", label=f"Alert threshold ({thr:.2f})")
axes[1].axvline(alert_day, color="darkorange", linestyle=":")
axes[1].axvline(reactive_day, color="black", linestyle=":")
axes[1].set_xlabel("Day since install"); axes[1].set_ylabel("Probability")
axes[1].legend(frameon=False, fontsize=8)
save(fig, "fig5_example_unit.png")
print(f"example unit={uid} alert={alert_day} reactive={reactive_day}")

# Fig 6 — architecture diagram (boxes and arrows, matplotlib only)
# Upper row (dashed): proposed IoT hardware, not built/tested.
# Lower row (solid): software pipeline evaluated in this study.
fig, ax = plt.subplots(figsize=(7.0, 3.4))
ax.axis("off")
hw_boxes = [
    ("TDS probe +\nflow sensor +\npressure sensors", 0.02),
    ("ESP32-class\ncontroller\n(daily reading)", 0.22),
    ("Home Wi-Fi\n(local buffer\noffline)", 0.42),
]
for text, x0 in hw_boxes:
    ax.add_patch(plt.Rectangle((x0, 0.62), 0.16, 0.30, fill=False,
                               linewidth=1.2, linestyle="--"))
    ax.text(x0 + 0.08, 0.77, text, ha="center", va="center", fontsize=8)
for i in range(len(hw_boxes) - 1):
    ax.annotate("", xy=(hw_boxes[i + 1][1] - 0.005, 0.77),
                xytext=(hw_boxes[i][1] + 0.165, 0.77),
                arrowprops=dict(arrowstyle="->", lw=1.2, linestyle="--"))
ax.text(0.66, 0.77, "proposed hardware\n(not built or tested)",
        ha="left", va="center", fontsize=8, style="italic")
# dashed arrow from hardware row down to the software pipeline
ax.annotate("", xy=(0.30, 0.47), xytext=(0.50, 0.615),
            arrowprops=dict(arrowstyle="->", lw=1.2, linestyle="--"))
boxes = [
    ("Synthetic data\ngeneration\n(200 units)", 0.02),
    ("Trailing feature\nengineering\n(24 features)", 0.22),
    ("Gradient boosting\n+ isotonic\ncalibration", 0.42),
    ("Safety-first\nthreshold\n(validation)", 0.62),
    ("Dashboard +\nsimulated\nfail-safe alert", 0.82),
]
for text, x0 in boxes:
    ax.add_patch(plt.Rectangle((x0, 0.14), 0.16, 0.32, fill=False, linewidth=1.2))
    ax.text(x0 + 0.08, 0.30, text, ha="center", va="center", fontsize=8)
for i in range(len(boxes) - 1):
    ax.annotate("", xy=(boxes[i + 1][1] - 0.005, 0.30),
                xytext=(boxes[i][1] + 0.165, 0.30),
                arrowprops=dict(arrowstyle="->", lw=1.2))
ax.set_xlim(0, 1); ax.set_ylim(0, 1)
ax.set_title("FilterGuard system pipeline (simulated prototype)", fontsize=10)
save(fig, "fig6_architecture.png")
print("done")
