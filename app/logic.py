"""Pure dashboard logic for AtomQuest FilterGuard (no Streamlit imports).

Keeping these helpers free of Streamlit makes them unit-testable without a
Streamlit runtime, and keeps app/dashboard.py focused on rendering.
"""

import pandas as pd

from app.config import FAIL_PROB_THRESHOLD, TDS_FAILURE_THRESHOLD


def clamp_sim_day(day, lifecycle):
    """Clamp the simulated 'today' into [1, lifecycle].

    Switching to a unit with a shorter lifecycle than the current sim day
    would otherwise hand Streamlit a slider value outside its range.
    """
    lifecycle = max(1, int(lifecycle))
    return max(1, min(lifecycle, int(day)))


def risk_band(prob, threshold=FAIL_PROB_THRESHOLD):
    """Human-readable risk band for a failure probability.

    Bands are a presentation aid only; the alert decision itself uses the
    single validation-selected threshold.
    """
    if prob is None or (isinstance(prob, float) and pd.isna(prob)):
        return "insufficient data"
    if prob >= threshold:
        return "high"
    if prob >= threshold / 2:
        return "watch"
    return "low"


def compute_unit_facts(df, threshold=FAIL_PROB_THRESHOLD,
                       tds_threshold=TDS_FAILURE_THRESHOLD):
    """Per-unit reactive/alert days from an enriched frame.

    df needs unit_id, day, tds_ppm and fail_prob columns. A unit that
    never crosses the TDS threshold gets reactive_day=None (instead of
    crashing), and advance warning is only defined when both days exist.
    """
    facts = {}
    for uid, g in df.groupby("unit_id"):
        g = g.sort_values("day")
        reactive_rows = g[g["tds_ppm"] >= tds_threshold]
        reactive_day = int(reactive_rows["day"].iloc[0]) if len(reactive_rows) else None
        alert_rows = g[g["fail_prob"] >= threshold]
        alert_day = int(alert_rows["day"].iloc[0]) if len(alert_rows) else None
        advance = (
            reactive_day - alert_day
            if reactive_day is not None and alert_day is not None
            else None
        )
        facts[uid] = {
            "reactive_day": reactive_day,
            "alert_day": alert_day,
            "advance": advance,
            "lifecycle": int(g["day"].max()),
            "base_tds": float(g["tds_ppm"].iloc[0]),
        }
    return facts
