"""Tests for app/logic.py — pure dashboard helpers (round 2)."""

import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.config import FAIL_PROB_THRESHOLD
from app.logic import clamp_sim_day, compute_unit_facts, risk_band


def test_clamp_sim_day_within_range():
    assert clamp_sim_day(50, 120) == 50


def test_clamp_sim_day_above_lifecycle():
    # Switching to a shorter-lived unit must not leave sim_day out of range.
    assert clamp_sim_day(180, 120) == 120


def test_clamp_sim_day_below_one():
    assert clamp_sim_day(0, 120) == 1
    assert clamp_sim_day(-5, 120) == 1


def test_risk_band_high_at_threshold():
    assert risk_band(FAIL_PROB_THRESHOLD) == "high"
    assert risk_band(0.99) == "high"


def test_risk_band_watch_and_low():
    assert risk_band(FAIL_PROB_THRESHOLD / 2) == "watch"
    assert risk_band(0.01) == "low"


def test_risk_band_insufficient_data():
    assert risk_band(None) == "insufficient data"
    assert risk_band(float("nan")) == "insufficient data"


def _frame(rows):
    return pd.DataFrame(rows, columns=["unit_id", "day", "tds_ppm", "fail_prob"])


def test_unit_facts_normal_unit():
    df = _frame([
        (1, 1, 40.0, 0.01), (1, 2, 80.0, 0.30), (1, 3, 105.0, 0.60),
    ])
    facts = compute_unit_facts(df)
    assert facts[1]["reactive_day"] == 3
    assert facts[1]["alert_day"] == 2
    assert facts[1]["advance"] == 1
    assert facts[1]["lifecycle"] == 3


def test_unit_facts_never_crosses_threshold_does_not_crash():
    df = _frame([(1, 1, 40.0, 0.01), (1, 2, 55.0, 0.02)])
    facts = compute_unit_facts(df)
    assert facts[1]["reactive_day"] is None
    assert facts[1]["alert_day"] is None
    assert facts[1]["advance"] is None


def test_unit_facts_alert_without_reactive_day():
    df = _frame([(1, 1, 40.0, 0.50), (1, 2, 60.0, 0.70)])
    facts = compute_unit_facts(df)
    assert facts[1]["alert_day"] == 1
    assert facts[1]["advance"] is None


def test_unit_facts_multiple_units_independent():
    df = _frame([
        (1, 1, 40.0, 0.01), (1, 2, 110.0, 0.90),
        (2, 1, 30.0, 0.01), (2, 2, 35.0, 0.02),
    ])
    facts = compute_unit_facts(df)
    assert facts[1]["reactive_day"] == 2
    assert facts[2]["reactive_day"] is None
