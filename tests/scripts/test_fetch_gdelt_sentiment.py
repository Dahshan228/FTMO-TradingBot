"""Unit tests for the GDELT sentiment fetcher pipeline.

Tests the pure functions (parsing, aggregation) without live HTTP calls so
the Phase 1 deliverable is validated even when GDELT rate-limits the
operator-machine IP. Live integration testing is the operator's job — run
the script outside a busy testing session and verify the CSV populates.
"""
from __future__ import annotations

from datetime import datetime, timedelta

import pandas as pd

from scripts.fetch_gdelt_sentiment import aggregate_to_daily


def test_aggregate_to_daily_empty_input():
    """Empty input must produce an empty DataFrame with the right schema."""
    df = aggregate_to_daily([])
    assert list(df.columns) == ["date", "n_buckets", "avg_tone", "std_tone"]
    assert df.empty


def test_aggregate_to_daily_single_day():
    """Multiple 15-minute buckets on the same calendar day collapse to one row
    whose avg_tone is the mean of the individual buckets."""
    buckets = [
        {"date": "20260515T091500Z", "value": 1.0},
        {"date": "20260515T093000Z", "value": 2.0},
        {"date": "20260515T094500Z", "value": 3.0},
    ]
    df = aggregate_to_daily(buckets)
    assert len(df) == 1
    row = df.iloc[0]
    assert row["n_buckets"] == 3
    assert row["avg_tone"] == 2.0
    assert row["std_tone"] > 0


def test_aggregate_to_daily_multi_day():
    """Buckets spanning multiple dates produce one row per date, properly grouped."""
    buckets = [
        {"date": "20260515T091500Z", "value": 1.0},
        {"date": "20260515T093000Z", "value": 1.0},
        {"date": "20260516T091500Z", "value": -1.0},
        {"date": "20260516T093000Z", "value": -1.0},
    ]
    df = aggregate_to_daily(buckets).sort_values("date").reset_index(drop=True)
    assert len(df) == 2
    assert df.iloc[0]["avg_tone"] == 1.0
    assert df.iloc[1]["avg_tone"] == -1.0


def test_aggregate_to_daily_handles_malformed_date():
    """Buckets with unparseable date strings should be silently dropped, not
    crash the entire pipeline. GDELT occasionally returns degenerate rows."""
    buckets = [
        {"date": "20260515T091500Z", "value": 1.0},
        {"date": "not-a-date", "value": 999.0},
        {"date": "20260515T093000Z", "value": 2.0},
    ]
    df = aggregate_to_daily(buckets)
    assert len(df) == 1  # the malformed row is dropped
    assert df.iloc[0]["avg_tone"] == 1.5  # mean of 1.0 and 2.0


def test_aggregate_to_daily_handles_zero_std():
    """A single bucket per day yields std=NaN from pandas. The aggregator
    must fill this with 0.0 so downstream code doesn't crash on NaN std."""
    buckets = [{"date": "20260515T091500Z", "value": 1.0}]
    df = aggregate_to_daily(buckets)
    assert df.iloc[0]["std_tone"] == 0.0
