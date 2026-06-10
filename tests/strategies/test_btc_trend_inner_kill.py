from __future__ import annotations

"""Tests for the inner-kill cap in backtest_btc_trend.

The live runners enforce a fixed per-position inner kill (4% unrealized
loss, checked every 5 minutes) ON TOP of the ATR stop. Whenever
``atr_stop_mult * ATR%`` exceeds ``inner_kill_pct`` the inner kill is the
binding stop — which happens on ~77% of BTC days (14d ATR% median 3.2-3.8%
vs 4%/1.5 = 2.67% threshold; audit 2026-06-09). Backtests that ignore it
validate a stop the live system does not trade. ``inner_kill_pct`` caps the
modeled stop distance at the live value; ``None`` preserves the legacy
ATR-only behavior for back-compat.
"""

import numpy as np
import pandas as pd
import pytest

from src.strategies.btc_trend import backtest_btc_trend

FAST, SLOW = 2, 5


def _make_high_atr_dip_bars() -> pd.DataFrame:
    """40 daily bars engineered so that:

    - ATR% at entry is huge (~60%), so the 1.5x ATR stop sits ~90% below
      entry and can never fire in-sample.
    - A golden cross (2/5) fires at bar 25 with entry close = 105.
    - Bar 28 dips intrabar to 7% below entry (low 97.65) then closes back
      on trend, so ONLY a capped stop at -4% (price 100.80) can trigger.
    - Closes keep rising to the end, so no death cross occurs.
    """
    n = 40
    close = np.full(n, 100.0)
    close[25:] = 100.0 + 5.0 * (np.arange(25, n) - 24)
    high = np.where(np.arange(n) < 24, close + 30.0, close + 1.0)
    low = np.where(np.arange(n) < 24, close - 30.0, close - 1.0)
    low[28] = 97.65  # intrabar dip 7% below the 105 entry
    return pd.DataFrame({
        "timestamp": pd.date_range("2024-01-01", periods=n, freq="D"),
        "open": close,
        "high": high,
        "low": low,
        "close": close,
    })


def test_inner_kill_cap_fires_where_atr_stop_would_not():
    bars = _make_high_atr_dip_bars()
    result = backtest_btc_trend(
        bars,
        position_size_pct=0.15,
        fast_window=FAST,
        slow_window=SLOW,
        atr_stop_mult=1.5,
        cost_round_trip_bps=0.0,
        slippage_bps_per_side=0.0,
        inner_kill_pct=0.04,
    )
    assert result["n_trades"] == 1
    trade = result["trades"][0]
    assert trade["exit_reason"] == "stop"
    assert trade["exit_price"] == pytest.approx(105.0 * 0.96)


def test_no_inner_kill_keeps_legacy_atr_only_stop():
    """Default (no inner_kill_pct) must preserve the legacy behavior: the
    ~90%-deep ATR stop never fires, the dip is ridden through, and the
    position is still open at the end of data (no closed trades)."""
    bars = _make_high_atr_dip_bars()
    result = backtest_btc_trend(
        bars,
        position_size_pct=0.15,
        fast_window=FAST,
        slow_window=SLOW,
        atr_stop_mult=1.5,
        cost_round_trip_bps=0.0,
        slippage_bps_per_side=0.0,
    )
    assert result["n_trades"] == 0
