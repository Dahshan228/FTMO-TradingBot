"""Tests for swap modeling in backtest_btc_trend (used by BTC and forex bots)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.strategies.btc_trend import backtest_btc_trend


def _trending_bars(n: int = 400, start_date: str = "2020-01-01") -> pd.DataFrame:
    """Up-trending daily bars long enough to satisfy slow_window=50."""
    np.random.seed(7)
    dates = pd.bdate_range(start_date, periods=n)
    close = 100 + np.cumsum(np.random.randn(n) * 0.4 + 0.15)
    high = close + np.abs(np.random.randn(n)) * 0.3
    low = close - np.abs(np.random.randn(n)) * 0.3
    open_ = close + np.random.randn(n) * 0.1
    return pd.DataFrame({
        "timestamp": dates, "open": open_, "high": high,
        "low": low, "close": close,
    })


def test_swap_zero_matches_legacy_behavior():
    """Default swap=0 keeps existing equity curve unchanged."""
    bars = _trending_bars()
    legacy = backtest_btc_trend(bars, fast_window=3, slow_window=50,
                                position_size_pct=0.15)
    new = backtest_btc_trend(bars, fast_window=3, slow_window=50,
                             position_size_pct=0.15, swap_pct_per_day=0.0)
    assert legacy["total_return"] == pytest.approx(new["total_return"], abs=1e-12)
    assert legacy["n_trades"] == new["n_trades"]


def test_positive_swap_reduces_total_return():
    """Cost rate (positive) drags equity curve below the no-swap baseline."""
    bars = _trending_bars()
    no_swap = backtest_btc_trend(bars, fast_window=3, slow_window=50,
                                 position_size_pct=0.15)
    with_cost = backtest_btc_trend(bars, fast_window=3, slow_window=50,
                                   position_size_pct=0.15,
                                   swap_pct_per_day=0.001)
    assert with_cost["total_return"] < no_swap["total_return"]
    # No new trades introduced (signals unaffected).
    assert with_cost["n_trades"] == no_swap["n_trades"]


def test_negative_swap_increases_total_return():
    """Income rate (negative, models JPY-cross positive carry) lifts equity."""
    bars = _trending_bars()
    no_swap = backtest_btc_trend(bars, fast_window=3, slow_window=50,
                                 position_size_pct=0.10)
    with_income = backtest_btc_trend(bars, fast_window=3, slow_window=50,
                                     position_size_pct=0.10,
                                     swap_pct_per_day=-0.0001)
    assert with_income["total_return"] > no_swap["total_return"]
    assert with_income["n_trades"] == no_swap["n_trades"]


def test_swap_scales_with_position_size():
    """Doubling position size doubles swap drag (linear in size)."""
    bars = _trending_bars()
    base = backtest_btc_trend(bars, fast_window=3, slow_window=50,
                              position_size_pct=0.05, swap_pct_per_day=0.001)
    base_no_swap = backtest_btc_trend(bars, fast_window=3, slow_window=50,
                                      position_size_pct=0.05)
    doubled = backtest_btc_trend(bars, fast_window=3, slow_window=50,
                                 position_size_pct=0.10, swap_pct_per_day=0.001)
    doubled_no_swap = backtest_btc_trend(bars, fast_window=3, slow_window=50,
                                         position_size_pct=0.10)

    # Approximate drag ratio (compounding makes it not exactly 2× but close).
    drag_base = base_no_swap["total_return"] - base["total_return"]
    drag_doubled = doubled_no_swap["total_return"] - doubled["total_return"]
    # 0.10 size should drag roughly 2× the 0.05 case (linear in position_size_pct).
    assert drag_doubled == pytest.approx(2 * drag_base, rel=0.10)


def test_swap_does_not_change_trade_count_or_entry_logic():
    """Swap drag adjusts PnL but never gates entry/exit decisions."""
    bars = _trending_bars()
    no_swap = backtest_btc_trend(bars, fast_window=3, slow_window=50,
                                 position_size_pct=0.15)
    with_swap = backtest_btc_trend(bars, fast_window=3, slow_window=50,
                                   position_size_pct=0.15,
                                   swap_pct_per_day=0.002)  # high drag
    assert with_swap["n_trades"] == no_swap["n_trades"]
    # Entry/exit indices must be identical — only PnL differs.
    for legacy_t, new_t in zip(no_swap["trades"], with_swap["trades"]):
        assert legacy_t["entry_idx"] == new_t["entry_idx"]
        assert legacy_t["exit_idx"] == new_t["exit_idx"]
        assert legacy_t["exit_reason"] == new_t["exit_reason"]
