"""Tests for src/execution/backtest.py — backtest harness using real ExecutionEngine."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.execution.backtest import BacktestResult, run_backtest


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_config():
    return {
        "execution": {
            "kelly_fraction": 0.10,
            "max_position_pct": 0.10,
            "atr_stop_loss_mult": 1.5,
            "atr_take_profit_mult": 3.0,
            "trailing_stop_pct": 0.015,
            "partial_profit_pct": 0.50,
            "partial_profit_threshold": 0.04,
            "cooldown_bars": 8,
            "cooldown_minutes": 120,
        },
        "model": {"signal_threshold": 0.3},
        "risk": {
            "circuit_breaker_count": 3,
            "circuit_breaker_window_min": 60,
            "kill_switch_pct": 0.06,
            "daily_loss_limit_pct": 0.03,
        },
    }


def _trending_up_data(n=100):
    np.random.seed(42)
    dates = pd.bdate_range("2024-01-02", periods=n)
    close = 100 + np.cumsum(np.random.randn(n) * 0.5 + 0.1)
    high = close + np.abs(np.random.randn(n))
    low = close - np.abs(np.random.randn(n))
    open_ = close + np.random.randn(n) * 0.3
    volume = np.random.randint(50_000_000, 100_000_000, n)
    prices = pd.DataFrame(
        {
            "timestamp": dates,
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
        }
    )
    signals = pd.Series([0.6] * n, index=dates)
    atr = pd.Series(np.full(n, 1.5), index=dates)
    return prices, signals, atr


def _flat_data(n=100):
    np.random.seed(42)
    dates = pd.bdate_range("2024-01-02", periods=n)
    close = np.full(n, 100.0) + np.random.randn(n) * 0.1
    prices = pd.DataFrame(
        {
            "timestamp": dates,
            "open": close,
            "high": close + 0.5,
            "low": close - 0.5,
            "close": close,
            "volume": np.random.randint(50_000_000, 100_000_000, n),
        }
    )
    signals = pd.Series([0.1] * n, index=dates)  # below threshold
    atr = pd.Series(np.full(n, 0.5), index=dates)
    return prices, signals, atr


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_returns_backtest_result():
    """Trending data returns a BacktestResult with the expected structure."""
    prices, signals, atr = _trending_up_data()
    result = run_backtest(prices, signals, atr, _make_config())
    assert isinstance(result, BacktestResult)
    assert isinstance(result.equity_curve, pd.Series)
    assert isinstance(result.trades, list)
    assert isinstance(result.summary, dict)
    assert "total_return" in result.summary


def test_no_trades_on_flat_signal():
    """Signals below the threshold produce no trades."""
    prices, signals, atr = _flat_data()
    result = run_backtest(prices, signals, atr, _make_config())
    assert result.summary["num_trades"] == 0
    assert len(result.trades) == 0


def test_trades_generated_on_signal():
    """Strong persistent signal produces at least one completed trade."""
    prices, signals, atr = _trending_up_data()
    result = run_backtest(prices, signals, atr, _make_config())
    assert len(result.trades) > 0


def test_equity_curve_length_matches_bars():
    """Equity curve has one entry per bar."""
    prices, signals, atr = _trending_up_data()
    result = run_backtest(prices, signals, atr, _make_config())
    assert len(result.equity_curve) == len(prices)


def test_initial_equity_default():
    """Default initial equity is 100_000."""
    prices, signals, atr = _trending_up_data()
    result = run_backtest(prices, signals, atr, _make_config())
    assert result.equity_curve.iloc[0] == pytest.approx(100_000)


def test_custom_initial_equity():
    """Custom initial_equity is reflected in the equity curve."""
    prices, signals, atr = _trending_up_data()
    result = run_backtest(prices, signals, atr, _make_config(), initial_equity=50_000)
    assert result.equity_curve.iloc[0] == pytest.approx(50_000)


def test_summary_has_required_keys():
    """Summary dict contains all required stat keys."""
    prices, signals, atr = _trending_up_data()
    result = run_backtest(prices, signals, atr, _make_config())
    required = {"total_return", "sharpe", "max_drawdown", "win_rate", "profit_factor", "num_trades"}
    assert required.issubset(result.summary.keys())


def test_costs_reduce_trade_pnl():
    """Each closed trade pays cost_bps — promotion gate must see after-cost metrics."""
    prices, signals, atr = _trending_up_data()
    free = run_backtest(prices, signals, atr, _make_config(), cost_bps=0.0)
    costed = run_backtest(prices, signals, atr, _make_config(), cost_bps=10.0)

    assert len(free.trades) == len(costed.trades)
    assert len(costed.trades) > 0

    cost_fraction = 10.0 / 10_000.0
    for f, c in zip(free.trades, costed.trades):
        assert c["pnl"] == pytest.approx(f["pnl"] - cost_fraction)
        assert c["gross_pnl"] == pytest.approx(f["pnl"])
        assert c["cost"] == pytest.approx(cost_fraction)

    # Net return after costs must be strictly less than frictionless return.
    assert costed.summary["total_return"] < free.summary["total_return"]


def test_default_cost_bps_is_applied():
    """Default cost_bps (10) is applied when caller omits the parameter."""
    prices, signals, atr = _trending_up_data()
    result = run_backtest(prices, signals, atr, _make_config())
    assert len(result.trades) > 0
    for t in result.trades:
        assert t["cost"] == pytest.approx(10.0 / 10_000.0)


def test_equity_curve_marks_open_positions_to_market():
    """Unrealized drawdowns must show up in the equity curve while a position is open."""
    n = 60
    dates = pd.bdate_range("2024-01-02", periods=n)
    # Rising into entry, sharp selloff mid-hold, recovery back above entry.
    close = np.concatenate([
        np.linspace(100, 110, 20),   # rise
        np.linspace(110, 90, 20),    # big drop while long
        np.linspace(90, 108, 20),    # partial recovery
    ])
    prices = pd.DataFrame({
        "timestamp": dates,
        "open": close,
        "high": close + 0.5,
        "low": close - 0.5,
        "close": close,
        "volume": np.full(n, 1_000_000),
    })
    signals = pd.Series([0.6] * n, index=dates)  # stay long
    atr = pd.Series(np.full(n, 2.0), index=dates)

    cfg = _make_config()
    cfg["execution"]["atr_stop_loss_mult"] = 100.0
    cfg["execution"]["atr_take_profit_mult"] = 100.0
    cfg["execution"]["trailing_stop_pct"] = 1.0
    cfg["execution"]["partial_profit_threshold"] = 10.0
    cfg["execution"]["time_stop_bars"] = 100
    result = run_backtest(prices, signals, atr, cfg, cost_bps=0.0)

    eq = result.equity_curve.to_numpy()
    # Equity must drop below the initial value during the mid-hold selloff —
    # this is exactly what the un-MTM'd version failed to capture.
    assert eq.min() < 100_000, "MTM equity curve should dip below initial during open loss"


def test_max_drawdown_reflects_intra_trade_dip():
    """Max drawdown with MTM must be strictly worse than peak-to-final return
    when a trade dips mid-hold — proves unrealized drawdown is captured."""
    n = 40
    dates = pd.bdate_range("2024-01-02", periods=n)
    close = np.concatenate([
        np.linspace(100, 115, 10),
        np.linspace(115, 95, 15),   # 17% dip while long
        np.linspace(95, 112, 15),
    ])
    prices = pd.DataFrame({
        "timestamp": dates,
        "open": close,
        "high": close + 0.3,
        "low": close - 0.3,
        "close": close,
        "volume": np.full(n, 1_000_000),
    })
    signals = pd.Series([0.6] * n, index=dates)
    atr = pd.Series(np.full(n, 2.0), index=dates)

    cfg = _make_config()
    cfg["execution"]["atr_stop_loss_mult"] = 100.0
    cfg["execution"]["trailing_stop_pct"] = 1.0
    cfg["execution"]["partial_profit_threshold"] = 10.0
    cfg["execution"]["time_stop_bars"] = 100
    result = run_backtest(prices, signals, atr, cfg, cost_bps=0.0)

    assert result.summary["max_drawdown"] < 0.0, "Open-trade selloff must produce a negative drawdown"
