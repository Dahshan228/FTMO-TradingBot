import numpy as np
import pandas as pd
import pytest

from src.model.backtest import backtest_signals, compute_metrics


class TestBacktestSignals:
    """Test the minimal backtester entry/exit logic."""

    def test_long_entry_above_threshold(self):
        """Signal > 0.3 should trigger LONG entry."""
        prices = pd.Series([100.0, 101.0, 102.0, 103.0, 104.0])
        signals = pd.Series([0.0, 0.5, 0.5, 0.5, 0.0])
        trades = backtest_signals(prices, signals, threshold=0.3, cost_bps=0)
        assert len(trades) >= 1
        assert trades[0]["side"] == "LONG"

    def test_short_entry_below_neg_threshold(self):
        """Signal < -0.3 should trigger SHORT entry."""
        prices = pd.Series([100.0, 99.0, 98.0, 97.0, 96.0])
        signals = pd.Series([0.0, -0.5, -0.5, -0.5, 0.0])
        trades = backtest_signals(prices, signals, threshold=0.3, cost_bps=0)
        assert len(trades) >= 1
        assert trades[0]["side"] == "SHORT"

    def test_no_entry_in_dead_zone(self):
        """Signal between -0.3 and +0.3 should not enter."""
        prices = pd.Series([100.0, 100.5, 101.0, 100.5, 100.0])
        signals = pd.Series([0.1, -0.1, 0.2, -0.2, 0.0])
        trades = backtest_signals(prices, signals, threshold=0.3, cost_bps=0)
        assert len(trades) == 0

    def test_exit_on_signal_reversal(self):
        """LONG exits when signal drops below -0.3."""
        prices = pd.Series([100.0, 101.0, 102.0, 101.0, 100.0])
        signals = pd.Series([0.5, 0.5, 0.5, -0.5, -0.5])
        trades = backtest_signals(prices, signals, threshold=0.3, cost_bps=0)
        assert len(trades) >= 1
        assert trades[0]["exit_bar"] is not None

    def test_time_stop_after_5_bars(self):
        """Position closes after 5 bars if no other exit."""
        prices = pd.Series([100.0] * 10)
        signals = pd.Series([0.5] * 10)
        trades = backtest_signals(prices, signals, threshold=0.3, cost_bps=0, time_stop=5)
        assert len(trades) >= 1
        held_bars = trades[0]["exit_bar"] - trades[0]["entry_bar"]
        assert held_bars == 5

    def test_transaction_costs_applied(self):
        """10bps round-trip cost should reduce PnL."""
        prices = pd.Series([100.0, 101.0, 102.0, 103.0, 102.0])
        signals = pd.Series([0.5, 0.5, 0.5, 0.0, 0.0])
        trades_no_cost = backtest_signals(prices, signals, threshold=0.3, cost_bps=0)
        trades_with_cost = backtest_signals(prices, signals, threshold=0.3, cost_bps=10)
        assert trades_with_cost[0]["pnl"] < trades_no_cost[0]["pnl"]

    def test_max_one_position(self):
        """Should never have overlapping positions."""
        prices = pd.Series([100.0 + i for i in range(20)])
        signals = pd.Series([0.5] * 20)
        trades = backtest_signals(prices, signals, threshold=0.3, cost_bps=0, time_stop=5)
        for i in range(len(trades) - 1):
            assert trades[i]["exit_bar"] <= trades[i + 1]["entry_bar"]


class TestComputeMetrics:
    """Test metric computation from trade list."""

    def test_metrics_keys(self):
        """compute_metrics returns all required fields."""
        trades = [
            {"pnl": 0.02, "entry_bar": 0, "exit_bar": 3},
            {"pnl": -0.01, "entry_bar": 5, "exit_bar": 8},
            {"pnl": 0.015, "entry_bar": 10, "exit_bar": 13},
        ]
        daily_returns = pd.Series([0.001, -0.002, 0.003, 0.001, -0.001] * 10)
        m = compute_metrics(trades, daily_returns)
        required = {"net_return", "sharpe", "max_drawdown", "win_rate",
                     "payoff_ratio", "profit_factor", "num_trades"}
        assert required.issubset(set(m.keys()))

    def test_no_trades_returns_zeros(self):
        """Empty trade list should return zero metrics without error."""
        daily_returns = pd.Series([0.0] * 10)
        m = compute_metrics([], daily_returns)
        assert m["num_trades"] == 0
        assert m["sharpe"] == 0.0

    def test_all_winners(self):
        """All winning trades: win_rate=1.0, profit_factor=inf or large."""
        trades = [{"pnl": 0.01, "entry_bar": 0, "exit_bar": 3},
                  {"pnl": 0.02, "entry_bar": 5, "exit_bar": 8}]
        daily_returns = pd.Series([0.001] * 20)
        m = compute_metrics(trades, daily_returns)
        assert m["win_rate"] == 1.0
        assert m["profit_factor"] == float("inf")

    def test_sharpe_annualized(self):
        """Sharpe should be annualized (multiplied by sqrt(252))."""
        rng = np.random.default_rng(42)
        daily_returns = pd.Series(rng.standard_normal(252) * 0.01 + 0.0005)
        trades = [{"pnl": 0.05, "entry_bar": 0, "exit_bar": 252}]
        m = compute_metrics(trades, daily_returns)
        # Annualized Sharpe for positive mean should be positive
        assert m["sharpe"] > 0
