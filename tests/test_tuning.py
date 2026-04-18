import numpy as np
import pandas as pd

from src.model.train import tune_hyperparameters


def _make_config() -> dict:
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


class TestHyperparameterTuning:
    """Test Optuna integration for walk-forward Sharpe optimization."""

    def _make_data(self):
        """Create small dataset for tuning tests."""
        np.random.seed(42)
        dates = pd.bdate_range("2006-01-03", "2025-12-31")
        n = len(dates)
        features_df = pd.DataFrame({
            "timestamp": dates,
            **{f"f{i}": np.random.randn(n) for i in range(12)},
        })
        labels = pd.Series(np.random.choice(["UP", "FLAT", "DOWN"], n), name="label")
        close = 100 + np.cumsum(np.random.randn(n) * 0.5)
        ohlc = pd.DataFrame({
            "timestamp": dates,
            "open": close - np.random.rand(n),
            "high": close + np.random.rand(n) * 2,
            "low": close - np.random.rand(n) * 2,
            "close": close,
            "volume": np.random.randint(1_000_000, 5_000_000, n),
        })
        atr = pd.Series(np.full(n, 1.0))  # constant ATR keeps stops reasonable
        return features_df, labels, ohlc, atr

    def test_returns_best_params(self):
        features_df, labels, ohlc, atr = self._make_data()
        best = tune_hyperparameters(
            features_df=features_df, labels=labels, ohlc_df=ohlc, atr=atr,
            config=_make_config(), n_trials=2,
        )
        assert isinstance(best, dict)
        assert "num_leaves" in best
        assert "learning_rate" in best

    def test_params_in_valid_range(self):
        features_df, labels, ohlc, atr = self._make_data()
        best = tune_hyperparameters(
            features_df=features_df, labels=labels, ohlc_df=ohlc, atr=atr,
            config=_make_config(), n_trials=2,
        )
        assert 15 <= best["num_leaves"] <= 63
        assert 0.01 <= best["learning_rate"] <= 0.3
        assert 20 <= best["min_child_samples"] <= 200
