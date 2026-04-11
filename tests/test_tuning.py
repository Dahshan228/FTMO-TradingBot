import numpy as np
import pandas as pd

from src.model.train import tune_hyperparameters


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
        prices = pd.Series(100 + np.cumsum(np.random.randn(n) * 0.5))
        return features_df, labels, prices

    def test_returns_best_params(self):
        """tune_hyperparameters should return a dict of LightGBM params."""
        features_df, labels, prices = self._make_data()
        best = tune_hyperparameters(features_df, labels, prices, n_trials=3)
        assert isinstance(best, dict)
        assert "num_leaves" in best
        assert "learning_rate" in best

    def test_params_in_valid_range(self):
        """Returned params should be within the search space."""
        features_df, labels, prices = self._make_data()
        best = tune_hyperparameters(features_df, labels, prices, n_trials=3)
        assert 15 <= best["num_leaves"] <= 63
        assert 0.01 <= best["learning_rate"] <= 0.3
        assert 20 <= best["min_child_samples"] <= 200
