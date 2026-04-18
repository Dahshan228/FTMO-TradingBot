import numpy as np
import pandas as pd
import pytest

from src.model.train import (
    aggregate_sizing_stats,
    load_sizing_stats,
    save_sizing_stats,
    walk_forward_splits,
    train_fold,
    run_walk_forward,
)


class TestWalkForwardSplits:
    """Test purged walk-forward CV split generation."""

    def _make_features(self, start="2006-01-03", end="2025-12-31"):
        """Helper to create feature DataFrame spanning a date range."""
        dates = pd.bdate_range(start, end)
        n = len(dates)
        df = pd.DataFrame({
            "timestamp": dates,
            **{f"f{i}": np.random.randn(n) for i in range(12)},
        })
        labels = pd.Series(
            np.random.choice(["UP", "FLAT", "DOWN"], n),
            name="label",
        )
        return df, labels

    def test_returns_7_folds(self):
        """Should generate exactly 7 folds."""
        df, labels = self._make_features()
        folds = walk_forward_splits(df, labels)
        assert len(folds) == 7

    def test_embargo_gap(self):
        """5 trading-day gap between train end and test start."""
        df, labels = self._make_features()
        folds = walk_forward_splits(df, labels)
        for fold in folds:
            train_end = fold["X_train"]["timestamp"].max()
            test_start = fold["X_test"]["timestamp"].min()
            gap = pd.bdate_range(train_end, test_start)
            # gap includes both endpoints, so length should be >= 6 (5 gap + 1 endpoint)
            assert len(gap) >= 6, f"Embargo too small: {len(gap)-1} days"

    def test_no_data_leakage(self):
        """Train timestamps must all be before test timestamps."""
        df, labels = self._make_features()
        folds = walk_forward_splits(df, labels)
        for fold in folds:
            assert fold["X_train"]["timestamp"].max() < fold["X_test"]["timestamp"].min()

    def test_expanding_window(self):
        """Each fold's training set should be larger than the previous."""
        df, labels = self._make_features()
        folds = walk_forward_splits(df, labels)
        sizes = [len(fold["X_train"]) for fold in folds]
        for i in range(1, len(sizes)):
            assert sizes[i] > sizes[i - 1]

    def test_labels_aligned(self):
        """y_train/y_test must have same length as X_train/X_test."""
        df, labels = self._make_features()
        folds = walk_forward_splits(df, labels)
        for fold in folds:
            assert len(fold["X_train"]) == len(fold["y_train"])
            assert len(fold["X_test"]) == len(fold["y_test"])


class TestTrainFold:
    """Test single-fold LightGBM training."""

    def test_returns_model_and_proba(self):
        """train_fold should return a model and test predictions."""
        X_train = pd.DataFrame(np.random.randn(200, 12), columns=[f"f{i}" for i in range(12)])
        y_train = np.random.choice([0, 1, 2], 200)
        X_test = pd.DataFrame(np.random.randn(50, 12), columns=[f"f{i}" for i in range(12)])

        model, proba = train_fold(X_train, y_train, X_test)
        assert proba.shape == (50, 3)
        assert model is not None

    def test_proba_sums_to_one(self):
        """Predicted probabilities should sum to ~1 per row."""
        X_train = pd.DataFrame(np.random.randn(200, 12), columns=[f"f{i}" for i in range(12)])
        y_train = np.random.choice([0, 1, 2], 200)
        X_test = pd.DataFrame(np.random.randn(50, 12), columns=[f"f{i}" for i in range(12)])

        _, proba = train_fold(X_train, y_train, X_test)
        row_sums = proba.sum(axis=1)
        np.testing.assert_allclose(row_sums, 1.0, atol=1e-6)


class TestSizingStats:
    """Trade-weighted aggregation of fold metrics to Kelly inputs."""

    def test_returns_defaults_when_no_trades(self):
        stats = aggregate_sizing_stats([{"num_trades": 0, "win_rate": 0.0,
                                         "avg_win": 0.0, "avg_loss": 0.0}])
        assert stats["num_trades"] == 0
        assert stats["win_rate"] == 0.55
        assert stats["avg_win"] == 0.02
        assert stats["avg_loss"] == 0.015

    def test_trade_weighted_across_folds(self):
        folds = [
            {"num_trades": 10, "win_rate": 0.60, "avg_win": 0.03, "avg_loss": 0.02},
            {"num_trades": 30, "win_rate": 0.50, "avg_win": 0.02, "avg_loss": 0.015},
        ]
        stats = aggregate_sizing_stats(folds)
        # Weighted win_rate = (0.60*10 + 0.50*30) / 40 = 21/40 = 0.525
        assert abs(stats["win_rate"] - 0.525) < 1e-9
        assert stats["num_trades"] == 40
        assert stats["avg_win"] > 0
        assert stats["avg_loss"] > 0

    def test_save_and_load_roundtrip(self, tmp_path):
        stats = {"win_rate": 0.52, "avg_win": 0.018, "avg_loss": 0.012, "num_trades": 47}
        save_sizing_stats(stats, str(tmp_path))
        loaded = load_sizing_stats(tmp_path / "sizing_stats.json")
        assert loaded == stats

    def test_load_returns_none_when_missing(self, tmp_path):
        assert load_sizing_stats(tmp_path / "nope.json") is None
