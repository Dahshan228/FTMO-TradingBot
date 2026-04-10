import numpy as np
import pandas as pd
import pytest

from src.model.predict import signal_score_from_proba, predict_signal


class TestSignalScore:
    """Test signal score computation from class probabilities."""

    def test_strong_up_signal(self):
        """High P(UP) should give score near +1."""
        proba = np.array([0.05, 0.05, 0.90])  # [DOWN, FLAT, UP]
        score = signal_score_from_proba(proba)
        assert score > 0.8

    def test_strong_down_signal(self):
        """High P(DOWN) should give score near -1."""
        proba = np.array([0.90, 0.05, 0.05])
        score = signal_score_from_proba(proba)
        assert score < -0.8

    def test_uncertain_signal_near_zero(self):
        """Equal probabilities should give score near 0."""
        proba = np.array([0.33, 0.34, 0.33])
        score = signal_score_from_proba(proba)
        assert abs(score) < 0.1

    def test_score_range(self):
        """Score must always be in [-1, +1]."""
        for _ in range(100):
            proba = np.random.dirichlet([1, 1, 1])
            score = signal_score_from_proba(proba)
            assert -1.0 <= score <= 1.0


class TestPredictSignal:
    """Test end-to-end prediction with a trained model."""

    def test_predict_returns_float(self, tmp_path):
        """predict_signal should return a float score."""
        import lightgbm as lgb

        # Train a tiny model for testing
        X = np.random.randn(100, 12)
        y = np.random.choice([0, 1, 2], size=100)
        train_data = lgb.Dataset(X, label=y)
        params = {"objective": "multiclass", "num_class": 3,
                  "verbosity": -1, "num_leaves": 4, "n_estimators": 10}
        model = lgb.train(params, train_data, num_boost_round=10)

        model_path = str(tmp_path / "test_model.lgb")
        model.save_model(model_path)

        features = pd.Series(np.random.randn(12),
                             index=[f"f{i}" for i in range(12)])
        score = predict_signal(model_path, features)
        assert isinstance(score, float)
        assert -1.0 <= score <= 1.0

    def test_predict_batch(self, tmp_path):
        """predict_batch should return scores for multiple rows."""
        import lightgbm as lgb

        X = np.random.randn(100, 12)
        y = np.random.choice([0, 1, 2], size=100)
        train_data = lgb.Dataset(X, label=y)
        params = {"objective": "multiclass", "num_class": 3,
                  "verbosity": -1, "num_leaves": 4, "n_estimators": 10}
        model = lgb.train(params, train_data, num_boost_round=10)

        model_path = str(tmp_path / "test_model.lgb")
        model.save_model(model_path)

        features_df = pd.DataFrame(np.random.randn(20, 12),
                                    columns=[f"f{i}" for i in range(12)])
        from src.model.predict import predict_batch
        scores = predict_batch(model_path, features_df)
        assert len(scores) == 20
        assert all(-1.0 <= s <= 1.0 for s in scores)
