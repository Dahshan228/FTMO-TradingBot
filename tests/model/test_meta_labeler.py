"""Tests for the meta-labeling + ensemble pipeline.

Tests:
- Meta-labeler trains on synthetic data without error
- Meta-filter reduces trade count when meta threshold is high
- Ensemble probability averaging is correct
- Feature building produces correct columns
- Outcome collection works on simple price series
- Labels-to-outcomes conversion is correct
- run_metalabel_training runs end-to-end on synthetic data
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.model.meta_label import (
    apply_meta_filter,
    build_meta_features,
    collect_trade_outcomes,
    predict_ensemble,
    proba_to_signal,
    train_meta_labeler,
    train_primary_ensemble,
)
from src.model.run_metalabel_training import (
    _labels_to_outcomes_by_signal,
    _aggregate_fold_metrics,
    run_metalabel_training,
)


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------

def _make_features(n: int = 200, seed: int = 42) -> pd.DataFrame:
    """Synthetic feature DataFrame with timestamp column."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2010-01-01", periods=n, freq="B")
    df = pd.DataFrame(
        {
            "vix_level": rng.uniform(12, 40, n),
            "vix_term_structure": rng.uniform(0.8, 1.2, n),
            "rv_iv_spread": rng.uniform(-5, 5, n),
            "atr_norm": rng.uniform(0.005, 0.02, n),
            "spy_tlt_corr_20d": rng.uniform(-0.8, 0.8, n),
            "hyg_lqd_spread": rng.uniform(75, 85, n),
            "dxy_momentum_5d": rng.uniform(-0.02, 0.02, n),
            "volume_change": rng.uniform(0.5, 2.0, n),
            "gap_pct": rng.uniform(-0.01, 0.01, n),
            "sma_20_ratio": rng.uniform(0.95, 1.05, n),
            "rsi_14": rng.uniform(30, 70, n),
            "macd_signal": rng.uniform(-2, 2, n),
            "regime_score": rng.integers(0, 4, n).astype(float),
        },
        index=range(n),
    )
    df.insert(0, "timestamp", dates)
    return df


def _make_signals(n: int = 200, seed: int = 42) -> pd.Series:
    rng = np.random.default_rng(seed)
    return pd.Series(rng.uniform(-1.0, 1.0, n), name="signal")


def _make_labels(n: int = 200, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 3, n)


def _make_prices(n: int = 200, seed: int = 42) -> pd.Series:
    rng = np.random.default_rng(seed)
    returns = rng.normal(0, 0.01, n)
    prices = 100.0 * np.cumprod(1 + returns)
    return pd.Series(prices)


# ---------------------------------------------------------------------------
# Ensemble tests
# ---------------------------------------------------------------------------

class TestEnsemble:
    """Tests for primary ensemble training and prediction."""

    def test_lgb_only_trains_without_error(self):
        """LightGBM-only training should complete and return correct shape."""
        features = _make_features(150)
        feat_cols = [c for c in features.columns if c != "timestamp"]
        X = features[feat_cols].values
        y = _make_labels(150)

        result = train_primary_ensemble(X, y, feat_cols)
        assert "lgb" in result["models"]
        assert result["ensemble_proba"].shape == (150, 3)

    def test_ensemble_proba_sums_to_one(self):
        """Ensemble soft-vote probabilities must sum to 1.0 per row."""
        features = _make_features(100)
        feat_cols = [c for c in features.columns if c != "timestamp"]
        X = features[feat_cols].values
        y = _make_labels(100)

        result = train_primary_ensemble(X, y, feat_cols)
        row_sums = result["ensemble_proba"].sum(axis=1)
        np.testing.assert_allclose(row_sums, 1.0, atol=1e-5)

    def test_predict_ensemble_returns_correct_shape(self):
        """predict_ensemble should return (n_samples, 3)."""
        features = _make_features(100)
        feat_cols = [c for c in features.columns if c != "timestamp"]
        X = features[feat_cols].values
        y = _make_labels(100)

        result = train_primary_ensemble(X, y, feat_cols)
        n_test = 30
        X_test = _make_features(n_test, seed=99)[feat_cols].values
        proba = predict_ensemble(result["models"], X_test, feat_cols)
        assert proba.shape == (n_test, 3)

    def test_proba_to_signal_range(self):
        """Signal scores must be in [-1, +1]."""
        proba = np.array([[0.6, 0.3, 0.1], [0.1, 0.2, 0.7], [0.33, 0.33, 0.34]])
        signals = proba_to_signal(proba)
        assert signals.min() >= -1.0
        assert signals.max() <= 1.0

    def test_proba_to_signal_sign_logic(self):
        """P(UP) > P(DOWN) should give positive signal."""
        proba = np.array([[0.1, 0.3, 0.6]])  # P(UP)=0.6, P(DOWN)=0.1
        sig = proba_to_signal(proba)
        assert sig[0] > 0.0

    def test_proba_to_signal_bearish(self):
        """P(DOWN) > P(UP) should give negative signal."""
        proba = np.array([[0.6, 0.3, 0.1]])  # P(DOWN)=0.6, P(UP)=0.1
        sig = proba_to_signal(proba)
        assert sig[0] < 0.0


# ---------------------------------------------------------------------------
# Meta-feature builder tests
# ---------------------------------------------------------------------------

class TestBuildMetaFeatures:
    """Tests for the meta-feature builder."""

    def test_returns_primary_feature_columns(self):
        """Meta-features must include all primary feature columns."""
        features = _make_features(100)
        signals = _make_signals(100)
        feat_cols = [c for c in features.columns if c != "timestamp"]

        meta = build_meta_features(features, signals)
        for col in feat_cols:
            assert col in meta.columns

    def test_adds_meta_columns(self):
        """Meta-feature builder must add the required meta columns."""
        features = _make_features(100)
        signals = _make_signals(100)
        meta = build_meta_features(features, signals)

        for col in ["primary_signal_magnitude", "primary_signal_direction",
                    "recent_signal_volatility", "recent_pnl_streak"]:
            assert col in meta.columns

    def test_no_timestamp_in_output(self):
        """Output must not include timestamp column."""
        features = _make_features(100)
        signals = _make_signals(100)
        meta = build_meta_features(features, signals)
        assert "timestamp" not in meta.columns

    def test_signal_magnitude_nonnegative(self):
        """primary_signal_magnitude must be >= 0."""
        features = _make_features(100)
        signals = _make_signals(100)
        meta = build_meta_features(features, signals)
        assert (meta["primary_signal_magnitude"] >= 0).all()

    def test_signal_direction_values(self):
        """primary_signal_direction should be -1, 0, or +1."""
        features = _make_features(100)
        signals = _make_signals(100)
        meta = build_meta_features(features, signals)
        valid_vals = {-1.0, 0.0, 1.0}
        unique_vals = set(meta["primary_signal_direction"].unique())
        assert unique_vals.issubset(valid_vals)

    def test_pnl_streak_with_outcomes(self):
        """recent_pnl_streak should reflect rolling sum of outcomes."""
        features = _make_features(50)
        signals = _make_signals(50)
        outcomes = pd.Series([1.0] * 25 + [0.0] * 25)
        meta = build_meta_features(features, signals, window_pnl_streak=5,
                                   realized_outcomes=outcomes)
        # Last 5 bars all 0 — streak should be 0
        assert meta["recent_pnl_streak"].iloc[-1] == 0.0


# ---------------------------------------------------------------------------
# Outcome collector tests
# ---------------------------------------------------------------------------

class TestCollectTradeOutcomes:
    """Tests for the simulated trade outcome collector."""

    def test_returns_series_same_length(self):
        """Output must be same length as input."""
        prices = _make_prices(100)
        signals = _make_signals(100)
        outcomes = collect_trade_outcomes(prices, signals, primary_threshold=0.3)
        assert len(outcomes) == 100

    def test_no_signal_bars_are_nan(self):
        """Bars where |signal| <= threshold must be NaN."""
        prices = _make_prices(100)
        # Only bar 10 has a strong signal
        signals = pd.Series(np.zeros(100))
        signals.iloc[10] = 0.8
        outcomes = collect_trade_outcomes(prices, signals, primary_threshold=0.3)
        # Bar 10 should not be NaN (it triggered)
        assert not pd.isna(outcomes.iloc[10])
        # Non-triggered bars should be NaN
        nan_mask = outcomes.isna()
        # Bar 10 (and possibly bars up to exit) should be the only non-NaN bars
        # that are entry bars — all other bars should be NaN
        # We verify at least that bar 0 is NaN
        assert pd.isna(outcomes.iloc[0])

    def test_outcome_values_binary(self):
        """Outcomes must be 0.0 or 1.0 (or NaN)."""
        prices = _make_prices(100)
        signals = _make_signals(100)
        outcomes = collect_trade_outcomes(prices, signals, primary_threshold=0.3)
        non_nan = outcomes.dropna()
        assert set(non_nan.unique()).issubset({0.0, 1.0})

    def test_strong_uptrend_produces_wins(self):
        """Strong bull signal on a rising price series should produce wins."""
        n = 50
        prices = pd.Series(100.0 * np.cumprod(1 + np.full(n, 0.005)))
        signals = pd.Series(np.full(n, 0.8))  # always strong LONG
        outcomes = collect_trade_outcomes(prices, signals, primary_threshold=0.3,
                                          cost_bps=2.0)
        wins = outcomes.dropna()
        assert len(wins) > 0
        assert (wins == 1.0).all(), "Rising market with strong LONG should all be wins"


# ---------------------------------------------------------------------------
# Meta-labeler training tests
# ---------------------------------------------------------------------------

class TestTrainMetaLabeler:
    """Tests for the meta-labeler binary classifier."""

    def _setup(self, n: int = 200):
        features = _make_features(n)
        signals = _make_signals(n)
        threshold = 0.3
        # Mark bars with |signal| > threshold as having outcomes
        outcomes = pd.Series(np.nan, index=range(n))
        triggered = signals.abs() > threshold
        rng = np.random.default_rng(7)
        outcomes.loc[triggered] = rng.choice([0.0, 1.0], size=triggered.sum())
        return features, signals, threshold, outcomes

    def test_trains_without_error(self):
        """train_meta_labeler must complete without raising."""
        features, signals, threshold, outcomes = self._setup(200)
        booster, metrics = train_meta_labeler(
            primary_signals=signals,
            primary_threshold=threshold,
            realized_outcomes=outcomes,
            features=features,
        )
        assert booster is not None
        assert "n_training_samples" in metrics
        assert metrics["n_training_samples"] > 0

    def test_returns_metrics_dict(self):
        """train_meta_labeler must return a metrics dict with required keys."""
        features, signals, threshold, outcomes = self._setup(200)
        _, metrics = train_meta_labeler(
            primary_signals=signals,
            primary_threshold=threshold,
            realized_outcomes=outcomes,
            features=features,
        )
        required = {"n_training_samples", "n_positive", "win_rate_train",
                    "n_features", "feature_names"}
        assert required.issubset(set(metrics.keys()))

    def test_win_rate_is_valid_fraction(self):
        """win_rate_train must be in [0, 1]."""
        features, signals, threshold, outcomes = self._setup(200)
        _, metrics = train_meta_labeler(
            primary_signals=signals,
            primary_threshold=threshold,
            realized_outcomes=outcomes,
            features=features,
        )
        assert 0.0 <= metrics["win_rate_train"] <= 1.0

    def test_uses_only_triggered_bars_for_training(self):
        """n_training_samples should equal bars where |signal| > threshold."""
        features = _make_features(200)
        signals = _make_signals(200)
        threshold = 0.3
        triggered_count = int((signals.abs() > threshold).sum())

        # All triggered bars get outcome = 1
        outcomes = pd.Series(np.nan, index=range(200))
        outcomes.loc[signals.abs() > threshold] = 1.0

        _, metrics = train_meta_labeler(
            primary_signals=signals,
            primary_threshold=threshold,
            realized_outcomes=outcomes,
            features=features,
        )
        assert metrics["n_training_samples"] == triggered_count


# ---------------------------------------------------------------------------
# Meta-filter tests
# ---------------------------------------------------------------------------

class TestApplyMetaFilter:
    """Tests for apply_meta_filter."""

    def _train_meta(self, n: int = 300):
        """Train a small meta-labeler for filter tests."""
        features = _make_features(n)
        signals = _make_signals(n)
        threshold = 0.3
        # Deterministic outcomes based on signal direction (easy pattern for model)
        outcomes = pd.Series(np.nan, index=range(n))
        triggered_mask = signals.abs() > threshold
        # Positive signals get win=1, negative get win=0
        outcomes.loc[triggered_mask & (signals > 0)] = 1.0
        outcomes.loc[triggered_mask & (signals <= 0)] = 0.0

        feat_cols = [c for c in features.columns if c != "timestamp"]
        booster, _ = train_meta_labeler(
            primary_signals=signals,
            primary_threshold=threshold,
            realized_outcomes=outcomes,
            features=features,
        )
        return booster, features, signals, threshold

    def test_high_threshold_reduces_trade_count(self):
        """A meta_threshold > 0.5 must result in fewer or equal signals vs primary."""
        booster, features, signals, primary_threshold = self._train_meta()
        feat_cols = [c for c in features.columns if c != "timestamp"]
        meta_features = build_meta_features(features, signals)

        filtered_strict = apply_meta_filter(
            primary_signals=signals,
            primary_threshold=primary_threshold,
            meta_booster=booster,
            meta_features=meta_features,
            meta_threshold=0.9,  # very strict
        )
        filtered_loose = apply_meta_filter(
            primary_signals=signals,
            primary_threshold=primary_threshold,
            meta_booster=booster,
            meta_features=meta_features,
            meta_threshold=0.5,  # lenient
        )
        n_strict = int((filtered_strict.abs() > primary_threshold).sum())
        n_loose = int((filtered_loose.abs() > primary_threshold).sum())
        assert n_strict <= n_loose, (
            f"Stricter threshold should not pass more signals: "
            f"strict={n_strict}, loose={n_loose}"
        )

    def test_meta_threshold_one_blocks_all(self):
        """meta_threshold=1.0 should block all signals (P(win) never reaches 1.0)."""
        booster, features, signals, primary_threshold = self._train_meta(100)
        feat_cols = [c for c in features.columns if c != "timestamp"]
        meta_features = build_meta_features(features, signals)

        filtered = apply_meta_filter(
            primary_signals=signals,
            primary_threshold=primary_threshold,
            meta_booster=booster,
            meta_features=meta_features,
            meta_threshold=1.0,
        )
        n_passed = int((filtered.abs() > primary_threshold).sum())
        assert n_passed == 0, f"threshold=1.0 should block all, got {n_passed}"

    def test_meta_threshold_zero_passes_all_triggered(self):
        """meta_threshold=0.0 should pass all primary-triggered bars."""
        booster, features, signals, primary_threshold = self._train_meta(100)
        meta_features = build_meta_features(features, signals)

        filtered = apply_meta_filter(
            primary_signals=signals,
            primary_threshold=primary_threshold,
            meta_booster=booster,
            meta_features=meta_features,
            meta_threshold=0.0,
        )
        # All triggered bars should pass
        triggered_primary = int((signals.abs() > primary_threshold).sum())
        triggered_filtered = int((filtered.abs() > primary_threshold).sum())
        assert triggered_filtered == triggered_primary

    def test_returns_series_same_length(self):
        """Output must be same length as primary_signals."""
        booster, features, signals, primary_threshold = self._train_meta(100)
        meta_features = build_meta_features(features, signals)
        filtered = apply_meta_filter(
            primary_signals=signals,
            primary_threshold=primary_threshold,
            meta_booster=booster,
            meta_features=meta_features,
            meta_threshold=0.55,
        )
        assert len(filtered) == len(signals)


# ---------------------------------------------------------------------------
# Labels-to-outcomes helper tests
# ---------------------------------------------------------------------------

class TestLabelsToOutcomes:
    """Tests for _labels_to_outcomes_by_signal."""

    def test_long_up_label_is_win(self):
        """LONG signal + UP label = win."""
        y = np.array([2])  # UP
        signals = pd.Series([0.8])
        result = _labels_to_outcomes_by_signal(y, signals, threshold=0.3)
        assert result.iloc[0] == 1.0

    def test_long_down_label_is_loss(self):
        """LONG signal + DOWN label = loss."""
        y = np.array([0])  # DOWN
        signals = pd.Series([0.8])
        result = _labels_to_outcomes_by_signal(y, signals, threshold=0.3)
        assert result.iloc[0] == 0.0

    def test_short_down_label_is_win(self):
        """SHORT signal + DOWN label = win."""
        y = np.array([0])  # DOWN
        signals = pd.Series([-0.8])
        result = _labels_to_outcomes_by_signal(y, signals, threshold=0.3)
        assert result.iloc[0] == 1.0

    def test_short_up_label_is_loss(self):
        """SHORT signal + UP label = loss."""
        y = np.array([2])  # UP
        signals = pd.Series([-0.8])
        result = _labels_to_outcomes_by_signal(y, signals, threshold=0.3)
        assert result.iloc[0] == 0.0

    def test_flat_signal_is_nan(self):
        """Bars below threshold should be NaN."""
        y = np.array([2])  # UP
        signals = pd.Series([0.1])  # below threshold 0.3
        result = _labels_to_outcomes_by_signal(y, signals, threshold=0.3)
        assert pd.isna(result.iloc[0])

    def test_length_matches_input(self):
        """Output length must equal input length."""
        n = 50
        y = np.array([0, 1, 2] * (n // 3) + [0] * (n % 3))
        signals = _make_signals(n)
        result = _labels_to_outcomes_by_signal(y, signals, threshold=0.3)
        assert len(result) == n


# ---------------------------------------------------------------------------
# Aggregate metrics helper tests
# ---------------------------------------------------------------------------

class TestAggregateMetrics:
    """Tests for _aggregate_fold_metrics."""

    def test_returns_zero_for_no_trades(self):
        """All-zero trade counts should not crash."""
        metrics = [{"num_trades": 0, "sharpe": 0.0, "win_rate": 0.0,
                    "avg_win": 0.0, "avg_loss": 0.0, "net_return": 0.0}]
        agg = _aggregate_fold_metrics(metrics)
        assert agg["num_trades"] == 0

    def test_trade_weighted_ev(self):
        """EV should be weighted by trade count."""
        metrics = [
            {"num_trades": 10, "sharpe": 1.0, "win_rate": 0.6,
             "avg_win": 0.02, "avg_loss": 0.01, "net_return": 0.05},
            {"num_trades": 20, "sharpe": 1.2, "win_rate": 0.5,
             "avg_win": 0.03, "avg_loss": 0.015, "net_return": 0.08},
        ]
        agg = _aggregate_fold_metrics(metrics)
        assert agg["num_trades"] == 30
        # EV should be positive given these win rates / payoffs
        assert agg["ev"] > 0.0

    def test_sharpe_is_median(self):
        """sharpe in agg should be median of fold sharpes."""
        metrics = [
            {"num_trades": 5, "sharpe": 1.0, "win_rate": 0.5,
             "avg_win": 0.02, "avg_loss": 0.01, "net_return": 0.02},
            {"num_trades": 5, "sharpe": 2.0, "win_rate": 0.5,
             "avg_win": 0.02, "avg_loss": 0.01, "net_return": 0.04},
            {"num_trades": 5, "sharpe": 3.0, "win_rate": 0.5,
             "avg_win": 0.02, "avg_loss": 0.01, "net_return": 0.06},
        ]
        agg = _aggregate_fold_metrics(metrics)
        assert agg["sharpe"] == pytest.approx(2.0)


# ---------------------------------------------------------------------------
# End-to-end pipeline test
# ---------------------------------------------------------------------------

class TestRunMetalabelTrainingEndToEnd:
    """Smoke test: run_metalabel_training on synthetic data must not crash."""

    def _make_synthetic_dataset(self, seed: int = 42):
        """Synthetic features + labels + prices for quick pipeline test.

        Spans 2010-2016 so walk_forward_splits generates valid folds
        (first_test_year=2013 needs data through at least end of 2013).
        """
        rng = np.random.default_rng(seed)
        # Use a full date range covering multiple years so folds are generated
        dates = pd.bdate_range("2010-01-01", "2016-12-31")
        n = len(dates)
        df = pd.DataFrame(
            {
                "vix_level": rng.uniform(12, 40, n),
                "vix_term_structure": rng.uniform(0.8, 1.2, n),
                "rv_iv_spread": rng.uniform(-5, 5, n),
                "atr_norm": rng.uniform(0.005, 0.02, n),
                "spy_tlt_corr_20d": rng.uniform(-0.8, 0.8, n),
                "hyg_lqd_spread": rng.uniform(75, 85, n),
                "dxy_momentum_5d": rng.uniform(-0.02, 0.02, n),
                "volume_change": rng.uniform(0.5, 2.0, n),
                "gap_pct": rng.uniform(-0.01, 0.01, n),
                "sma_20_ratio": rng.uniform(0.95, 1.05, n),
                "rsi_14": rng.uniform(30, 70, n),
                "macd_signal": rng.uniform(-2, 2, n),
                "regime_score": rng.integers(0, 4, n).astype(float),
            },
        )
        df.insert(0, "timestamp", dates)

        # Labels: simple random 3-class
        label_arr = rng.choice(["UP", "FLAT", "DOWN"], size=n,
                               p=[0.35, 0.30, 0.35])
        labels = pd.Series(label_arr)

        # Prices: random walk
        prices = pd.Series(
            100.0 * np.cumprod(1 + rng.normal(0, 0.01, n))
        )
        return df, labels, prices

    def test_pipeline_runs_without_error(self):
        """Full pipeline should run on synthetic data without raising."""
        features_df, labels, prices = self._make_synthetic_dataset()
        result = run_metalabel_training(
            features_df=features_df,
            labels=labels,
            prices=prices,
            primary_threshold=0.2,
            meta_threshold=0.55,
            cost_bps=4.0,
            stride=2,  # wide stride so fewer folds
        )
        assert isinstance(result, dict)
        assert "meta_fold_metrics" in result
        assert "primary_fold_metrics" in result

    def test_pipeline_returns_required_keys(self):
        """Output dict must contain all required top-level keys."""
        features_df, labels, prices = self._make_synthetic_dataset()
        result = run_metalabel_training(
            features_df=features_df,
            labels=labels,
            prices=prices,
            primary_threshold=0.2,
            meta_threshold=0.55,
            stride=2,
        )
        required_keys = {
            "primary_fold_metrics", "meta_fold_metrics",
            "fold_results", "primary_agg", "meta_agg",
            "ev_uplift", "meta_gate_extras",
        }
        assert required_keys.issubset(set(result.keys()))

    def test_meta_filter_reduces_or_keeps_same_trade_count(self):
        """Meta-filtered trades must be <= primary trades in each fold."""
        features_df, labels, prices = self._make_synthetic_dataset()
        result = run_metalabel_training(
            features_df=features_df,
            labels=labels,
            prices=prices,
            primary_threshold=0.2,
            meta_threshold=0.7,  # moderately strict
            stride=2,
        )
        for r in result["fold_results"]:
            assert r["n_meta_signals"] <= r["n_primary_signals"], (
                f"Meta should not pass more signals than primary: "
                f"meta={r['n_meta_signals']}, primary={r['n_primary_signals']}"
            )

    def test_meta_pass_rate_in_range(self):
        """meta_pass_rate must be in [0, 1] for each fold."""
        features_df, labels, prices = self._make_synthetic_dataset()
        result = run_metalabel_training(
            features_df=features_df,
            labels=labels,
            prices=prices,
            primary_threshold=0.2,
            meta_threshold=0.55,
            stride=2,
        )
        for r in result["fold_results"]:
            assert 0.0 <= r["meta_pass_rate"] <= 1.0

    def test_ev_uplift_is_finite_or_nan(self):
        """ev_uplift must be finite (or NaN if primary EV is zero)."""
        features_df, labels, prices = self._make_synthetic_dataset()
        result = run_metalabel_training(
            features_df=features_df,
            labels=labels,
            prices=prices,
            primary_threshold=0.2,
            meta_threshold=0.55,
            stride=2,
        )
        uplift = result.get("ev_uplift")
        # Either NaN or finite — must not be +/-inf
        if uplift is not None and not np.isnan(uplift):
            assert np.isfinite(uplift), f"ev_uplift must be finite, got {uplift}"
