import pandas as pd
import numpy as np
import pytest


@pytest.fixture
def multi_ticker_bars():
    """Realistic bars for SPY, VIX, VIX9D, VIX3M, TLT, HYG, LQD, DXY — 60 days."""
    np.random.seed(42)
    n = 60
    dates = pd.bdate_range("2024-01-02", periods=n)

    spy_close = 470 + np.cumsum(np.random.randn(n) * 2)
    vix_close = 15 + np.cumsum(np.random.randn(n) * 0.5)
    vix_close = np.clip(vix_close, 10, 40)
    vix9d_close = vix_close - np.random.rand(n) * 2
    vix3m_close = vix_close + np.random.rand(n) * 3

    tlt_close = 95 + np.cumsum(np.random.randn(n) * 0.5)
    hyg_close = 75 + np.cumsum(np.random.randn(n) * 0.3)
    lqd_close = 110 + np.cumsum(np.random.randn(n) * 0.2)
    dxy_close = 103 + np.cumsum(np.random.randn(n) * 0.3)

    def make_bars(ticker, close_arr):
        return pd.DataFrame({
            "timestamp": dates,
            "ticker": ticker,
            "open": close_arr - np.random.rand(n) * 0.5,
            "high": close_arr + np.random.rand(n) * 1.5,
            "low": close_arr - np.random.rand(n) * 1.5,
            "close": close_arr,
            "volume": np.random.randint(1_000_000, 100_000_000, n),
            "vwap": close_arr + np.random.randn(n) * 0.1,
        })

    return {
        "SPY": make_bars("SPY", spy_close),
        "^VIX": make_bars("^VIX", vix_close),
        "^VIX9D": make_bars("^VIX9D", vix9d_close),
        "^VIX3M": make_bars("^VIX3M", vix3m_close),
        "TLT": make_bars("TLT", tlt_close),
        "HYG": make_bars("HYG", hyg_close),
        "LQD": make_bars("LQD", lqd_close),
        "DXY=F": make_bars("DXY=F", dxy_close),
    }


class TestVolatilityFeatures:
    def test_vix_level(self, multi_ticker_bars):
        from src.features.engine import compute_features
        features = compute_features(multi_ticker_bars)
        assert "vix_level" in features.columns
        assert features["vix_level"].notna().sum() > 0
        assert features["vix_level"].dropna().between(5, 80).all()

    def test_vix_term_structure(self, multi_ticker_bars):
        from src.features.engine import compute_features
        features = compute_features(multi_ticker_bars)
        assert "vix_term_structure" in features.columns
        assert features["vix_term_structure"].notna().sum() > 0

    def test_rv_iv_spread(self, multi_ticker_bars):
        from src.features.engine import compute_features
        features = compute_features(multi_ticker_bars)
        assert "rv_iv_spread" in features.columns
        assert features["rv_iv_spread"].notna().sum() > 20

    def test_atr_norm(self, multi_ticker_bars):
        from src.features.engine import compute_features
        features = compute_features(multi_ticker_bars)
        assert "atr_norm" in features.columns
        valid = features["atr_norm"].dropna()
        assert len(valid) > 0
        assert (valid > 0).all()


class TestCrossAssetFeatures:
    def test_spy_tlt_corr(self, multi_ticker_bars):
        from src.features.engine import compute_features
        features = compute_features(multi_ticker_bars)
        assert "spy_tlt_corr_20d" in features.columns
        valid = features["spy_tlt_corr_20d"].dropna()
        assert len(valid) > 0
        assert valid.between(-1, 1).all()

    def test_hyg_lqd_spread(self, multi_ticker_bars):
        from src.features.engine import compute_features
        features = compute_features(multi_ticker_bars)
        assert "hyg_lqd_spread" in features.columns
        assert features["hyg_lqd_spread"].notna().sum() > 0

    def test_dxy_momentum(self, multi_ticker_bars):
        from src.features.engine import compute_features
        features = compute_features(multi_ticker_bars)
        assert "dxy_momentum_5d" in features.columns
        assert features["dxy_momentum_5d"].notna().sum() > 0


class TestPriceVolumeFeatures:
    def test_volume_change(self, multi_ticker_bars):
        from src.features.engine import compute_features
        features = compute_features(multi_ticker_bars)
        assert "volume_change" in features.columns
        valid = features["volume_change"].dropna()
        assert (valid > 0).all()

    def test_gap_pct(self, multi_ticker_bars):
        from src.features.engine import compute_features
        features = compute_features(multi_ticker_bars)
        assert "gap_pct" in features.columns
        assert features["gap_pct"].notna().sum() > 0

    def test_sma_20_ratio(self, multi_ticker_bars):
        from src.features.engine import compute_features
        features = compute_features(multi_ticker_bars)
        assert "sma_20_ratio" in features.columns
        valid = features["sma_20_ratio"].dropna()
        assert len(valid) > 0
        assert (valid > 0).all()

    def test_rsi_14(self, multi_ticker_bars):
        from src.features.engine import compute_features
        features = compute_features(multi_ticker_bars)
        assert "rsi_14" in features.columns
        valid = features["rsi_14"].dropna()
        assert valid.between(0, 100).all()

    def test_macd_signal(self, multi_ticker_bars):
        from src.features.engine import compute_features
        features = compute_features(multi_ticker_bars)
        assert "macd_signal" in features.columns
        assert features["macd_signal"].notna().sum() > 0


class TestFeatureCompleteness:
    def test_all_12_features_present(self, multi_ticker_bars):
        from src.features.engine import compute_features
        features = compute_features(multi_ticker_bars)

        expected = [
            "vix_level", "vix_term_structure", "rv_iv_spread", "atr_norm",
            "spy_tlt_corr_20d", "hyg_lqd_spread", "dxy_momentum_5d",
            "volume_change", "gap_pct", "sma_20_ratio", "rsi_14", "macd_signal",
        ]
        for feat in expected:
            assert feat in features.columns, f"Missing feature: {feat}"

    def test_features_aligned_with_spy_timestamps(self, multi_ticker_bars):
        from src.features.engine import compute_features
        features = compute_features(multi_ticker_bars)
        spy_timestamps = multi_ticker_bars["SPY"]["timestamp"].tolist()
        feature_timestamps = features["timestamp"].tolist()
        assert feature_timestamps == spy_timestamps

    def test_no_inf_values(self, multi_ticker_bars):
        from src.features.engine import compute_features
        features = compute_features(multi_ticker_bars)
        numeric_cols = features.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            assert not np.isinf(features[col]).any(), f"Inf found in {col}"
