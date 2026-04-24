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

    def test_zero_volume_does_not_produce_inf(self, multi_ticker_bars):
        """A zero-volume window divides by zero in volume_change. Must clamp
        to NaN so the downstream dropna filters it, not inf which silently
        passes through.
        """
        from src.features.engine import compute_features

        bars = {k: v.copy() for k, v in multi_ticker_bars.items()}
        spy = bars["SPY"].copy()
        # Zero out 20 consecutive SPY volumes — rolling(20).mean will be 0.
        spy.loc[0:19, "volume"] = 0
        bars["SPY"] = spy

        features = compute_features(bars)
        vc = features["volume_change"]
        # No infs anywhere.
        assert not np.isinf(vc.fillna(0)).any(), (
            f"Inf leaked into volume_change: {vc[np.isinf(vc.fillna(0))]}"
        )


class TestHolidayGapHandling:
    """Satellite series (VIX, TLT, HYG, LQD, DXY) occasionally miss bars when
    their venue is closed but SPY trades, or vice versa. A bare reindex leaves
    NaN rows that downstream dropna silently discards, zeroing the signal for
    a whole session. Forward-fill within a bounded window so short gaps do
    not wipe the feature row."""

    def test_short_vix_gap_forward_fills(self, multi_ticker_bars):
        """A single missing VIX bar mid-stream should ffill, not turn into NaN."""
        from src.features.engine import compute_features

        bars = {k: v.copy() for k, v in multi_ticker_bars.items()}
        # Drop day index 10 from VIX (simulates a 1-day VIX holiday).
        vix = bars["^VIX"]
        dropped_ts = vix["timestamp"].iloc[10]
        bars["^VIX"] = vix.drop(index=10).reset_index(drop=True)

        features = compute_features(bars)
        # vix_level on the dropped day should still be populated (ffill from prior).
        row = features.loc[features["timestamp"] == dropped_ts]
        assert len(row) == 1
        assert pd.notna(row["vix_level"].iloc[0])

    def test_long_gap_beyond_limit_stays_nan(self, multi_ticker_bars):
        """A gap larger than the ffill window must stay NaN so the bot refuses
        to trade on genuinely stale cross-asset data."""
        from src.features.engine import compute_features

        bars = {k: v.copy() for k, v in multi_ticker_bars.items()}
        # Drop 10 consecutive TLT days — far beyond _MAX_SATELLITE_GAP_DAYS (3).
        tlt = bars["TLT"]
        drop_range = list(range(20, 30))
        dropped_ts = tlt["timestamp"].iloc[drop_range].tolist()
        bars["TLT"] = tlt.drop(index=drop_range).reset_index(drop=True)

        features = compute_features(bars)
        # The last few rows of the dropped window must be NaN in hyg_lqd_spread
        # is TLT-independent, but spy_tlt_corr_20d depends on TLT ffill.
        # Easier check: the ffilled TLT used in corr should go NaN after 3-day limit,
        # so later rows of the gap will have NaN corr.
        late_gap = features.loc[features["timestamp"] == dropped_ts[-1]]
        assert len(late_gap) == 1
        # 20d correlation rolls so it may stay valid from prior window; we can
        # assert feature-level NaN propagation by probing the ffilled TLT series
        # through the helper directly.
        from src.features.engine import _reindex_ffill
        spy_idx = bars["SPY"].set_index("timestamp").sort_index().index
        tlt_series = bars["TLT"].set_index("timestamp").sort_index()["close"]
        filled = _reindex_ffill(tlt_series, spy_idx)
        # Positions beyond ffill limit (limit=3) must still be NaN.
        gap_positions = [dropped_ts[i] for i in (3, 5, 9)]  # 4th, 6th, 10th day of gap
        for ts in gap_positions:
            if ts in filled.index:
                assert pd.isna(filled.loc[ts]), f"Expected NaN at {ts} past ffill limit"
