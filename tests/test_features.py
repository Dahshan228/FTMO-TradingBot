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


class TestDataQualityFixes:
    """Regression tests for the two data-hygiene bugs fixed in engine.py."""

    def test_dxy_momentum_nan_during_3day_gap(self, multi_ticker_bars):
        """dxy_momentum_5d must be NaN on days whose momentum spans a DXY data gap.

        When DXY is missing for e.g. 3 consecutive trading days, the old code
        ffilled the raw close then called pct_change(5), which returned ~0 over
        the flat block.  The fix computes pct_change on the original DXY series
        first; rows where the gap-filled momentum value would be more than 1 day
        stale should be NaN.
        """
        from src.features.engine import compute_features

        bars = {k: v.copy() for k, v in multi_ticker_bars.items()}
        dxy = bars["DXY=F"].copy()

        # Drop DXY rows 20, 21, 22 (3-day gap in the middle of the series).
        drop_indices = [20, 21, 22]
        dropped_ts = dxy["timestamp"].iloc[drop_indices].tolist()
        bars["DXY=F"] = dxy.drop(index=drop_indices).reset_index(drop=True)

        features = compute_features(bars)

        # With max_gap=1, the 2nd and 3rd gap days should be NaN in the feature.
        # (The first missing day may still be filled by the 1-day ffill allowance.)
        nan_days = dropped_ts[1:]  # days 21 and 22 of the gap
        for ts in nan_days:
            row = features.loc[features["timestamp"] == ts]
            assert len(row) == 1, f"Timestamp {ts} missing from features"
            assert pd.isna(row["dxy_momentum_5d"].iloc[0]), (
                f"Expected NaN for dxy_momentum_5d on gap day {ts}, "
                f"got {row['dxy_momentum_5d'].iloc[0]}"
            )

    def test_vix_term_structure_nan_when_only_one_leg_missing_beyond_limit(
        self, multi_ticker_bars
    ):
        """vix_term_structure goes NaN when one leg has a gap exceeding the ffill limit.

        The old code ffilled each leg independently, so a stale VIX9D + fresh
        VIX3M would still produce a (wrong) ratio.  The fix joins both legs on
        their common dates before computing the ratio: the ratio series itself
        has a gap wherever either leg is missing, and the standard ffill limit
        applies to the ratio.  A gap of 4 days (> _MAX_SATELLITE_GAP_DAYS = 3)
        in VIX9D must therefore produce NaN for the final day of the gap in the
        feature output, regardless of VIX3M being fully present.
        """
        from src.features.engine import compute_features

        bars = {k: v.copy() for k, v in multi_ticker_bars.items()}

        # Drop VIX9D bars 15-18 (4 consecutive days) while keeping VIX3M intact.
        vix9d = bars["^VIX9D"].copy()
        drop_indices = [15, 16, 17, 18]
        dropped_ts = vix9d["timestamp"].iloc[drop_indices].tolist()
        bars["^VIX9D"] = vix9d.drop(index=drop_indices).reset_index(drop=True)

        features = compute_features(bars)

        # The 4th day of the gap is beyond the 3-day ffill limit; it must be NaN.
        last_gap_ts = dropped_ts[-1]
        row = features.loc[features["timestamp"] == last_gap_ts]
        assert len(row) == 1, f"Timestamp {last_gap_ts} missing from features"
        assert pd.isna(row["vix_term_structure"].iloc[0]), (
            f"Expected NaN for vix_term_structure on day 4 of VIX9D gap "
            f"({last_gap_ts}), got {row['vix_term_structure'].iloc[0]}"
        )

    def test_vix_term_structure_not_mixed_legs(self, multi_ticker_bars):
        """vix_term_structure ratio is computed on dates both legs share, not mixed.

        With the old independent-ffill approach, dropping VIX9D for 1 day while
        keeping VIX3M would produce a ratio = ffilled_VIX9D / fresh_VIX3M.
        With the new inner-join approach, the missing VIX9D day has no ratio
        entry in the raw series; it is only recovered by ffilling the ratio
        itself (i.e. carrying forward the previous day's ratio, which was computed
        from both real values).  The scalar ratio that gets ffilled is therefore
        always sourced from a day when BOTH legs were real.
        We verify this indirectly: the feature value on the gap day must equal
        the feature value on the preceding day (simple ffill of the ratio),
        not a structurally different value from mixing legs.
        """
        from src.features.engine import compute_features

        bars = {k: v.copy() for k, v in multi_ticker_bars.items()}

        # Drop VIX9D bar on day index 15 only; VIX3M present.
        vix9d = bars["^VIX9D"].copy()
        missing_ts = vix9d["timestamp"].iloc[15]
        prior_ts = vix9d["timestamp"].iloc[14]
        bars["^VIX9D"] = vix9d.drop(index=15).reset_index(drop=True)

        features = compute_features(bars)

        gap_val = features.loc[features["timestamp"] == missing_ts, "vix_term_structure"].iloc[0]
        prior_val = features.loc[features["timestamp"] == prior_ts, "vix_term_structure"].iloc[0]

        # The gap day should carry the prior day's ratio (pure ffill of the ratio).
        assert abs(gap_val - prior_val) < 1e-10, (
            f"Expected gap day ratio to equal prior day ratio via ffill: "
            f"gap={gap_val}, prior={prior_val}"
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
