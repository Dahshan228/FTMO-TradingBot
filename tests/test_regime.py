from __future__ import annotations

"""Tests for src/features/regime.py and engine regime gating."""

import pytest

from src.features.regime import (
    CALM_VIX_MAX,
    CRISIS_VIX,
    TREND_DOWN_RATIO,
    TREND_UP_RATIO,
    VALID_REGIMES,
    classify,
    is_blocked,
)


class TestClassifyBuckets:
    def test_crisis_overrides_trend(self):
        """High VIX is crisis regardless of trend — stress regimes break
        the feature correlations the model was trained on."""
        snap = classify(vix=40.0, close=500.0, sma200=400.0)  # clearly trending up
        assert snap.regime == "crisis"
        assert snap.is_crisis is True

    def test_exact_crisis_boundary_included(self):
        """VIX == 35 must classify as crisis (>= not >)."""
        snap = classify(vix=CRISIS_VIX, close=500.0, sma200=400.0)
        assert snap.regime == "crisis"

    def test_just_below_crisis_is_chop(self):
        """VIX = 34.99 and no clear trend → chop (elevated vol, no edge)."""
        snap = classify(vix=CRISIS_VIX - 0.01, close=500.0, sma200=500.0)
        assert snap.regime == "chop"

    def test_trend_up_when_calm_and_above_sma(self):
        snap = classify(vix=15.0, close=510.0, sma200=500.0)  # ratio = 1.02
        assert snap.regime == "trend_up"

    def test_trend_up_boundary_inclusive(self):
        """close == sma200 × 1.02 must flip to trend_up."""
        sma = 500.0
        close = sma * TREND_UP_RATIO
        snap = classify(vix=15.0, close=close, sma200=sma)
        assert snap.regime == "trend_up"

    def test_trend_down_when_calm_and_below_sma(self):
        snap = classify(vix=15.0, close=490.0, sma200=500.0)  # ratio = 0.98
        assert snap.regime == "trend_down"

    def test_trend_down_boundary_inclusive(self):
        sma = 500.0
        close = sma * TREND_DOWN_RATIO
        snap = classify(vix=15.0, close=close, sma200=sma)
        assert snap.regime == "trend_down"

    def test_chop_when_calm_and_near_sma(self):
        """Within ±2% of SMA200 with calm VIX → chop (no directional conviction)."""
        snap = classify(vix=15.0, close=505.0, sma200=500.0)
        assert snap.regime == "chop"

    def test_chop_when_elevated_vix_and_trend(self):
        """VIX between 25 and 35: neither calm nor crisis → chop regardless of trend."""
        snap = classify(vix=28.0, close=600.0, sma200=400.0)
        assert snap.regime == "chop"

    def test_vix_exactly_at_calm_max_still_trendable(self):
        """VIX == 25 is the cliff between calm and elevated; must still trend."""
        snap = classify(vix=CALM_VIX_MAX, close=510.0, sma200=500.0)
        assert snap.regime == "trend_up"


class TestClassifyInvalidInputs:
    """Invalid inputs (zero/negative VIX, close, or SMA200) must fail-closed
    by returning ``crisis``. ``crisis`` is in the default ``regime_blocks``
    config, so the engine pauses entries until the feed recovers — the prior
    ``chop`` fallback silently disabled the regime filter on degraded feeds."""

    def test_zero_vix_falls_to_crisis(self):
        snap = classify(vix=0.0, close=500.0, sma200=500.0)
        assert snap.regime == "crisis"

    def test_negative_close_falls_to_crisis(self):
        snap = classify(vix=15.0, close=-1.0, sma200=500.0)
        assert snap.regime == "crisis"

    def test_zero_sma_falls_to_crisis(self):
        snap = classify(vix=15.0, close=500.0, sma200=0.0)
        assert snap.regime == "crisis"


class TestIsBlocked:
    def test_crisis_blocked_by_default_list(self):
        assert is_blocked("crisis", ["crisis"]) is True

    def test_trend_up_not_blocked(self):
        assert is_blocked("trend_up", ["crisis"]) is False

    def test_empty_list_never_blocks(self):
        assert is_blocked("crisis", []) is False

    def test_all_regimes_listed_block(self):
        for regime in VALID_REGIMES:
            assert is_blocked(regime, list(VALID_REGIMES)) is True
