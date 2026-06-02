"""Verify the central swap-rates module exists and is consumed by callers
that previously hardcoded their own (sometimes stale) constants.

Audit 2026-05-15 found three different BTC swap rates living in the
codebase: 0.00015 (forex_redeploy_backtest.py), 0.00060
(live_divergence_analysis.py), and 0.00072 (divergence_monitor.py +
freshly written test scripts). The first two were stale; the consolidation
centralized them into src/risk/swap_rates.py.
"""
from __future__ import annotations


def test_btc_swap_rate_is_live_calibrated():
    """The central BTC swap constant must equal the live-calibrated rate.

    If broker conditions change and this rate drifts, update swap_rates.py
    in one place rather than chasing duplicates across scripts. Recalibrated
    2026-06-02: realized swap rose to ~0.098%/day (R3 +36% vs the old 0.072%
    floor); bumped to a conservative 0.085%/day midpoint (not the full spike,
    since the broker rate is variable). Mitigation stays closed -- this is
    projection-honesty only.
    """
    from src.risk.swap_rates import BTC_SWAP_PCT_PER_DAY
    assert BTC_SWAP_PCT_PER_DAY == 0.00085, (
        "BTC swap rate drifted from live-calibrated baseline. If broker raised "
        "rates, update both swap_rates.py AND re-calibrate backtest income forecasts."
    )


def test_divergence_monitor_uses_central_swap_rate():
    """The DivergenceConfig dataclass must default its BTC swap to the
    central constant, not a hardcoded duplicate. Prevents future drift
    of the divergence-alert R3 threshold from the rest of the codebase.
    """
    from src.risk.divergence_monitor import DivergenceConfig
    from src.risk.swap_rates import BTC_SWAP_PCT_PER_DAY
    cfg = DivergenceConfig(
        as_of="2026-05-15",
        expected_yearly={"btc": 1000.0},
        thresholds={},
        initial_equity=100_000.0,
    )
    assert cfg.backtest_swap_per_day["btc"] == BTC_SWAP_PCT_PER_DAY
