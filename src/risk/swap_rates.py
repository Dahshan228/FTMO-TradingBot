"""Centralized live-measured FTMO swap rates (decimal % per day on notional).

These are the rates used by:
  - Backtest scripts (test_btc_*.py, forex_redeploy_backtest.py, ...)
  - Divergence monitoring (divergence_monitor.py)
  - Live divergence analysis CLI (live_divergence_analysis.py)

Before this module existed, the same constant was duplicated in 4+ places
with two different stale values (-0.00015 and -0.00060) producing inconsistent
swap-drag estimates across the codebase. Audit 2026-05-15 surfaced the gap
and consolidated all sources to point here.

Source of truth: live demo data 2026-05-08+. Verified per-symbol against
broker statements in `memory/project_demo_audit_2026_05_09.md`.

Negative values represent COST (long pays). Positive = carry income (long earns).
"""
from __future__ import annotations

# BTC long-swap on FTMO CFD wrapper.
# Live measured 2026-05-08 → 2026-05-15: -0.072 to -0.075%/day (floor used).
# RECALIBRATED 2026-06-02: realized swap drifted up. Divergence rule R3 read
# 0.098%/day averaged over the last 10 closed BTC trades (+36% vs the old
# 0.072% floor; the monitor flagged +20% on 2026-05-08, now +36%). Bumped to
# 0.00085 -- a conservative midpoint, NOT the full 0.098 spike, since the broker
# rate is variable and the closed-trade sample is modest. This re-baselines R3
# (delta back to ~+15%, OK band; re-warns only if realized swap exceeds
# ~0.106%/day) and makes BTC backtest income honest (~ -$1,400/yr more drag at
# $200K than the old floor). Mitigation is NOT an option (exhaustively closed
# 2026-05-15) -- this is projection-honesty only.
BTC_SWAP_PCT_PER_DAY = 0.00085  # cost; use as negative drag in P&L modeling

# Equity (US500 / SPX index CFD) long-swap.
# Live measured 2026-04-27 → 2026-05-09: -0.0098%/day single-trade sample.
# Absorbed by the 60% live degradation multiplier (per CLAUDE.md design note);
# not currently modeled explicitly in backtest_btc_trend or execution backtest.
EQUITY_SWAP_PCT_PER_DAY = 0.000098  # informational; not directly consumed by backtests

# Forex JPY-cross positive carry. Live measured 2026-04-27 → 2026-05-09:
# +0.004 to +0.010%/day on GBPJPY/USDJPY long. Used as a 0.005%/day blended
# estimate in the differential swap analysis (forex_redeploy_backtest.py).
FOREX_JPY_CARRY_PCT_PER_DAY_ESTIMATE = 0.00005  # blended estimate; per-pair varies

__all__ = [
    "BTC_SWAP_PCT_PER_DAY",
    "EQUITY_SWAP_PCT_PER_DAY",
    "FOREX_JPY_CARRY_PCT_PER_DAY_ESTIMATE",
]
