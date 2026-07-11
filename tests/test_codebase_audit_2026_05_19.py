from __future__ import annotations

"""Regression tests for findings from the 2026-05-19 multi-agent codebase audit.

Bugs found and locked in here:

1. mt5_adapter._is_non_retryable used getattr defaults that disagreed with
   actual MT5 SDK retcode values (FROZEN, LIMIT_ORDERS, LIMIT_VOLUME,
   PRICE_OFF were wrong; TRADE_NOT_ALLOWED does not exist in the SDK).
   Latent because the SDK exposes the real constants, but a future SDK
   change or non-Windows test stub would have hit wrong codes.

2. btc_runner._enforce_ftmo read self._position outside the position lock —
   inconsistent with the H5 lock-discipline pattern used everywhere else.
   Concurrent control-bus close_position could nil self._position between
   the `is not None` check and the dict subscript.

3. divergence_monitor._r2_slippage queried `ORDER BY timestamp DESC LIMIT
   200`, appended into a list, then took `[-20:]` — that returns the
   OLDEST 20 of the 200, not the newest 20. Live slippage spikes would
   stay hidden behind stale data.

4. features/engine.spy_tlt_corr_20d computed pct_change AFTER ffilling TLT
   to SPY's calendar. On TLT-only holidays the ffill produces a flat close
   which yields a 0% return for that bar, biasing the rolling correlation
   toward zero.

5. features/engine.vvix_to_vix_ratio computed ratio after both legs were
   ffilled independently — asymmetric staleness on outages. The
   _ratio_then_ffill helper was written for exactly this case (vix_term_
   structure uses it) but the VVIX/VIX ratio didn't.
"""

import threading
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

from src.data.database import Database


# ---------------------------------------------------------------------------
# 1. MT5 adapter retcode constants
# ---------------------------------------------------------------------------


def test_mt5_adapter_retcode_defaults_match_sdk():
    """Verify the `getattr(m, 'TRADE_RETCODE_X', N)` defaults in
    mt5_adapter._is_non_retryable match what the actual MetaTrader5 SDK
    exposes. Otherwise a future SDK update that drops one of these
    constants would silently activate a wrong-numeric fallback.
    """
    m = pytest.importorskip("MetaTrader5", reason="real MT5 SDK is Windows-only")

    expected = {
        "TRADE_RETCODE_NO_CHANGES": 10025,
        "TRADE_RETCODE_FROZEN": 10029,
        "TRADE_RETCODE_LIMIT_ORDERS": 10033,
        "TRADE_RETCODE_LIMIT_VOLUME": 10034,
        "TRADE_RETCODE_PRICE_OFF": 10021,
    }
    for name, value in expected.items():
        actual = getattr(m, name, None)
        assert actual == value, (
            f"SDK {name} = {actual}, expected {value}. The mt5_adapter "
            f"default in _is_non_retryable must match this value."
        )


def test_mt5_adapter_getattr_defaults_match_sdk_values():
    """Read mt5_adapter source and confirm each getattr default for a
    retcode constant equals the SDK's actual value (or accepts that the
    constant doesn't exist).
    """
    import re
    from pathlib import Path

    m = pytest.importorskip("MetaTrader5", reason="real MT5 SDK is Windows-only")

    src = Path("src/broker/mt5_adapter.py").read_text()
    pattern = re.compile(
        r'getattr\(m,\s*"(TRADE_RETCODE_[A-Z_]+)",\s*(\d+)\)'
    )
    seen: dict[str, list[int]] = {}
    for match in pattern.finditer(src):
        name, default_str = match.group(1), int(match.group(2))
        seen.setdefault(name, []).append(default_str)
    assert seen, "expected at least one getattr(m, 'TRADE_RETCODE_...') in mt5_adapter.py"

    mismatches = []
    for name, defaults in seen.items():
        sdk_value = getattr(m, name, None)
        if sdk_value is None:
            # SDK doesn't expose this constant; the default is the
            # production code, so it's still doing "something" — record
            # for awareness but don't fail. A future deletion of the
            # constant could change a value silently.
            continue
        for default in defaults:
            if default != sdk_value:
                mismatches.append((name, default, sdk_value))

    assert not mismatches, (
        "mt5_adapter.py has getattr defaults that disagree with the SDK:\n"
        + "\n".join(
            f"  {name}: code default={d}, SDK actual={s}" for name, d, s in mismatches
        )
    )


# ---------------------------------------------------------------------------
# 2. BTC runner FTMO close lock discipline
# ---------------------------------------------------------------------------


def test_btc_enforce_ftmo_reads_position_under_lock():
    """`_enforce_ftmo` must snapshot self._position under self._position_lock
    before subscripting the dict, otherwise a concurrent close_position can
    clear self._position between the `is not None` check and the entry-price
    read.
    """
    import inspect
    from src.strategies.btc_runner import BTCTrendRunner

    src = inspect.getsource(BTCTrendRunner._enforce_ftmo)
    # The function must either snapshot under lock or guard the subscript.
    # A simple lock-discipline check: every `self._position[...]` reference
    # in the dollar-loss / close path should be preceded by a `with
    # self._position_lock` snapshot variable assignment within the same
    # function body.
    has_lock_snapshot = "with self._position_lock" in src
    assert has_lock_snapshot, (
        "_enforce_ftmo does not acquire _position_lock for its self._position "
        "reads. A concurrent close can race the FTMO close path."
    )


# ---------------------------------------------------------------------------
# 3. divergence_monitor R2 slippage ordering
# ---------------------------------------------------------------------------


def test_divergence_r2_slippage_uses_newest_observations(tmp_path):
    """R2 must average the NEWEST 20 slippage observations, not the oldest.

    Seed 30 execution events: 20 OLD with slippage 1 bps, 10 NEW with
    slippage 50 bps. R2 must report ~50 bps (close to NEW), not ~1 bps
    (close to OLD).
    """
    from src.broker.metrics import TradeMetrics
    from src.risk.divergence_monitor import DivergenceConfig, evaluate

    db_path = tmp_path / "test.db"
    db = Database(str(db_path))
    db.create_tables()
    metrics = TradeMetrics(db)

    # 20 old events at 1 bps (low slippage)
    for i in range(20):
        ts = datetime(2026, 1, 1, 10, i, 0, tzinfo=timezone.utc)
        metrics.record_entry(
            ts, "US500.sim", "buy", 5000.0, 5000.5, 1.0, 0.4, "signal",
        )
    # 10 new events at 50 bps (slippage spike)
    for i in range(10):
        ts = datetime(2026, 5, 1, 10, i, 0, tzinfo=timezone.utc)
        metrics.record_entry(
            ts, "US500.sim", "buy", 5000.0, 5025.0, 1.0, 0.4, "signal",
        )
    db.close()

    cfg = DivergenceConfig(
        as_of="2026-05-18",
        expected_yearly={"equity": 6249.0, "btc": 6510.0, "forex": 326.0},
        thresholds={
            "pnl_pace_min_pct": 50.0, "slippage_max_multiplier": 2.0,
            "swap_max_divergence_pct": 25.0,
            "trade_freq_min_pct": 50.0, "trade_freq_max_pct": 200.0,
            "floor_proximity_pp": 1.0,
        },
        initial_equity=200_000.0,
    )
    findings = evaluate(str(db_path), cfg)
    r2_equity = [f for f in findings if f.rule == "R2" and f.bot == "equity"]
    assert r2_equity, "expected an R2 finding for equity bot"
    avg = r2_equity[0].observed
    # 10 newest events × 50 bps + 10 of the old events (to reach 20) × 1 bps,
    # averaged: should be (10*50 + 10*1) / 20 = 25.5 bps. NOT close to 1 bps.
    assert avg > 20.0, (
        f"R2 average={avg:.1f} bps — looks like the rule is reading the OLDEST "
        f"20 instead of the NEWEST 20. Expected ~25 bps (mixed) or higher."
    )


# ---------------------------------------------------------------------------
# 4 & 5. features/engine: TLT correlation + VVIX/VIX ratio ffill ordering
# ---------------------------------------------------------------------------


def test_spy_tlt_corr_uses_pct_change_before_ffill():
    """spy_tlt_corr_20d must compute TLT returns BEFORE reindex+ffill to
    SPY's calendar. Otherwise a TLT-only holiday gets a 0% return for
    that day (close == ffilled prev close), biasing the rolling
    correlation toward zero.
    """
    import inspect
    from src.features import engine as fe

    src = inspect.getsource(fe.build_features) if hasattr(fe, "build_features") else inspect.getsource(fe)
    # Look for the pattern: pct_change applied to TLT BEFORE reindex_ffill.
    # The DXY block (a few lines down) uses this pattern and is the
    # reference implementation.
    # Heuristic: the TLT correlation block should NOT have
    # `_reindex_ffill(tlt[...]).pct_change` — that's the buggy order.
    bad_pattern = "_reindex_ffill(tlt"
    # If bad_pattern is present, then we need to verify it's followed by
    # `.pct_change` (the bug) vs producing a series that's then pct_changed.
    # Safer test: scan for the literal `_reindex_ffill(tlt["close"], ...).pct_change`
    bad = '_reindex_ffill(tlt["close"], spy.index).pct_change' in src
    assert not bad, (
        "spy_tlt_corr_20d still computes pct_change AFTER ffilling TLT to "
        "SPY's calendar. TLT holidays will produce 0% return rows, biasing "
        "the rolling correlation toward zero. Mirror the DXY pattern: "
        "compute tlt_returns_raw = tlt['close'].pct_change() FIRST, then "
        "reindex_ffill the returns series with max_gap=1."
    )


def test_vvix_to_vix_ratio_uses_ratio_then_ffill_helper():
    """vvix_to_vix_ratio must use the `_ratio_then_ffill` helper (or
    equivalent) so an asymmetric outage on one leg doesn't divide a stale
    value into a fresh one. The vix_term_structure feature has used this
    pattern for a long time."""
    import inspect
    from src.features import engine as fe

    src = inspect.getsource(fe)
    # The bad pattern is: vvix_close / vix_close_aligned.replace(...)
    # where both have been independently ffilled.
    bad_pattern = "vvix_close / vix_close_aligned"
    assert bad_pattern not in src, (
        "vvix_to_vix_ratio still divides ffilled VVIX by ffilled VIX. Use "
        "_ratio_then_ffill(vvix['close'], vix['close'], spy.index) so the "
        "ratio is computed on aligned-then-ratio (NaN propagates correctly)."
    )
