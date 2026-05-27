"""Tests for the mechanical Fibonacci-retracement primitives.

The whole point of this strategy is that it must be *mechanical* — zero human
judgment — and *look-ahead safe*. A rule backtest that peeks at future bars
will manufacture a fake edge, so the centerpiece here is a prefix-stability
test: the signal at bar i must be identical whether or not future bars exist.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.strategies.btc_trend import backtest_btc_trend
from src.strategies.fib_retracement import (
    atr_pct,
    swing_pivots,
    fib_entry_signals,
    backtest_fib,
    backtest_fib_exit,
)


def _bars(closes, highs=None, lows=None) -> pd.DataFrame:
    """Build an OHLC frame. Defaults high=low=close so pivots key off close."""
    closes = list(closes)
    highs = list(highs) if highs is not None else list(closes)
    lows = list(lows) if lows is not None else list(closes)
    return pd.DataFrame({
        "open": closes,
        "high": highs,
        "low": lows,
        "close": closes,
    })


def test_atr_pct_is_positive_and_nan_warmup():
    bars = _bars([100, 102, 101, 103, 105, 104, 106, 108])
    a = atr_pct(bars["close"], bars["high"], bars["low"], window=3)
    assert a.iloc[:2].isna().all()       # warmup window has no ATR
    assert (a.dropna() >= 0).all()


def test_swing_pivots_flags_clear_peak_and_trough():
    # Trough at idx 3 (96), peak at idx 7 (120), k=2.
    closes = [100, 99, 98, 96, 100, 108, 115, 120, 116, 110, 108]
    is_high, is_low = swing_pivots(pd.Series(closes), pd.Series(closes), k=2)
    assert bool(is_low.iloc[3]) is True
    assert bool(is_high.iloc[7]) is True
    # A non-pivot interior bar is neither.
    assert bool(is_high.iloc[5]) is False
    assert bool(is_low.iloc[5]) is False


def test_swing_pivots_never_flags_unconfirmable_edges():
    # Bars within k of either end can't be confirmed as pivots.
    closes = [120, 100, 90, 95, 100, 105, 130]  # ends look extreme but are unconfirmable
    is_high, is_low = swing_pivots(pd.Series(closes), pd.Series(closes), k=2)
    for j in (0, 1, len(closes) - 2, len(closes) - 1):
        assert bool(is_high.iloc[j]) is False
        assert bool(is_low.iloc[j]) is False


def test_fib_entry_fires_on_0382_pullback_in_uptrend():
    # Warmup uptrend, swing low=103@6, swing high=180@10, pull back to the
    # 0.382 level (150.6) at idx 12 while the fast MA is still above the slow.
    closes = [100, 101, 102, 103, 104, 105, 103, 120, 140, 160, 180, 170, 150]
    bars = _bars(closes)
    sig = fib_entry_signals(
        bars, k=2, ratio=0.382, tol=0.02, fast_window=3, slow_window=6
    )
    assert sig.iloc[12] == 1
    # No premature fire before the swing high is even in (idx 9 is mid-rally).
    assert sig.iloc[9] == 0


def test_fib_entry_suppressed_when_pullback_breaches_swing_low():
    # Same leg, but the pullback closes below the swing low (103) — invalidated.
    closes = [100, 101, 102, 103, 104, 105, 103, 120, 140, 160, 180, 170, 100]
    bars = _bars(closes)
    sig = fib_entry_signals(
        bars, k=2, ratio=0.382, tol=0.02, fast_window=3, slow_window=6
    )
    assert sig.iloc[12] == 0


def test_fib_entry_no_signal_in_downtrend():
    # Monotonic decline: fast MA never exceeds slow MA, so never long.
    closes = list(np.linspace(200, 100, 40))
    bars = _bars(closes)
    sig = fib_entry_signals(
        bars, k=3, ratio=0.618, tol=0.01, fast_window=5, slow_window=20
    )
    assert (sig == 0).all()


def test_fib_entry_is_lookahead_safe():
    """THE critical test: signal[i] must not change when future bars appear.

    Build a varied path (rallies + pullbacks), compute the full-series signal,
    then recompute on every truncated prefix and require the value at the last
    bar of each prefix to match the full-series value at that index.
    """
    rng = np.random.default_rng(7)
    # Trending-up-with-noise then a pullback, enough bars to clear slow MA.
    base = np.concatenate([
        np.linspace(100, 240, 80),
        np.linspace(240, 190, 20),
        np.linspace(190, 300, 40),
    ])
    closes = base + rng.normal(0, 2.0, size=base.size)
    bars = _bars(closes)
    full = fib_entry_signals(
        bars, k=5, ratio=0.618, tol=0.01, fast_window=3, slow_window=50
    )
    # Check the tail region (after warmup) for prefix stability.
    for i in range(60, len(bars)):
        prefix = fib_entry_signals(
            bars.iloc[: i + 1], k=5, ratio=0.618, tol=0.01,
            fast_window=3, slow_window=50,
        )
        assert prefix.iloc[i] == full.iloc[i], f"look-ahead leak at bar {i}"


def test_backtest_no_entries_leaves_equity_flat():
    """No fib signal (pure downtrend) => no trades and equity never moves.

    This guards the core accounting invariant: equity only changes on days a
    position is actually held.
    """
    closes = list(np.linspace(200, 100, 40))
    bars = _bars(closes)
    res = backtest_fib(
        bars, position_size_pct=0.15, k=3, ratio=0.618, tol=0.01,
        fast_window=5, slow_window=20, atr_stop_mult=2.0,
        cost_round_trip_bps=10.0, slippage_bps_per_side=5.0,
        swap_pct_per_day=0.00072,
    )
    assert res["n_trades"] == 0
    assert np.allclose(res["equity_curve"], 1.0)


def test_backtest_takes_one_trade_entering_on_a_fib_signal_bar():
    """A fib pullback fires at idx 12; price then falls into a death-cross /
    stop exit. Exactly one trade, entered on the fib-signal bar (not earlier),
    and every entry coincides with a fib signal == 1."""
    closes = [100, 101, 102, 103, 104, 105, 103, 120, 140, 160, 180,
              170, 150, 145, 140, 135, 130, 125, 120, 118]
    bars = _bars(closes)
    # Small atr_window so the engine's ATR warmup doesn't skip past this short
    # synthetic series (production uses 14).
    kw = dict(k=2, ratio=0.382, tol=0.02, fast_window=3, slow_window=6,
              atr_stop_mult=2.0, atr_window=3)
    sig = fib_entry_signals(bars, k=2, ratio=0.382, tol=0.02,
                            fast_window=3, slow_window=6)
    res = backtest_fib(bars, position_size_pct=0.15,
                       cost_round_trip_bps=10.0, slippage_bps_per_side=5.0,
                       swap_pct_per_day=0.00072, **kw)
    assert res["n_trades"] == 1
    trade = res["trades"][0]
    assert trade["entry_idx"] == 12
    assert trade["exit_idx"] > 12
    assert trade["exit_reason"] in ("death_cross", "stop")
    # Entries must coincide with a fib trigger bar.
    for t in res["trades"]:
        assert sig.iloc[t["entry_idx"]] == 1


def _hump(up=40, down=40, lo=100.0, hi=150.0):
    """A single rise-then-fall path: clean golden cross then death cross."""
    return list(np.linspace(lo, hi, up)) + list(np.linspace(hi, lo, down))[1:]


def test_fib_exit_none_mode_matches_incumbent_exactly():
    """Overlay OFF must reproduce backtest_btc_trend bar-for-bar — this proves
    the exit-overlay engine shares the incumbent's entry + accounting, so any
    later difference is attributable solely to the Fib exit."""
    bars = _bars(_hump())
    common = dict(position_size_pct=0.15, fast_window=3, slow_window=5,
                  atr_stop_mult=2.0, cost_round_trip_bps=10.0,
                  slippage_bps_per_side=5.0, swap_pct_per_day=0.00072)
    inc = backtest_btc_trend(bars, **common)
    ov = backtest_fib_exit(bars, mode="none", **common)
    assert ov["n_trades"] == inc["n_trades"]
    assert ov["cagr"] == pytest.approx(inc["cagr"])
    assert [round(t["pnl_pct"], 9) for t in ov["trades"]] == \
           [round(t["pnl_pct"], 9) for t in inc["trades"]]


def test_fib_extension_take_profit_fires():
    closes = [100, 100, 100, 101, 103, 106, 110, 115, 121, 128, 136]
    bars = _bars(closes)
    res = backtest_fib_exit(
        bars, mode="tp_ext", position_size_pct=0.15, fast_window=2,
        slow_window=3, atr_stop_mult=5.0, atr_window=2, tp_ext=0.618,
        tp_lookback=3, cost_round_trip_bps=10.0, slippage_bps_per_side=5.0,
    )
    assert any(t["exit_reason"] == "fib_tp" for t in res["trades"])


def test_fib_trailing_giveback_fires():
    closes = [100, 100, 100, 101, 110, 120, 130, 125, 118, 110]
    bars = _bars(closes)
    res = backtest_fib_exit(
        bars, mode="trail_giveback", position_size_pct=0.15, fast_window=2,
        slow_window=3, atr_stop_mult=5.0, atr_window=2, giveback=0.382,
        cost_round_trip_bps=10.0, slippage_bps_per_side=5.0,
    )
    assert any(t["exit_reason"] == "fib_trail" for t in res["trades"])


def test_fib_trailing_uses_prior_bar_high_not_current_intrabar():
    """The trailing level on bar i must be set by the max high through i-1, not
    bar i's own high. Otherwise a single wide bar manufactures an exit near its
    own high (an intrabar path-ordering bias that fabricates Sharpe).

    Setup: enter at idx3 (101). idx4 is a wide spike (high 130, low 110). The
    giveback exit must NOT fire on idx4 off idx4's own high; it should fire on
    idx5, using idx4's high as the (now prior-bar) trailing reference.
    """
    closes = [100, 100, 100, 101, 115, 105]
    highs = [100, 100, 100, 101, 130, 108]
    lows = [100, 100, 100, 101, 110, 100]
    bars = _bars(closes, highs, lows)
    res = backtest_fib_exit(
        bars, mode="trail_giveback", position_size_pct=0.15, fast_window=2,
        slow_window=3, atr_stop_mult=10.0, atr_window=2, giveback=0.236,
        cost_round_trip_bps=10.0, slippage_bps_per_side=5.0,
    )
    assert len(res["trades"]) == 1
    assert res["trades"][0]["exit_reason"] == "fib_trail"
    assert res["trades"][0]["exit_idx"] == 5  # NOT 4 (the spike bar)


def test_fib_trailing_on_close_fills_at_close_not_level():
    """Conservative model: when trail_on_close=True the exit confirms on and
    fills at the close, not at the (higher) trailing level."""
    closes = [100, 100, 100, 101, 110, 120, 130, 125, 118, 110]
    bars = _bars(closes)
    res = backtest_fib_exit(
        bars, mode="trail_giveback", position_size_pct=0.15, fast_window=2,
        slow_window=3, atr_stop_mult=5.0, atr_window=2, giveback=0.382,
        trail_on_close=True, cost_round_trip_bps=10.0, slippage_bps_per_side=5.0,
    )
    trail = [t for t in res["trades"] if t["exit_reason"] == "fib_trail"]
    assert trail
    t = trail[0]
    assert t["exit_price"] == pytest.approx(closes[t["exit_idx"]])


def test_fib_exit_lookahead_safe():
    """Closed trades up to bar i must be identical whether computed on the
    prefix or the full series (giveback/TP must not peek ahead)."""
    bars = _bars(_hump(up=30, down=30))
    kw = dict(mode="trail_giveback", position_size_pct=0.15, fast_window=3,
              slow_window=5, atr_stop_mult=2.0, atr_window=5, giveback=0.5)
    full = backtest_fib_exit(bars, **kw)
    cutoff = len(bars) - 5
    closed_full = [(t["entry_idx"], t["exit_idx"]) for t in full["trades"]
                   if t["exit_idx"] <= cutoff]
    prefix = backtest_fib_exit(bars.iloc[: cutoff + 1].reset_index(drop=True), **kw)
    closed_prefix = [(t["entry_idx"], t["exit_idx"]) for t in prefix["trades"]
                     if t["exit_idx"] <= cutoff]
    assert closed_prefix == closed_full
