from __future__ import annotations

import pytest
from src.execution.stops import StopResult, StopState, check_stops


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_state(
    side: str = "long",
    entry_price: float = 100.0,
    atr: float = 2.0,
    atr_stop_loss_mult: float = 1.5,
    atr_take_profit_mult: float = 3.0,
    trailing_stop_pct: float = 0.03,
    partial_profit_pct: float = 0.50,
    partial_profit_threshold: float = 0.04,
    time_stop_bars: int = 20,
    entry_bar: int = 0,
) -> StopState:
    return StopState.from_entry(
        side=side,
        entry_price=entry_price,
        atr=atr,
        atr_stop_loss_mult=atr_stop_loss_mult,
        atr_take_profit_mult=atr_take_profit_mult,
        trailing_stop_pct=trailing_stop_pct,
        partial_profit_pct=partial_profit_pct,
        partial_profit_threshold=partial_profit_threshold,
        time_stop_bars=time_stop_bars,
        entry_bar=entry_bar,
    )


# ---------------------------------------------------------------------------
# TestStopLoss
# ---------------------------------------------------------------------------

class TestStopLoss:
    def test_long_stop_loss_triggers(self):
        # entry=100, atr=2, mult=1.5 → SL at 97. low=96 triggers it.
        state = _make_state(side="long", entry_price=100.0, atr=2.0, atr_stop_loss_mult=1.5)
        result = check_stops(state, bar_idx=1, high=98.0, low=96.0, close=97.5)
        assert result is not None
        assert result.reason == "stop_loss"
        assert result.exit_price == pytest.approx(97.0)
        assert result.close_fraction == pytest.approx(1.0)

    def test_long_stop_loss_not_triggered(self):
        # low=99 doesn't trigger SL at 97
        state = _make_state(side="long", entry_price=100.0, atr=2.0, atr_stop_loss_mult=1.5)
        result = check_stops(state, bar_idx=1, high=101.0, low=99.0, close=100.5)
        assert result is None

    def test_long_gap_through_stop_fills_at_open_not_stop(self):
        # entry=100, SL=97. Bar opens at 94 (gaps through SL), low=93.
        # Fair backtest fill = 94 (the open), not 97.
        state = _make_state(side="long", entry_price=100.0, atr=2.0, atr_stop_loss_mult=1.5)
        result = check_stops(
            state, bar_idx=1, high=95.0, low=93.0, close=94.5, open_=94.0,
        )
        assert result is not None
        assert result.reason == "stop_loss"
        assert result.exit_price == pytest.approx(94.0)

    def test_long_non_gap_fills_at_stop_price(self):
        # Bar opens above stop (99), then trades down to 96 — old behaviour:
        # fill at the stop level 97, not at low.
        state = _make_state(side="long", entry_price=100.0, atr=2.0, atr_stop_loss_mult=1.5)
        result = check_stops(
            state, bar_idx=1, high=99.5, low=96.0, close=96.5, open_=99.0,
        )
        assert result is not None
        assert result.reason == "stop_loss"
        assert result.exit_price == pytest.approx(97.0)

    def test_short_gap_through_stop_fills_at_open_not_stop(self):
        # entry=100, SL=103 for short. Open gaps up to 105 above stop.
        state = _make_state(side="short", entry_price=100.0, atr=2.0, atr_stop_loss_mult=1.5)
        result = check_stops(
            state, bar_idx=1, high=106.0, low=104.5, close=105.5, open_=105.0,
        )
        assert result is not None
        assert result.reason == "stop_loss"
        assert result.exit_price == pytest.approx(105.0)

    def test_short_stop_loss_triggers(self):
        # entry=100, atr=2, mult=1.5 → SL at 103. high=104 triggers it.
        state = _make_state(side="short", entry_price=100.0, atr=2.0, atr_stop_loss_mult=1.5)
        result = check_stops(state, bar_idx=1, high=104.0, low=100.5, close=101.0)
        assert result is not None
        assert result.reason == "stop_loss"
        assert result.exit_price == pytest.approx(103.0)
        assert result.close_fraction == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# TestTakeProfit
# ---------------------------------------------------------------------------

class TestTakeProfit:
    def test_long_take_profit_triggers(self):
        # entry=100, atr=2, tp_mult=3.0 → TP at 106. high=107 triggers it.
        state = _make_state(side="long", entry_price=100.0, atr=2.0, atr_take_profit_mult=3.0)
        result = check_stops(state, bar_idx=1, high=107.0, low=101.0, close=106.5)
        assert result is not None
        assert result.reason == "take_profit"
        assert result.exit_price == pytest.approx(106.0)
        assert result.close_fraction == pytest.approx(1.0)

    def test_short_take_profit_triggers(self):
        # entry=100, atr=2, tp_mult=3.0 → TP at 94. low=93 triggers it.
        state = _make_state(side="short", entry_price=100.0, atr=2.0, atr_take_profit_mult=3.0)
        result = check_stops(state, bar_idx=1, high=99.0, low=93.0, close=95.0)
        assert result is not None
        assert result.reason == "take_profit"
        assert result.exit_price == pytest.approx(94.0)
        assert result.close_fraction == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# TestTrailingStop
# ---------------------------------------------------------------------------

class TestTrailingStop:
    def test_trailing_activates_and_triggers(self):
        # Use high TP (10.0) and partial threshold (0.10) so they don't interfere.
        # trailing_stop_pct=0.03, activation at gain >= 0.06 (pct*2)
        # entry=100, trail activates when high reaches >=106
        # Bar 1: high=104.5 → gain = 4.5% >= 3%*2=6%? No, 4.5% < 6%. Need high >= 106.
        # Let's set entry=100, trailing_stop_pct=0.02 → activates at 4% gain (high>=104)
        state = StopState.from_entry(
            side="long",
            entry_price=100.0,
            atr=2.0,
            atr_stop_loss_mult=100.0,   # SL way below — won't trigger
            atr_take_profit_mult=100.0,  # TP way above — won't trigger
            trailing_stop_pct=0.02,
            partial_profit_pct=0.50,
            partial_profit_threshold=0.10,  # partial needs 10% gain — won't trigger
            time_stop_bars=100,
            entry_bar=0,
        )
        # Bar 1: high=104.5 → gain_pct from high = (104.5-100)/100 = 4.5% >= 4% → activates trail
        # trail price = 104.5 * (1 - 0.02) = 102.41
        result1 = check_stops(state, bar_idx=1, high=104.5, low=103.0, close=104.0)
        assert result1 is None  # activates but doesn't trigger yet
        assert state.trailing_active is True

        # Bar 2: low drops below trail level (102.41) → triggers
        result2 = check_stops(state, bar_idx=2, high=104.0, low=101.5, close=102.0)
        assert result2 is not None
        assert result2.reason == "trailing_stop"
        assert result2.close_fraction == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# TestPartialProfit
# ---------------------------------------------------------------------------

class TestPartialProfit:
    def test_partial_triggers_at_threshold(self):
        # entry=100, threshold=0.04 → at close=104.2, partial fires with close_fraction=0.50
        state = _make_state(
            side="long",
            entry_price=100.0,
            atr=2.0,
            atr_stop_loss_mult=100.0,   # won't trigger
            atr_take_profit_mult=100.0,  # won't trigger
            trailing_stop_pct=0.50,     # activation requires 100% gain — won't trigger
            partial_profit_pct=0.50,
            partial_profit_threshold=0.04,
            time_stop_bars=100,
        )
        result = check_stops(state, bar_idx=1, high=104.5, low=104.0, close=104.2)
        assert result is not None
        assert result.reason == "partial_profit"
        assert result.close_fraction == pytest.approx(0.50)

    def test_partial_triggers_on_intrabar_high_even_when_close_below(self):
        # Long entry=100, threshold=4%. Bar prints high=104.5 (above threshold)
        # but retraces to close=103. Partial should still fire at 104.
        state = _make_state(
            side="long",
            entry_price=100.0,
            atr=2.0,
            atr_stop_loss_mult=100.0,
            atr_take_profit_mult=100.0,
            trailing_stop_pct=0.50,
            partial_profit_pct=0.50,
            partial_profit_threshold=0.04,
            time_stop_bars=100,
        )
        result = check_stops(state, bar_idx=1, high=104.5, low=100.0, close=103.0)
        assert result is not None
        assert result.reason == "partial_profit"
        assert result.exit_price == pytest.approx(104.0)

    def test_partial_triggers_on_intrabar_low_for_short(self):
        # Short entry=100, threshold=4%. Bar prints low=95.5 (profit >4%), close=97.
        state = _make_state(
            side="short",
            entry_price=100.0,
            atr=2.0,
            atr_stop_loss_mult=100.0,
            atr_take_profit_mult=100.0,
            trailing_stop_pct=0.50,
            partial_profit_pct=0.50,
            partial_profit_threshold=0.04,
            time_stop_bars=100,
        )
        result = check_stops(state, bar_idx=1, high=100.0, low=95.5, close=97.0)
        assert result is not None
        assert result.reason == "partial_profit"
        assert result.exit_price == pytest.approx(96.0)

    def test_partial_does_not_trigger_when_high_below_threshold(self):
        # entry=100, threshold=4%. Bar high=103.5 (only 3.5% gain) → no trigger.
        state = _make_state(
            side="long",
            entry_price=100.0,
            atr=2.0,
            atr_stop_loss_mult=100.0,
            atr_take_profit_mult=100.0,
            trailing_stop_pct=0.50,
            partial_profit_pct=0.50,
            partial_profit_threshold=0.04,
            time_stop_bars=100,
        )
        result = check_stops(state, bar_idx=1, high=103.5, low=101.0, close=103.0)
        assert result is None

    def test_partial_re_anchors_stop_loss_to_breakeven_long(self):
        """After partial profit on a long, stop_loss_price moves to entry_price (breakeven).

        Verifies that (a) the SL is now at entry after partial fires and
        (b) a subsequent bar that falls back to just above entry does NOT
        trigger the old (lower) stop loss.
        """
        entry = 100.0
        state = _make_state(
            side="long",
            entry_price=entry,
            atr=2.0,
            atr_stop_loss_mult=1.5,        # original SL = 97.0
            atr_take_profit_mult=100.0,
            trailing_stop_pct=0.50,
            partial_profit_pct=0.50,
            partial_profit_threshold=0.04,  # fires at 104.0
            time_stop_bars=100,
        )
        # Confirm original SL is below entry.
        assert state.stop_loss_price == pytest.approx(97.0)

        # Trigger partial profit.
        result = check_stops(state, bar_idx=1, high=104.5, low=104.0, close=104.2)
        assert result is not None
        assert result.reason == "partial_profit"

        # SL must now be at breakeven (entry price), not the original 97.
        assert state.stop_loss_price == pytest.approx(entry)

        # A subsequent bar that dips to 100.5 (above new SL=100) must NOT close.
        result2 = check_stops(state, bar_idx=2, high=104.0, low=100.5, close=102.0)
        assert result2 is None

        # A bar that dips to 99.5 (below new SL=100) MUST close.
        result3 = check_stops(state, bar_idx=3, high=101.0, low=99.5, close=100.5)
        assert result3 is not None
        assert result3.reason == "stop_loss"

    def test_partial_re_anchors_stop_loss_to_breakeven_short(self):
        """Same breakeven re-anchor logic for the short side."""
        entry = 100.0
        state = _make_state(
            side="short",
            entry_price=entry,
            atr=2.0,
            atr_stop_loss_mult=1.5,        # original SL = 103.0
            atr_take_profit_mult=100.0,
            trailing_stop_pct=0.50,
            partial_profit_pct=0.50,
            partial_profit_threshold=0.04,  # fires at 96.0
            time_stop_bars=100,
        )
        assert state.stop_loss_price == pytest.approx(103.0)

        result = check_stops(state, bar_idx=1, high=100.0, low=95.5, close=97.0)
        assert result is not None
        assert result.reason == "partial_profit"

        # SL re-anchored to breakeven (entry).
        assert state.stop_loss_price == pytest.approx(entry)

        # Bar that rises to 100.3 (below new SL=100) must NOT close.
        result2 = check_stops(state, bar_idx=2, high=99.5, low=96.0, close=97.5)
        assert result2 is None

        # Bar that rises to 100.5 (above new SL=100) MUST close.
        result3 = check_stops(state, bar_idx=3, high=100.5, low=97.0, close=99.0)
        assert result3 is not None
        assert result3.reason == "stop_loss"

    def test_partial_lifts_sl_to_trail_when_trail_active_long(self):
        """When trail is already active at partial-fire time, SL must lift to
        max(entry, trail_price). Without this, a same-bar retrace exits at
        entry rather than at the higher trail level (silent profit leakage)."""
        # trail_pct=0.015 -> activates at 3% gain; partial fires at 4%.
        state = _make_state(
            side="long",
            entry_price=100.0,
            atr=2.0,
            atr_stop_loss_mult=100.0,
            atr_take_profit_mult=100.0,
            trailing_stop_pct=0.015,
            partial_profit_pct=0.50,
            partial_profit_threshold=0.04,
            time_stop_bars=100,
        )
        # Bar that fires partial. Trail activates same bar at 104*0.985=102.44.
        # low=103.0 stays above trail to avoid same-bar trail exit, so partial
        # fires as the explicit check we're testing.
        result = check_stops(state, bar_idx=1, high=104.5, low=103.0, close=104.0)
        assert result is not None
        assert result.reason == "partial_profit"
        # Trail at 104.5 * 0.985 = 102.9325. SL floor = max(100, 102.93) = 102.93.
        assert state.stop_loss_price == pytest.approx(104.5 * 0.985, rel=1e-3)
        assert state.stop_loss_price > 100.0

    def test_partial_then_trail_ratchets_sl_up_long(self):
        """On subsequent bars after partial, when trail tightens above SL,
        SL must ratchet up. Otherwise SL stays stuck at the partial-time level
        and same-bar retraces lose the tightening trail provides."""
        state = _make_state(
            side="long",
            entry_price=100.0,
            atr=2.0,
            atr_stop_loss_mult=100.0,
            atr_take_profit_mult=100.0,
            trailing_stop_pct=0.015,
            partial_profit_pct=0.50,
            partial_profit_threshold=0.04,
            time_stop_bars=100,
        )
        # Bar 1: partial fires at high=104.5. SL lifts to trail (102.9325).
        r1 = check_stops(state, bar_idx=1, high=104.5, low=103.0, close=104.0)
        assert r1.reason == "partial_profit"
        sl_after_partial = state.stop_loss_price

        # Bar 2: price climbs further to 108. The trail uses PRIOR high (104.5)
        # this bar — same trail price as bar 1 — so no SL change yet.
        r2 = check_stops(state, bar_idx=2, high=108.0, low=107.0, close=107.5)
        assert r2 is None

        # Bar 3: trail now references the prior-bar high of 108, tightening to
        # 108 * 0.985 = 106.38. SL must ratchet up to this level — without
        # the ratchet, SL would stay at 102.93 and a same-bar retrace through
        # both levels would exit at 102.93 instead of the better 106.38.
        r3 = check_stops(state, bar_idx=3, high=108.5, low=107.5, close=108.0)
        assert r3 is None
        assert state.stop_loss_price == pytest.approx(108.0 * 0.985, rel=1e-3)
        assert state.stop_loss_price > sl_after_partial

    def test_partial_does_not_lift_sl_when_trail_inactive(self):
        """When trail has not activated by partial-fire time, SL re-anchors to
        entry (the documented break-even floor) — preserves original
        behaviour."""
        # trail_pct=0.50 -> activates at 100% gain (never).
        state = _make_state(
            side="long",
            entry_price=100.0,
            atr=2.0,
            atr_stop_loss_mult=100.0,
            atr_take_profit_mult=100.0,
            trailing_stop_pct=0.50,
            partial_profit_pct=0.50,
            partial_profit_threshold=0.04,
            time_stop_bars=100,
        )
        result = check_stops(state, bar_idx=1, high=104.5, low=104.0, close=104.2)
        assert result.reason == "partial_profit"
        assert state.stop_loss_price == pytest.approx(100.0)  # entry, not above

    def test_partial_only_fires_once(self):
        # After first partial, same price shouldn't fire again.
        state = _make_state(
            side="long",
            entry_price=100.0,
            atr=2.0,
            atr_stop_loss_mult=100.0,
            atr_take_profit_mult=100.0,
            trailing_stop_pct=0.50,
            partial_profit_pct=0.50,
            partial_profit_threshold=0.04,
            time_stop_bars=100,
        )
        result1 = check_stops(state, bar_idx=1, high=104.5, low=104.0, close=104.2)
        assert result1 is not None
        assert result1.reason == "partial_profit"

        result2 = check_stops(state, bar_idx=2, high=105.0, low=104.0, close=104.5)
        assert result2 is None


# ---------------------------------------------------------------------------
# TestTimeStop
# ---------------------------------------------------------------------------

class TestTimeStop:
    def test_time_stop_at_max_bars(self):
        # entry_bar=0, time_stop_bars=20, bar_idx=20 → triggers.
        state = _make_state(
            side="long",
            entry_price=100.0,
            atr=2.0,
            atr_stop_loss_mult=100.0,
            atr_take_profit_mult=100.0,
            trailing_stop_pct=0.50,
            partial_profit_pct=0.50,
            partial_profit_threshold=0.50,  # won't trigger
            time_stop_bars=20,
            entry_bar=0,
        )
        result = check_stops(state, bar_idx=20, high=100.5, low=99.5, close=100.2)
        assert result is not None
        assert result.reason == "time_stop"
        assert result.exit_price == pytest.approx(100.2)
        assert result.close_fraction == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# TestStopPriority
# ---------------------------------------------------------------------------

class TestStopPriority:
    def test_stop_loss_beats_time_stop(self):
        # Both SL and time stop on same bar → SL wins.
        state = _make_state(
            side="long",
            entry_price=100.0,
            atr=2.0,
            atr_stop_loss_mult=1.5,   # SL at 97
            atr_take_profit_mult=100.0,
            trailing_stop_pct=0.50,
            partial_profit_pct=0.50,
            partial_profit_threshold=0.50,
            time_stop_bars=20,
            entry_bar=0,
        )
        # bar_idx=20 triggers time stop; low=96 triggers SL → SL should win
        result = check_stops(state, bar_idx=20, high=98.0, low=96.0, close=97.5)
        assert result is not None
        assert result.reason == "stop_loss"
        assert result.exit_price == pytest.approx(97.0)


class TestDailyBarConservativeOrdering:
    """Daily-bar backtests can't see whether the trailing stop activated
    before or after the bar's low. The conservative assumption is "no" —
    don't grant a same-bar trailing exit because intraday it might never
    have been triggered. Without this gate, daily backtest Sharpe is
    overstated relative to live 15-min execution."""

    def test_intraday_mode_allows_same_bar_activation_and_fire(self):
        """Default behavior (intraday) preserved: trail can activate AND fire
        in one bar — a 15-min bar reasonably approximates the price path."""
        state = _make_state(
            side="long",
            entry_price=100.0,
            atr=2.0,
            atr_stop_loss_mult=100.0,
            atr_take_profit_mult=100.0,
            trailing_stop_pct=0.02,
            partial_profit_pct=0.50,
            partial_profit_threshold=0.50,
            time_stop_bars=100,
        )
        # high=104.5 activates (gain=4.5% >= 4%); trail=104.5*0.98=102.41
        # low=101.5 < 102.41 → trailing fires same bar
        result = check_stops(state, bar_idx=1, high=104.5, low=101.5, close=102.0)
        assert result is not None
        assert result.reason == "trailing_stop"

    def test_daily_bar_mode_blocks_same_bar_activation_and_fire(self):
        """Daily mode: even if low would trigger trail post-activation, defer
        the fire to the next bar. Intraday the high might come AFTER the low,
        in which case the trail never triggers."""
        state = _make_state(
            side="long",
            entry_price=100.0,
            atr=2.0,
            atr_stop_loss_mult=100.0,
            atr_take_profit_mult=100.0,
            trailing_stop_pct=0.02,
            partial_profit_pct=0.50,
            partial_profit_threshold=0.50,
            time_stop_bars=100,
        )
        result = check_stops(
            state, bar_idx=1, high=104.5, low=101.5, close=102.0,
            daily_bar_mode=True,
        )
        # Trail activates but does NOT fire this bar
        assert result is None
        assert state.trailing_active is True

        # Next bar still under trail price → fires now
        result2 = check_stops(
            state, bar_idx=2, high=103.0, low=101.0, close=101.5,
            daily_bar_mode=True,
        )
        assert result2 is not None
        assert result2.reason == "trailing_stop"

    def test_daily_bar_mode_short_blocks_same_bar_activation_and_fire(self):
        state = _make_state(
            side="short",
            entry_price=100.0,
            atr=2.0,
            atr_stop_loss_mult=100.0,
            atr_take_profit_mult=100.0,
            trailing_stop_pct=0.02,
            partial_profit_pct=0.50,
            partial_profit_threshold=0.50,
            time_stop_bars=100,
        )
        # low=95.5 → gain=(100-95.5)/100 = 4.5% >= 4% activation
        # trail = 95.5 * 1.02 = 97.41; high=98.5 > 97.41 → would fire
        result = check_stops(
            state, bar_idx=1, high=98.5, low=95.5, close=98.0,
            daily_bar_mode=True,
        )
        assert result is None
        assert state.trailing_active is True

    def test_daily_bar_mode_already_active_still_fires(self):
        """If the trail was already active from a prior bar, today's exit fires
        normally — the deferral only protects the activation bar itself."""
        state = _make_state(
            side="long",
            entry_price=100.0,
            atr=2.0,
            atr_stop_loss_mult=100.0,
            atr_take_profit_mult=100.0,
            trailing_stop_pct=0.02,
            partial_profit_pct=0.50,
            partial_profit_threshold=0.50,
            time_stop_bars=100,
        )
        # Activate on bar 1 in daily mode (defer fire)
        check_stops(state, bar_idx=1, high=104.5, low=104.0, close=104.0,
                    daily_bar_mode=True)
        assert state.trailing_active is True
        # Bar 2 in daily mode: trail price = 104.5*0.98 = 102.41; low=102 fires
        result = check_stops(state, bar_idx=2, high=104.0, low=102.0, close=102.5,
                             daily_bar_mode=True)
        assert result is not None
        assert result.reason == "trailing_stop"
