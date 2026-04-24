from __future__ import annotations

"""Tests for src/execution/engine.py."""

from datetime import datetime, timedelta

import pytest

from src.execution.engine import ExecutionEngine, TradeAction, Position


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _make_engine(**overrides) -> ExecutionEngine:
    config = {
        "execution": {
            "kelly_fraction": 0.10,
            "max_position_pct": 0.10,
            "atr_stop_loss_mult": 1.5,
            "atr_take_profit_mult": 3.0,
            "trailing_stop_pct": 0.015,
            "partial_profit_pct": 0.50,
            "partial_profit_threshold": 0.04,
            "cooldown_bars": 8,
            "cooldown_minutes": 120,
        },
        "model": {"signal_threshold": 0.3},
        "risk": {
            "circuit_breaker_count": 3,
            "circuit_breaker_window_min": 60,
            "kill_switch_pct": 0.06,
            "daily_loss_limit_pct": 0.03,
        },
    }
    for k, v in overrides.items():
        section, key = k.rsplit(".", 1)
        config[section][key] = v
    return ExecutionEngine(config, win_rate=0.55, avg_win=0.02, avg_loss=0.015)


def _bar(engine, bar_idx, signal, *, open_=100.0, high=101.0, low=99.0, close=100.0,
         atr=2.0, timestamp=None, regime=None):
    """Helper to call on_bar with sensible defaults."""
    if timestamp is None:
        timestamp = datetime(2024, 1, 2, 9, 30) + timedelta(minutes=bar_idx * 15)
    return engine.on_bar(bar_idx, timestamp, open_, high, low, close, signal, atr,
                         regime=regime)


# ===========================================================================
# TestEntrySignals
# ===========================================================================

class TestEntrySignals:
    def test_long_entry_on_strong_signal(self):
        engine = _make_engine()
        actions = _bar(engine, 0, signal=0.6)
        assert len(actions) == 1
        a = actions[0]
        assert a.action == "buy"
        assert a.reason == "signal_long"
        assert a.size > 0

    def test_short_entry_on_negative_signal(self):
        engine = _make_engine()
        actions = _bar(engine, 0, signal=-0.6)
        assert len(actions) == 1
        a = actions[0]
        assert a.action == "sell"
        assert a.reason == "signal_short"
        assert a.size > 0

    def test_no_entry_in_flat_zone(self):
        engine = _make_engine()
        actions = _bar(engine, 0, signal=0.1)
        assert actions == []

    def test_no_entry_when_atr_is_zero(self):
        """ATR=0 means stops collapse to entry price (instant exit on next tick).
        The live loop's _daily_atr fail-closed branch returns 0 when no cached
        ATR exists, so the engine MUST refuse entries on ATR<=0."""
        engine = _make_engine()
        actions = _bar(engine, 0, signal=0.6, atr=0.0)
        assert actions == []
        assert engine.position is None

    def test_no_entry_when_atr_is_negative(self):
        engine = _make_engine()
        actions = _bar(engine, 0, signal=0.6, atr=-0.5)
        assert actions == []
        assert engine.position is None


class TestAtrScaledFlatZone:
    """Effective signal threshold widens when current vol exceeds the ref.

    Mirrors the ATR-scaled flat zone from label generation — without this,
    the execution gate uses a fixed threshold while training labels treat
    the FLAT zone as vol-adaptive. In high-vol regimes a signal above the
    static threshold may still land inside the model's dynamic dead zone.
    """

    def test_high_vol_requires_stronger_signal(self):
        engine = _make_engine(**{"model.flat_zone_atr_ref_pct": 0.01})
        # atr/close = 4/100 = 0.04 — 4x the reference.
        # Effective threshold = 0.3 * 4 = 1.2; signal 0.6 should not enter.
        actions = _bar(engine, 0, signal=0.6, atr=4.0, close=100.0,
                       high=104.0, low=96.0)
        assert actions == []
        assert engine.position is None

    def test_high_vol_still_allows_very_strong_signal(self):
        engine = _make_engine(**{"model.flat_zone_atr_ref_pct": 0.01})
        # atr/close = 2/100 = 0.02 — 2x the reference, threshold widens to 0.6.
        # signal 0.9 > 0.6 should enter.
        actions = _bar(engine, 0, signal=0.9, atr=2.0, close=100.0,
                       high=102.0, low=98.0)
        assert len(actions) == 1 and actions[0].action == "buy"

    def test_low_vol_does_not_loosen_threshold(self):
        """Scale is floored at 1.0 — low-vol regimes use the base threshold."""
        engine = _make_engine(**{"model.flat_zone_atr_ref_pct": 0.02})
        # atr/close = 0.5/100 = 0.005 — 0.25x ref; scale floored at 1.0.
        # signal 0.2 < base threshold 0.3 → no entry (no loosening).
        actions = _bar(engine, 0, signal=0.2, atr=0.5, close=100.0,
                       high=100.5, low=99.5)
        assert actions == []

    def test_null_ref_disables_scaling(self):
        engine = _make_engine(**{"model.flat_zone_atr_ref_pct": None})
        # High-vol regime but scaling disabled — base threshold applies.
        actions = _bar(engine, 0, signal=0.6, atr=4.0, close=100.0,
                       high=104.0, low=96.0)
        assert len(actions) == 1 and actions[0].action == "buy"

    def test_max_scale_cap_prevents_lockout(self):
        """A hard cap on the vol-scaled multiplier keeps the bot trade-able in
        stress regimes. Without a cap, ATR% = 5x ref → threshold = 1.5, which
        is unreachable since |signal| ≤ 1.0 — bot stops trading entirely.
        """
        engine = _make_engine(**{
            "model.flat_zone_atr_ref_pct": 0.01,
            "model.flat_zone_atr_max_scale": 2.0,
        })
        # atr/close = 5/100 = 0.05 — would be 5x without cap. Capped at 2x →
        # effective threshold = 0.3 * 2 = 0.6. Signal 0.7 clears the cap.
        actions = _bar(engine, 0, signal=0.7, atr=5.0, close=100.0,
                       high=105.0, low=95.0)
        assert len(actions) == 1 and actions[0].action == "buy"


class TestRegimeGating:
    """The regime filter blocks entries in stress regimes while leaving exits
    unaffected. Without this, a crisis-regime entry inherits all the feature
    correlations the model learned in calm regimes — and pays for them."""

    def test_crisis_regime_blocks_entry(self):
        engine = _make_engine()
        actions = _bar(engine, 0, signal=0.6, regime="crisis")
        assert actions == []
        assert engine.position is None

    def test_trend_regime_allows_entry(self):
        engine = _make_engine()
        actions = _bar(engine, 0, signal=0.6, regime="trend_up")
        assert len(actions) == 1
        assert actions[0].action == "buy"

    def test_none_regime_preserves_legacy_behaviour(self):
        """Callers that don't supply a regime (older configs, tests without
        VIX/SMA context) must not get gated — gate only fires on positive match."""
        engine = _make_engine()
        actions = _bar(engine, 0, signal=0.6, regime=None)
        assert len(actions) == 1
        assert actions[0].action == "buy"

    def test_custom_block_list(self):
        engine = _make_engine(**{"execution.regime_blocks": ["chop"]})
        actions = _bar(engine, 0, signal=0.6, regime="chop")
        assert actions == []
        actions2 = _bar(engine, 0, signal=0.6, regime="trend_up")
        assert len(actions2) == 1

    def test_empty_block_list_disables_filter(self):
        engine = _make_engine(**{"execution.regime_blocks": []})
        actions = _bar(engine, 0, signal=0.6, regime="crisis")
        assert len(actions) == 1

    def test_regime_does_not_block_exits(self):
        """A long in a stress regime must still exit on signal reversal or stop.
        Entry block + exit block would strand a losing position through the spike."""
        engine = _make_engine()
        t0 = datetime(2024, 1, 2, 9, 30)
        # Enter in calm regime
        engine.on_bar(0, t0, 100.0, 101.0, 99.0, 100.0, 0.6, 2.0, regime="trend_up")
        assert engine.position is not None

        # Regime flips to crisis; signal reverses — exit must fire.
        t1 = t0 + timedelta(minutes=15)
        actions = engine.on_bar(1, t1, 100.0, 101.0, 99.0, 100.0, -0.5, 2.0,
                                 regime="crisis")
        close_actions = [a for a in actions if a.action == "close"]
        assert len(close_actions) == 1
        assert engine.position is None


# ===========================================================================
# TestCooldown
# ===========================================================================

class TestCooldown:
    def test_cooldown_blocks_immediate_reentry(self):
        engine = _make_engine()
        t0 = datetime(2024, 1, 2, 9, 30)

        # Enter long at bar 0
        engine.on_bar(0, t0, 100.0, 101.0, 99.0, 100.0, 0.6, 2.0)
        assert engine.position is not None

        # Close via reversal at bar 1 (15 min later)
        t1 = t0 + timedelta(minutes=15)
        engine.on_bar(1, t1, 100.0, 101.0, 99.0, 100.0, -0.5, 2.0)
        assert engine.position is None

        # Try to re-enter at bar 2 (30 min total) — both cooldown_bars=8 and cooldown_minutes=120 block
        t2 = t0 + timedelta(minutes=30)
        actions = engine.on_bar(2, t2, 100.0, 101.0, 99.0, 100.0, 0.6, 2.0)
        buy_actions = [a for a in actions if a.action == "buy"]
        assert buy_actions == []

    def test_cooldown_allows_after_elapsed(self):
        engine = _make_engine()
        t0 = datetime(2024, 1, 2, 9, 30)

        # Enter at bar 0
        engine.on_bar(0, t0, 100.0, 101.0, 99.0, 100.0, 0.6, 2.0)

        # Close at bar 1
        t1 = t0 + timedelta(minutes=15)
        engine.on_bar(1, t1, 100.0, 101.0, 99.0, 100.0, -0.5, 2.0)
        assert engine.position is None

        # Re-enter at bar 10 (150 min) — both cooldowns elapsed
        t10 = t0 + timedelta(minutes=150)
        actions = engine.on_bar(10, t10, 100.0, 101.0, 99.0, 100.0, 0.6, 2.0)
        buy_actions = [a for a in actions if a.action == "buy"]
        assert len(buy_actions) == 1


# ===========================================================================
# TestExits
# ===========================================================================

class TestExits:
    def test_signal_reversal_exit(self):
        engine = _make_engine()
        t0 = datetime(2024, 1, 2, 9, 30)

        # Enter long
        engine.on_bar(0, t0, 100.0, 101.0, 99.0, 100.0, 0.6, 2.0)
        assert engine.position is not None

        # Negative signal → close with reason "signal_reversal"
        t1 = t0 + timedelta(minutes=15)
        actions = engine.on_bar(1, t1, 100.0, 101.0, 99.0, 100.0, -0.5, 2.0)
        close_actions = [a for a in actions if a.action == "close"]
        assert len(close_actions) == 1
        assert close_actions[0].reason == "signal_reversal"
        assert engine.position is None

    def test_stop_loss_exit(self):
        # ATR=2, SL_mult=1.5 → stop at entry - 3 = 97. Price drops to low=96.
        engine = _make_engine()
        t0 = datetime(2024, 1, 2, 9, 30)

        # Enter long at close=100
        engine.on_bar(0, t0, 100.0, 101.0, 99.0, 100.0, 0.6, 2.0)
        assert engine.position is not None

        # Price drops below stop
        t1 = t0 + timedelta(minutes=15)
        actions = engine.on_bar(1, t1, 97.0, 98.0, 96.0, 96.5, 0.1, 2.0)
        close_actions = [a for a in actions if a.action == "close"]
        assert len(close_actions) == 1
        assert close_actions[0].reason == "stop_loss"
        assert engine.position is None

    def test_no_double_position(self):
        engine = _make_engine()
        t0 = datetime(2024, 1, 2, 9, 30)

        # Enter long
        engine.on_bar(0, t0, 100.0, 101.0, 99.0, 100.0, 0.6, 2.0)
        assert engine.position is not None

        # Strong signal again — should not open a second position
        t1 = t0 + timedelta(minutes=15)
        actions = engine.on_bar(1, t1, 100.0, 101.0, 99.0, 100.0, 0.8, 2.0)
        buy_actions = [a for a in actions if a.action == "buy"]
        assert buy_actions == []

    def test_stop_wins_over_signal_reversal_on_same_bar(self):
        """When SL is hit intrabar AND signal reverses on the same bar, the
        stop must win — exit at the stop price, not the bar close. Otherwise
        backtest risk accounting drifts from live reality."""
        engine = _make_engine()
        t0 = datetime(2024, 1, 2, 9, 30)

        # Enter long at 100. ATR=2, SL_mult=1.5 → stop at 97.
        engine.on_bar(0, t0, 100.0, 101.0, 99.0, 100.0, 0.6, 2.0)
        assert engine.position is not None

        # Bar gaps down through stop (low=96) AND signal has reversed below
        # -signal_threshold. Stop must fire at 97, not close at 96.5.
        t1 = t0 + timedelta(minutes=15)
        actions = engine.on_bar(1, t1, 97.0, 98.0, 96.0, 96.5, -0.5, 2.0)
        close_actions = [a for a in actions if a.action == "close"]
        assert len(close_actions) == 1
        assert close_actions[0].reason == "stop_loss"
        assert close_actions[0].price == 97.0
        assert engine.position is None


# ===========================================================================
# TestTradeLog
# ===========================================================================

class TestTradeLog:
    def test_completed_trades_recorded(self):
        engine = _make_engine()
        t0 = datetime(2024, 1, 2, 9, 30)

        # Enter long at 100
        engine.on_bar(0, t0, 100.0, 101.0, 99.0, 100.0, 0.6, 2.0)

        # Close via reversal at bar 1. Bar range stays inside the SL/TP/trailing
        # envelope (gain < 2×trailing_stop_pct so trailing never activates; low
        # well above SL=97) so the exit fires cleanly on signal reversal.
        t1 = t0 + timedelta(minutes=15)
        engine.on_bar(1, t1, 100.0, 100.5, 99.5, 100.2, -0.5, 2.0)

        assert len(engine.trade_log) == 1
        log = engine.trade_log[0]
        assert log["entry_price"] == 100.0
        assert "exit_price" in log
        assert "pnl" in log
        assert "exit_reason" in log
        assert log["exit_reason"] == "signal_reversal"
        # pnl for long: (exit - entry) / entry
        expected_pnl = (log["exit_price"] - 100.0) / 100.0
        assert abs(log["pnl"] - expected_pnl) < 1e-9
