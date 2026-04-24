from __future__ import annotations

"""Tests for startup-time helpers in src/broker/main.py."""

from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from src.broker.adapter import BrokerPosition
from src.broker.main import is_daily_state_stale, reconcile_startup
from src.execution.engine import Position
from src.execution.stops import StopState

ET = ZoneInfo("US/Eastern")


def _make_stop_state(side: str, entry_price: float) -> StopState:
    return StopState.from_entry(
        side=side,
        entry_price=entry_price,
        atr=2.0,
        atr_stop_loss_mult=1.5,
        atr_take_profit_mult=3.0,
        trailing_stop_pct=0.015,
        partial_profit_pct=0.5,
        partial_profit_threshold=0.04,
        time_stop_bars=20,
        entry_bar=0,
    )


def _make_saved_pos(
    side: str = "long",
    entry_price: float = 470.0,
    size: float = 0.08,
    qty: int = 0,
) -> Position:
    return Position(
        side=side,
        entry_price=entry_price,
        entry_bar=0,
        entry_time=datetime(2026, 4, 16, 10, 30, tzinfo=ZoneInfo("US/Eastern")),
        size=size,
        qty=qty,
        stop_state=_make_stop_state(side, entry_price),
    )


def _make_broker_pos(
    side: str = "long",
    qty: int = 17,
    avg_entry_price: float = 470.0,
) -> BrokerPosition:
    return BrokerPosition(
        symbol="SPY",
        qty=qty,
        side=side,
        avg_entry_price=avg_entry_price,
        current_price=avg_entry_price,
        unrealized_pnl=0.0,
    )


class TestReconcileStartup:
    def test_both_flat_is_ok(self):
        status, _ = reconcile_startup(saved_pos=None, broker_pos=None)
        assert status == "ok"

    def test_broker_has_position_db_flat_halts(self):
        status, msg = reconcile_startup(
            saved_pos=None, broker_pos=_make_broker_pos(),
        )
        assert status == "halt"
        assert "Broker holds" in msg

    def test_db_has_position_broker_flat_clears_db(self):
        status, _ = reconcile_startup(
            saved_pos=_make_saved_pos(), broker_pos=None,
        )
        assert status == "clear_db"

    def test_matching_side_price_qty_is_ok(self):
        # size=0.08 * equity=100_000 / entry=470 = 17.02 shares → broker qty=17
        status, msg = reconcile_startup(
            saved_pos=_make_saved_pos(side="long", entry_price=470.0, size=0.08),
            broker_pos=_make_broker_pos(side="long", qty=17, avg_entry_price=470.0),
            sizing_equity=100_000.0,
        )
        assert status == "ok"

    def test_side_mismatch_halts(self):
        status, msg = reconcile_startup(
            saved_pos=_make_saved_pos(side="long"),
            broker_pos=_make_broker_pos(side="short"),
            sizing_equity=100_000.0,
        )
        assert status == "halt"
        assert "Side mismatch" in msg

    def test_qty_mismatch_halts(self):
        # Expected ~17 shares; broker has 10 → partial fill or manual tweak.
        status, msg = reconcile_startup(
            saved_pos=_make_saved_pos(side="long", entry_price=470.0, size=0.08),
            broker_pos=_make_broker_pos(side="long", qty=10, avg_entry_price=470.0),
            sizing_equity=100_000.0,
        )
        assert status == "halt"
        assert "Qty mismatch" in msg

    def test_qty_tolerance_allows_small_delta(self):
        # Expected 17, broker has 18 — within tolerance=2.
        status, _ = reconcile_startup(
            saved_pos=_make_saved_pos(side="long", entry_price=470.0, size=0.08),
            broker_pos=_make_broker_pos(side="long", qty=18, avg_entry_price=470.0),
            sizing_equity=100_000.0,
            qty_tolerance=2,
        )
        assert status == "ok"

    def test_price_mismatch_halts(self):
        # 25bps tolerance → >1.175 delta on a 470 entry triggers halt.
        status, msg = reconcile_startup(
            saved_pos=_make_saved_pos(side="long", entry_price=470.0, size=0.08),
            broker_pos=_make_broker_pos(
                side="long", qty=17, avg_entry_price=475.0,
            ),
            sizing_equity=100_000.0,
        )
        assert status == "halt"
        assert "price" in msg.lower()

    def test_price_tolerance_allows_small_delta(self):
        # Broker price 470.50 vs engine 470.00 → ~10.6bps — within 25bps default.
        status, _ = reconcile_startup(
            saved_pos=_make_saved_pos(side="long", entry_price=470.0, size=0.08),
            broker_pos=_make_broker_pos(
                side="long", qty=17, avg_entry_price=470.50,
            ),
            sizing_equity=100_000.0,
        )
        assert status == "ok"

    def test_skips_qty_check_when_equity_missing(self):
        # Without sizing_equity, we cannot derive expected shares — don't halt.
        status, _ = reconcile_startup(
            saved_pos=_make_saved_pos(side="long", entry_price=470.0, size=0.08),
            broker_pos=_make_broker_pos(side="long", qty=10, avg_entry_price=470.0),
            sizing_equity=None,
        )
        assert status == "ok"

    def test_saved_qty_path_insensitive_to_equity_drift(self):
        # With Position.qty persisted, reconciliation compares directly to the
        # stored count and does not drift with MTM-changed equity. Previously,
        # size × current_equity / entry_price could false-halt on a large
        # unrealized move; the direct qty comparison is the intended fix.
        saved = _make_saved_pos(
            side="long", entry_price=470.0, size=0.08, qty=17,
        )
        broker = _make_broker_pos(side="long", qty=17, avg_entry_price=470.0)
        # Equity up 25% from entry — equity-formula path would expect ~21
        # shares and false-halt. Direct-qty path stays green.
        status, _ = reconcile_startup(
            saved_pos=saved, broker_pos=broker, sizing_equity=125_000.0,
        )
        assert status == "ok"

    def test_saved_qty_path_detects_real_qty_drift(self):
        # Direct-qty path should still catch actual mismatch (e.g. manual
        # broker-side adjustment).
        saved = _make_saved_pos(
            side="long", entry_price=470.0, size=0.08, qty=17,
        )
        broker = _make_broker_pos(side="long", qty=10, avg_entry_price=470.0)
        status, msg = reconcile_startup(
            saved_pos=saved, broker_pos=broker, sizing_equity=100_000.0,
        )
        assert status == "halt"
        assert "Qty mismatch" in msg
        assert "Position.qty" in msg

    def test_legacy_zero_qty_falls_back_to_equity_formula(self):
        # Legacy saved positions (pre-qty-field) must still reconcile via the
        # equity formula so rolling out the change doesn't brick existing DB
        # state on upgrade.
        saved = _make_saved_pos(
            side="long", entry_price=470.0, size=0.08, qty=0,
        )
        broker = _make_broker_pos(side="long", qty=17, avg_entry_price=470.0)
        status, _ = reconcile_startup(
            saved_pos=saved, broker_pos=broker, sizing_equity=100_000.0,
        )
        assert status == "ok"


class TestIsDailyStateStale:
    def test_no_last_trade_is_stale(self):
        now = datetime(2026, 4, 18, 10, 0, tzinfo=ET)
        assert is_daily_state_stale(None, now, ET) is True

    def test_same_day_not_stale(self):
        now = datetime(2026, 4, 18, 10, 0, tzinfo=ET)
        last = datetime(2026, 4, 18, 9, 45, tzinfo=ET)
        assert is_daily_state_stale(last, now, ET) is False

    def test_yesterday_is_stale(self):
        now = datetime(2026, 4, 18, 10, 0, tzinfo=ET)
        last = datetime(2026, 4, 17, 15, 55, tzinfo=ET)
        assert is_daily_state_stale(last, now, ET) is True

    def test_naive_last_treated_as_trading_tz(self):
        # Naive datetime is interpreted in the trading tz.
        now = datetime(2026, 4, 18, 10, 0, tzinfo=ET)
        last = datetime(2026, 4, 17, 15, 55)  # naive — treat as ET
        assert is_daily_state_stale(last, now, ET) is True

    def test_crossed_midnight_utc_but_same_ny_day(self):
        # 23:30 ET Friday = 04:30 UTC Saturday — but still Friday in ET.
        # If "now" is Friday 23:45 ET and last was Friday 10:00 ET → not stale.
        now = datetime(2026, 4, 17, 23, 45, tzinfo=ET)
        last = datetime(2026, 4, 17, 10, 0, tzinfo=ET)
        assert is_daily_state_stale(last, now, ET) is False
