from __future__ import annotations

"""Tests for src/broker/order_stream.py — async order/fill event stream."""

import tempfile
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.broker.order_stream import (
    AlpacaOrderStream,
    MockOrderStream,
    OrderEvent,
    OrderEventStore,
)
from src.data.database import Database


@pytest.fixture
def db():
    tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
    tmp.close()
    d = Database(tmp.name)
    d.create_tables()
    yield d
    d.close()


class TestAlpacaOrderStreamTimestamp:
    def test_on_trade_update_produces_timezone_aware_timestamp(self):
        """AlpacaOrderStream._on_trade_update must use datetime.now(timezone.utc)
        so that the timestamp stored in order_events is timezone-aware."""
        import asyncio

        mock_stream = MagicMock()
        mock_stream.subscribe_trade_updates = MagicMock()

        with patch("src.broker.order_stream.AlpacaOrderStream.__init__", lambda self, *a, **kw: None):
            stream = AlpacaOrderStream.__new__(AlpacaOrderStream)
            stream._handlers = []

        captured: list[OrderEvent] = []
        stream._handlers.append(captured.append)

        # Build a fake trade update
        fake_order = MagicMock()
        fake_order.id = "order-123"
        fake_order.symbol = "SPY"
        fake_order.side = "buy"
        fake_order.qty = 10
        fake_order.filled_qty = 10
        fake_order.filled_avg_price = 470.5
        fake_order.status = "filled"

        fake_data = MagicMock()
        fake_data.event = "fill"
        fake_data.order = fake_order

        asyncio.run(stream._on_trade_update(fake_data))
        assert len(captured) == 1
        ts = captured[0].timestamp
        assert ts.tzinfo is not None, "Timestamp must be timezone-aware (got naive datetime)"


class TestOrderEventStore:
    def test_creates_table_on_init(self, db):
        OrderEventStore(db)
        cur = db.conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='order_events'"
        )
        assert cur.fetchone() is not None

    def test_record_persists_event(self, db):
        store = OrderEventStore(db)
        ev = OrderEvent(
            order_id="abc",
            event_type="fill",
            symbol="SPY",
            side="buy",
            qty=10,
            filled_qty=10,
            filled_avg_price=470.5,
            status="filled",
            timestamp=datetime(2026, 4, 16, 10, 30),
        )
        store.record(ev)
        rows = store.recent(limit=10)
        assert len(rows) == 1
        assert rows[0].order_id == "abc"
        assert rows[0].event_type == "fill"
        assert rows[0].filled_avg_price == 470.5

    def test_recent_returns_newest_first(self, db):
        store = OrderEventStore(db)
        for i in range(3):
            store.record(OrderEvent(
                order_id=f"order_{i}",
                event_type="fill",
                symbol="SPY",
                side="buy",
                qty=1,
                filled_qty=1,
                filled_avg_price=100.0 + i,
                status="filled",
                timestamp=datetime(2026, 4, 16, 10, i),
            ))
        rows = store.recent(limit=10)
        assert [r.order_id for r in rows] == ["order_2", "order_1", "order_0"]


class TestMockOrderStream:
    def test_subscribe_and_emit(self):
        stream = MockOrderStream()
        captured = []
        stream.subscribe(captured.append)

        ev = OrderEvent(
            order_id="x", event_type="fill", symbol="SPY", side="buy",
            qty=1, filled_qty=1, filled_avg_price=100.0, status="filled",
            timestamp=datetime.now(),
        )
        stream.emit(ev)
        assert captured == [ev]

    def test_multiple_handlers(self):
        stream = MockOrderStream()
        a, b = [], []
        stream.subscribe(a.append)
        stream.subscribe(b.append)
        ev = OrderEvent(
            order_id="x", event_type="fill", symbol="SPY", side="buy",
            qty=1, filled_qty=1, filled_avg_price=100.0, status="filled",
            timestamp=datetime.now(),
        )
        stream.emit(ev)
        assert len(a) == 1 and len(b) == 1


class TestStreamToStore:
    def test_handler_records_to_store(self, db):
        store = OrderEventStore(db)
        stream = MockOrderStream()
        stream.subscribe(store.record)

        stream.emit(OrderEvent(
            order_id="o1", event_type="partial_fill", symbol="SPY", side="buy",
            qty=10, filled_qty=4, filled_avg_price=470.0, status="partially_filled",
            timestamp=datetime.now(),
        ))
        stream.emit(OrderEvent(
            order_id="o1", event_type="fill", symbol="SPY", side="buy",
            qty=10, filled_qty=10, filled_avg_price=470.2, status="filled",
            timestamp=datetime.now(),
        ))
        rows = store.recent(limit=10)
        assert len(rows) == 2
        assert {r.event_type for r in rows} == {"partial_fill", "fill"}


def _make_live_loop(db):
    """Construct a LiveTradingLoop with a notifier whose send_* methods are
    MagicMocks, so tests can assert how the loop reacts to order events."""
    from unittest.mock import MagicMock
    from src.broker.discord import DiscordNotifier
    from src.broker.live_loop import LiveTradingLoop
    from src.broker.mock_adapter import MockAdapter
    from src.broker.news_gate import NewsGate
    from src.broker.state import StateManager
    from src.execution.engine import ExecutionEngine

    config = {
        "broker": {"provider": "mock", "base_url": "https://paper-api.alpaca.markets",
                   "timeframe": "15Min", "symbol": "SPY",
                   "retry_attempts": 3, "retry_backoff_base": 1.0},
        "execution": {"kelly_fraction": 0.10, "max_position_pct": 0.10,
                      "atr_stop_loss_mult": 1.5, "atr_take_profit_mult": 3.0,
                      "trailing_stop_pct": 0.015, "partial_profit_pct": 0.50,
                      "partial_profit_threshold": 0.04, "cooldown_bars": 8,
                      "cooldown_minutes": 120},
        "model": {"signal_threshold": 0.3},
        "risk": {"circuit_breaker_count": 3, "circuit_breaker_window_min": 60,
                 "kill_switch_pct": 0.06, "daily_loss_limit_pct": 0.03},
        "news": {"enabled": False, "block_minutes_before": 30, "block_minutes_after": 15,
                 "calendar_path": "/nonexistent.json"},
        "live": {"bar_interval_minutes": 15, "market_open": "09:30",
                 "market_close": "16:00", "timezone": "US/Eastern",
                 "feature_lookback_days": 60, "force_close_eod": True},
        "data": {"tickers": ["SPY"]},
    }
    notifier = DiscordNotifier(webhook_url=None)
    notifier.send_error = MagicMock()
    notifier.send_trade = MagicMock()
    loop = LiveTradingLoop(
        config=config,
        broker=MockAdapter(equity=100_000),
        engine=ExecutionEngine(config, win_rate=0.55, avg_win=0.02, avg_loss=0.015),
        news_gate=NewsGate("/nonexistent.json", 30, 15),
        state_manager=StateManager(db),
        notifier=notifier,
    )
    return loop, notifier


def _seed_position(loop, *, side="long", entry_price=470.0, sl=465.0, tp=480.0):
    """Attach a Position with explicit SL/TP to loop._engine for close tests."""
    from src.execution.engine import Position
    from src.execution.stops import StopState
    stop = StopState(
        side=side, entry_price=entry_price, entry_bar=0,
        stop_loss_price=sl, take_profit_price=tp,
        trailing_stop_pct=0.015, trailing_active=False,
        trailing_stop_price=sl, highest_price=entry_price, lowest_price=entry_price,
        partial_profit_pct=0.5, partial_profit_threshold=0.04, partial_taken=False,
        time_stop_bars=20, atr=2.0,
    )
    loop._engine.position = Position(
        side=side, entry_price=entry_price, entry_bar=0,
        entry_time=datetime(2026, 4, 16, 10, 30), size=0.08, stop_state=stop,
        qty=10.0, broker_ref="123",
    )


class TestLiveLoopOrderEventHandler:
    def test_rejection_sends_error(self, db):
        loop, notifier = _make_live_loop(db)
        loop._on_order_event(OrderEvent(
            order_id="x", event_type="rejected", symbol="SPY", side="buy",
            qty=10, filled_qty=0, filled_avg_price=None, status="rejected",
            timestamp=datetime.now(),
        ))
        assert notifier.send_error.called

    def test_close_event_clears_engine_state(self, db):
        """Broker autonomously closed (TP/SL filled). MT5OrderStream emits a
        'close' event. The handler must clear engine.position so the next
        reconcile doesn't immediately flag drift."""
        loop, _ = _make_live_loop(db)
        _seed_position(loop, side="long", entry_price=470.0, sl=465.0, tp=480.0)
        loop._on_order_event(OrderEvent(
            order_id="123", event_type="close", symbol="SPY", side="sell",
            qty=10, filled_qty=10, filled_avg_price=480.0, status="filled",
            timestamp=datetime.now(),
        ))
        assert loop._engine.position is None

    def test_close_event_books_pnl_via_engine_close_position(self, db):
        """The handler must route through engine._close_position so realized
        P&L is booked into trade_log and risk_manager. A direct
        engine.position = None would silently lose the trade from accounting."""
        from unittest.mock import patch
        loop, _ = _make_live_loop(db)
        _seed_position(loop, side="long", entry_price=470.0, sl=465.0, tp=480.0)
        with patch.object(loop._engine, "_close_position", wraps=loop._engine._close_position) as spy:
            loop._on_order_event(OrderEvent(
                order_id="123", event_type="close", symbol="SPY", side="sell",
                qty=10, filled_qty=10, filled_avg_price=480.0, status="filled",
                timestamp=datetime.now(),
            ))
        assert spy.called
        # exit_price arg (3rd positional) must match the broker fill price.
        call_args = spy.call_args
        # _close_position(bar_idx, timestamp, exit_price, reason)
        exit_price = call_args.args[2] if len(call_args.args) >= 3 else call_args.kwargs["exit_price"]
        assert exit_price == pytest.approx(480.0)

    def test_close_event_take_profit_reason(self, db):
        """Exit price within tolerance of take_profit_price → reason includes
        'take_profit'. Tolerance handles intra-bar slippage between TP push
        and broker fill."""
        from unittest.mock import patch
        loop, _ = _make_live_loop(db)
        _seed_position(loop, side="long", entry_price=470.0, sl=465.0, tp=480.0)
        with patch.object(loop._engine, "_close_position", wraps=loop._engine._close_position) as spy:
            loop._on_order_event(OrderEvent(
                order_id="123", event_type="close", symbol="SPY", side="sell",
                qty=10, filled_qty=10, filled_avg_price=480.05, status="filled",
                timestamp=datetime.now(),
            ))
        reason = spy.call_args.args[3] if len(spy.call_args.args) >= 4 else spy.call_args.kwargs["reason"]
        assert "take_profit" in reason

    def test_close_event_stop_loss_reason(self, db):
        from unittest.mock import patch
        loop, _ = _make_live_loop(db)
        _seed_position(loop, side="long", entry_price=470.0, sl=465.0, tp=480.0)
        with patch.object(loop._engine, "_close_position", wraps=loop._engine._close_position) as spy:
            loop._on_order_event(OrderEvent(
                order_id="123", event_type="close", symbol="SPY", side="sell",
                qty=10, filled_qty=10, filled_avg_price=464.95, status="filled",
                timestamp=datetime.now(),
            ))
        reason = spy.call_args.args[3] if len(spy.call_args.args) >= 4 else spy.call_args.kwargs["reason"]
        assert "stop_loss" in reason

    def test_close_event_manual_close_reason(self, db):
        """Exit price between SL and TP → manual close (not a TP/SL fill).
        Reason should be 'broker_close', not a TP/SL claim."""
        from unittest.mock import patch
        loop, _ = _make_live_loop(db)
        _seed_position(loop, side="long", entry_price=470.0, sl=465.0, tp=480.0)
        with patch.object(loop._engine, "_close_position", wraps=loop._engine._close_position) as spy:
            loop._on_order_event(OrderEvent(
                order_id="123", event_type="close", symbol="SPY", side="sell",
                qty=10, filled_qty=10, filled_avg_price=472.5, status="filled",
                timestamp=datetime.now(),
            ))
        reason = spy.call_args.args[3] if len(spy.call_args.args) >= 4 else spy.call_args.kwargs["reason"]
        assert "broker_close" in reason
        assert "take_profit" not in reason
        assert "stop_loss" not in reason

    def test_close_event_noop_when_engine_already_flat(self, db):
        """When the engine's own bar logic already closed the position, the
        broker's vanish-poll will also fire a 'close' event. The handler must
        be idempotent: no second _close_position call, no bogus notification."""
        from unittest.mock import MagicMock
        loop, notifier = _make_live_loop(db)
        loop._engine.position = None
        loop._engine._close_position = MagicMock()
        loop._on_order_event(OrderEvent(
            order_id="123", event_type="close", symbol="SPY", side="sell",
            qty=10, filled_qty=10, filled_avg_price=480.0, status="filled",
            timestamp=datetime.now(),
        ))
        loop._engine._close_position.assert_not_called()
        notifier.send_error.assert_not_called()

    def test_close_event_sends_notification(self, db):
        """Operator must learn about broker-side closes. Without this, a
        silent TP fill hides the win and matches today's reported symptom.
        Format mirrors the engine's own close path (send_trade) so the
        Discord trade log is consistent across exit reasons."""
        loop, notifier = _make_live_loop(db)
        _seed_position(loop, side="long", entry_price=470.0, sl=465.0, tp=480.0)
        loop._on_order_event(OrderEvent(
            order_id="123", event_type="close", symbol="SPY", side="sell",
            qty=10, filled_qty=10, filled_avg_price=480.0, status="filled",
            timestamp=datetime.now(),
        ))
        notifier.send_trade.assert_called_once()
        trade = notifier.send_trade.call_args.args[0]
        assert trade["exit_price"] == pytest.approx(480.0)
        assert trade["entry_price"] == pytest.approx(470.0)
        assert trade["side"] == "long"
        assert trade["exit_reason"] == "broker_take_profit"
        assert trade["pnl"] == pytest.approx((480.0 - 470.0) / 470.0)

    def test_close_event_persists_state(self, db):
        """After a close, the SQLite position row must be cleared so a cold
        restart doesn't restore a stale position from disk."""
        loop, _ = _make_live_loop(db)
        _seed_position(loop, side="long", entry_price=470.0, sl=465.0, tp=480.0)
        loop._state.save_position(loop._engine.position)
        assert loop._state.load_position() is not None
        loop._on_order_event(OrderEvent(
            order_id="123", event_type="close", symbol="SPY", side="sell",
            qty=10, filled_qty=10, filled_avg_price=480.0, status="filled",
            timestamp=datetime.now(),
        ))
        assert loop._state.load_position() is None

    def test_close_event_resets_last_pushed_sl(self, db):
        """Stops are no longer attached after the position closes. If
        _last_pushed_sl stayed pinned to the old SL price, the next entry's
        first stop push could be skipped by the delta-bps filter."""
        loop, _ = _make_live_loop(db)
        _seed_position(loop, side="long", entry_price=470.0, sl=465.0, tp=480.0)
        loop._last_pushed_sl = 465.0
        loop._on_order_event(OrderEvent(
            order_id="123", event_type="close", symbol="SPY", side="sell",
            qty=10, filled_qty=10, filled_avg_price=480.0, status="filled",
            timestamp=datetime.now(),
        ))
        assert loop._last_pushed_sl is None

    def test_close_event_short_take_profit_reason(self, db):
        """Short positions: TP is below entry, SL is above. Verify the
        side-aware reason classification picks the right label."""
        from unittest.mock import patch
        loop, _ = _make_live_loop(db)
        _seed_position(loop, side="short", entry_price=470.0, sl=475.0, tp=460.0)
        with patch.object(loop._engine, "_close_position", wraps=loop._engine._close_position) as spy:
            loop._on_order_event(OrderEvent(
                order_id="123", event_type="close", symbol="SPY", side="buy",
                qty=10, filled_qty=10, filled_avg_price=460.0, status="filled",
                timestamp=datetime.now(),
            ))
        reason = spy.call_args.args[3] if len(spy.call_args.args) >= 4 else spy.call_args.kwargs["reason"]
        assert "take_profit" in reason
