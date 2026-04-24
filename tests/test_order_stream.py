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


class TestLiveLoopOrderEventHandler:
    def test_rejection_sends_error(self, db):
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
        loop = LiveTradingLoop(
            config=config,
            broker=MockAdapter(equity=100_000),
            engine=ExecutionEngine(config, win_rate=0.55, avg_win=0.02, avg_loss=0.015),
            news_gate=NewsGate("/nonexistent.json", 30, 15),
            state_manager=StateManager(db),
            notifier=notifier,
        )
        loop._on_order_event(OrderEvent(
            order_id="x", event_type="rejected", symbol="SPY", side="buy",
            qty=10, filled_qty=0, filled_avg_price=None, status="rejected",
            timestamp=datetime.now(),
        ))
        assert notifier.send_error.called
