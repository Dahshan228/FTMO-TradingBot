from __future__ import annotations

"""Async order/fill event stream — captures partial fills, rejections, and broker-side cancels.

Architecture mirrors `stream.py`: an abstract `OrderStream` ABC with `AlpacaOrderStream`
and `MockOrderStream` implementations, plus an `OrderEventStore` that persists events to
the SQLite `order_events` table.
"""

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable

from src.data.database import Database

logger = logging.getLogger(__name__)


@dataclass
class OrderEvent:
    order_id: str
    event_type: str          # "new", "partial_fill", "fill", "canceled", "rejected", "expired", "replaced"
    symbol: str
    side: str                # "buy" | "sell"
    qty: float               # ordered qty (float to support fractional MT5 lots; integer for Alpaca shares)
    filled_qty: float        # cumulative filled (float to support fractional MT5 lots)
    filled_avg_price: float | None
    status: str              # "new", "filled", "partially_filled", "canceled", "rejected", "expired"
    timestamp: datetime


@dataclass
class OrderEventStore:
    db: Database

    def __post_init__(self) -> None:
        self.db.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS order_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                order_id TEXT NOT NULL,
                event_type TEXT NOT NULL,
                symbol TEXT NOT NULL,
                side TEXT NOT NULL,
                qty REAL NOT NULL,
                filled_qty REAL NOT NULL,
                filled_avg_price REAL,
                status TEXT NOT NULL,
                timestamp TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_order_events_ts ON order_events(timestamp);
            """
        )
        self.db.conn.commit()

    def record(self, ev: OrderEvent) -> None:
        try:
            with self.db.write_lock:
                self.db.conn.execute(
                    "INSERT INTO order_events (order_id, event_type, symbol, side, qty, "
                    "filled_qty, filled_avg_price, status, timestamp) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        ev.order_id, ev.event_type, ev.symbol, ev.side, ev.qty,
                        ev.filled_qty, ev.filled_avg_price, ev.status,
                        ev.timestamp.isoformat(),
                    ),
                )
                self.db.conn.commit()
        except Exception:
            logger.exception("Failed to record order event")

    def recent(self, limit: int = 50) -> list[OrderEvent]:
        cur = self.db.conn.execute(
            "SELECT order_id, event_type, symbol, side, qty, filled_qty, "
            "filled_avg_price, status, timestamp "
            "FROM order_events ORDER BY id DESC LIMIT ?",
            (limit,),
        )
        return [
            OrderEvent(
                order_id=r[0],
                event_type=r[1],
                symbol=r[2],
                side=r[3],
                qty=r[4],
                filled_qty=r[5],
                filled_avg_price=r[6],
                status=r[7],
                timestamp=datetime.fromisoformat(r[8]),
            )
            for r in cur.fetchall()
        ]


class OrderStream(ABC):
    @abstractmethod
    def subscribe(self, handler: Callable[[OrderEvent], None]) -> None: ...

    @abstractmethod
    def run(self) -> None: ...

    @abstractmethod
    def stop(self) -> None: ...


@dataclass
class MockOrderStream(OrderStream):
    handlers: list[Callable[[OrderEvent], None]] = field(default_factory=list)
    _stopped: bool = False

    def subscribe(self, handler: Callable[[OrderEvent], None]) -> None:
        self.handlers.append(handler)

    def emit(self, ev: OrderEvent) -> None:
        for h in self.handlers:
            try:
                h(ev)
            except Exception:
                logger.exception("Mock order stream handler raised")

    def run(self) -> None:
        # Tests drive emit() manually; nothing to do here.
        pass

    def stop(self) -> None:
        self._stopped = True


class AlpacaOrderStream(OrderStream):
    """Wraps alpaca-py's TradingStream for async order/fill notifications.

    Alpaca emits `TradeUpdate` events with `event` ∈ {new, fill, partial_fill, canceled,
    expired, replaced, rejected}. We normalize them to `OrderEvent` and dispatch.
    """

    def __init__(self, api_key: str, secret_key: str, paper: bool = True) -> None:
        from alpaca.trading.stream import TradingStream  # type: ignore
        self._stream = TradingStream(api_key, secret_key, paper=paper)
        self._handlers: list[Callable[[OrderEvent], None]] = []
        self._stream.subscribe_trade_updates(self._on_trade_update)

    def subscribe(self, handler: Callable[[OrderEvent], None]) -> None:
        self._handlers.append(handler)

    async def _on_trade_update(self, data) -> None:
        try:
            order = data.order
            ev = OrderEvent(
                order_id=str(order.id),
                event_type=str(data.event),
                symbol=str(order.symbol),
                side=str(order.side),
                # Preserve fractional qty. Alpaca supports fractional shares
                # and MT5 always uses fractional lots; truncating via int()
                # records 1.5 → 1 and a 0.4 partial fill on a 1.0-share
                # order would round to "0/1" — a missed-fill signature in
                # reconciliation tooling.
                qty=float(order.qty) if order.qty else 0.0,
                filled_qty=float(order.filled_qty) if order.filled_qty else 0.0,
                filled_avg_price=float(order.filled_avg_price) if order.filled_avg_price else None,
                status=str(order.status),
                timestamp=datetime.now(timezone.utc),
            )
        except Exception:
            logger.exception("Failed to parse trade update")
            return
        for h in self._handlers:
            try:
                h(ev)
            except Exception:
                logger.exception("Order stream handler raised")

    def run(self) -> None:
        self._stream.run()

    def stop(self) -> None:
        try:
            self._stream.stop()
        except Exception:
            logger.exception("Error stopping order stream")
