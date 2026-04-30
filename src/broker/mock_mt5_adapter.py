from __future__ import annotations

"""Deterministic in-memory MT5 broker stub for unit tests.

Mirrors the BrokerAdapter contract, exposes the MT5-specific lot-based
quantize_size, and tracks server-side SL/TP attachment so tests can
verify modify_stops behavior. Not a real MT5 connection -- never imports
the MetaTrader5 package.
"""

import math
import uuid
from dataclasses import dataclass
from datetime import datetime

import pandas as pd

from src.broker.adapter import (
    AccountInfo,
    BrokerAdapter,
    BrokerAPIError,
    BrokerPosition,
    Order,
)


@dataclass
class _Position:
    side: str
    qty: float
    avg_entry_price: float
    sl: float | None
    tp: float | None
    ticket: str


class MockMT5Adapter(BrokerAdapter):
    def __init__(
        self,
        symbol: str = "US500",
        initial_equity: float = 100_000.0,
        contract_size_per_lot: float = 1.0,
        volume_min: float = 0.01,
        volume_step: float = 0.01,
        price: float = 5500.0,
    ) -> None:
        self._symbol = symbol
        self._equity = initial_equity
        self._cash = initial_equity
        self._contract_size = contract_size_per_lot
        self._volume_min = volume_min
        self._volume_step = volume_step
        self._price = price
        self._position: _Position | None = None
        self._orders: list[Order] = []
        self._bars: pd.DataFrame | None = None
        self._disconnected = False

    # ---- Test instrumentation ----

    @property
    def position_sl(self) -> float | None:
        return self._position.sl if self._position else None

    @property
    def position_tp(self) -> float | None:
        return self._position.tp if self._position else None

    @property
    def last_position_ref(self) -> str | None:
        return self._position.ticket if self._position else None

    def seed_bars(self, df: pd.DataFrame) -> None:
        self._bars = df.copy()

    def set_price(self, price: float) -> None:
        self._price = price

    def simulate_disconnect(self) -> None:
        self._disconnected = True

    def restore_connection(self) -> None:
        self._disconnected = False

    def _check_connected(self) -> None:
        if self._disconnected:
            raise BrokerAPIError("MockMT5Adapter: simulated disconnect")

    # ---- BrokerAdapter contract ----

    def submit_order(
        self,
        side: str,
        qty: float,
        symbol: str,
        order_type: str = "market",
        time_in_force: str = "day",
        sl: float | None = None,
        tp: float | None = None,
        position_ref: str | None = None,
    ) -> Order:
        del position_ref  # mock netting close-by-side suffices for tests
        self._check_connected()
        ticket = uuid.uuid4().hex[:12]
        if side == "buy":
            self._position = _Position(
                side="long", qty=float(qty), avg_entry_price=self._price,
                sl=sl, tp=tp, ticket=ticket,
            )
        elif side == "sell":
            if self._position and self._position.side == "long":
                self._position = None  # closing
            else:
                self._position = _Position(
                    side="short", qty=float(qty), avg_entry_price=self._price,
                    sl=sl, tp=tp, ticket=ticket,
                )
        else:
            raise ValueError(f"Unknown side: {side}")

        order = Order(
            id=ticket, symbol=symbol, side=side,
            qty=float(qty), filled_qty=float(qty),
            status="filled", filled_avg_price=self._price,
        )
        self._orders.append(order)
        return order

    def cancel_order(self, order_id: str) -> None:
        self._check_connected()
        # Mock doesn't support pending orders; no-op.

    def get_order(self, order_id: str) -> Order:
        self._check_connected()
        for o in self._orders:
            if o.id == order_id:
                return o
        raise BrokerAPIError(f"Order {order_id} not found")

    def get_position(self, symbol: str) -> BrokerPosition | None:
        self._check_connected()
        if self._position is None:
            return None
        unrealized = (
            (self._price - self._position.avg_entry_price) * self._position.qty
            * self._contract_size
            * (1 if self._position.side == "long" else -1)
        )
        return BrokerPosition(
            symbol=symbol,
            qty=self._position.qty,
            side=self._position.side,
            avg_entry_price=self._position.avg_entry_price,
            current_price=self._price,
            unrealized_pnl=unrealized,
        )

    def get_account(self) -> AccountInfo:
        self._check_connected()
        return AccountInfo(
            equity=self._equity, cash=self._cash, buying_power=self._cash * 5,
        )

    def get_bars(
        self,
        symbol: str,
        timeframe: str,
        start: datetime,
        end: datetime | None = None,
        limit: int | None = None,
    ) -> pd.DataFrame:
        self._check_connected()
        if self._bars is None:
            return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume"])
        return self._bars.copy()

    # ---- MT5-specific overrides ----

    def quantize_size(
        self,
        size_frac: float,
        equity: float,
        price: float,
        symbol: str | None = None,
    ) -> float:
        # Mock ignores ``symbol`` — single contract size per instance is fine
        # for tests; multi-symbol tests use MultiSymbolMockAdapter instead.
        notional = size_frac * equity
        raw_lots = notional / (price * self._contract_size)
        lots = math.floor(raw_lots / self._volume_step) * self._volume_step
        # Floating-point cleanup
        lots = round(lots, 8)
        return lots if lots >= self._volume_min else 0.0

    def min_order_qty(self, symbol: str | None = None) -> float:
        """Return the minimum lot size for this MT5 symbol."""
        return float(self._volume_min)

    def modify_stops(
        self,
        position_ref: str,
        sl: float | None = None,
        tp: float | None = None,
    ) -> None:
        self._check_connected()
        if self._position is None or self._position.ticket != position_ref:
            raise BrokerAPIError(f"No matching position for ref {position_ref}")
        if sl is not None:
            self._position.sl = sl
        if tp is not None:
            self._position.tp = tp

    def is_connected(self) -> bool:
        """Return True when not simulating a disconnect."""
        return not self._disconnected
