from __future__ import annotations

"""Mock broker adapter for testing — deterministic, in-memory."""

from datetime import datetime
from uuid import uuid4

import pandas as pd

from src.broker.adapter import (
    AccountInfo,
    BrokerAdapter,
    BrokerPosition,
    Order,
)


class MockAdapter(BrokerAdapter):
    """Deterministic mock broker for testing.

    Fills orders immediately at `fill_price`. Tracks one position per symbol.
    """

    def __init__(
        self,
        equity: float = 100_000,
        fill_price: float = 100.0,
        bars: pd.DataFrame | None = None,
        buying_power: float | None = None,
        submit_status: str = "filled",
        fill_on_get: bool = True,
    ) -> None:
        self._equity = equity
        self.fill_price = fill_price
        self._bars = bars if bars is not None else pd.DataFrame()
        self._positions: dict[str, BrokerPosition] = {}
        self.order_history: list[Order] = []
        self._buying_power = buying_power if buying_power is not None else equity
        # Status that submit_order returns. "filled" keeps the historic contract;
        # tests can pass "accepted"/"new" to simulate broker-side async fills.
        self._submit_status = submit_status
        # If True, get_order() flips a pending order to "filled" on first call,
        # mirroring fast broker fills. Tests can set False to simulate a stuck order.
        self._fill_on_get = fill_on_get

    def submit_order(
        self,
        side: str,
        qty: float,
        symbol: str,
        order_type: str = "market",
        time_in_force: str = "day",
        position_ref: str | None = None,
    ) -> Order:
        del position_ref  # mock ignores per-position handles
        filled_now = self._submit_status == "filled"
        # Preserve fractional qty so test paths exercise the same arithmetic
        # the real Alpaca + MT5 adapters use. The previous int() truncation
        # silently rounded 0.7 → 0, hiding fractional-share bugs in callers.
        qty_f = float(qty)
        order = Order(
            id=str(uuid4()),
            symbol=symbol,
            side=side,
            qty=qty_f,
            filled_qty=qty_f if filled_now else 0.0,
            status=self._submit_status,
            filled_avg_price=self.fill_price if filled_now else None,
        )
        self.order_history.append(order)
        if filled_now:
            self._update_position(symbol, side, qty_f, self.fill_price)
        return order

    def cancel_order(self, order_id: str) -> None:
        for o in self.order_history:
            if o.id == order_id and o.status not in ("filled", "rejected", "expired"):
                o.status = "canceled"
                return

    def get_order(self, order_id: str) -> Order:
        for o in self.order_history:
            if o.id == order_id:
                if o.status == "filled":
                    return o
                if self._fill_on_get:
                    o.status = "filled"
                    o.filled_qty = o.qty
                    o.filled_avg_price = self.fill_price
                    self._update_position(o.symbol, o.side, o.qty, self.fill_price)
                return o
        raise KeyError(f"unknown order_id: {order_id}")

    def get_position(self, symbol: str) -> BrokerPosition | None:
        return self._positions.get(symbol)

    def get_account(self) -> AccountInfo:
        return AccountInfo(
            equity=self._equity,
            cash=self._equity,
            buying_power=self._buying_power,
        )

    def get_bars(
        self,
        symbol: str,
        timeframe: str,
        start: datetime,
        end: datetime | None = None,
        limit: int | None = None,
    ) -> pd.DataFrame:
        if self._bars.empty:
            return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume"])
        df = self._bars.copy()
        if limit is not None:
            df = df.tail(limit)
        return df.reset_index(drop=True)

    def set_mark_price(self, symbol: str, price: float) -> None:
        """Update the mark price for an existing position, recomputing unrealized_pnl."""
        pos = self._positions.get(symbol)
        if pos is None:
            return
        pos.current_price = price
        if pos.side == "long":
            pos.unrealized_pnl = (price - pos.avg_entry_price) * pos.qty
        else:
            pos.unrealized_pnl = (pos.avg_entry_price - price) * pos.qty

    def _update_position(self, symbol: str, side: str, qty: int, price: float) -> None:
        existing = self._positions.get(symbol)
        if existing is None:
            pos_side = "long" if side == "buy" else "short"
            self._positions[symbol] = BrokerPosition(
                symbol=symbol,
                qty=qty,
                side=pos_side,
                avg_entry_price=price,
                current_price=price,
                unrealized_pnl=0.0,
            )
        else:
            is_closing = (
                (existing.side == "long" and side == "sell")
                or (existing.side == "short" and side == "buy")
            )
            if is_closing and qty >= existing.qty:
                del self._positions[symbol]
            elif is_closing:
                existing.qty -= qty
                # Recompute unrealized_pnl for remaining qty at last known mark price
                mark = existing.current_price
                if existing.side == "long":
                    existing.unrealized_pnl = (mark - existing.avg_entry_price) * existing.qty
                else:
                    existing.unrealized_pnl = (existing.avg_entry_price - mark) * existing.qty
            else:
                existing.qty += qty
                existing.current_price = price
