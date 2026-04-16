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
    ) -> None:
        self._equity = equity
        self.fill_price = fill_price
        self._bars = bars if bars is not None else pd.DataFrame()
        self._positions: dict[str, BrokerPosition] = {}
        self.order_history: list[Order] = []

    def submit_order(
        self,
        side: str,
        qty: int,
        symbol: str,
        order_type: str = "market",
        time_in_force: str = "day",
    ) -> Order:
        order = Order(
            id=str(uuid4()),
            symbol=symbol,
            side=side,
            qty=qty,
            filled_qty=qty,
            status="filled",
            filled_avg_price=self.fill_price,
        )
        self.order_history.append(order)
        self._update_position(symbol, side, qty, self.fill_price)
        return order

    def cancel_order(self, order_id: str) -> None:
        pass

    def get_position(self, symbol: str) -> BrokerPosition | None:
        return self._positions.get(symbol)

    def get_account(self) -> AccountInfo:
        return AccountInfo(
            equity=self._equity,
            cash=self._equity,
            buying_power=self._equity,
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
            else:
                existing.qty += qty
                existing.current_price = price
