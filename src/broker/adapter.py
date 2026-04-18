from __future__ import annotations

"""BrokerAdapter ABC and shared data types."""

import logging
import os
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime

import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class Order:
    id: str
    symbol: str
    side: str          # "buy" or "sell"
    qty: int
    filled_qty: int
    status: str        # "new", "filled", "partially_filled", "canceled", "rejected"
    filled_avg_price: float | None = None


@dataclass
class BrokerPosition:
    symbol: str
    qty: int
    side: str          # "long" or "short"
    avg_entry_price: float
    current_price: float
    unrealized_pnl: float


@dataclass
class AccountInfo:
    equity: float
    cash: float
    buying_power: float


class BrokerAPIError(Exception):
    """Raised when a broker call fails for any reason other than a well-defined
    'no such resource' response. Callers must distinguish this from a None
    result — a transient 500 from the broker must not be treated as 'flat'."""


def _is_no_position_error(exc: BaseException) -> bool:
    """Alpaca raises APIError with status_code=404 when the symbol has no open
    position. Any other status means something went wrong and callers must not
    interpret the failure as 'flat'."""
    status = getattr(exc, "status_code", None)
    if status == 404:
        return True
    msg = str(exc).lower()
    return "position does not exist" in msg or "no position" in msg


class BrokerAdapter(ABC):
    """Abstract interface for broker operations."""

    @abstractmethod
    def submit_order(
        self,
        side: str,
        qty: int,
        symbol: str,
        order_type: str = "market",
        time_in_force: str = "day",
    ) -> Order:
        ...

    @abstractmethod
    def cancel_order(self, order_id: str) -> None:
        ...

    @abstractmethod
    def get_order(self, order_id: str) -> Order:
        """Return the current state of an order by ID."""
        ...

    @abstractmethod
    def get_position(self, symbol: str) -> BrokerPosition | None:
        ...

    @abstractmethod
    def get_account(self) -> AccountInfo:
        ...

    @abstractmethod
    def get_bars(
        self,
        symbol: str,
        timeframe: str,
        start: datetime,
        end: datetime | None = None,
        limit: int | None = None,
    ) -> pd.DataFrame:
        """Return DataFrame with columns: timestamp, open, high, low, close, volume."""
        ...


class AlpacaAdapter(BrokerAdapter):
    """Alpaca broker adapter using alpaca-py SDK."""

    def __init__(self, config: dict) -> None:
        from alpaca.trading.client import TradingClient
        from alpaca.data.historical import StockHistoricalDataClient

        broker_cfg = config["broker"]
        api_key = os.environ.get("ALPACA_API_KEY", "")
        secret_key = os.environ.get("ALPACA_SECRET_KEY", "")

        if not api_key or not secret_key:
            raise EnvironmentError(
                "ALPACA_API_KEY and ALPACA_SECRET_KEY must be set"
            )

        is_paper = "paper" in broker_cfg.get("base_url", "paper")
        self._trading = TradingClient(api_key, secret_key, paper=is_paper)
        self._data = StockHistoricalDataClient(api_key, secret_key)
        self._retry_attempts = broker_cfg.get("retry_attempts", 3)
        self._retry_backoff = broker_cfg.get("retry_backoff_base", 1.0)

    def submit_order(
        self,
        side: str,
        qty: int,
        symbol: str,
        order_type: str = "market",
        time_in_force: str = "day",
    ) -> Order:
        from alpaca.trading.requests import MarketOrderRequest
        from alpaca.trading.enums import OrderSide, TimeInForce

        request = MarketOrderRequest(
            symbol=symbol,
            qty=qty,
            side=OrderSide.BUY if side == "buy" else OrderSide.SELL,
            time_in_force=TimeInForce.DAY if time_in_force == "day" else TimeInForce.GTC,
        )

        raw = self._retry(lambda: self._trading.submit_order(request))

        return Order(
            id=str(raw.id),
            symbol=symbol,
            side=side,
            qty=qty,
            filled_qty=int(raw.filled_qty or 0),
            status=str(raw.status.value) if raw.status else "unknown",
            filled_avg_price=float(raw.filled_avg_price) if raw.filled_avg_price else None,
        )

    def cancel_order(self, order_id: str) -> None:
        self._retry(lambda: self._trading.cancel_order_by_id(order_id))

    def get_order(self, order_id: str) -> Order:
        raw = self._retry(lambda: self._trading.get_order_by_id(order_id))
        return Order(
            id=str(raw.id),
            symbol=str(raw.symbol),
            side=str(raw.side.value) if raw.side else "",
            qty=int(raw.qty or 0),
            filled_qty=int(raw.filled_qty or 0),
            status=str(raw.status.value) if raw.status else "unknown",
            filled_avg_price=float(raw.filled_avg_price) if raw.filled_avg_price else None,
        )

    def get_position(self, symbol: str) -> BrokerPosition | None:
        try:
            raw = self._retry(lambda: self._trading.get_open_position(symbol))
        except Exception as exc:
            if _is_no_position_error(exc):
                return None
            raise BrokerAPIError(f"get_position({symbol}) failed: {exc}") from exc

        return BrokerPosition(
            symbol=symbol,
            qty=abs(int(raw.qty)),
            side="long" if int(raw.qty) > 0 else "short",
            avg_entry_price=float(raw.avg_entry_price),
            current_price=float(raw.current_price),
            unrealized_pnl=float(raw.unrealized_pl),
        )

    def get_account(self) -> AccountInfo:
        raw = self._retry(lambda: self._trading.get_account())
        return AccountInfo(
            equity=float(raw.equity),
            cash=float(raw.cash),
            buying_power=float(raw.buying_power),
        )

    def get_bars(
        self,
        symbol: str,
        timeframe: str,
        start: datetime,
        end: datetime | None = None,
        limit: int | None = None,
    ) -> pd.DataFrame:
        from alpaca.data.requests import StockBarsRequest
        from alpaca.data.timeframe import TimeFrame

        tf_map = {
            "1Min": TimeFrame.Minute,
            "5Min": TimeFrame(5, "Min"),
            "15Min": TimeFrame(15, "Min"),
            "1Hour": TimeFrame.Hour,
            "1Day": TimeFrame.Day,
        }
        tf = tf_map.get(timeframe, TimeFrame(15, "Min"))

        params = StockBarsRequest(
            symbol_or_symbols=symbol,
            timeframe=tf,
            start=start,
            end=end,
            limit=limit,
        )

        raw = self._retry(lambda: self._data.get_stock_bars(params))
        bars_list = raw[symbol] if symbol in raw else []

        if not bars_list:
            return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume"])

        rows = []
        for bar in bars_list:
            rows.append({
                "timestamp": bar.timestamp,
                "open": float(bar.open),
                "high": float(bar.high),
                "low": float(bar.low),
                "close": float(bar.close),
                "volume": int(bar.volume),
            })

        return pd.DataFrame(rows)

    def _retry(self, fn, attempts: int | None = None):
        """Retry with exponential backoff."""
        max_attempts = attempts or self._retry_attempts
        for attempt in range(max_attempts):
            try:
                return fn()
            except Exception as e:
                if attempt == max_attempts - 1:
                    raise
                wait = self._retry_backoff * (2 ** attempt)
                logger.warning(f"Broker API error (attempt {attempt + 1}/{max_attempts}): {e}. Retrying in {wait}s")
                time.sleep(wait)
