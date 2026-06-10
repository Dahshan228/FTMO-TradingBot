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
    qty: float
    filled_qty: float
    status: str        # "new", "filled", "partially_filled", "canceled", "rejected"
    filled_avg_price: float | None = None


@dataclass
class BrokerPosition:
    symbol: str
    qty: float
    side: str          # "long" or "short"
    avg_entry_price: float
    current_price: float
    unrealized_pnl: float
    # Broker-side ticket/handle for THIS position leg (MT5 ticket as a
    # string). On hedging accounts a symbol can carry multiple legs (main +
    # scale-on-profit add-on) and get_position surfaces only positions[0] —
    # callers reconciling volumes must check ``ref`` against their stored
    # broker_ref before trusting the read. None for adapters that don't
    # expose per-position handles (Alpaca, legacy mocks).
    ref: str | None = None


@dataclass
class AccountInfo:
    equity: float
    cash: float
    buying_power: float
    # Realized balance (excludes floating P/L). FTMO's daily-loss reference is
    # the BALANCE at 00:00 CE(S)T, not equity. Defaults to 0.0 for adapters
    # that don't distinguish it; callers that need it fall back to equity.
    balance: float = 0.0


class BrokerAPIError(Exception):
    """Raised when a broker call fails for any reason other than a well-defined
    'no such resource' response. Callers must distinguish this from a None
    result — a transient 500 from the broker must not be treated as 'flat'."""


class MarketClosedError(BrokerAPIError):
    """Raised when an order is rejected because the market is closed.

    Subclass of BrokerAPIError so existing ``except BrokerAPIError`` catches
    still work. Bots SHOULD catch MarketClosedError separately and treat it
    as informational (no Discord notification, no alarming log) — it's an
    expected condition during weekends, holidays, and broker-side maintenance
    breaks. Operator never needs to act on it."""


def _is_no_position_error(exc: BaseException) -> bool:
    """Alpaca raises APIError with status_code=404 when the symbol has no open
    position. Any other status means something went wrong and callers must not
    interpret the failure as 'flat'."""
    status = getattr(exc, "status_code", None)
    if status == 404:
        return True
    msg = str(exc).lower()
    return "position does not exist" in msg or "no position" in msg


def _is_duplicate_client_order_id_error(exc: BaseException) -> bool:
    """Alpaca returns 422 with a 'client_order_id must be unique' message when
    a submit retries with the same client_order_id and the prior attempt
    actually landed. Callers should treat this as 'order already exists' and
    fetch by client_order_id rather than retrying.

    Alpaca's specific error codes for this case are 42210000 / 40010001
    depending on endpoint variant; matching on the substring keeps us robust
    to code changes."""
    status = getattr(exc, "status_code", None)
    if status not in (None, 422, 400, 409):
        return False
    msg = str(exc).lower()
    return (
        "client_order_id" in msg
        and ("unique" in msg or "duplicate" in msg or "already" in msg)
    )


def _is_non_retryable_error(exc: BaseException) -> bool:
    """4xx-class errors (other than rate limit) signal a bad request that won't
    succeed on retry — wrong qty, insufficient buying power, market closed.
    Retry only on 5xx, network errors, and 429. Without this, a malformed
    request causes a flurry of duplicate retry attempts and uses up the
    backoff budget on a request that can never succeed."""
    status = getattr(exc, "status_code", None)
    if status is None:
        return False
    # 429 (rate limit) is retryable; 4xx otherwise is not.
    return 400 <= status < 500 and status != 429


class BrokerAdapter(ABC):
    """Abstract interface for broker operations."""

    @abstractmethod
    def submit_order(
        self,
        side: str,
        qty: float,
        symbol: str,
        order_type: str = "market",
        time_in_force: str = "day",
        position_ref: str | None = None,
    ) -> Order:
        """Submit a market order.

        ``position_ref`` is an optional broker-side handle for the position
        this order is meant to close. MT5 hedging mode uses it to route
        through close-by-ticket so the close cannot be confused with a
        fresh open of the opposite side when ``positions_get`` is briefly
        empty. Brokers that don't need a per-position handle (Alpaca)
        ignore the value.
        """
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

    def get_open_refs(self, symbol: str) -> set[str] | None:
        """Return the set of open broker position refs (tickets) for ``symbol``.

        Used to detect when a scale-on-profit add-on -- a separate broker
        ticket from the main position -- has closed on its own break-even SL
        while the main is still open (``get_position`` only surfaces one
        position per symbol). Returns ``None`` when the broker cannot enumerate
        per-position tickets; callers must treat ``None`` as "unknown" and take
        no action. MT5Adapter overrides this with a ``positions_get`` query.
        """
        return None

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

    def modify_stops(
        self,
        position_ref: str,
        sl: float | None = None,
        tp: float | None = None,
    ) -> None:
        """Modify the SL/TP attached to an open position at the broker.

        Base is a no-op: Alpaca manages stops in software and does not
        need broker-side SL/TP attachment. MT5Adapter overrides this with
        a position_modify call to the broker.
        """
        return

    def quantize_size(
        self,
        size_frac: float,
        equity: float,
        price: float,
        symbol: str | None = None,
    ) -> float:
        """Convert a fraction-of-equity into broker-native order quantity.

        Returns 0.0 if the resulting size is below the broker's minimum increment --
        callers skip the entry when this returns 0.0. Default behaviour is share-based
        (integer-valued float). Subclasses override for instrument-specific quantization
        (e.g. lot rounding for MT5 -- see MT5Adapter.quantize_size).

        ``symbol`` is optional and ignored by the share-based default; MT5 uses
        it to select the right contract_size when sizing forex pairs whose
        contract_size differs from the configured default symbol.
        """
        notional = size_frac * equity
        return float(int(notional / price))

    def min_order_qty(self, symbol: str | None = None) -> float:
        """Minimum tradeable quantity in broker-native units.

        Returns 1.0 for share-based brokers (Alpaca). MT5Adapter overrides this
        with symbol_info.volume_min so the close path can detect positions that
        are too small to partially close.
        """
        return 1.0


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
        qty: float,
        symbol: str,
        order_type: str = "market",
        time_in_force: str = "day",
        position_ref: str | None = None,
    ) -> Order:
        from alpaca.trading.requests import MarketOrderRequest
        from alpaca.trading.enums import OrderSide, TimeInForce
        import uuid

        # Alpaca closes by symbol+side+qty, not by per-position handle.
        # Accept the parameter for adapter parity but do not act on it.
        del position_ref

        # Generate client_order_id BEFORE the retry loop so a transient network
        # error after the broker accepted the order doesn't produce a duplicate
        # on retry. Alpaca rejects same client_order_id with 422 which we then
        # treat as "already exists" and fetch the original order instead of
        # creating a second leg.
        client_order_id = f"spy-{uuid.uuid4().hex[:24]}"

        request = MarketOrderRequest(
            symbol=symbol,
            qty=int(qty),  # Alpaca SDK expects integer share count
            side=OrderSide.BUY if side == "buy" else OrderSide.SELL,
            time_in_force=TimeInForce.DAY if time_in_force == "day" else TimeInForce.GTC,
            client_order_id=client_order_id,
        )

        raw = self._submit_with_idempotency(request, client_order_id)

        return Order(
            id=str(raw.id),
            symbol=symbol,
            side=side,
            qty=qty,
            filled_qty=int(raw.filled_qty or 0),
            status=str(raw.status.value) if raw.status else "unknown",
            filled_avg_price=float(raw.filled_avg_price) if raw.filled_avg_price else None,
        )

    def _submit_with_idempotency(self, request, client_order_id: str):
        """Submit with retry that detects already-accepted prior attempts.

        Behavior:
          * 4xx (bad request, no buying power, etc.) — raise immediately; retry
            wouldn't help and would burn the backoff window on a doomed request.
          * 422 with 'client_order_id must be unique' — the previous attempt did
            land on the broker before the response timeout. Fetch the existing
            order by client_order_id and return it.
          * 5xx / network / 429 — retry with exponential backoff.
        """
        last_exc: BaseException | None = None
        for attempt in range(self._retry_attempts):
            try:
                return self._trading.submit_order(request)
            except Exception as e:
                if _is_duplicate_client_order_id_error(e):
                    logger.info(
                        f"Submit retry detected duplicate client_order_id "
                        f"{client_order_id} — fetching existing order"
                    )
                    return self._trading.get_order_by_client_order_id(client_order_id)
                if _is_non_retryable_error(e):
                    logger.error(
                        f"Submit failed with non-retryable error "
                        f"(status={getattr(e, 'status_code', '?')}): {e}"
                    )
                    raise
                last_exc = e
                if attempt < self._retry_attempts - 1:
                    wait = self._retry_backoff * (2 ** attempt)
                    logger.warning(
                        f"Submit retry {attempt + 1}/{self._retry_attempts}: "
                        f"{e}. Waiting {wait}s"
                    )
                    time.sleep(wait)
        # Exhausted retries
        raise last_exc if last_exc is not None else RuntimeError("submit_order failed")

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
        """Retry with exponential backoff.

        Skips retry on:
          * 4xx errors (other than 429) — the request itself is bad and won't
            succeed on retry. Without this, ``get_position`` against a flat
            paper account burns 3+ seconds retrying a 404 every boot, and the
            auto-reconcile job repeats the burn every 30 min while the bot
            holds no position.
          * "no position" 404s — caller (``get_position``) handles these as a
            valid None response after the retry loop completes.
        """
        max_attempts = attempts or self._retry_attempts
        for attempt in range(max_attempts):
            try:
                return fn()
            except Exception as e:
                if _is_no_position_error(e) or _is_non_retryable_error(e):
                    raise
                if attempt == max_attempts - 1:
                    raise
                wait = self._retry_backoff * (2 ** attempt)
                logger.warning(f"Broker API error (attempt {attempt + 1}/{max_attempts}): {e}. Retrying in {wait}s")
                time.sleep(wait)
