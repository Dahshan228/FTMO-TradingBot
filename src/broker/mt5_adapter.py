from __future__ import annotations

"""MT5Adapter -- wraps MetaTrader5 Python package for FTMO MT5 servers.

The MetaTrader5 module is Windows-only and requires a running MT5
terminal. Tests stub the module via tests/conftest.py:mock_mt5.
"""

import logging
import math
import os
import time
import uuid
from datetime import datetime, timezone

import pandas as pd

from src.broker.adapter import (
    AccountInfo,
    BrokerAPIError,
    BrokerAdapter,
    BrokerPosition,
    Order,
)

logger = logging.getLogger(__name__)


def _tf_map(mt5):
    return {
        "M1": mt5.TIMEFRAME_M1,
        "M5": mt5.TIMEFRAME_M5,
        "M15": mt5.TIMEFRAME_M15,
        "M30": mt5.TIMEFRAME_M30,
        "H1": mt5.TIMEFRAME_H1,
        "D1": mt5.TIMEFRAME_D1,
    }


class MT5Adapter(BrokerAdapter):
    def __init__(self, config: dict) -> None:
        import MetaTrader5 as mt5  # noqa: N813

        self._mt5 = mt5
        broker_cfg = config["broker"]
        mt5_cfg = broker_cfg["mt5"]
        self._symbol_cfg = mt5_cfg["symbol"]
        self._contract_size_cfg = float(mt5_cfg.get("contract_size_per_lot", 1.0))
        self._retry_attempts = broker_cfg.get("retry_attempts", 3)
        self._retry_backoff = broker_cfg.get("retry_backoff_base", 1.0)

        account = os.environ.get("FTMO_MT5_ACCOUNT")
        password = os.environ.get("FTMO_MT5_PASSWORD")
        server = os.environ.get("FTMO_MT5_SERVER", mt5_cfg.get("server"))
        if not account or not password:
            raise EnvironmentError(
                "FTMO_MT5_ACCOUNT and FTMO_MT5_PASSWORD must be set in env"
            )

        if not mt5.initialize():
            raise EnvironmentError(f"mt5.initialize failed: {mt5.last_error()}")
        if not mt5.login(int(account), password=password, server=server):
            raise EnvironmentError(f"mt5.login failed: {mt5.last_error()}")

        # Verify netting mode (FTMO uses netting). Fail loud on hedging.
        acct = mt5.account_info()
        if acct is None:
            raise EnvironmentError(f"mt5.account_info returned None: {mt5.last_error()}")
        if acct.margin_mode == mt5.ACCOUNT_MARGIN_MODE_RETAIL_HEDGING:
            raise EnvironmentError(
                "FTMO server reports HEDGING mode but engine assumes "
                "netting (one position per symbol). Refusing to start."
            )

        # Resolve broker-specific symbol name (US500 / US500.cash / SPX500)
        symbols = mt5.symbols_get(group=f"*{self._symbol_cfg}*")
        if not symbols:
            raise EnvironmentError(
                f"No symbol matching pattern *{self._symbol_cfg}* on server {server}"
            )
        # Prefer exact match; else first hit
        match = next((s for s in symbols if s.name == self._symbol_cfg), symbols[0])
        self._resolved_symbol = match.name
        self._symbol_info = mt5.symbol_info(self._resolved_symbol)
        if self._symbol_info is None:
            raise EnvironmentError(
                f"mt5.symbol_info({self._resolved_symbol}) returned None"
            )

        logger.info(
            f"MT5Adapter connected: account={account} server={server} "
            f"symbol={self._resolved_symbol} (resolved from {self._symbol_cfg})"
        )

    def is_connected(self) -> bool:
        return self._mt5.terminal_info() is not None

    def get_account(self) -> AccountInfo:
        acct = self._retry(self._mt5.account_info)
        if acct is None:
            raise BrokerAPIError(f"account_info returned None: {self._mt5.last_error()}")
        return AccountInfo(
            equity=float(acct.equity),
            cash=float(acct.balance),
            buying_power=float(acct.margin_free),
        )

    def get_position(self, symbol: str) -> BrokerPosition | None:
        positions = self._retry(
            lambda: self._mt5.positions_get(symbol=self._resolved_symbol)
        )
        if positions is None:
            raise BrokerAPIError(
                f"positions_get failed: {self._mt5.last_error()}"
            )
        if len(positions) == 0:
            return None
        # Netting mode: at most one position per symbol
        p = positions[0]
        side = "long" if p.type == self._mt5.POSITION_TYPE_BUY else "short"
        return BrokerPosition(
            symbol=symbol,
            qty=float(p.volume),
            side=side,
            avg_entry_price=float(p.price_open),
            current_price=float(p.price_current),
            unrealized_pnl=float(p.profit),
        )

    def get_order(self, order_id: str) -> Order:
        order_id_int = int(order_id)
        result = self._mt5.orders_get(ticket=order_id_int)
        if result is None or len(result) == 0:
            result = self._mt5.history_orders_get(ticket=order_id_int)
        if result is None or len(result) == 0:
            raise BrokerAPIError(f"Order {order_id} not found")
        o = result[0]
        side = "buy" if o.type == self._mt5.ORDER_TYPE_BUY else "sell"
        return Order(
            id=str(o.ticket),
            symbol=str(o.symbol),
            side=side,
            qty=float(o.volume_initial),
            filled_qty=float(o.volume_initial - o.volume_current),
            status=self._map_order_state(o.state),
            filled_avg_price=float(o.price_current) if o.price_current else None,
        )

    def get_bars(
        self,
        symbol: str,
        timeframe: str,
        start: datetime,
        end: datetime | None = None,
        limit: int | None = None,
    ) -> pd.DataFrame:
        tf = _tf_map(self._mt5).get(timeframe)
        if tf is None:
            raise ValueError(f"Unsupported timeframe: {timeframe}")
        if end is None:
            end = datetime.now(tz=timezone.utc)
        rates = self._mt5.copy_rates_range(self._resolved_symbol, tf, start, end)
        if rates is None or len(rates) == 0:
            return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume"])
        df = pd.DataFrame(rates)
        df["timestamp"] = pd.to_datetime(df["time"], unit="s", utc=True)
        df = df.rename(columns={"tick_volume": "volume"})
        return df[["timestamp", "open", "high", "low", "close", "volume"]]

    # ------------------------------------------------------------------ #
    # Write methods                                                        #
    # ------------------------------------------------------------------ #

    def submit_order(
        self,
        side: str,
        qty: float,
        symbol: str,
        order_type: str = "market",
        time_in_force: str = "day",
        sl: float | None = None,
        tp: float | None = None,
    ) -> Order:
        m = self._mt5
        if order_type != "market":
            raise NotImplementedError("Only market orders supported on MT5 path")

        # Generate magic + comment for idempotent retries.
        client_uuid = uuid.uuid4()
        magic = client_uuid.int & 0x7FFFFFFF  # MT5 magic is signed int32
        comment = client_uuid.hex[:24]
        order_type_mt5 = m.ORDER_TYPE_BUY if side == "buy" else m.ORDER_TYPE_SELL

        request = {
            "action": m.TRADE_ACTION_DEAL,
            "symbol": self._resolved_symbol,
            "volume": float(qty),
            "type": order_type_mt5,
            "type_filling": m.ORDER_FILLING_IOC,
            "magic": magic,
            "comment": comment,
            "deviation": 20,  # max slippage in points
        }
        if sl is not None:
            request["sl"] = float(sl)
        if tp is not None:
            request["tp"] = float(tp)

        last_exc: BaseException | None = None
        for attempt in range(self._retry_attempts):
            try:
                result = m.order_send(request)
            except Exception as e:
                logger.warning(
                    f"order_send raised on attempt {attempt + 1}: {e}. "
                    f"Scanning positions for magic={magic} before retry"
                )
                existing = self._find_position_by_magic(magic)
                if existing is not None:
                    logger.info(f"Found landed order via magic — ticket={existing.ticket}")
                    return Order(
                        id=str(existing.ticket), symbol=symbol, side=side,
                        qty=float(existing.volume),
                        filled_qty=float(existing.volume),
                        status="filled", filled_avg_price=float(existing.price_open),
                    )
                last_exc = e
                if attempt < self._retry_attempts - 1:
                    time.sleep(self._retry_backoff * (2 ** attempt))
                    continue
                raise BrokerAPIError(
                    f"order_send raised after {self._retry_attempts} attempts: {e}"
                ) from e

            if result is None:
                # MT5 returned no result — transient connection issue
                logger.warning(
                    f"order_send returned None on attempt {attempt + 1}. "
                    f"Scanning positions for magic={magic} before retry"
                )
                existing = self._find_position_by_magic(magic)
                if existing is not None:
                    return Order(
                        id=str(existing.ticket), symbol=symbol, side=side,
                        qty=float(existing.volume),
                        filled_qty=float(existing.volume),
                        status="filled", filled_avg_price=float(existing.price_open),
                    )
                if attempt < self._retry_attempts - 1:
                    time.sleep(self._retry_backoff * (2 ** attempt))
                    continue
                raise BrokerAPIError(
                    f"order_send returned None after {self._retry_attempts} attempts: "
                    f"{self._mt5.last_error()}"
                )

            if result.retcode == m.TRADE_RETCODE_DONE:
                return Order(
                    id=str(result.order), symbol=symbol, side=side,
                    qty=float(qty), filled_qty=float(qty),
                    status="filled",
                    filled_avg_price=float(result.price),
                )

            # Non-retryable retcodes raise immediately
            if self._is_non_retryable(result.retcode):
                raise BrokerAPIError(
                    f"order_send {self._retcode_name(result.retcode)}: {result.comment}"
                )

            # Retryable: requote, connection
            logger.warning(
                f"order_send retcode={self._retcode_name(result.retcode)} "
                f"({result.comment}) — retry {attempt + 1}/{self._retry_attempts}"
            )
            if attempt < self._retry_attempts - 1:
                time.sleep(self._retry_backoff * (2 ** attempt))
                # Before retrying, scan for an existing position with our magic
                existing = self._find_position_by_magic(magic)
                if existing is not None:
                    return Order(
                        id=str(existing.ticket), symbol=symbol, side=side,
                        qty=float(existing.volume),
                        filled_qty=float(existing.volume),
                        status="filled", filled_avg_price=float(existing.price_open),
                    )
        raise BrokerAPIError(
            f"order_send exhausted {self._retry_attempts} retries"
        )

    def cancel_order(self, order_id: str) -> None:
        m = self._mt5
        request = {
            "action": m.TRADE_ACTION_REMOVE,
            "order": int(order_id),
        }
        result = m.order_send(request)
        if result is None or result.retcode != m.TRADE_RETCODE_DONE:
            raise BrokerAPIError(
                f"cancel_order({order_id}) failed: "
                f"{self._retcode_name(result.retcode if result else -1)}"
            )

    def modify_stops(
        self,
        position_ref: str,
        sl: float | None = None,
        tp: float | None = None,
    ) -> None:
        m = self._mt5
        request = {
            "action": m.TRADE_ACTION_SLTP,
            "position": int(position_ref),
            "sl": float(sl) if sl is not None else 0.0,
            "tp": float(tp) if tp is not None else 0.0,
        }
        result = m.order_send(request)
        if result is None or result.retcode != m.TRADE_RETCODE_DONE:
            raise BrokerAPIError(
                f"modify_stops({position_ref}) failed: "
                f"{self._retcode_name(result.retcode if result else -1)}"
            )

    def quantize_size(
        self,
        size_frac: float,
        equity: float,
        price: float,
    ) -> float:
        si = self._symbol_info
        notional = size_frac * equity
        raw_lots = notional / (price * si.trade_contract_size)
        lots = math.floor(raw_lots / si.volume_step) * si.volume_step
        lots = round(lots, 8)  # FP cleanup
        return lots if lots >= si.volume_min else 0.0

    def min_order_qty(self) -> float:
        """Return the minimum lot size for this MT5 symbol (volume_min)."""
        return float(self._symbol_info.volume_min)

    # ------------------------------------------------------------------ #
    # Helpers                                                              #
    # ------------------------------------------------------------------ #

    def _is_non_retryable(self, retcode: int) -> bool:
        m = self._mt5
        return retcode in {
            m.TRADE_RETCODE_INVALID_VOLUME,
            m.TRADE_RETCODE_NO_MONEY,
            m.TRADE_RETCODE_MARKET_CLOSED,
        }

    def _retcode_name(self, retcode: int) -> str:
        m = self._mt5
        return {
            m.TRADE_RETCODE_DONE: "DONE",
            m.TRADE_RETCODE_REQUOTE: "REQUOTE",
            m.TRADE_RETCODE_CONNECTION: "CONNECTION",
            m.TRADE_RETCODE_INVALID_VOLUME: "INVALID_VOLUME",
            m.TRADE_RETCODE_NO_MONEY: "NO_MONEY",
            m.TRADE_RETCODE_MARKET_CLOSED: "MARKET_CLOSED",
        }.get(retcode, f"UNKNOWN({retcode})")

    def _find_position_by_magic(self, magic: int):
        positions = self._mt5.positions_get(symbol=self._resolved_symbol)
        if positions is None or len(positions) == 0:
            return None
        for p in positions:
            if getattr(p, "magic", None) == magic:
                return p
        return None

    def _map_order_state(self, state: int) -> str:
        return {
            0: "new",
            1: "filled",
            2: "partially_filled",
            3: "canceled",
            4: "rejected",
        }.get(state, "unknown")

    def _retry(self, fn, attempts: int | None = None, retry_on_none: bool = False):
        max_attempts = attempts or self._retry_attempts
        last_exc: BaseException | None = None
        for attempt in range(max_attempts):
            try:
                result = fn()
                if retry_on_none and result is None and attempt < max_attempts - 1:
                    wait = self._retry_backoff * (2 ** attempt)
                    logger.warning(
                        f"MT5 call returned None — retry {attempt + 1}/{max_attempts}. "
                        f"Waiting {wait}s"
                    )
                    time.sleep(wait)
                    continue
                return result
            except Exception as e:
                last_exc = e
                if attempt < max_attempts - 1:
                    wait = self._retry_backoff * (2 ** attempt)
                    logger.warning(
                        f"MT5 call retry {attempt + 1}/{max_attempts}: {e}. "
                        f"Waiting {wait}s"
                    )
                    time.sleep(wait)
        if last_exc:
            raise last_exc
