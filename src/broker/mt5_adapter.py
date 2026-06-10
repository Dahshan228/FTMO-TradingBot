from __future__ import annotations

"""MT5Adapter -- wraps MetaTrader5 Python package for FTMO MT5 servers.

The MetaTrader5 module is Windows-only and requires a running MT5
terminal. Tests stub the module via tests/conftest.py:mock_mt5.
"""

import logging
import os
import time
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any

import pandas as pd

from src.broker.adapter import (
    AccountInfo,
    BrokerAPIError,
    BrokerAdapter,
    BrokerPosition,
    MarketClosedError,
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

        # Detect margin mode; warn on hedging but do not refuse to start.
        acct = mt5.account_info()
        if acct is None:
            raise EnvironmentError(f"mt5.account_info returned None: {mt5.last_error()}")
        self._is_hedging = (acct.margin_mode == mt5.ACCOUNT_MARGIN_MODE_RETAIL_HEDGING)
        if self._is_hedging:
            logger.warning(
                "FTMO server reports HEDGING mode. Adapter will translate "
                "engine-issued closes into close-by-ticket calls. Note: the "
                "engine still assumes one logical position per symbol, so "
                "do not run multiple bots against the same MT5 account."
            )

        # Per-call symbol resolution caches.  ``_resolved_symbol_cache`` maps a
        # caller-supplied symbol (e.g. "EURUSD.sim" or the config "US500") to
        # the broker's actual symbol name; ``_symbol_info_cache`` caches the
        # resolved info struct so quantize_size doesn't re-query MT5 per call.
        self._resolved_symbol_cache: dict[str, str] = {}
        self._symbol_info_cache: dict[str, Any] = {}

        # Pre-resolve the configured symbol so legacy callers that don't pass
        # a symbol still see the same self._resolved_symbol / self._symbol_info
        # they always did.
        self._resolved_symbol = self._resolve_symbol(self._symbol_cfg)
        self._symbol_info = self._lookup_symbol_info(self._resolved_symbol)

        logger.info(
            f"MT5Adapter connected: account={account} server={server} "
            f"symbol={self._resolved_symbol} (resolved from {self._symbol_cfg})"
        )

    # ------------------------------------------------------------------ #
    # Per-symbol resolution + info caching                                  #
    # ------------------------------------------------------------------ #

    def _resolve_symbol(self, symbol: str) -> str:
        """Resolve a config / caller symbol to the broker's actual name.

        Examples: 'US500' -> 'US500.sim' on FTMO Demo, 'US500' on funded.
        Forex pairs typically resolve to themselves (e.g. 'EURUSD.sim').
        Raises BrokerAPIError if nothing matches.

        Resolution order (strict, no fuzzy fallback):
          1. Exact match (``s.name == symbol``)
          2. ``symbol + ".sim"`` (FTMO Demo suffix)
          3. ``symbol + "."`` followed by anything (other broker suffixes)
        We REFUSE to fall back to ``symbols[0]`` of a wildcard match — the
        previous behaviour silently routed e.g. config ``EUR`` to ``EURGBP``
        if that happened to come first alphabetically.
        """
        cached = self._resolved_symbol_cache.get(symbol)
        if cached is not None:
            return cached
        symbols = self._mt5.symbols_get(group=f"*{symbol}*")
        if not symbols:
            raise BrokerAPIError(
                f"No symbol matching pattern *{symbol}* on the broker"
            )
        # 1. Exact
        match = next((s for s in symbols if s.name == symbol), None)
        # 2. Demo .sim suffix
        if match is None:
            match = next((s for s in symbols if s.name == f"{symbol}.sim"), None)
        # 3. Any "<symbol>.<suffix>" form
        if match is None:
            match = next(
                (s for s in symbols if s.name.startswith(f"{symbol}.")), None,
            )
        if match is None:
            raise BrokerAPIError(
                f"No exact / .sim / .<suffix> match for symbol={symbol!r}; "
                f"refusing to guess from {[s.name for s in symbols][:5]}. "
                "Set the explicit broker symbol in config."
            )
        self._resolved_symbol_cache[symbol] = match.name
        return match.name

    def _lookup_symbol_info(self, resolved_symbol: str):
        """Fetch and cache mt5.symbol_info for a resolved symbol name."""
        cached = self._symbol_info_cache.get(resolved_symbol)
        if cached is not None:
            return cached
        info = self._mt5.symbol_info(resolved_symbol)
        if info is None:
            raise BrokerAPIError(
                f"mt5.symbol_info({resolved_symbol}) returned None"
            )
        self._symbol_info_cache[resolved_symbol] = info
        return info

    def _resolve_for_call(self, symbol: str | None) -> str:
        """Resolve a per-call symbol, falling back to the configured symbol."""
        if not symbol:
            return self._resolved_symbol
        return self._resolve_symbol(symbol)

    def is_connected(self) -> bool:
        """True only when both the local terminal AND the broker session are up.

        ``terminal_info()`` returns truthy as long as the MT5 desktop process
        is alive locally; it does NOT verify the FTMO server session is
        reachable. Without the account_info() probe the bot would happily
        report "connected" while every order silently failed during a network
        outage to the broker.
        """
        try:
            term = self._mt5.terminal_info()
        except Exception:
            return False
        if term is None:
            return False
        try:
            acct = self._mt5.account_info()
        except Exception:
            return False
        return acct is not None

    def get_account(self) -> AccountInfo:
        acct = self._retry(self._mt5.account_info)
        if acct is None:
            raise BrokerAPIError(f"account_info returned None: {self._mt5.last_error()}")
        # Account fields are a snapshot of the local terminal's last sync
        # with the broker. ``trade_allowed`` is reset by MT5 when the
        # session disconnects from the FTMO server even while the local
        # process keeps reporting account_info. Surface the disabled state
        # so callers (FTMO gates, sizing) can refuse to act on stale equity.
        if hasattr(acct, "trade_allowed") and not acct.trade_allowed:
            logger.warning(
                "MT5 account_info: trade_allowed=False (broker session "
                "may be disconnected); equity=%.2f may be stale",
                float(acct.equity),
            )
        return AccountInfo(
            equity=float(acct.equity),
            cash=float(acct.balance),
            buying_power=float(acct.margin_free),
            balance=float(acct.balance),
        )

    def get_position(self, symbol: str) -> BrokerPosition | None:
        resolved = self._resolve_for_call(symbol)
        positions = self._retry(
            lambda: self._mt5.positions_get(symbol=resolved)
        )
        if positions is None:
            raise BrokerAPIError(
                f"positions_get failed: {self._mt5.last_error()}"
            )
        if len(positions) == 0:
            return None
        # Netting mode: at most one position per symbol; FTMO Demo runs in
        # hedging mode where multiple positions per symbol are possible
        # (e.g. residual leg from a partial close, or a manual GUI entry
        # alongside the bot's). Surface this so the operator knows the
        # bot's reads will only see whatever positions[0] returns first.
        if self._is_hedging and len(positions) > 1:
            logger.warning(
                "get_position(%s): hedging mode with %d positions on the "
                "broker — bot tracks only positions[0] (ticket=%s); other "
                "tickets: %s",
                resolved, len(positions), positions[0].ticket,
                [p.ticket for p in positions[1:]],
            )
        p = positions[0]
        side = "long" if p.type == self._mt5.POSITION_TYPE_BUY else "short"
        return BrokerPosition(
            symbol=symbol,
            qty=float(p.volume),
            side=side,
            avg_entry_price=float(p.price_open),
            current_price=float(p.price_current),
            unrealized_pnl=float(p.profit),
            ref=str(p.ticket),
        )

    def get_open_refs(self, symbol: str) -> set[str]:
        """Return every open position ticket for ``symbol`` as strings.

        Unlike ``get_position`` (which surfaces only ``positions[0]``), this
        returns all tickets so callers can tell whether a specific leg -- e.g.
        a scale-on-profit add-on that closed on its own break-even SL while the
        main is still open -- is gone. Raises on a comms failure (mirrors
        ``get_position``); a returned set is authoritative (empty == flat).
        """
        resolved = self._resolve_for_call(symbol)
        positions = self._retry(
            lambda: self._mt5.positions_get(symbol=resolved)
        )
        if positions is None:
            raise BrokerAPIError(
                f"positions_get failed: {self._mt5.last_error()}"
            )
        return {str(p.ticket) for p in positions}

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
        resolved = self._resolve_for_call(symbol)
        # Ensure the symbol is selected for the Python session — MT5 silently
        # returns 0 bars for unselected symbols even when they appear on a chart.
        # Check the return so a missing-symbol path raises with a clear error
        # instead of silently returning an empty DataFrame that downstream
        # treats as "no bars" / "halt loop".
        if not self._mt5.symbol_select(resolved, True):
            raise BrokerAPIError(
                f"symbol_select({resolved}) returned False: {self._mt5.last_error()}"
            )
        if end is None:
            # Pad end by 1 day. copy_rates_range returns 0 bars when ``end``
            # falls in a market-closed gap (weekends, post-session) even
            # though there ARE valid bars in the [start, end] window. Padding
            # past the current time ensures the query reaches the most recent
            # available bar regardless of session state. MT5 silently caps at
            # the last real bar, no future bars are fabricated.
            end = datetime.now(tz=timezone.utc) + timedelta(days=1)
        rates = self._mt5.copy_rates_range(resolved, tf, start, end)
        if rates is None or len(rates) == 0:
            return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume"])
        df = pd.DataFrame(rates)
        df["timestamp"] = pd.to_datetime(df["time"], unit="s", utc=True)
        df = df.rename(columns={"tick_volume": "volume"})
        # If caller supplied an explicit end, trim future-of-end rows that the
        # +1 day padding might have admitted. Padding only kicks in when
        # end was None, so this is a no-op for explicit end values.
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
        position_ref: str | None = None,
    ) -> Order:
        m = self._mt5
        if order_type != "market":
            raise NotImplementedError("Only market orders supported on MT5 path")

        resolved = self._resolve_for_call(symbol)
        si = self._lookup_symbol_info(resolved)

        # Pick filling mode supported by THIS symbol. BTCUSD.sim on FTMO
        # rejects IOC with retcode 10030; the symbol bitmask says FOK only.
        primary_fill = self._pick_filling_mode(si)
        secondary_fill = (
            m.ORDER_FILLING_IOC if primary_fill == self._fok_request_const()
            else self._fok_request_const()
        )
        use_secondary = False

        # Generate magic + comment for idempotent retries.
        client_uuid = uuid.uuid4()
        magic = client_uuid.int & 0x7FFFFFFF  # MT5 magic is signed int32
        comment = client_uuid.hex[:24]
        order_type_mt5 = m.ORDER_TYPE_BUY if side == "buy" else m.ORDER_TYPE_SELL

        request = {
            "action": m.TRADE_ACTION_DEAL,
            "symbol": resolved,
            "volume": float(qty),
            "type": order_type_mt5,
            "type_filling": primary_fill,
            "magic": magic,
            "comment": comment,
            "deviation": 20,  # max slippage in points
        }
        if sl is not None:
            request["sl"] = float(sl)
        if tp is not None:
            request["tp"] = float(tp)

        # Hedging-mode close detection: MT5 in hedging mode requires the
        # explicit ``position=<ticket>`` field to close a specific ticket
        # rather than opening a new opposing position.
        #
        # Two paths:
        #   (a) Caller passed ``position_ref`` — this is unambiguously a
        #       close. Use that ticket directly. Don't depend on
        #       ``positions_get`` returning the position right now: a
        #       transient empty response previously caused the close to
        #       go through as a fresh opposing OPEN, leaving a phantom
        #       position on the broker that subsequent entries would
        #       trip over.
        #   (b) No ``position_ref`` — fall back to the legacy scan. This
        #       path stays for opens (the scan finds nothing and the
        #       order routes as a fresh open) and for legacy callers that
        #       haven't been migrated yet.
        if self._is_hedging and position_ref is not None:
            try:
                ticket_int = int(position_ref)
            except (TypeError, ValueError):
                raise BrokerAPIError(
                    f"submit_order: invalid position_ref={position_ref!r}"
                )
            existing_volume: float | None = None
            try:
                refs = m.positions_get(ticket=ticket_int) or ()
                if refs:
                    existing_volume = float(refs[0].volume)
            except Exception as exc:
                logger.warning(
                    f"submit_order: positions_get(ticket={ticket_int}) raised "
                    f"{exc} — proceeding with caller-supplied volume"
                )
            request["position"] = ticket_int
            if existing_volume is not None:
                request["volume"] = min(float(qty), existing_volume)
            logger.info(
                f"Hedging mode: routing submit_order side={side} qty={qty} "
                f"as close-by-ticket of position {ticket_int} "
                f"(broker volume={existing_volume})"
            )
        elif self._is_hedging:
            existing_positions = m.positions_get(symbol=resolved) or ()
            for p in existing_positions:
                p_side = "buy" if p.type == m.POSITION_TYPE_BUY else "sell"
                if p_side != side:
                    # Opposite side -> treat as close-by-ticket
                    request["position"] = int(p.ticket)
                    # Cap volume at the existing position's volume so we never
                    # close more than exists (engine should send matching qty
                    # but be defensive -- a partial close passes through cleanly).
                    request["volume"] = min(float(qty), float(p.volume))
                    logger.info(
                        f"Hedging mode: routing submit_order side={side} qty={qty} "
                        f"as close-by-ticket of position {p.ticket} "
                        f"(existing volume={p.volume}) — auto-detected, no "
                        "position_ref supplied"
                    )
                    break  # only one position expected (engine invariant)

        last_retcode: int | None = None
        last_comment: str = ""
        for attempt in range(self._retry_attempts):
            try:
                result = m.order_send(request)
            except Exception as e:
                logger.warning(
                    f"order_send raised on attempt {attempt + 1}: {e}. "
                    f"Scanning positions for magic={magic} before retry"
                )
                existing = self._find_position_by_magic(magic, resolved, comment)
                if existing is not None:
                    logger.info(f"Found landed order via magic — ticket={existing.ticket}")
                    return Order(
                        id=str(existing.ticket), symbol=symbol, side=side,
                        qty=float(qty),
                        filled_qty=float(existing.volume),
                        status=("partially_filled"
                                if float(existing.volume) < float(qty)
                                else "filled"),
                        filled_avg_price=float(existing.price_open),
                    )
                if attempt < self._retry_attempts - 1:
                    time.sleep(self._retry_backoff * (2 ** attempt))
                    continue
                # Final scan in case the very last attempt landed despite raising
                existing = self._find_position_by_magic(magic, resolved, comment)
                if existing is not None:
                    return Order(
                        id=str(existing.ticket), symbol=symbol, side=side,
                        qty=float(qty),
                        filled_qty=float(existing.volume),
                        status=("partially_filled"
                                if float(existing.volume) < float(qty)
                                else "filled"),
                        filled_avg_price=float(existing.price_open),
                    )
                raise BrokerAPIError(
                    f"order_send raised after {self._retry_attempts} attempts: {e}"
                ) from e

            if result is None:
                # MT5 returned no result — transient connection issue
                logger.warning(
                    f"order_send returned None on attempt {attempt + 1}. "
                    f"Scanning positions for magic={magic} before retry"
                )
                existing = self._find_position_by_magic(magic, resolved, comment)
                if existing is not None:
                    return Order(
                        id=str(existing.ticket), symbol=symbol, side=side,
                        qty=float(qty),
                        filled_qty=float(existing.volume),
                        status=("partially_filled"
                                if float(existing.volume) < float(qty)
                                else "filled"),
                        filled_avg_price=float(existing.price_open),
                    )
                if attempt < self._retry_attempts - 1:
                    time.sleep(self._retry_backoff * (2 ** attempt))
                    continue
                # Final scan in case the very last attempt landed despite returning None
                existing = self._find_position_by_magic(magic, resolved, comment)
                if existing is not None:
                    return Order(
                        id=str(existing.ticket), symbol=symbol, side=side,
                        qty=float(qty),
                        filled_qty=float(existing.volume),
                        status=("partially_filled"
                                if float(existing.volume) < float(qty)
                                else "filled"),
                        filled_avg_price=float(existing.price_open),
                    )
                raise BrokerAPIError(
                    f"order_send returned None after {self._retry_attempts} attempts: "
                    f"{self._mt5.last_error()}"
                )

            # DONE_PARTIAL: broker accepted only part of the volume. Treating
            # it as a retryable error would re-submit and risk double-filling
            # on top of the existing partial. Funnel both DONE and DONE_PARTIAL
            # through the same success branch — let the broker's actual filled
            # qty (resolved via positions_get) dictate ``filled_qty``.
            done_partial = getattr(m, "TRADE_RETCODE_DONE_PARTIAL", None)
            is_done = result.retcode == m.TRADE_RETCODE_DONE
            is_done_partial = done_partial is not None and result.retcode == done_partial
            if is_done or is_done_partial:
                # ``result.price`` can disagree with the broker's recorded
                # avg_entry_price when there's slippage between the request
                # and the fill (e.g. BTC drifted 1.2% overnight while the
                # bot used yesterday's close as its reference price). The
                # broker's positions_get is authoritative; result.price is
                # only used as a fallback when we can't find the position
                # by magic+comment. This prevents the BTC reconcile from
                # halting on price mismatches that are real but inevitable.
                broker_price = self._post_fill_avg_entry_price(
                    magic=magic, comment=comment, resolved=resolved,
                )
                fill_price = (
                    broker_price if broker_price is not None
                    else float(result.price)
                )
                # On DONE_PARTIAL the broker recorded a smaller volume than
                # requested. Pull the actual filled qty from positions_get;
                # fall back to result.volume (the deal's filled amount) if
                # the position-scan can't resolve it.
                actual_filled = float(qty)
                if is_done_partial:
                    existing = self._find_position_by_magic(magic, resolved, comment)
                    if existing is not None:
                        actual_filled = float(existing.volume)
                    else:
                        actual_filled = float(getattr(result, "volume", qty))
                filled_order = Order(
                    id=str(result.order), symbol=symbol, side=side,
                    qty=float(qty), filled_qty=actual_filled,
                    status=(
                        "partially_filled"
                        if actual_filled < float(qty)
                        else "filled"
                    ),
                    filled_avg_price=fill_price,
                )
                if is_done_partial:
                    logger.warning(
                        f"order_send DONE_PARTIAL: requested {qty}, "
                        f"filled {actual_filled} ({result.comment})"
                    )
                # Verify the broker actually attached the requested SL.
                # MT5 can silently drop SL/TP (e.g. on netting-mode close
                # trades, or when the level violates stop-level restrictions).
                # Skip the check when:
                #   * No SL/TP was requested (pure close order), OR
                #   * The request was routed as a close-by-ticket
                #     (``request["position"]`` set). The transaction
                #     CLOSED an existing position rather than opening a
                #     new one, so there's no fresh position to attach
                #     stops to. Verifying anyway hits a phantom position
                #     and triggers a spurious "Position is naked" alarm.
                is_close_by_ticket = "position" in request
                if (sl is not None or tp is not None) and not is_close_by_ticket:
                    self._verify_sl_attached(
                        ticket=result.order,
                        symbol=symbol,
                        resolved_symbol=resolved,
                        sl=sl,
                        tp=tp,
                    )
                return filled_order

            # Non-retryable retcodes raise immediately. MARKET_CLOSED gets a
            # dedicated subclass so callers can suppress the (expected, noisy)
            # weekend / holiday / broker-maintenance case.
            if result.retcode == m.TRADE_RETCODE_MARKET_CLOSED:
                raise MarketClosedError(
                    f"order_send MARKET_CLOSED: {result.comment}"
                )

            # INVALID_FILL: broker rejected our filling mode. Swap FOK<->IOC
            # for the next attempt without consuming retry budget, so a
            # symbol whose advertised bitmask disagrees with what the broker
            # actually accepts still goes through on the second attempt.
            if self._is_invalid_fill_retcode(result.retcode):
                if not use_secondary:
                    use_secondary = True
                    request["type_filling"] = secondary_fill
                    logger.warning(
                        f"order_send INVALID_FILL with type_filling={primary_fill} "
                        f"({result.comment}) — swapping to {secondary_fill} and retrying"
                    )
                    continue  # immediate retry with swapped fill
                # Both FOK and IOC rejected — non-retryable
                raise BrokerAPIError(
                    f"order_send INVALID_FILL: both FOK and IOC rejected "
                    f"({result.comment})"
                )

            if self._is_non_retryable(result.retcode):
                raise BrokerAPIError(
                    f"order_send {self._retcode_name(result.retcode)}: {result.comment}"
                )

            # Retryable: requote, connection
            last_retcode = result.retcode
            last_comment = result.comment
            logger.warning(
                f"order_send retcode={self._retcode_name(result.retcode)} "
                f"({result.comment}) — retry {attempt + 1}/{self._retry_attempts}"
            )
            if attempt < self._retry_attempts - 1:
                time.sleep(self._retry_backoff * (2 ** attempt))
                # Before retrying, scan for an existing position with our magic
                existing = self._find_position_by_magic(magic, resolved, comment)
                if existing is not None:
                    return Order(
                        id=str(existing.ticket), symbol=symbol, side=side,
                        qty=float(qty),
                        filled_qty=float(existing.volume),
                        status=("partially_filled"
                                if float(existing.volume) < float(qty)
                                else "filled"),
                        filled_avg_price=float(existing.price_open),
                    )
        # Final magic-scan after retry exhaustion: a transient connection
        # failure on the LAST attempt may still have landed broker-side.
        existing = self._find_position_by_magic(magic, resolved, comment)
        if existing is not None:
            return Order(
                id=str(existing.ticket), symbol=symbol, side=side,
                qty=float(qty),
                filled_qty=float(existing.volume),
                status=("partially_filled"
                        if float(existing.volume) < float(qty)
                        else "filled"),
                filled_avg_price=float(existing.price_open),
            )
        raise BrokerAPIError(
            f"order_send exhausted {self._retry_attempts} retries "
            f"last_retcode={self._retcode_name(last_retcode) if last_retcode is not None else 'none'} "
            f"comment={last_comment!r}"
        )

    def _send_with_retry(self, request: dict, op_name: str):
        """Run order_send with retry on transient retcodes (REQUOTE/CONNECTION).

        Used by cancel_order and modify_stops; submit_order has its own
        more elaborate retry path because of magic-based idempotency.
        """
        m = self._mt5
        result = None
        for attempt in range(self._retry_attempts):
            result = m.order_send(request)
            if result is None:
                if attempt < self._retry_attempts - 1:
                    time.sleep(self._retry_backoff * (2 ** attempt))
                    continue
                return result
            if result.retcode == m.TRADE_RETCODE_DONE:
                return result
            # Transient: retry. Non-transient: return as-is for caller to raise.
            transient = result.retcode in {
                m.TRADE_RETCODE_REQUOTE,
                m.TRADE_RETCODE_CONNECTION,
            }
            if not transient:
                return result
            if attempt < self._retry_attempts - 1:
                logger.warning(
                    f"{op_name} retcode={self._retcode_name(result.retcode)} "
                    f"({result.comment}) — retry {attempt+1}/{self._retry_attempts}"
                )
                time.sleep(self._retry_backoff * (2 ** attempt))
        return result

    def cancel_order(self, order_id: str) -> None:
        m = self._mt5
        request = {
            "action": m.TRADE_ACTION_REMOVE,
            "order": int(order_id),
        }
        result = self._send_with_retry(request, op_name=f"cancel_order({order_id})")
        if result is None or result.retcode != m.TRADE_RETCODE_DONE:
            last_err = m.last_error()
            retcode = result.retcode if result else -1
            if result is not None and retcode == m.TRADE_RETCODE_MARKET_CLOSED:
                raise MarketClosedError(
                    f"cancel_order({order_id}) MARKET_CLOSED: {result.comment}"
                )
            raise BrokerAPIError(
                f"cancel_order({order_id}) failed: "
                f"{self._retcode_name(retcode)} "
                f"last_error={last_err}"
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
        result = self._send_with_retry(
            request, op_name=f"modify_stops({position_ref})"
        )
        if result is None or result.retcode != m.TRADE_RETCODE_DONE:
            last_err = m.last_error()
            retcode = result.retcode if result else -1
            # NO_CHANGES (10025) is MT5 saying "the SL/TP you sent already
            # matches what's on the position." That's a no-op success, not a
            # failure — silently return so live_loop can update its
            # _last_pushed_sl tracker and stop re-trying every bar.
            no_changes = getattr(m, "TRADE_RETCODE_NO_CHANGES", 10025)
            if result is not None and retcode == no_changes:
                return
            # MARKET_CLOSED needs the dedicated subclass so callers (notably
            # _verify_sl_attached) can suppress the (expected) weekend case
            # rather than reporting a "naked position".
            if result is not None and retcode == m.TRADE_RETCODE_MARKET_CLOSED:
                raise MarketClosedError(
                    f"modify_stops({position_ref}) MARKET_CLOSED: {result.comment}"
                )
            raise BrokerAPIError(
                f"modify_stops({position_ref}) failed: "
                f"{self._retcode_name(retcode)} "
                f"last_error={last_err}"
            )

    def quantize_size(
        self,
        size_frac: float,
        equity: float,
        price: float,
        symbol: str | None = None,
    ) -> float:
        """Convert a fraction-of-equity sizing into a broker lot count.

        Semantics: ``size_frac=0.05`` means 5% of equity exposed to the move.
        A 1% price move on the resulting position should P&L roughly
        ``0.01 * size_frac * equity`` in account currency. This matches the
        backtest formula ``pnl = (close - entry) / entry * size_pct * equity``
        which is asset-class neutral.

        Implementation uses MT5's ``order_calc_profit`` to derive PnL per lot
        for a hypothetical 1% move. This auto-handles all FX conversions:
        - BTC/US500 (USD-quoted, contract_size=1): 1 lot * 1% move = price/100
        - GBPUSD (USD-quoted forex): 1 lot * 1% = 100,000 * price * 0.01
        - GBPJPY (JPY-quoted forex): broker converts JPY P&L to USD via USDJPY

        The legacy formula ``notional / (price * contract_size)`` only worked
        for USD-quoted contracts with contract_size=1. It returned 0 for forex
        because a 100,000-unit lot at $5K notional yields ~0.0002 lots, below
        every broker's 0.01 minimum.

        Falls back to the legacy formula when ``order_calc_profit`` is
        unavailable (older MT5 SDK or returns None).
        """
        if symbol:
            resolved = self._resolve_for_call(symbol)
            si = self._lookup_symbol_info(resolved)
        else:
            resolved = self._resolved_symbol
            si = self._symbol_info

        target_pnl = float(size_frac) * 0.01 * float(equity)
        raw_lots: float | None = None

        calc = getattr(self._mt5, "order_calc_profit", None)
        if calc is not None and target_pnl > 0:
            try:
                one_lot_pnl = calc(
                    self._mt5.ORDER_TYPE_BUY,
                    resolved,
                    1.0,
                    float(price),
                    float(price) * 1.01,
                )
            except Exception as exc:
                logger.warning(
                    f"order_calc_profit raised for {resolved}: {exc} "
                    "— falling back to legacy lot formula"
                )
                one_lot_pnl = None
            if one_lot_pnl is not None and float(one_lot_pnl) > 0:
                raw_lots = target_pnl / float(one_lot_pnl)

        if raw_lots is None:
            # Legacy fallback. Correct for USD-quoted instruments with
            # contract_size=1; under-sizes forex.
            notional = size_frac * equity
            raw_lots = notional / (price * si.trade_contract_size)

        # Round-to-nearest-step. Closest to backtest's continuous-lot
        # semantics; overshoots by at most 0.5 step. Callers that pass a
        # PRE-CAPPED size_frac (live_loop._execute_action respects
        # max_notional_pct and buying_power) accept that round-up may
        # exceed the cap by at most 0.5 step worth of notional — small
        # enough to be tolerable given the bot's 22% combined exposure
        # vs 60% combined cap. BTC/forex runners use size_pct directly
        # (no pre-cap) so round-to-nearest matches backtest behaviour.
        # The volume_min gate still catches genuinely-too-small targets
        # (raw_lots < 0.5 step rounds to 0).
        step = float(si.volume_step)
        lots = round(raw_lots / step) * step
        lots = round(lots, 8)  # FP cleanup
        return lots if lots >= float(si.volume_min) else 0.0

    def min_order_qty(self, symbol: str | None = None) -> float:
        """Return the minimum lot size for an MT5 symbol (volume_min)."""
        if symbol:
            resolved = self._resolve_for_call(symbol)
            return float(self._lookup_symbol_info(resolved).volume_min)
        return float(self._symbol_info.volume_min)

    # ------------------------------------------------------------------ #
    # Helpers                                                              #
    # ------------------------------------------------------------------ #

    def _verify_sl_attached(
        self,
        ticket: int,
        symbol: str,
        sl: float | None,
        tp: float | None,
        resolved_symbol: str | None = None,
    ) -> None:
        """Confirm the broker attached the requested SL to the new position.

        After a successful fill, query positions_get and check that sl > 0
        when an SL was requested. If the broker silently dropped it, attempt
        a defensive modify_stops call. If that also fails, raise
        ``BrokerAPIError`` so the live loop knows the position is naked.

        Only runs when at least one of sl/tp was requested by the caller.
        If positions_get returns nothing or the position lacks an ``sl``
        attribute (unusual response format), the check is skipped with a
        warning rather than raising — defensive but non-crashing.
        """
        m = self._mt5
        target = resolved_symbol or self._resolved_symbol

        def _find_match() -> object | None:
            try:
                positions = m.positions_get(symbol=target)
            except Exception as exc:
                logger.warning(
                    f"_verify_sl_attached: positions_get raised: {exc}"
                )
                return None
            if not positions:
                return None
            for p in positions:
                if getattr(p, "ticket", None) == ticket:
                    return p
            return None

        pos = _find_match()
        if pos is None:
            # Tiny pause to ride out broker-side replication latency between
            # ``order_send`` returning and ``positions_get`` reflecting the
            # new position. Single retry, then warn-and-skip rather than
            # blindly modifying whatever happens to be on the book — the
            # previous ``positions_list[0]`` fallback could target an
            # unrelated position (especially during a close-by-ticket
            # transaction where the matching ticket never appears as an
            # open position).
            time.sleep(0.5)
            pos = _find_match()
        if pos is None:
            logger.warning(
                f"_verify_sl_attached: no position with ticket={ticket} "
                f"found on broker after retry — skipping SL verification. "
                "Most likely the order was a close (no new position to "
                "verify) or replication has not caught up. Reconcile / "
                "health check will catch a true naked position."
            )
            return
        # When SL/TP was REQUESTED, treat both an explicit-zero AND a
        # missing/None attribute on the broker side as "stop missing".
        # The previous "only check explicit zero" logic let a degraded
        # MT5 response that returned positions without an ``sl`` attribute
        # silently pass through — leaving the bot believing the SL is
        # attached when there is no broker-side stop. Defensive modify
        # is the safer default; if the attribute is genuinely missing
        # because of an unusual broker response, modify_stops will be
        # idempotent (no-op when stops are already correct).
        sl_on_broker = getattr(pos, "sl", None)
        tp_on_broker = getattr(pos, "tp", None)
        sl_missing = sl is not None and (
            sl_on_broker is None or float(sl_on_broker) == 0.0
        )
        tp_missing = tp is not None and (
            tp_on_broker is None or float(tp_on_broker) == 0.0
        )
        if not sl_missing and not tp_missing:
            return  # stops attached correctly

        logger.error(
            f"MT5 silently dropped SL/TP after fill: ticket={ticket} "
            f"sl_requested={sl} sl_on_broker={sl_on_broker} "
            f"tp_requested={tp} tp_on_broker={tp_on_broker} "
            "— attempting defensive modify_stops"
        )
        try:
            self.modify_stops(position_ref=str(pos.ticket), sl=sl, tp=tp)
            logger.info(f"Defensive modify_stops succeeded for ticket={ticket}")
        except MarketClosedError:
            # Market closed during weekend / holiday: broker-side stops were
            # set when the position was opened in-session, so client-side
            # modify failing here is expected. Re-raise as-is so callers can
            # treat it as the (quiet) market-closed case.
            raise
        except BrokerAPIError as exc:
            raise BrokerAPIError(
                f"Position {ticket} is naked — SL/TP attach and defensive "
                f"modify_stops both failed: {exc}"
            ) from exc

    def _is_non_retryable(self, retcode: int) -> bool:
        m = self._mt5
        # Codes 10018/10020/10024/10025/10026 added 2026-05-11 after audit
        # showed retry-with-sleep on these burns 7s+ per occurrence — long
        # enough during FTMO fast markets to trip the daily-loss limit. The
        # caller's next loop iteration refreshes price/state and resubmits
        # cleanly, which is the correct behaviour for price-stale rejects.
        return retcode in {
            m.TRADE_RETCODE_INVALID_VOLUME,
            m.TRADE_RETCODE_NO_MONEY,
            m.TRADE_RETCODE_MARKET_CLOSED,
            # Defaults verified against the MetaTrader5 Python SDK
            # constants (see tests/test_codebase_audit_2026_05_19.py).
            # The earlier defaults silently collided with other codes if
            # the SDK ever stopped exposing one of these constants.
            # SERVER/CLIENT_DISABLES_AT replaced the legacy non-existent
            # name "TRADE_RETCODE_TRADE_NOT_ALLOWED" — the original
            # default of 10026 happened to match SERVER_DISABLES_AT, but
            # the name didn't exist in the SDK so a getattr indirection
            # was dead.
            getattr(m, "TRADE_RETCODE_INVALID_PRICE", 10015),
            getattr(m, "TRADE_RETCODE_INVALID_STOPS", 10016),
            getattr(m, "TRADE_RETCODE_TRADE_DISABLED", 10017),
            getattr(m, "TRADE_RETCODE_PRICE_CHANGED", 10020),
            getattr(m, "TRADE_RETCODE_PRICE_OFF", 10021),
            getattr(m, "TRADE_RETCODE_TOO_MANY_REQUESTS", 10024),
            getattr(m, "TRADE_RETCODE_SERVER_DISABLES_AT", 10026),
            getattr(m, "TRADE_RETCODE_CLIENT_DISABLES_AT", 10027),
            getattr(m, "TRADE_RETCODE_LOCKED", 10028),
            getattr(m, "TRADE_RETCODE_FROZEN", 10029),
            getattr(m, "TRADE_RETCODE_LIMIT_ORDERS", 10033),
            getattr(m, "TRADE_RETCODE_LIMIT_VOLUME", 10034),
            getattr(m, "TRADE_RETCODE_REJECT", 10006),
        }

    def _is_invalid_fill_retcode(self, retcode: int) -> bool:
        m = self._mt5
        return retcode == getattr(m, "TRADE_RETCODE_INVALID_FILL", 10030)

    def _fok_request_const(self) -> int:
        return getattr(self._mt5, "ORDER_FILLING_FOK", 0)

    def _pick_filling_mode(self, si) -> int:
        """Pick a market-order filling mode supported by THIS symbol.

        si.filling_mode is a bitmask: SYMBOL_FILLING_FOK | SYMBOL_FILLING_IOC.
        BTCUSD.sim on FTMO advertises FOK only and rejects IOC with retcode
        10030. We prefer FOK (atomic, no partial fills); fall back to IOC if
        only IOC is supported. Default to FOK as last resort so a symbol with
        a missing/zero bitmask fails visibly rather than silently using
        whatever the legacy hardcoded value was.
        """
        m = self._mt5
        bits = int(getattr(si, "filling_mode", 0) or 0)
        fok_bit = getattr(m, "SYMBOL_FILLING_FOK", 1)
        ioc_bit = getattr(m, "SYMBOL_FILLING_IOC", 2)
        if bits & fok_bit:
            return self._fok_request_const()
        if bits & ioc_bit:
            return m.ORDER_FILLING_IOC
        return self._fok_request_const()

    def _retcode_name(self, retcode: int) -> str:
        m = self._mt5
        return {
            m.TRADE_RETCODE_DONE: "DONE",
            m.TRADE_RETCODE_REQUOTE: "REQUOTE",
            m.TRADE_RETCODE_CONNECTION: "CONNECTION",
            m.TRADE_RETCODE_INVALID_VOLUME: "INVALID_VOLUME",
            m.TRADE_RETCODE_NO_MONEY: "NO_MONEY",
            m.TRADE_RETCODE_MARKET_CLOSED: "MARKET_CLOSED",
            getattr(m, "TRADE_RETCODE_INVALID_FILL", 10030): "INVALID_FILL",
            getattr(m, "TRADE_RETCODE_INVALID_PRICE", 10015): "INVALID_PRICE",
            getattr(m, "TRADE_RETCODE_INVALID_STOPS", 10016): "INVALID_STOPS",
            getattr(m, "TRADE_RETCODE_TRADE_DISABLED", 10017): "TRADE_DISABLED",
            getattr(m, "TRADE_RETCODE_REJECT", 10006): "REJECT",
            getattr(m, "TRADE_RETCODE_NO_CHANGES", 10025): "NO_CHANGES",
        }.get(retcode, f"UNKNOWN({retcode})")

    def _post_fill_avg_entry_price(
        self,
        magic: int,
        comment: str,
        resolved: str,
    ) -> float | None:
        """Read the broker's authoritative avg_entry_price for the just-filled order.

        ``order_send.result.price`` is documented as the deal execution price
        but in practice can disagree with the position's actual ``price_open``
        when there's slippage between request and fill. Storing
        ``result.price`` as the engine's entry leaves the DB out of sync with
        what the broker reports — the next startup reconcile then halts on
        the mismatch.

        Strategy: look up the position by magic+comment (set on the request),
        return its ``price_open``. Returns None if no matching position is
        found, in which case the caller falls back to ``result.price``.
        """
        try:
            existing = self._find_position_by_magic(magic, resolved, comment)
        except Exception as exc:
            logger.warning(
                f"_post_fill_avg_entry_price: magic scan raised: {exc}"
            )
            return None
        if existing is None:
            return None
        try:
            return float(existing.price_open)
        except (AttributeError, TypeError, ValueError):
            return None

    def _find_position_by_magic(
        self,
        magic: int,
        resolved_symbol: str | None = None,
        comment: str | None = None,
    ):
        """Find an open position by magic, optionally tightening with comment.

        Magic alone is 31-bit (truncated UUID) so collisions across long-running
        sessions are possible. Comment carries 24 hex chars from the same UUID,
        so requiring both effectively eliminates false matches against stale or
        manually-opened positions.
        """
        target = resolved_symbol or self._resolved_symbol
        positions = self._mt5.positions_get(symbol=target)
        if positions is None or len(positions) == 0:
            return None
        for p in positions:
            if getattr(p, "magic", None) != magic:
                continue
            if comment is not None:
                p_comment = getattr(p, "comment", None)
                if p_comment is not None and p_comment != comment:
                    continue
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
