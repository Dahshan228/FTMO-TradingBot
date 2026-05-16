from __future__ import annotations

"""MT5 bar/order streams -- poll-based.

MT5's Python wrapper has no async push for bars or orders. We poll on
daemon threads at the configured interval. The interface mirrors
AlpacaBarStream / AlpacaOrderStream so live_loop integration is identical.
"""

import logging
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Callable

from src.broker.order_stream import OrderEvent  # noqa: F401 -- re-exported for callers

logger = logging.getLogger(__name__)


# MT5 deal entry types (mt5.DEAL_ENTRY_*). Hard-coded so this module stays
# importable on machines without MetaTrader5 installed (CI, dev workstations).
_DEAL_ENTRY_OUT = 1


def _close_price_from_history(mt5, ticket: int, fallback: float) -> float:
    """Look up the actual fill price of the deal that closed ``ticket``.

    MT5 prices each closing fill in ``history_deals_get`` as a deal with
    ``entry == DEAL_ENTRY_OUT``. We pick the most recent OUT deal so partial
    closes return the final-leg price, not an earlier partial-fill price.

    Falls back to ``fallback`` (the last polled price_current) if history is
    unavailable or contains no OUT deals — surfacing *some* close event is
    better than dropping it, even if the price is up to one poll-interval
    stale.
    """
    try:
        deals = mt5.history_deals_get(position=ticket)
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"history_deals_get(position={ticket}) raised: {exc}")
        return fallback
    if not deals:
        return fallback
    out_deals = [d for d in deals if getattr(d, "entry", None) == _DEAL_ENTRY_OUT]
    if not out_deals:
        return fallback
    last_out = max(out_deals, key=lambda d: getattr(d, "time", 0))
    return float(last_out.price)


@dataclass
class StreamBar:
    symbol: str
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: int


def _resolve_tf(mt5, timeframe: str) -> int:
    return {
        "M1": mt5.TIMEFRAME_M1,
        "M5": mt5.TIMEFRAME_M5,
        "M15": mt5.TIMEFRAME_M15,
        "M30": mt5.TIMEFRAME_M30,
        "H1": mt5.TIMEFRAME_H1,
        "D1": mt5.TIMEFRAME_D1,
    }[timeframe]


class MT5BarStream:
    """Poll copy_rates_from_pos(symbol, tf, 0, 2) on a daemon thread.

    copy_rates_from_pos returns bars in chronological order: rates[0] is the
    older bar, rates[1] is the most recent (current in-progress) bar.  We
    save rates[1] on each poll and emit the *saved* bar only when the next
    poll reveals a newer rates[1].  This one-poll delay guarantees the bar
    we emit is truly final — no further OHLCV updates will arrive.
    """

    def __init__(self, symbol: str, timeframe: str, poll_interval_s: float = 5.0):
        import MetaTrader5 as mt5  # noqa: N813
        self._mt5 = mt5
        self._symbol = symbol
        self._tf = _resolve_tf(mt5, timeframe)
        self._poll_interval = poll_interval_s
        self._handlers: list[Callable[[StreamBar], None]] = []
        self._last_seen_bar_time: int | None = None
        self._last_seen_bar: StreamBar | None = None
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        # Audit M4: track consecutive poll failures so a persistent broker
        # outage is observable. Heartbeat readers can surface this via
        # ``last_poll_error_count`` instead of silently logging warnings
        # for hours.
        self.last_poll_error_count: int = 0
        self.last_poll_error: str = ""

    def subscribe(self, handler: Callable[[StreamBar], None]) -> None:
        self._handlers.append(handler)

    def start(self) -> None:
        if self._thread is not None:
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, daemon=True, name="MT5BarStream")
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def run(self) -> None:
        """Blocking run -- starts the poll thread and blocks until stop() is called.

        Used by LiveTradingLoop's supervised-thread pattern that calls run() in
        its own thread context.
        """
        self.start()
        self._stop_event.wait()

    def flush_stale_window(self, now: datetime) -> None:
        """No-op for MT5 -- there's no aggregator to flush.

        MT5 polls bars at the target timeframe directly, so there's no partial
        window that could go stale. Method exists only to match the BarStream
        interface that live_loop expects (Alpaca's path uses BarAggregator
        which DOES have a stale-window concept; MT5 doesn't need one).
        """
        return

    def _run(self) -> None:
        while not self._stop_event.is_set():
            try:
                self._poll_once()
                # Successful poll resets the error counter so the watchdog
                # only escalates on SUSTAINED failures, not transient blips.
                self.last_poll_error_count = 0
                self.last_poll_error = ""
            except Exception as e:  # noqa: BLE001
                self.last_poll_error_count += 1
                self.last_poll_error = f"{type(e).__name__}: {e}"
                logger.warning(
                    "MT5BarStream poll error (%d consecutive): %s",
                    self.last_poll_error_count, e,
                )
            self._stop_event.wait(self._poll_interval)

    def _poll_once(self) -> None:
        rates = self._mt5.copy_rates_from_pos(self._symbol, self._tf, 0, 2)
        if rates is None or len(rates) == 0:
            return
        # rates[0] = older completed bar; rates[1] = current in-progress bar.
        # On the very first poll after a CFD session opens MT5 sometimes
        # returns only 1 bar (no prior history yet within the new session
        # boundary). Without bootstrapping from a 1-bar response the stream
        # would silently sit idle waiting for a 2-bar return — costing up to
        # the bar's full timeframe of dead time at Sunday 17:00 ET CFD open.
        if len(rates) == 1:
            if self._last_seen_bar_time is None:
                only = rates[0]
                self._last_seen_bar_time = int(only["time"])
                self._last_seen_bar = StreamBar(
                    symbol=self._symbol,
                    timestamp=datetime.fromtimestamp(int(only["time"]), tz=timezone.utc),
                    open=float(only["open"]),
                    high=float(only["high"]),
                    low=float(only["low"]),
                    close=float(only["close"]),
                    volume=int(only["tick_volume"]),
                )
            return
        latest = rates[1]
        latest_time = int(latest["time"])

        if self._last_seen_bar_time is None:
            # First poll: save the current in-progress bar as baseline; nothing to emit yet.
            self._last_seen_bar_time = latest_time
            self._last_seen_bar = StreamBar(
                symbol=self._symbol,
                timestamp=datetime.fromtimestamp(latest_time, tz=timezone.utc),
                open=float(latest["open"]),
                high=float(latest["high"]),
                low=float(latest["low"]),
                close=float(latest["close"]),
                volume=int(latest["tick_volume"]),
            )
            return

        if latest_time == self._last_seen_bar_time:
            # Still on the same in-progress bar; nothing to emit.
            return

        # A new in-progress bar has appeared, which means the previously-saved
        # bar is now truly final.  Emit it before updating state.
        bar_to_emit = self._last_seen_bar

        # Advance state to the new in-progress bar.
        self._last_seen_bar_time = latest_time
        self._last_seen_bar = StreamBar(
            symbol=self._symbol,
            timestamp=datetime.fromtimestamp(latest_time, tz=timezone.utc),
            open=float(latest["open"]),
            high=float(latest["high"]),
            low=float(latest["low"]),
            close=float(latest["close"]),
            volume=int(latest["tick_volume"]),
        )

        for h in self._handlers:
            try:
                h(bar_to_emit)
            except Exception as e:  # noqa: BLE001
                logger.error(f"BarStream handler raised: {e}")


def _pos_dict(p) -> dict:
    return {
        "symbol": p.symbol,
        "volume": float(p.volume),
        "price_open": float(p.price_open),
        "price_current": float(p.price_current),
        "profit": float(p.profit),
        "magic": int(getattr(p, "magic", 0)),
        "type": int(getattr(p, "type", 0)),  # 0 = POSITION_TYPE_BUY, 1 = POSITION_TYPE_SELL
        "ticket": int(p.ticket),
    }


class MT5OrderStream:
    """Poll positions_get on a daemon thread and diff against in-memory state.

    New positions   -> "fill" event
    Reduced volume  -> "partial_fill" event
    Disappeared     -> "close" event
    """

    # Number of consecutive polls without a ticket before treating it as
    # truly closed. Tolerates transient empty positions_get responses
    # (broker reconnect, terminal busy state) that would otherwise emit
    # a phantom close + re-fill pair on the next successful poll
    # (audit finding H2). 2 ≈ 4s at the default 2s poll interval —
    # tolerates a single blip but keeps close-event latency low.
    _MISSING_TICKET_CLOSE_THRESHOLD: int = 2

    def __init__(self, symbol: str, poll_interval_s: float = 2.0):
        import MetaTrader5 as mt5  # noqa: N813
        self._mt5 = mt5
        self._symbol = symbol
        self._poll_interval = poll_interval_s
        self._handlers: list[Callable[[OrderEvent], None]] = []
        self._known_positions: dict[int, dict] = {}
        # Per-ticket count of consecutive polls where the ticket was absent.
        # Incremented on each empty/missing poll; reset to 0 when ticket
        # reappears. Used by _poll_once to defer the synthetic close.
        self._missing_ticket_streaks: dict[int, int] = {}
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def subscribe(self, handler: Callable[[OrderEvent], None]) -> None:
        self._handlers.append(handler)

    def start(self) -> None:
        if self._thread is not None:
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, daemon=True, name="MT5OrderStream")
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def run(self) -> None:
        """Blocking run -- starts the poll thread and blocks until stop() is called.

        Used by LiveTradingLoop's supervised-thread pattern that calls run() in
        its own thread context.
        """
        self.start()
        self._stop_event.wait()

    def _run(self) -> None:
        # Prime known_positions from current broker state at startup so existing
        # positions are NOT emitted as phantom "fill" events when the supervisor
        # restarts. Without this, every supervisor restart logs one fake fill
        # per currently-open position (audit 2026-05-15 finding: 17 duplicate
        # fills on a single BTC ticket over 6 days = ~15 supervisor restarts).
        # The 2026-05-10 audit fix (H2) addressed within-process transient
        # empty polls but not the cross-process restart case.
        self._prime_known_positions()
        while not self._stop_event.is_set():
            try:
                self._poll_once()
            except Exception as e:  # noqa: BLE001
                logger.warning(f"MT5OrderStream poll error: {e}")
            self._stop_event.wait(self._poll_interval)

    def _prime_known_positions(self) -> None:
        """Populate _known_positions from broker state at stream startup.

        Race: a position opened in the ~ms gap between priming and the first
        poll would be missed. In practice the gap is small enough to not matter
        — entries are placed by THIS process via order_send, which can only
        run after this method returns and the run loop is alive.
        """
        try:
            positions = self._mt5.positions_get(symbol=self._symbol) or ()
            self._known_positions = {p.ticket: _pos_dict(p) for p in positions}
            if self._known_positions:
                logger.info(
                    "MT5OrderStream primed with %d existing position(s) at startup: %s",
                    len(self._known_positions),
                    sorted(self._known_positions.keys()),
                )
        except Exception as e:  # noqa: BLE001
            logger.warning(f"MT5OrderStream priming failed (will treat all positions as new): {e}")

    def _poll_once(self) -> None:
        m = self._mt5
        positions = m.positions_get(symbol=self._symbol) or ()
        current = {p.ticket: _pos_dict(p) for p in positions}

        # New positions -> fills
        for ticket, info in current.items():
            side = "buy" if info["type"] == 0 else "sell"
            if ticket not in self._known_positions:
                vol = info["volume"]
                self._emit(OrderEvent(
                    order_id=str(ticket),
                    event_type="fill",
                    symbol=info["symbol"],
                    side=side,
                    qty=vol,
                    filled_qty=vol,
                    filled_avg_price=info["price_open"],
                    status="filled",
                    timestamp=datetime.now(tz=timezone.utc),
                ))
            elif current[ticket]["volume"] < self._known_positions[ticket]["volume"]:
                # Volume reduced -> partial close
                delta = self._known_positions[ticket]["volume"] - current[ticket]["volume"]
                # Same correctness concern as the close path: ``price_current``
                # is up to one poll-interval stale and would misreport
                # realized fractional P&L on every partial close.
                partial_price = _close_price_from_history(
                    self._mt5, ticket, fallback=info["price_current"],
                )
                self._emit(OrderEvent(
                    order_id=str(ticket),
                    event_type="partial_fill",
                    symbol=info["symbol"],
                    side=side,
                    qty=delta,
                    filled_qty=delta,
                    filled_avg_price=partial_price,
                    status="partially_filled",
                    timestamp=datetime.now(tz=timezone.utc),
                ))

        # Disappeared positions -> close. Defer the synthetic close until
        # the ticket has been missing for N consecutive polls so a transient
        # empty positions_get (broker blip) doesn't generate phantom
        # close+re-fill pairs in order_events (audit H2).
        new_known = dict(current)
        for ticket, info in self._known_positions.items():
            if ticket in current:
                # Reappearance — reset any prior missing streak.
                self._missing_ticket_streaks.pop(ticket, None)
                continue
            streak = self._missing_ticket_streaks.get(ticket, 0) + 1
            if streak < self._MISSING_TICKET_CLOSE_THRESHOLD:
                # Tolerate the absence; keep the ticket in known so a later
                # reappearance doesn't trigger a phantom fill.
                self._missing_ticket_streaks[ticket] = streak
                new_known[ticket] = info
                continue
            # Threshold reached — treat as a real close.
            side = "buy" if info["type"] == 0 else "sell"
            vol = info["volume"]
            # Pull the real close price from MT5 history. The poll-based
            # ``price_current`` we cached can be 2-4 seconds stale -- enough
            # to misreport realized P&L on every TP/SL fill. The history
            # deal carries the broker's actual fill price.
            close_price = _close_price_from_history(
                self._mt5, ticket, fallback=info["price_current"],
            )
            self._emit(OrderEvent(
                order_id=str(ticket),
                event_type="close",
                symbol=info["symbol"],
                side=side,
                qty=vol,
                filled_qty=vol,
                filled_avg_price=close_price,
                status="filled",
                timestamp=datetime.now(tz=timezone.utc),
            ))
            self._missing_ticket_streaks.pop(ticket, None)

        self._known_positions = new_known

    def _emit(self, event: OrderEvent) -> None:
        for h in self._handlers:
            try:
                h(event)
            except Exception as e:  # noqa: BLE001
                logger.error(f"OrderStream handler raised: {e}")
