from __future__ import annotations

"""Real-time bar streaming — aggregates minute bars into the target timeframe.

Alpaca's free IEX websocket streams 1-minute bars only. `BarAggregator` rolls
those up into N-minute bars (OHLCV merge; timestamp = window start) and emits
each completed bar to the registered handler.

Architecture:
    AlpacaBarStream ──1-min bars──▶ BarAggregator ──N-min bars──▶ handler

`MockBarStream` lets tests drive the pipeline synchronously without Alpaca.
`AlpacaBarStream` wraps `alpaca.data.live.StockDataStream` — imports are lazy
so tests don't need the SDK.
"""

import logging
import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable

logger = logging.getLogger(__name__)


@dataclass
class StreamBar:
    symbol: str
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: int


@dataclass
class BarAggregator:
    """Rolls minute bars up into timeframe_minutes bars."""

    timeframe_minutes: int
    _window_start: datetime | None = field(default=None, init=False)
    _symbol: str | None = field(default=None, init=False)
    _open: float = field(default=0.0, init=False)
    _high: float = field(default=0.0, init=False)
    _low: float = field(default=0.0, init=False)
    _close: float = field(default=0.0, init=False)
    _volume: int = field(default=0, init=False)

    def _window_for(self, ts: datetime) -> datetime:
        """Return the window-start timestamp for a given bar timestamp."""
        minutes_since_hour = ts.minute
        bucket = (minutes_since_hour // self.timeframe_minutes) * self.timeframe_minutes
        return ts.replace(minute=bucket, second=0, microsecond=0)

    def _reset_with(self, bar: StreamBar) -> None:
        self._window_start = self._window_for(bar.timestamp)
        self._symbol = bar.symbol
        self._open = bar.open
        self._high = bar.high
        self._low = bar.low
        self._close = bar.close
        self._volume = bar.volume

    def _emit_current(self) -> StreamBar | None:
        if self._window_start is None or self._symbol is None:
            return None
        return StreamBar(
            symbol=self._symbol,
            timestamp=self._window_start,
            open=self._open,
            high=self._high,
            low=self._low,
            close=self._close,
            volume=self._volume,
        )

    def push(self, bar: StreamBar) -> StreamBar | None:
        """Accumulate a minute bar. Returns the completed aggregated bar when
        a window boundary is crossed; otherwise None.
        """
        if self._symbol is not None and bar.symbol != self._symbol:
            return None

        window = self._window_for(bar.timestamp)

        if self._window_start is not None and window < self._window_start:
            return None  # late bar; ignore

        if self._window_start is None:
            self._reset_with(bar)
            return None

        if window == self._window_start:
            # Still inside the same window — merge
            self._high = max(self._high, bar.high)
            self._low = min(self._low, bar.low)
            self._close = bar.close
            self._volume += bar.volume
            return None

        # New window — emit the completed prior window, start a new one
        completed = self._emit_current()
        self._reset_with(bar)
        return completed


class BarStream(ABC):
    """Abstract real-time bar stream."""

    @abstractmethod
    def subscribe(self, symbols: list[str], handler: Callable[[StreamBar], None]) -> None:
        ...

    @abstractmethod
    def run(self) -> None:
        """Block until `stop()` is called or the connection terminates."""
        ...

    @abstractmethod
    def stop(self) -> None:
        ...


class MockBarStream(BarStream):
    """In-memory stream for tests. Call `emit(bar)` to fire the handler."""

    def __init__(self) -> None:
        self._symbols: set[str] = set()
        self._handler: Callable[[StreamBar], None] | None = None
        self._stopped = False

    def subscribe(self, symbols: list[str], handler: Callable[[StreamBar], None]) -> None:
        self._symbols = set(symbols)
        self._handler = handler

    def emit(self, bar: StreamBar) -> None:
        if self._stopped or self._handler is None:
            return
        if bar.symbol not in self._symbols:
            return
        self._handler(bar)

    def run(self) -> None:
        # Nothing to do; tests drive emission directly.
        return

    def stop(self) -> None:
        self._stopped = True


class AlpacaBarStream(BarStream):
    """Live stream backed by alpaca-py `StockDataStream`.

    Subscribes to 1-minute bars and aggregates to `timeframe_minutes` internally.
    """

    def __init__(self, api_key: str, secret_key: str, timeframe_minutes: int = 15,
                 feed: str = "iex") -> None:
        if not api_key or not secret_key:
            raise EnvironmentError("ALPACA_API_KEY and ALPACA_SECRET_KEY required for AlpacaBarStream")
        self._api_key = api_key
        self._secret_key = secret_key
        self._feed = feed
        self._aggregator = BarAggregator(timeframe_minutes=timeframe_minutes)
        self._handler: Callable[[StreamBar], None] | None = None
        self._symbols: list[str] = []
        self._stream = None
        self._thread: threading.Thread | None = None

    def subscribe(self, symbols: list[str], handler: Callable[[StreamBar], None]) -> None:
        self._symbols = list(symbols)
        self._handler = handler

    async def _on_minute_bar(self, raw) -> None:
        """alpaca-py callback — converts raw Bar → StreamBar, pushes to aggregator."""
        bar = StreamBar(
            symbol=raw.symbol,
            timestamp=raw.timestamp,
            open=float(raw.open),
            high=float(raw.high),
            low=float(raw.low),
            close=float(raw.close),
            volume=int(raw.volume),
        )
        completed = self._aggregator.push(bar)
        if completed is not None and self._handler is not None:
            try:
                self._handler(completed)
            except Exception as e:
                logger.exception(f"Bar handler raised: {e}")

    def run(self) -> None:
        from alpaca.data.live import StockDataStream
        from alpaca.data.enums import DataFeed

        feed_map = {"iex": DataFeed.IEX, "sip": DataFeed.SIP}
        feed = feed_map.get(self._feed.lower(), DataFeed.IEX)

        self._stream = StockDataStream(self._api_key, self._secret_key, feed=feed)
        self._stream.subscribe_bars(self._on_minute_bar, *self._symbols)
        logger.info(f"Alpaca websocket connecting ({self._feed}) for {self._symbols}")
        self._stream.run()  # blocks until stop()

    def stop(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
            except Exception as e:
                logger.warning(f"Error stopping stream: {e}")
