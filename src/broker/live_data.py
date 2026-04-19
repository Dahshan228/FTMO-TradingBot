from __future__ import annotations

"""Multi-ticker daily bar fetcher for live feature computation.

Feature engine needs SPY + VIX term structure + TLT/HYG/LQD + DXY.
Alpaca only covers US equities/ETFs — VIX indices and DXY futures come from
yfinance, so we use yfinance for every ticker to keep one data path.

Cached per trading day — the model features are daily, so refetching on every
15-min bar tick wastes API calls and can trip rate limits.

Per-ticker fallback: if one non-primary ticker fails (e.g. a flaky VIX feed)
we reuse its last good copy up to ``max_staleness_days`` rather than zeroing
the whole feature set for the day. The primary ticker (first in ``tickers``,
typically SPY) never reuses stale cache — a fresh primary fetch either lands
or we fail the whole pull. Stale SPY bars drive stale signal/ATR, and the
whole point of this layer is to refuse to trade on bad primary data.
"""

from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo
import logging

import pandas as pd

from src.data.fetcher import fetch_historical

logger = logging.getLogger(__name__)

DEFAULT_TRADING_TZ = ZoneInfo("US/Eastern")


@dataclass
class MultiTickerFetcher:
    tickers: list[str]
    lookback_days: int = 120
    tz: ZoneInfo = DEFAULT_TRADING_TZ
    max_staleness_days: int = 3
    _cache: dict[str, pd.DataFrame] = field(default_factory=dict, init=False, repr=False)
    _cache_dates: dict[str, date] = field(default_factory=dict, init=False, repr=False)
    _cached_on: date | None = field(default=None, init=False, repr=False)

    @property
    def _primary(self) -> str | None:
        return self.tickers[0] if self.tickers else None

    def _trading_date(self) -> date:
        """Current date in the trading timezone — not the server's local date."""
        return datetime.now(self.tz).date()

    def fetch(self) -> dict[str, pd.DataFrame]:
        today = self._trading_date()
        if self._cached_on == today and self._cache:
            # Full fresh hit — every ticker was successfully fetched today.
            return self._cache

        start = (datetime.now(self.tz) - timedelta(days=self.lookback_days)).strftime("%Y-%m-%d")
        primary = self._primary

        bars: dict[str, pd.DataFrame] = {}
        for ticker in self.tickers:
            try:
                df = fetch_historical(ticker, start=start)
            except Exception as exc:
                logger.warning(f"Failed to fetch {ticker}: {exc}")
                df = None

            if df is None or getattr(df, "empty", True):
                cached, cached_age = self._cached_copy(ticker, today)
                if ticker == primary:
                    logger.error(
                        f"Primary ticker {ticker} fetch failed (cached age={cached_age}d) — "
                        f"failing closed; primary never reuses stale cache."
                    )
                    return {}
                if cached is not None and cached_age <= self.max_staleness_days:
                    logger.warning(
                        f"Reusing cached {ticker} (age={cached_age}d) — fetch returned empty"
                    )
                    bars[ticker] = cached
                    continue
                logger.error(
                    f"Ticker {ticker} fetch failed and cache too stale "
                    f"(age={cached_age}d > {self.max_staleness_days}d) — returning empty"
                )
                return {}

            bars[ticker] = df
            self._cache[ticker] = df
            self._cache_dates[ticker] = today

        self._cached_on = today
        return bars

    def _cached_copy(self, ticker: str, today: date) -> tuple[pd.DataFrame | None, int]:
        df = self._cache.get(ticker)
        fetched_on = self._cache_dates.get(ticker)
        if df is None or fetched_on is None:
            return None, 10**9
        return df, (today - fetched_on).days
