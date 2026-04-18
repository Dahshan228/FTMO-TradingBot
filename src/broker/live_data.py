from __future__ import annotations

"""Multi-ticker daily bar fetcher for live feature computation.

Feature engine needs SPY + VIX term structure + TLT/HYG/LQD + DXY.
Alpaca only covers US equities/ETFs — VIX indices and DXY futures come from
yfinance, so we use yfinance for every ticker to keep one data path.

Cached per trading day — the model features are daily, so refetching on every
15-min bar tick wastes API calls and can trip rate limits.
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
    _cache: dict[str, pd.DataFrame] = field(default_factory=dict, init=False, repr=False)
    _cached_on: date | None = field(default=None, init=False, repr=False)

    def _trading_date(self) -> date:
        """Current date in the trading timezone — not the server's local date."""
        return datetime.now(self.tz).date()

    def fetch(self) -> dict[str, pd.DataFrame]:
        today = self._trading_date()
        if self._cached_on == today and self._cache:
            return self._cache

        start = (datetime.now(self.tz) - timedelta(days=self.lookback_days)).strftime("%Y-%m-%d")
        bars: dict[str, pd.DataFrame] = {}
        for ticker in self.tickers:
            try:
                df = fetch_historical(ticker, start=start)
            except Exception as exc:
                logger.warning(f"Failed to fetch {ticker}: {exc}")
                return {}
            if df is None or df.empty:
                logger.warning(f"No data returned for {ticker}")
                return {}
            bars[ticker] = df

        self._cache = bars
        self._cached_on = today
        return bars
