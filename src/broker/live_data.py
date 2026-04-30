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

from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo
import json
import logging
import re
import time

import pandas as pd

from src.data.fetcher import fetch_historical

# Hard ceiling on a single fetch_historical call. yfinance can hang for
# minutes under load; without a thread-level timeout, a single bad ticker
# blocks the bar-handler decision lock for the entire hang. 30 seconds is
# generous for a single-ticker daily fetch (typical: 1-3 seconds).
_FETCH_TIMEOUT_S = 30.0

logger = logging.getLogger(__name__)

DEFAULT_TRADING_TZ = ZoneInfo("US/Eastern")

# Default location for persisted per-ticker caches. Keyed by ticker so a
# cold-start read doesn't need to parse the whole file to pull one symbol.
DEFAULT_CACHE_DIR = "data/ticker_cache"


def _safe_ticker_filename(ticker: str) -> str:
    """Map a yfinance ticker to a filesystem-safe stem.

    yfinance uses ``^VIX``, ``DXY=F``, ``^VIX9D`` etc. Those characters are
    legal in most OSes but ``^`` and ``=`` are tripwires on Windows shells and
    any tool that assumes bare alphanumerics. Swap them for underscores; the
    function is deterministic so a prior write is readable on the next run.
    """
    return re.sub(r"[^A-Za-z0-9_\-]", "_", ticker)


@dataclass
class MultiTickerFetcher:
    tickers: list[str]
    lookback_days: int = 120
    tz: ZoneInfo = DEFAULT_TRADING_TZ
    max_staleness_days: int = 3
    # Primary-only retry on a miss. Secondary tickers (VIX/TLT/etc.) still
    # fail on first empty so their per-ticker cache fallback kicks in quickly.
    # A transient yfinance hiccup on the primary would otherwise fail the
    # whole pull and trip the data-outage circuit on two consecutive ticks.
    primary_max_attempts: int = 3
    primary_retry_backoff_s: float = 1.0
    # Persistent cache directory. Default None means in-memory only (the
    # safer default for tests and transient callers). Live callers pass
    # ``DEFAULT_CACHE_DIR`` so restarts pick up the last good snapshot —
    # cold start otherwise zeros the cache and any simultaneous yfinance
    # outage trips the fetch circuit before the loop can trade.
    cache_dir: str | None = None
    # Data source for the primary ticker. "yfinance" (default) preserves the
    # existing behaviour. "mt5" routes the primary ticker through MT5
    # copy_rates_range (D1) so SPY-equivalent CFDs (e.g. US500) can feed the
    # feature engine without depending on yfinance for the signal ticker.
    # Secondary/macro tickers always use yfinance regardless of this setting.
    primary_source: str = "yfinance"
    _cache: dict[str, pd.DataFrame] = field(default_factory=dict, init=False, repr=False)
    _cache_dates: dict[str, date] = field(default_factory=dict, init=False, repr=False)
    _cached_on: date | None = field(default=None, init=False, repr=False)
    # Tickers served from stale cache on the most recent fetch (ticker -> age days).
    # Empty when every secondary returned fresh data. Lets the live loop alert
    # before silent edge degradation builds up.
    last_stale_tickers: dict[str, int] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        # Load any persisted cache on construction so the first tick after
        # restart can serve cached bars while a fresh fetch is in flight.
        self._load_persistent_cache()

    @property
    def _primary(self) -> str | None:
        return self.tickers[0] if self.tickers else None

    def _trading_date(self) -> date:
        """Current date in the trading timezone — not the server's local date."""
        return datetime.now(self.tz).date()

    def _fetch_with_retry(self, ticker: str, start: str, max_attempts: int) -> pd.DataFrame | None:
        """Attempt fetch_historical up to ``max_attempts`` times with linear backoff.

        Empty results, exceptions, and timeouts all count as failures. Returns
        the first non-empty DataFrame, or None if every attempt fails. Retries
        sleep ``primary_retry_backoff_s * attempt`` seconds between tries so
        short yfinance outages recover without tripping the circuit breaker.

        Each call is wrapped in a thread-level timeout so a hung yfinance
        request can't block the bar handler for minutes. The thread is
        abandoned on timeout (Python can't kill it cleanly) but the result is
        ignored — at worst we leak one thread per timed-out fetch which is
        acceptable for a process the supervisor can restart.
        """
        last_error: str | None = None
        for attempt in range(1, max_attempts + 1):
            df: pd.DataFrame | None = None
            # Don't use `with ThreadPoolExecutor(...)`: __exit__ calls
            # shutdown(wait=True) which BLOCKS for the still-hung
            # fetch_historical thread to complete, defeating the timeout.
            # Use shutdown(wait=False, cancel_futures=True) so a timed-out
            # fetch leaks a daemon thread (acceptable — the supervisor can
            # always restart) but does NOT hold the bar handler's
            # decision lock for as long as yfinance hangs.
            executor = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix=f"yf-fetch-{ticker}"
            )
            try:
                future = executor.submit(fetch_historical, ticker, start)
                try:
                    df = future.result(timeout=_FETCH_TIMEOUT_S)
                except FuturesTimeoutError:
                    last_error = f"timeout after {_FETCH_TIMEOUT_S}s"
                    df = None
            except Exception as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                df = None
            finally:
                executor.shutdown(wait=False, cancel_futures=True)
            if df is not None and not getattr(df, "empty", True):
                if attempt > 1:
                    logger.info(f"Fetch succeeded for {ticker} on attempt {attempt}")
                return df
            if attempt < max_attempts:
                logger.warning(
                    f"Fetch attempt {attempt}/{max_attempts} for {ticker} failed "
                    f"({last_error or 'empty result'}), retrying..."
                )
                time.sleep(self.primary_retry_backoff_s * attempt)
        if last_error:
            logger.warning(f"All {max_attempts} attempts for {ticker} failed: {last_error}")
        return None

    def fetch(self) -> dict[str, pd.DataFrame]:
        today = self._trading_date()
        if self._cached_on == today and self._cache:
            # Full fresh hit — every ticker was successfully fetched today.
            # Filter to currently-configured tickers in case a runtime config
            # change shrunk self.tickers; without filtering, the cache would
            # return stale entries for tickers that are no longer subscribed.
            return {t: v for t, v in self._cache.items() if t in self.tickers}

        start = (datetime.now(self.tz) - timedelta(days=self.lookback_days)).strftime("%Y-%m-%d")
        primary = self._primary

        bars: dict[str, pd.DataFrame] = {}
        stale_this_run: dict[str, int] = {}
        for ticker in self.tickers:
            is_primary = ticker == primary
            attempts = self.primary_max_attempts if is_primary else 1
            if is_primary and self.primary_source == "mt5":
                from src.data.mt5_fetcher import fetch_historical_mt5
                _start_date = (datetime.now(self.tz) - timedelta(days=self.lookback_days)).date()
                _end_date = datetime.now(self.tz).date()
                try:
                    df = fetch_historical_mt5(ticker, timeframe="D1", start=_start_date, end=_end_date)
                except Exception as exc:
                    logger.warning(f"MT5 fetch failed for primary {ticker}: {exc}")
                    df = None
                if df is not None and df.empty:
                    df = None
            else:
                df = self._fetch_with_retry(ticker, start, attempts)

            if df is None or getattr(df, "empty", True):
                cached, cached_age = self._cached_copy(ticker, today)
                if is_primary:
                    logger.error(
                        f"Primary ticker {ticker} fetch failed after {attempts} attempt(s) "
                        f"(cached age={cached_age}d) — failing closed; primary never reuses stale cache."
                    )
                    return {}
                if cached is not None and cached_age <= self.max_staleness_days:
                    logger.warning(
                        f"Reusing cached {ticker} (age={cached_age}d) — fetch returned empty"
                    )
                    bars[ticker] = cached
                    stale_this_run[ticker] = cached_age
                    continue
                logger.error(
                    f"Ticker {ticker} fetch failed and cache too stale "
                    f"(age={cached_age}d > {self.max_staleness_days}d) — returning empty"
                )
                return {}

            bars[ticker] = df
            self._cache[ticker] = df
            # Track LATEST BAR date, not fetch date. The previous behavior
            # set _cache_dates[ticker] = today even when the fetch returned
            # bars whose latest row was from yesterday (yfinance lag). On
            # the next fetch failure that age=1 cache was reused, but the
            # actual data was 2+ trading days stale. Falling back to today
            # on a parse failure preserves prior behavior.
            try:
                latest_bar_date = pd.Timestamp(df["timestamp"].max()).date()
                self._cache_dates[ticker] = latest_bar_date
            except Exception:
                self._cache_dates[ticker] = today

        self._cached_on = today
        self.last_stale_tickers = stale_this_run
        self._persist_cache()
        return bars

    def _cached_copy(self, ticker: str, today: date) -> tuple[pd.DataFrame | None, int]:
        df = self._cache.get(ticker)
        fetched_on = self._cache_dates.get(ticker)
        if df is None or fetched_on is None:
            return None, 10**9
        return df, (today - fetched_on).days

    def _cache_root(self) -> Path | None:
        if self.cache_dir is None:
            return None
        return Path(self.cache_dir)

    def _load_persistent_cache(self) -> None:
        """Rehydrate the in-memory cache from ``cache_dir`` on startup.

        Best-effort: any read error wipes the affected ticker and logs; the
        in-memory state stays empty and the next fetch does a fresh pull.
        Corrupt files must not prevent the bot from starting."""
        root = self._cache_root()
        if root is None:
            return
        index_path = root / "index.json"
        if not index_path.exists():
            return
        try:
            meta = json.loads(index_path.read_text())
        except (OSError, json.JSONDecodeError) as e:
            logger.warning(f"Could not read ticker cache index {index_path}: {e}")
            return
        # Reject cached tickers that aren't in the CURRENT fetcher's
        # ticker list. Without this filter, switching providers (alpaca
        # → mt5) leaves a stale SPY.parquet from a prior run sitting in
        # the cache dir; index.json's dict iterator would rehydrate it
        # alongside the new US500.sim, polluting downstream code that
        # iterates self._cache (e.g. _compute_regime, _check_stale_tickers).
        # The filter is a set membership check on self.tickers — the
        # source of truth for "what should be in the cache right now".
        configured = set(self.tickers)
        for ticker, iso_date in meta.items():
            if ticker not in configured:
                logger.info(
                    "Skipping stale cache entry for %r — not in current "
                    "fetcher tickers (likely left over from a prior provider)",
                    ticker,
                )
                continue
            df_path = root / f"{_safe_ticker_filename(ticker)}.parquet"
            if not df_path.exists():
                continue
            try:
                df = pd.read_parquet(df_path)
                claimed = date.fromisoformat(iso_date)
                # Validate the parquet's actual latest-bar date matches the
                # claim in index.json. A partially-written parquet from a
                # crashed _persist_cache leaves the file with stale rows
                # while index.json was rewritten with today's date — using
                # that combo would feed N-day-old data as "fresh" to the
                # signal pipeline. Drop on mismatch and force a re-fetch.
                actual = pd.Timestamp(df["timestamp"].max()).date()
                if actual < claimed:
                    logger.warning(
                        f"Cache mismatch for {ticker}: index claims {claimed} "
                        f"but parquet's latest bar is {actual} — discarding."
                    )
                    continue
                self._cache[ticker] = df
                self._cache_dates[ticker] = actual  # use the actual data date
            except Exception as e:
                logger.warning(f"Could not load cached {ticker} from {df_path}: {e}")
        if self._cache:
            logger.info(
                f"Loaded ticker cache for {len(self._cache)} tickers from {root}"
            )

    def _persist_cache(self) -> None:
        """Write the current cache to disk. Best-effort, swallows errors.

        Called after every successful ``fetch()`` so a subsequent restart
        picks up where we left off. Parquet-per-ticker keeps the cache
        scannable (you can inspect a single ticker without reading all) and
        survives schema drift — yfinance occasionally adds columns.
        """
        root = self._cache_root()
        if root is None or not self._cache:
            return
        try:
            root.mkdir(parents=True, exist_ok=True)
            for ticker, df in self._cache.items():
                df_path = root / f"{_safe_ticker_filename(ticker)}.parquet"
                df.to_parquet(df_path, index=False)
            meta = {
                ticker: d.isoformat()
                for ticker, d in self._cache_dates.items()
                if ticker in self._cache
            }
            (root / "index.json").write_text(json.dumps(meta))
        except Exception as e:
            logger.warning(f"Failed to persist ticker cache: {e}")
