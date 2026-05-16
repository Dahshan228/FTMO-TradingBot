"""Fetch BTC 1-hour OHLCV history from CryptoCompare, cache to local CSV.

CryptoCompare's free histohour endpoint returns up to 2000 hourly bars per call
and supports backward pagination via `toTs`. To build a multi-year intraday
history we chain calls backwards from the most-recent bar.

Cache file: data/btc_1h.csv
   Columns: timestamp (UTC), open, high, low, close, volume
   Rows: indexed chronologically (oldest first)

Run: python -m scripts.fetch_btc_intraday [years_back=7]

Caching is idempotent: if the cache exists and covers the requested range, the
script exits without re-fetching. Pass --force to re-pull.
"""
from __future__ import annotations

import json
import logging
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

CACHE_PATH = Path("data/btc_1h.csv")
CC_URL = "https://min-api.cryptocompare.com/data/v2/histohour?fsym=BTC&tsym=USD&limit=2000&toTs={ts}"


def fetch_chunk(to_ts: int) -> list[dict]:
    url = CC_URL.format(ts=to_ts)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        data = json.loads(resp.read())
    if data.get("Response") != "Success":
        logger.warning("CC error at ts=%s: %s", to_ts, data.get("Message", "unknown"))
        return []
    return data["Data"]["Data"]


def fetch_intraday(years_back: int = 7) -> pd.DataFrame:
    """Paginate backward to fetch ~years_back of 1h BTC data."""
    now_ts = int(datetime.now(tz=timezone.utc).timestamp())
    target_start = now_ts - (years_back * 365 * 24 * 3600)
    all_rows = []
    cur_to = now_ts

    while cur_to > target_start:
        chunk = fetch_chunk(cur_to)
        if not chunk:
            logger.warning("Empty chunk at ts=%s — stopping", cur_to)
            break
        # CC returns bars in chronological order (oldest first within the chunk)
        # Keep only bars older than what we've already collected to avoid overlap
        if all_rows:
            prev_oldest = all_rows[0]["time"]
            chunk = [b for b in chunk if b["time"] < prev_oldest]
        if not chunk:
            break
        all_rows = chunk + all_rows
        oldest_ts = chunk[0]["time"]
        newest_ts = chunk[-1]["time"]
        logger.info("Fetched %d bars: %s to %s (total=%d)",
                    len(chunk),
                    datetime.fromtimestamp(oldest_ts, tz=timezone.utc).date(),
                    datetime.fromtimestamp(newest_ts, tz=timezone.utc).date(),
                    len(all_rows))
        cur_to = oldest_ts - 1
        if oldest_ts <= target_start:
            break
        time.sleep(0.3)  # be polite

    df = pd.DataFrame(all_rows)
    if df.empty:
        return df
    df = df.rename(columns={"volumeto": "volume_usd", "volumefrom": "volume"})
    df["timestamp"] = pd.to_datetime(df["time"], unit="s", utc=True).dt.tz_convert(None)
    df = df[["timestamp", "open", "high", "low", "close", "volume"]]
    df = df.sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
    return df


def main():
    years_back = 7
    force = False
    for arg in sys.argv[1:]:
        if arg == "--force":
            force = True
        else:
            try:
                years_back = int(arg)
            except ValueError:
                logger.warning("Unknown arg: %s", arg)

    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    if CACHE_PATH.exists() and not force:
        existing = pd.read_csv(CACHE_PATH, parse_dates=["timestamp"])
        target_start = datetime.now() - pd.Timedelta(days=years_back * 365)
        if existing["timestamp"].min() <= target_start:
            logger.info("Cache exists at %s with %d bars (%s to %s) — covers requested range.",
                        CACHE_PATH, len(existing),
                        existing["timestamp"].min().date(),
                        existing["timestamp"].max().date())
            logger.info("Pass --force to re-fetch.")
            return
        logger.info("Cache exists but only covers from %s; need %s. Re-fetching.",
                    existing["timestamp"].min().date(), target_start.date())

    df = fetch_intraday(years_back=years_back)
    if df.empty:
        logger.error("No data fetched")
        return

    df.to_csv(CACHE_PATH, index=False)
    logger.info("Saved %d bars to %s", len(df), CACHE_PATH)
    logger.info("Range: %s to %s", df["timestamp"].min(), df["timestamp"].max())


if __name__ == "__main__":
    main()
