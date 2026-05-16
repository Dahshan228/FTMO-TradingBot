"""Fetch GDELT news-sentiment time series for equity-bot alt-data research.

PHASE 1 of the news-sentiment NLP track. This script builds the raw data
infrastructure. Phases 2-4 (feature engineering, retraining, validation)
consume the cache this script produces.

Hypothesis: GDELT Global Knowledge Graph (GKG) carries pre-priced news
sentiment that's orthogonal to anything in our existing 22-feature LightGBM.
Three independent 2026-05-11 research sessions confirmed the equity bot is
at its structural ceiling on market-data-only features. News sentiment is
the highest-EV remaining alpha lever; it's also the only one accessible
with free data (no paid feed required).

Data source: GDELT 2.0 DOC API TimelineTone endpoint
   https://api.gdeltproject.org/api/v2/doc/doc?query=...&mode=TimelineTone
   Returns 15-minute average tone scores [-10, +10] for matching articles.
   Public + no auth; rate-limit ~1 req/sec.

Output cache: `data/gdelt_sentiment_daily.csv`
   Columns: date (YYYY-MM-DD), avg_tone_15min_count, daily_avg_tone, daily_std_tone

Phase 1 deliverable: a working cache for the last N days. The full historical
backfill (2015-2026 = 11 years × 365 days × 96 buckets ≈ 385K data points)
is a separate Phase 1b run that the operator triggers when ready to commit
the API time.

Run: python -m scripts.fetch_gdelt_sentiment [--days 30] [--query "stock market"] [--out data/gdelt_sentiment_daily.csv]
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone, timedelta
from pathlib import Path

import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

GDELT_BASE = "https://api.gdeltproject.org/api/v2/doc/doc"

# Curated query for S&P-relevant news. Broad enough to get many articles per
# day; narrow enough to filter out unrelated noise. GDELT's query DSL supports
# OR via space-separated terms when each is quoted.
DEFAULT_QUERY = '"stock market" OR "S&P 500" OR "Federal Reserve" OR "Wall Street"'

# Chunk size: GDELT TimelineTone is most reliable at 1-week chunks. Longer
# spans can return truncated results.
CHUNK_DAYS = 7

# Sleep between calls. GDELT rate-limits aggressively (HTTP 429 on burst).
SLEEP_BETWEEN_CALLS_S = 2.0


def fetch_timeline_tone(query: str, start: datetime, end: datetime,
                        retries: int = 3) -> list[dict]:
    """Fetch GDELT TimelineTone for a date range. Returns 15-min buckets."""
    sdt = start.strftime("%Y%m%d%H%M%S")
    edt = end.strftime("%Y%m%d%H%M%S")
    params = {
        "query": query,
        "mode": "TimelineTone",
        "format": "json",
        "startdatetime": sdt,
        "enddatetime": edt,
    }
    url = f"{GDELT_BASE}?{urllib.parse.urlencode(params)}"
    req = urllib.request.Request(url, headers={
        "User-Agent": "Mozilla/5.0 SPY-bot research (operator: alidahshan1@gmail.com)",
    })
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = json.loads(resp.read())
            break
        except urllib.error.HTTPError as e:
            if e.code == 429:
                wait = 15 * (attempt + 1)
                logger.warning("HTTP 429 from GDELT — backing off %ds", wait)
                time.sleep(wait)
                continue
            raise
        except Exception as e:
            if attempt == retries - 1:
                logger.error("GDELT fetch failed after %d attempts: %s", retries, e)
                return []
            time.sleep(5)
    else:
        return []

    timeline = data.get("timeline") or []
    if not timeline:
        return []
    return timeline[0].get("data") or []


def aggregate_to_daily(buckets: list[dict]) -> pd.DataFrame:
    """Collapse 15-minute buckets to daily mean / std / count."""
    if not buckets:
        return pd.DataFrame(columns=["date", "n_buckets", "avg_tone", "std_tone"])
    rows = []
    for b in buckets:
        ts_str = b.get("date", "")
        try:
            ts = datetime.strptime(ts_str, "%Y%m%dT%H%M%SZ")
        except ValueError:
            continue
        rows.append({"timestamp": ts, "tone": float(b.get("value", 0.0))})
    if not rows:
        return pd.DataFrame(columns=["date", "n_buckets", "avg_tone", "std_tone"])
    df = pd.DataFrame(rows)
    df["date"] = df["timestamp"].dt.date
    daily = (df.groupby("date")
               .agg(n_buckets=("tone", "count"),
                    avg_tone=("tone", "mean"),
                    std_tone=("tone", "std"))
               .reset_index())
    daily["std_tone"] = daily["std_tone"].fillna(0.0)
    return daily


def fetch_in_chunks(query: str, start: datetime, end: datetime,
                    chunk_days: int = CHUNK_DAYS) -> pd.DataFrame:
    """Iterate the date range in chunks to stay under GDELT's per-call limits."""
    all_daily = []
    cur = start
    chunk_count = 0
    while cur < end:
        chunk_end = min(cur + timedelta(days=chunk_days), end)
        logger.info("Fetching chunk %s -> %s",
                    cur.date(), chunk_end.date())
        buckets = fetch_timeline_tone(query, cur, chunk_end)
        if buckets:
            daily = aggregate_to_daily(buckets)
            all_daily.append(daily)
            logger.info("  → %d daily rows", len(daily))
        else:
            logger.warning("  → no data returned for this chunk")
        chunk_count += 1
        cur = chunk_end
        time.sleep(SLEEP_BETWEEN_CALLS_S)

    if not all_daily:
        return pd.DataFrame(columns=["date", "n_buckets", "avg_tone", "std_tone"])
    combined = pd.concat(all_daily, ignore_index=True)
    combined = (combined.groupby("date")
                .agg(n_buckets=("n_buckets", "sum"),
                     avg_tone=("avg_tone", "mean"),
                     std_tone=("std_tone", "mean"))
                .reset_index()
                .sort_values("date"))
    return combined


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", type=int, default=30,
                        help="How many days of history to fetch (default 30 for Phase 1 smoke test).")
    parser.add_argument("--query", default=DEFAULT_QUERY,
                        help="GDELT query DSL. Default targets S&P-relevant news.")
    parser.add_argument("--out", default="data/gdelt_sentiment_daily.csv",
                        help="Output CSV path.")
    parser.add_argument("--start", default=None,
                        help="Explicit start date YYYY-MM-DD; overrides --days.")
    parser.add_argument("--end", default=None,
                        help="Explicit end date YYYY-MM-DD; defaults to today.")
    args = parser.parse_args()

    end_dt = datetime.fromisoformat(args.end) if args.end else datetime.now(timezone.utc).replace(tzinfo=None)
    if args.start:
        start_dt = datetime.fromisoformat(args.start)
    else:
        start_dt = end_dt - timedelta(days=args.days)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    logger.info("Fetching GDELT sentiment %s -> %s, query=%r",
                start_dt.date(), end_dt.date(), args.query)
    df = fetch_in_chunks(args.query, start_dt, end_dt)
    if df.empty:
        logger.error("No data fetched. Check rate-limiting and query syntax.")
        return 1

    df.to_csv(out_path, index=False)
    logger.info("Saved %d daily rows to %s", len(df), out_path)
    logger.info("Date range: %s -> %s", df["date"].min(), df["date"].max())
    logger.info("Avg tone over period: %.3f (range %.3f to %.3f)",
                df["avg_tone"].mean(), df["avg_tone"].min(), df["avg_tone"].max())
    return 0


if __name__ == "__main__":
    sys.exit(main())
