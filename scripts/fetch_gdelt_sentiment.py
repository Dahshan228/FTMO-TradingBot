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

# Chunk size: increased from 7 to 45 days (2026-05-15) because GDELT's free
# tier rate-limits the TimelineTone endpoint aggressively. Larger chunks
# reduce the total number of calls dramatically. TimelineTone supports up
# to ~5000 data points per response = ~52 days at 15-min granularity, so
# 45 keeps a safety margin.
CHUNK_DAYS = 45

# Sleep between successful calls. GDELT publishes a "no more than 1
# query / 5s" guideline for the DOC API; we use 10s for a comfortable margin
# so unattended overnight runs don't trip the per-minute throttle.
SLEEP_BETWEEN_CALLS_S = 10.0

# On HTTP 429, back off in stages: 1min, 3min, 5min, 10min, 30min. The
# previous schedule (15s, 30s, 45s) was too aggressive for a sustained
# quota block — the API stayed blocked for hours after my earlier dev
# spam. With this schedule a daily-quota block clears within ~30 min and
# the script keeps trying.
BACKOFF_LADDER_S = [60, 180, 300, 600, 1800]


def fetch_timeline_tone(query: str, start: datetime, end: datetime,
                        retries: int = 5) -> list[dict]:
    """Fetch GDELT TimelineTone for a date range. Returns 15-min buckets.

    Retries with exponential backoff on rate-limit. Empty-body 200 responses
    (which GDELT sometimes returns when over quota) are treated identically
    to 429s — backoff and retry.
    """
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

    data = None
    for attempt in range(retries):
        wait = BACKOFF_LADDER_S[min(attempt, len(BACKOFF_LADDER_S) - 1)]
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                body = resp.read()
            if not body:
                logger.warning(
                    "GDELT returned empty body (likely soft rate-limit) — "
                    "attempt %d/%d, backing off %ds",
                    attempt + 1, retries, wait,
                )
                time.sleep(wait)
                continue
            try:
                data = json.loads(body)
                break
            except json.JSONDecodeError:
                logger.warning(
                    "GDELT returned non-JSON body (attempt %d/%d): %r — "
                    "backing off %ds",
                    attempt + 1, retries, body[:120], wait,
                )
                time.sleep(wait)
                continue
        except urllib.error.HTTPError as e:
            if e.code == 429:
                logger.warning(
                    "HTTP 429 from GDELT — attempt %d/%d, backing off %ds",
                    attempt + 1, retries, wait,
                )
                time.sleep(wait)
                continue
            raise
        except Exception as e:
            if attempt == retries - 1:
                logger.error("GDELT fetch failed after %d attempts: %s", retries, e)
                return []
            logger.warning(
                "GDELT transient error (attempt %d/%d): %s — backing off %ds",
                attempt + 1, retries, e, wait,
            )
            time.sleep(wait)

    if data is None:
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
                    chunk_days: int = CHUNK_DAYS,
                    checkpoint_path: Path | None = None) -> pd.DataFrame:
    """Iterate the date range in chunks to stay under GDELT's per-call limits.

    If checkpoint_path is provided, writes the partial cache after EVERY
    successful chunk so a crash or kill doesn't lose hours of progress.
    Re-running the script reads the existing checkpoint and resumes from
    the latest completed date.
    """
    all_daily: list[pd.DataFrame] = []

    # Resume support: if a checkpoint exists, skip date ranges we've already
    # filled. Refuse to resume from synthetic data — that would silently
    # produce a hybrid cache the model wouldn't know to flag.
    if checkpoint_path is not None and checkpoint_path.exists():
        existing = pd.read_csv(checkpoint_path)
        if "synthetic" in existing.columns and existing["synthetic"].any():
            logger.warning(
                "Existing cache at %s is SYNTHETIC. Refusing to resume into it. "
                "Move it aside (e.g. mv %s %s.synthetic) and rerun.",
                checkpoint_path, checkpoint_path, checkpoint_path,
            )
            raise SystemExit(
                f"Refusing to overlay real data on synthetic cache at {checkpoint_path}"
            )
        if not existing.empty:
            existing["date"] = pd.to_datetime(existing["date"])
            last_date = existing["date"].max()
            if pd.notna(last_date) and last_date.to_pydatetime() >= start:
                resume_from = last_date.to_pydatetime() + timedelta(days=1)
                logger.info(
                    "Resuming from %s (checkpoint had %d rows ending %s)",
                    resume_from.date(), len(existing), last_date.date(),
                )
                start = resume_from
                # Carry forward the existing rows so the final dedupe sees them.
                all_daily.append(existing.rename(
                    columns={"date": "date"}  # already named correctly
                ))

    cur = start
    while cur < end:
        chunk_end = min(cur + timedelta(days=chunk_days), end)
        logger.info("Fetching chunk %s -> %s (size %d days)",
                    cur.date(), chunk_end.date(),
                    (chunk_end - cur).days)
        buckets = fetch_timeline_tone(query, cur, chunk_end)
        if buckets:
            daily = aggregate_to_daily(buckets)
            all_daily.append(daily)
            logger.info("  → %d daily rows", len(daily))

            # Checkpoint: write the partial cache so a kill doesn't lose progress.
            if checkpoint_path is not None and all_daily:
                partial = pd.concat(all_daily, ignore_index=True)
                partial = (partial.groupby("date")
                           .agg(n_buckets=("n_buckets", "sum"),
                                avg_tone=("avg_tone", "mean"),
                                std_tone=("std_tone", "mean"))
                           .reset_index()
                           .sort_values("date"))
                partial.to_csv(checkpoint_path, index=False)
        else:
            logger.warning("  → no data returned for this chunk")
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
    df = fetch_in_chunks(args.query, start_dt, end_dt,
                         checkpoint_path=out_path)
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
