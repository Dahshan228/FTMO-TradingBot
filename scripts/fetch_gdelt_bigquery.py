"""Fetch GDELT news sentiment from BigQuery public dataset.

ALTERNATIVE to scripts/fetch_gdelt_sentiment.py — uses BigQuery's free tier
(1TB/month) instead of the rate-limited DOC API. Required when the API IP
quota is exhausted.

Cost: a single full run with the default filter scans ~50-150 GB of the
gdelt-bq.gdeltv2.gkg_partitioned table — well within the 1TB free-tier
allowance. Re-runs across the same date range are cheap because BigQuery
caches identical queries for 24h at zero cost.

Setup (one-time):
  pip install google-cloud-bigquery
  gcloud auth application-default login    # browser-based GCP auth
  # Set your GCP project id (any free-tier project works for public data):
  #   gcloud config set project YOUR_PROJECT_ID
  # OR pass --project on the command line.

Output: data/gdelt_sentiment_daily.csv  (schema matches the API fetcher)

Run:
  python -m scripts.fetch_gdelt_bigquery \\
      --start 2015-01-01 --end 2026-05-15 --project YOUR_PROJECT_ID

Dry-run (no billing, returns bytes that would be scanned):
  python -m scripts.fetch_gdelt_bigquery --dry-run --project YOUR_PROJECT_ID
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

OUTPUT_DEFAULT = Path("data/gdelt_sentiment_daily.csv")

# Themes that capture S&P-relevant news. GDELT themes are documented at
# http://data.gdeltproject.org/api/v2/guides/LOOKUP-GKGTHEMES.TXT — these
# four together cover most US equity-market sentiment without going so
# broad that we pull in unrelated economic news.
DEFAULT_THEMES = [
    "ECON_STOCKMARKET",       # explicit stock-market coverage
    "ECON_INTEREST_RATES",    # Fed / yield curve news
    "ECON_CENTRAL_BANK",      # central-bank coverage broader than just FOMC
    "ECON_EARNINGS",          # earnings season + corporate guidance
]


def build_query(start_date: str, end_date: str, themes: list[str]) -> str:
    """Return the parameterized SQL. Aggregates one row per UTC date.

    SAFE_CAST + SAFE_OFFSET because a small fraction of GKG rows have
    malformed V2Tone strings; safe variants return NULL instead of failing
    the whole query.
    """
    theme_predicate = " OR ".join(
        f"V2Themes LIKE '%{t}%'" for t in themes
    )
    return f"""
        SELECT
            DATE(_PARTITIONTIME) AS date,
            COUNT(*) AS n_articles,
            AVG(SAFE_CAST(SPLIT(V2Tone, ',')[SAFE_OFFSET(0)] AS FLOAT64)) AS avg_tone,
            STDDEV(SAFE_CAST(SPLIT(V2Tone, ',')[SAFE_OFFSET(0)] AS FLOAT64)) AS std_tone
        FROM `gdelt-bq.gdeltv2.gkg_partitioned`
        WHERE _PARTITIONTIME BETWEEN TIMESTAMP('{start_date}') AND TIMESTAMP('{end_date}')
          AND ({theme_predicate})
        GROUP BY date
        ORDER BY date
    """


def run_dry_run(client, query: str) -> int:
    """Estimate bytes scanned without billing."""
    from google.cloud import bigquery
    job_config = bigquery.QueryJobConfig(dry_run=True, use_query_cache=False)
    job = client.query(query, job_config=job_config)
    return job.total_bytes_processed


def run_query(client, query: str) -> pd.DataFrame:
    """Execute the query and return results as a DataFrame."""
    job = client.query(query)
    return job.result().to_dataframe()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2015-01-01",
                        help="Start date YYYY-MM-DD (inclusive)")
    parser.add_argument("--end", default="2026-05-15",
                        help="End date YYYY-MM-DD (inclusive)")
    parser.add_argument("--project", default=None,
                        help="GCP project id (defaults to gcloud config)")
    parser.add_argument("--out", default=str(OUTPUT_DEFAULT),
                        help="Output CSV path")
    parser.add_argument("--dry-run", action="store_true",
                        help="Estimate bytes scanned, do not run the query")
    parser.add_argument("--themes", nargs="+", default=DEFAULT_THEMES,
                        help="GDELT theme tags to filter on")
    args = parser.parse_args()

    try:
        from google.cloud import bigquery
    except ImportError:
        logger.error(
            "google-cloud-bigquery not installed. Run: "
            "pip install google-cloud-bigquery"
        )
        return 2

    client = bigquery.Client(project=args.project) if args.project else bigquery.Client()
    logger.info("BigQuery project: %s", client.project)

    query = build_query(args.start, args.end, args.themes)
    logger.info("Query date range: %s to %s", args.start, args.end)
    logger.info("Themes filter: %s", args.themes)

    bytes_scanned = run_dry_run(client, query)
    gb = bytes_scanned / 1e9
    logger.info("Dry-run estimate: %.2f GB scanned (free tier: 1024 GB/month)",
                gb)
    if args.dry_run:
        logger.info("Dry-run flag set — not executing. Bytes: %d", bytes_scanned)
        return 0
    if gb > 500:
        logger.warning(
            "Query would scan %.0f GB — that's >50%% of monthly free tier. "
            "Press Ctrl+C in the next 5 seconds to abort.", gb,
        )
        import time
        time.sleep(5)

    logger.info("Executing query (this may take 30-90 seconds)...")
    df = run_query(client, query)
    if df.empty:
        logger.error("Query returned no rows — check theme filter / date range")
        return 1

    # Reshape to the schema news_sentiment.py expects.
    df = df.rename(columns={"n_articles": "n_buckets"})
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    df = df[["date", "n_buckets", "avg_tone", "std_tone"]].sort_values("date")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    logger.info("Wrote %d rows to %s", len(df), out_path)
    logger.info("Date range: %s to %s", df["date"].iloc[0], df["date"].iloc[-1])
    logger.info("Avg tone: mean=%.3f, min=%.3f, max=%.3f",
                df["avg_tone"].mean(), df["avg_tone"].min(), df["avg_tone"].max())
    return 0


if __name__ == "__main__":
    sys.exit(main())
