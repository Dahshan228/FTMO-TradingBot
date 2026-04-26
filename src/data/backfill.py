from __future__ import annotations

import argparse
import logging

from src.config import load_config
from src.data.database import Database
from src.data.fetcher import fetch_all_historical, fetch_historical

logger = logging.getLogger(__name__)


def run_backfill(
    db_path: str,
    tickers: list[str],
    start: str,
    end: str | None = None,
    auto_adjust: bool = False,
):
    """Fetch historical data for all tickers and store in SQLite.

    Idempotent — uses INSERT OR IGNORE so duplicate bars are skipped.

    ``auto_adjust`` defaults to False so the stored prices match Alpaca's raw
    live feed. Set to True only if training history spans pre-2005 SPY
    splits and the discontinuity must be smoothed. After toggling, drop
    the existing ``spy_bars.db`` so the DB does not mix adjustment regimes.
    """
    logger.info(f"Starting backfill: {len(tickers)} tickers from {start}")

    db = Database(db_path)
    db.create_tables()

    results = fetch_all_historical(tickers, start=start, end=end, auto_adjust=auto_adjust)

    for ticker, bars_df in results.items():
        if bars_df.empty:
            logger.warning(f"No data for {ticker}, skipping")
            continue
        db.insert_bars(bars_df)
        logger.info(f"Stored {len(bars_df)} bars for {ticker}")

    db.close()
    logger.info("Backfill complete")


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for backfilling historical bar data.

    Parameters
    ----------
    argv:
        Argument list to parse. Defaults to ``sys.argv[1:]`` when ``None``
        (standard argparse behaviour).
    """
    parser = argparse.ArgumentParser(description="Backfill historical bar data")
    parser.add_argument(
        "--primary", default=None,
        help=(
            "Override primary ticker; reorders ticker list so primary is first. "
            "Shorthand: 'GSPC' becomes '^GSPC'."
        ),
    )
    args = parser.parse_args(argv)

    config = load_config()
    tickers = list(config["data"]["tickers"])

    if args.primary:
        # Allow shorthand: GSPC -> ^GSPC
        primary = args.primary if args.primary.startswith("^") else f"^{args.primary}"
        if primary in tickers:
            tickers.remove(primary)
        tickers.insert(0, primary)

    db_path = config["data"]["db_path"]
    start = config["data"]["history_start"]
    auto_adjust = bool(config["data"].get("auto_adjust", False))

    db = Database(db_path)
    db.create_tables()

    for ticker in tickers:
        bars_df = fetch_historical(ticker, start=start, auto_adjust=auto_adjust)
        if bars_df.empty:
            logger.warning(f"No data for {ticker}, skipping")
            continue
        # Ensure ticker column is set (monkeypatched fetchers may omit it)
        bars_df = bars_df.copy()
        bars_df["ticker"] = ticker
        if "vwap" not in bars_df.columns:
            bars_df["vwap"] = (bars_df["high"] + bars_df["low"] + bars_df["close"]) / 3
        db.insert_bars(bars_df)
        logger.info(f"Stored {len(bars_df)} bars for {ticker}")

    db.close()
    logger.info("Backfill complete")


if __name__ == "__main__":
    import sys
    sys.path.insert(0, ".")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    main()
