import logging

from src.data.database import Database
from src.data.fetcher import fetch_all_historical

logger = logging.getLogger(__name__)


def run_backfill(
    db_path: str,
    tickers: list[str],
    start: str,
    end: str | None = None,
):
    """Fetch historical data for all tickers and store in SQLite.

    Idempotent — uses INSERT OR IGNORE so duplicate bars are skipped.
    """
    logger.info(f"Starting backfill: {len(tickers)} tickers from {start}")

    db = Database(db_path)
    db.create_tables()

    results = fetch_all_historical(tickers, start=start, end=end)

    for ticker, bars_df in results.items():
        if bars_df.empty:
            logger.warning(f"No data for {ticker}, skipping")
            continue
        db.insert_bars(bars_df)
        logger.info(f"Stored {len(bars_df)} bars for {ticker}")

    db.close()
    logger.info("Backfill complete")


if __name__ == "__main__":
    import sys
    sys.path.insert(0, ".")
    from src.config import load_config

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")

    config = load_config()
    run_backfill(
        db_path=config["data"]["db_path"],
        tickers=config["data"]["tickers"],
        start=config["data"]["history_start"],
    )
