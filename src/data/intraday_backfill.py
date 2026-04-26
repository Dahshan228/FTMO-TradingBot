from __future__ import annotations

"""Intraday MT5 bar backfill into trading.db.

Adds an `intraday_bars` table (separate from daily `bars` to avoid coupling
the existing pipeline) and pulls M15 OHLCV from MT5 in monthly chunks.

Usage:
    python -m src.data.intraday_backfill --symbol US500.sim --timeframe M15 --years 4

The script is idempotent — re-running fills any missing windows without
duplicating existing rows. Schema:

    intraday_bars (
        symbol TEXT, timeframe TEXT, timestamp TEXT,
        open REAL, high REAL, low REAL, close REAL, volume INTEGER,
        PRIMARY KEY (symbol, timeframe, timestamp)
    )

Designed to coexist with the daily `bars` table — different cadence, different
queries, no risk to the daily-cadence training pipeline.
"""

import argparse
import logging
from datetime import datetime, timedelta, timezone

import pandas as pd

from src.data.database import Database

logger = logging.getLogger(__name__)


_TF_MAP = {
    "M5": ("TIMEFRAME_M5", 5),
    "M15": ("TIMEFRAME_M15", 15),
    "M30": ("TIMEFRAME_M30", 30),
    "H1": ("TIMEFRAME_H1", 60),
}


def _ensure_table(db: Database) -> None:
    with db.get_connection() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS intraday_bars (
                symbol     TEXT    NOT NULL,
                timeframe  TEXT    NOT NULL,
                timestamp  TEXT    NOT NULL,
                open       REAL    NOT NULL,
                high       REAL    NOT NULL,
                low        REAL    NOT NULL,
                close      REAL    NOT NULL,
                volume     INTEGER NOT NULL,
                PRIMARY KEY (symbol, timeframe, timestamp)
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_intraday_sym_tf_ts "
            "ON intraday_bars(symbol, timeframe, timestamp)"
        )
        conn.commit()


def fetch_chunk(symbol: str, timeframe: str, start: datetime, end: datetime) -> pd.DataFrame:
    """Fetch a single time window from MT5 and return as DataFrame."""
    import MetaTrader5 as mt5

    tf_attr, _ = _TF_MAP[timeframe]
    tf_const = getattr(mt5, tf_attr)
    rates = mt5.copy_rates_range(symbol, tf_const, start, end)
    if rates is None or len(rates) == 0:
        return pd.DataFrame(
            columns=["timestamp", "open", "high", "low", "close", "volume"]
        )
    df = pd.DataFrame(rates)
    df["timestamp"] = pd.to_datetime(df["time"], unit="s", utc=True)
    df = df.rename(columns={"tick_volume": "volume"})
    return df[["timestamp", "open", "high", "low", "close", "volume"]]


def backfill(
    db: Database,
    symbol: str,
    timeframe: str,
    years: int,
    chunk_days: int = 180,
) -> int:
    """Walk back `years` worth of history in `chunk_days` chunks. Idempotent."""
    import MetaTrader5 as mt5

    if not mt5.initialize():
        raise EnvironmentError(f"mt5.initialize failed: {mt5.last_error()}")
    mt5.symbol_select(symbol, True)

    _ensure_table(db)

    now = datetime.now(timezone.utc)
    inserted = 0
    for chunk_idx in range((years * 365 // chunk_days) + 2):
        chunk_end = now - timedelta(days=chunk_idx * chunk_days)
        chunk_start = chunk_end - timedelta(days=chunk_days)
        df = fetch_chunk(symbol, timeframe, chunk_start, chunk_end)
        if df.empty:
            logger.info(
                f"chunk {chunk_idx}: {chunk_start.date()} to {chunk_end.date()}: empty -- stopping"
            )
            break
        # Insert with ON CONFLICT IGNORE for idempotency
        with db.get_connection() as conn:
            for _, row in df.iterrows():
                conn.execute(
                    "INSERT OR IGNORE INTO intraday_bars "
                    "(symbol, timeframe, timestamp, open, high, low, close, volume) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        symbol, timeframe, row["timestamp"].isoformat(),
                        float(row["open"]), float(row["high"]),
                        float(row["low"]), float(row["close"]),
                        int(row["volume"]),
                    ),
                )
            conn.commit()
        logger.info(
            f"chunk {chunk_idx}: {chunk_start.date()} to {chunk_end.date()}: "
            f"{len(df)} bars stored"
        )
        inserted += len(df)

    mt5.shutdown()
    return inserted


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(description="Backfill intraday MT5 bars")
    parser.add_argument("--symbol", default="US500.sim")
    parser.add_argument("--timeframe", default="M15", choices=list(_TF_MAP))
    parser.add_argument("--years", type=int, default=4)
    parser.add_argument("--db", default="data/trading.db")
    args = parser.parse_args(argv)

    db = Database(args.db)
    inserted = backfill(db, args.symbol, args.timeframe, args.years)
    logger.info(f"Backfill complete -- {inserted} rows touched")


if __name__ == "__main__":
    main()
