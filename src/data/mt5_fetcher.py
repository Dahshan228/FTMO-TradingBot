from __future__ import annotations

"""MT5 historical bar fetcher — mirrors src/data/fetcher.py interface."""

from datetime import date, datetime, time, timedelta, timezone

import pandas as pd


def fetch_historical_mt5(
    symbol: str, timeframe: str,
    start: date, end: date,
) -> pd.DataFrame:
    """Fetch historical bars from MT5 between [start, end] dates (UTC).

    Returns a DataFrame with columns: timestamp, open, high, low, close, volume.
    Empty DataFrame on no data or fetch error.
    """
    import MetaTrader5 as mt5  # noqa: N813

    tf_map = {
        "M1": mt5.TIMEFRAME_M1, "M5": mt5.TIMEFRAME_M5,
        "M15": mt5.TIMEFRAME_M15, "M30": mt5.TIMEFRAME_M30,
        "H1": mt5.TIMEFRAME_H1, "D1": mt5.TIMEFRAME_D1,
    }
    tf = tf_map.get(timeframe)
    if tf is None:
        raise ValueError(f"Unsupported timeframe: {timeframe}")

    start_dt = datetime.combine(start, time(0, 0), tzinfo=timezone.utc)
    # Use start-of-next-day as the upper bound rather than 23:59:59. MT5 D1
    # bars are timestamped at midnight UTC of the bar's open day; brokers
    # that use the next-day midnight would see today's bar excluded by a
    # 23:59:59 ceiling, so the bot would silently trade on yesterday's signal.
    end_dt = datetime.combine(end + timedelta(days=1), time(0, 0), tzinfo=timezone.utc)
    rates = mt5.copy_rates_range(symbol, tf, start_dt, end_dt)
    if rates is None or len(rates) == 0:
        return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume"])
    df = pd.DataFrame(rates)
    df["timestamp"] = pd.to_datetime(df["time"], unit="s", utc=True)
    df = df.rename(columns={"tick_volume": "volume"})
    return df[["timestamp", "open", "high", "low", "close", "volume"]]
