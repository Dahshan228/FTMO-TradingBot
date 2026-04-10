import logging

import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)


def fetch_historical(ticker: str, start: str, end: str | None = None) -> pd.DataFrame:
    """Fetch daily historical bars from yfinance.

    Returns DataFrame with columns: timestamp, ticker, open, high, low, close, volume, vwap
    """
    logger.info(f"Fetching {ticker} from {start} to {end or 'now'}")
    data = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True)

    if data.empty:
        logger.warning(f"No data returned for {ticker}")
        return pd.DataFrame(columns=["timestamp", "ticker", "open", "high", "low", "close", "volume", "vwap"])

    # Handle MultiIndex columns from yfinance (happens with single ticker too sometimes)
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    df = pd.DataFrame({
        "timestamp": data.index,
        "ticker": ticker,
        "open": data["Open"].values,
        "high": data["High"].values,
        "low": data["Low"].values,
        "close": data["Close"].values,
        "volume": data["Volume"].values.astype(int),
        "vwap": ((data["High"] + data["Low"] + data["Close"]) / 3).values,  # Approximation for daily
    })

    df = df.reset_index(drop=True)
    logger.info(f"Fetched {len(df)} bars for {ticker}")
    return df


def fetch_all_historical(tickers: list[str], start: str, end: str | None = None) -> dict[str, pd.DataFrame]:
    """Fetch historical data for all tickers. Returns dict of ticker -> DataFrame."""
    results = {}
    for ticker in tickers:
        results[ticker] = fetch_historical(ticker, start=start, end=end)
    return results
