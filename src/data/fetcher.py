import logging

import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)

# yfinance symbol overrides. Keep the internal ticker key stable (feature
# engine, cache filenames, DB schema, tests all reference the original
# string) and only swap the symbol passed to yf.download. Yahoo 404s
# 'DXY=F' as of Apr 2026 but still serves the ICE US Dollar Index under
# 'DX-Y.NYB'.
_YFINANCE_SYMBOL_OVERRIDES = {
    "DXY=F": "DX-Y.NYB",
}


def fetch_historical(
    ticker: str,
    start: str,
    end: str | None = None,
    auto_adjust: bool = False,
) -> pd.DataFrame:
    """Fetch daily historical bars from yfinance.

    Returns DataFrame with columns: timestamp, ticker, open, high, low, close, volume, vwap

    ``auto_adjust`` defaults to False so training prices match Alpaca's live
    feed (raw, not dividend-adjusted). Mismatched adjustment skews ATR,
    return-based features, label thresholds, and promotion-gate metrics vs
    live fills. Callers that need split-adjusted history for pre-2005 SPY
    should pass ``auto_adjust=True`` explicitly and re-backfill the DB.
    """
    yf_symbol = _YFINANCE_SYMBOL_OVERRIDES.get(ticker, ticker)
    logger.info(f"Fetching {ticker} from {start} to {end or 'now'}")
    data = yf.download(yf_symbol, start=start, end=end, progress=False, auto_adjust=auto_adjust)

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


def fetch_all_historical(
    tickers: list[str],
    start: str,
    end: str | None = None,
    auto_adjust: bool = False,
) -> dict[str, pd.DataFrame]:
    """Fetch historical data for all tickers. Returns dict of ticker -> DataFrame."""
    results = {}
    for ticker in tickers:
        results[ticker] = fetch_historical(ticker, start=start, end=end, auto_adjust=auto_adjust)
    return results


def fetch_ex_dividend_dates(ticker: str = "SPY") -> set:
    """Return the set of ex-dividend dates for ``ticker`` from yfinance.

    Labels use raw (unadjusted) prices so ex-div days create artificial ~0.3%
    DOWN moves that a trend-reading model would mis-learn as bearish signal.
    Passing this set into ``generate_labels`` nulls the labels whose lookahead
    window straddles an ex-date.

    Returns an empty set on any error — the caller must tolerate a missing
    dividend calendar (e.g. network failure during training prep) rather than
    fail the whole pipeline.
    """
    try:
        divs = yf.Ticker(ticker).dividends
    except Exception as e:
        logger.warning(f"Could not fetch dividend history for {ticker}: {e}")
        return set()
    if divs is None or len(divs) == 0:
        return set()
    return {ts.date() for ts in divs.index}
