import numpy as np
import pandas as pd
from ta.volatility import AverageTrueRange
from ta.momentum import RSIIndicator
from ta.trend import MACD, SMAIndicator


def compute_features(bars: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Compute all 12 daily features from multi-ticker bar data.

    Args:
        bars: dict mapping ticker -> DataFrame with columns:
              timestamp, ticker, open, high, low, close, volume, vwap

    Returns:
        DataFrame indexed by timestamp with one column per feature.
    """
    spy = bars["SPY"].set_index("timestamp").sort_index()
    vix = bars["^VIX"].set_index("timestamp").sort_index()
    vix9d = bars["^VIX9D"].set_index("timestamp").sort_index()
    vix3m = bars["^VIX3M"].set_index("timestamp").sort_index()
    tlt = bars["TLT"].set_index("timestamp").sort_index()
    hyg = bars["HYG"].set_index("timestamp").sort_index()
    lqd = bars["LQD"].set_index("timestamp").sort_index()
    dxy = bars["DXY=F"].set_index("timestamp").sort_index()

    features = pd.DataFrame(index=spy.index)

    # --- Volatility features (1-4) ---
    features["vix_level"] = vix["close"].reindex(spy.index)
    features["vix_term_structure"] = (
        vix9d["close"].reindex(spy.index) / vix3m["close"].reindex(spy.index)
    )
    features["rv_iv_spread"] = _rv_iv_spread(spy, vix)
    features["atr_norm"] = _atr_norm(spy)

    # --- Cross-asset features (5-7) ---
    features["spy_tlt_corr_20d"] = _rolling_corr(spy["close"], tlt["close"].reindex(spy.index), window=20)
    features["hyg_lqd_spread"] = (
        hyg["close"].reindex(spy.index) - lqd["close"].reindex(spy.index)
    )
    features["dxy_momentum_5d"] = dxy["close"].reindex(spy.index).pct_change(5)

    # --- Price/volume features (8-12) ---
    features["volume_change"] = spy["volume"] / spy["volume"].rolling(20).mean()
    features["gap_pct"] = (spy["open"] - spy["close"].shift(1)) / spy["close"].shift(1)
    features["sma_20_ratio"] = spy["close"] / SMAIndicator(spy["close"], window=20).sma_indicator()
    features["rsi_14"] = RSIIndicator(spy["close"], window=14).rsi()
    macd = MACD(spy["close"])
    features["macd_signal"] = macd.macd() - macd.macd_signal()

    features = features.reset_index().rename(columns={"index": "timestamp"})
    return features


def _atr_norm(spy: pd.DataFrame) -> pd.Series:
    """ATR(14) normalized by close price."""
    atr = AverageTrueRange(spy["high"], spy["low"], spy["close"], window=14)
    atr_values = atr.average_true_range().replace(0, np.nan)
    return atr_values / spy["close"]


def _rv_iv_spread(spy: pd.DataFrame, vix: pd.DataFrame) -> pd.Series:
    """Realized volatility (20-day) minus implied volatility (VIX).
    Both annualized as percentages."""
    log_returns = np.log(spy["close"] / spy["close"].shift(1))
    rv_20 = log_returns.rolling(20).std() * np.sqrt(252) * 100
    iv = vix["close"].reindex(spy.index)
    return rv_20 - iv


def _rolling_corr(series_a: pd.Series, series_b: pd.Series, window: int) -> pd.Series:
    """Rolling Pearson correlation between two series."""
    return series_a.rolling(window).corr(series_b)
