import numpy as np
import pandas as pd
from ta.volatility import AverageTrueRange
from ta.momentum import RSIIndicator
from ta.trend import MACD, SMAIndicator

# Max trading days a satellite series can lag SPY before we stop forward-filling.
# Holidays on satellite feeds (VIX outages, FX holidays, bond-market closes) mean
# a raw reindex-to-SPY leaves NaN rows that _compute_signal drops entirely, which
# silently zeroes the signal for a whole session. Ffill within this window keeps
# the feature row usable; beyond it we prefer NaN so the bot refuses to trade on
# truly stale cross-asset data rather than treating last week's VIX as current.
_MAX_SATELLITE_GAP_DAYS = 3


def _reindex_ffill(series: pd.Series, target_index: pd.Index, max_gap: int = _MAX_SATELLITE_GAP_DAYS) -> pd.Series:
    """Reindex ``series`` to ``target_index``, forward-filling holes ≤ ``max_gap`` rows.

    Gaps longer than ``max_gap`` stay NaN so downstream dropna catches
    genuinely stale feeds.
    """
    reindexed = series.reindex(target_index)
    return reindexed.ffill(limit=max_gap)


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
    features["vix_level"] = _reindex_ffill(vix["close"], spy.index)

    # vix_term_structure: compute ratio on the raw series joined on common dates
    # (inner join) so both legs always come from the same trading day. Ffilling
    # independently could pair a fresh numerator with a stale denominator (or
    # vice versa) during data outages, producing structurally wrong ratio values.
    # After computing the ratio on real shared dates, reindex+ffill the scalar
    # ratio to SPY's index with the standard gap limit.
    features["vix_term_structure"] = _ratio_then_ffill(
        vix9d["close"], vix3m["close"], spy.index
    )

    features["rv_iv_spread"] = _rv_iv_spread(spy, vix)
    features["atr_norm"] = _atr_norm(spy)

    # --- Cross-asset features (5-7) ---
    features["spy_tlt_corr_20d"] = _rolling_corr(
        spy["close"], _reindex_ffill(tlt["close"], spy.index), window=20
    )
    features["hyg_lqd_spread"] = (
        _reindex_ffill(hyg["close"], spy.index) - _reindex_ffill(lqd["close"], spy.index)
    )

    # dxy_momentum_5d: compute pct_change(5) on the original DXY series FIRST
    # (before reindexing to SPY's calendar), then reindex+ffill the resulting
    # momentum values with a tight 1-day limit.  This ensures momentum is always
    # computed on real DXY moves; ffilling the raw close across a gap and then
    # calling pct_change would return ~0 over the flat block, making the feature
    # read "no DXY momentum" during exactly the macro-shock periods that caused
    # the data gap.
    dxy_momentum_raw = dxy["close"].pct_change(5)
    features["dxy_momentum_5d"] = _reindex_ffill(dxy_momentum_raw, spy.index, max_gap=1)

    # --- Price/volume features (8-12) ---
    features["volume_change"] = spy["volume"] / spy["volume"].rolling(20).mean()
    features["gap_pct"] = (spy["open"] - spy["close"].shift(1)) / spy["close"].shift(1)
    features["sma_20_ratio"] = spy["close"] / SMAIndicator(spy["close"], window=20).sma_indicator()
    features["rsi_14"] = RSIIndicator(spy["close"], window=14).rsi()
    macd = MACD(spy["close"])
    features["macd_signal"] = macd.macd() - macd.macd_signal()

    # Clamp infinities to NaN before returning. Division-by-zero in any rolling
    # denominator (volume_change, rv_iv_spread, etc.) produces ±inf which
    # dropna() does NOT catch — the model would then receive junk input and
    # extrapolate wildly. Replacing with NaN lets callers' dropna filter them.
    features = features.replace([np.inf, -np.inf], np.nan)

    features = features.reset_index().rename(columns={"index": "timestamp"})
    return features


def _ratio_then_ffill(
    numerator: pd.Series,
    denominator: pd.Series,
    target_index: pd.Index,
    max_gap: int = _MAX_SATELLITE_GAP_DAYS,
) -> pd.Series:
    """Compute numerator/denominator on their shared dates, then reindex+ffill.

    Both series are aligned on their common dates via an inner join before the
    ratio is computed.  This prevents the asymmetry that arises from ffilling
    each leg independently: if one series is stale and the other is fresh, the
    ratio would be structurally wrong during data outages.  The scalar ratio is
    then reindexed to ``target_index`` with the normal ffill gap limit.
    """
    combined = pd.concat(
        [numerator.rename("num"), denominator.rename("den")], axis=1, join="inner"
    )
    ratio = combined["num"] / combined["den"]
    return _reindex_ffill(ratio, target_index, max_gap=max_gap)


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
    iv = _reindex_ffill(vix["close"], spy.index)
    return rv_20 - iv


def _rolling_corr(series_a: pd.Series, series_b: pd.Series, window: int) -> pd.Series:
    """Rolling Pearson correlation between two series."""
    return series_a.rolling(window).corr(series_b)
