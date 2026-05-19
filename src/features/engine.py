import numpy as np
import pandas as pd
from ta.volatility import AverageTrueRange
from ta.momentum import RSIIndicator
from ta.trend import MACD, SMAIndicator

from src.features.regime import classify


class MissingTickerError(KeyError):
    """Raised when ``compute_features`` is called without one of its
    required tickers in the input dict. Subclasses KeyError so existing
    `except KeyError` paths still catch it; the typed name lets the live
    loop's data-outage circuit attribute the failure correctly.
    """
    def __init__(self, missing: list[str]) -> None:
        super().__init__(missing)
        self.missing = list(missing)

    def __str__(self) -> str:
        return f"compute_features missing required tickers: {self.missing}"

# Ordinal encoding for the regime feature so a single tree split can separate
# "risk on" from "risk off". Higher = more bullish — preserves order so the
# model can learn monotonic regime effects without one-hot column blow-up.
_REGIME_SCORE = {"crisis": 0, "trend_down": 1, "chop": 2, "trend_up": 3}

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
    # Validate required tickers up front. A KeyError partway through would
    # surface as a generic "Error in _compute_signal" without identifying
    # WHICH ticker disappeared from the fetcher's payload — the data-outage
    # circuit needs that detail to diagnose. Surface a typed error.
    REQUIRED = ("SPY", "^VIX", "^VIX9D", "^VIX3M", "TLT", "HYG", "LQD", "DXY=F")
    missing_required = [t for t in REQUIRED if t not in bars]
    if missing_required:
        raise MissingTickerError(missing_required)
    spy = bars["SPY"].set_index("timestamp").sort_index()
    vix = bars["^VIX"].set_index("timestamp").sort_index()
    vix9d = bars["^VIX9D"].set_index("timestamp").sort_index()
    vix3m = bars["^VIX3M"].set_index("timestamp").sort_index()
    tlt = bars["TLT"].set_index("timestamp").sort_index()
    hyg = bars["HYG"].set_index("timestamp").sort_index()
    lqd = bars["LQD"].set_index("timestamp").sort_index()
    dxy = bars["DXY=F"].set_index("timestamp").sort_index()
    # Options-implied series — present in newer DBs only. Use .get() so older
    # databases still load; missing series produce NaN features which the
    # downstream dropna filter will drop alongside other warmup rows.
    vvix = bars.get("^VVIX")
    skew = bars.get("^SKEW")
    if vvix is not None:
        vvix = vvix.set_index("timestamp").sort_index()
    if skew is not None:
        skew = skew.set_index("timestamp").sort_index()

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
    # Correlate daily returns, not raw closes. Two trending price series produce
    # a near-constant correlation (close to ±1) dominated by the shared trend
    # rather than by joint daily moves; the SHAP audit ranked the prior-version
    # spy_tlt_corr_20d as a near-zero-importance feature for this reason. With
    # returns the rolling correlation captures the actual co-movement signal we
    # care about — risk-on (corr ↓) vs risk-off (corr ↑) regimes.
    # Compute TLT returns FIRST on its own calendar, THEN reindex the
    # returns series to SPY's index with a tight 1-day max_gap. The
    # earlier order (reindex+ffill the raw close, then pct_change)
    # produced 0% returns on TLT-only holidays (a ffilled close has zero
    # day-over-day change), biasing the rolling correlation toward zero.
    # Mirrors the dxy_momentum_5d pattern a few lines down.
    spy_returns = spy["close"].pct_change(fill_method=None)
    tlt_returns_raw = tlt["close"].pct_change(fill_method=None)
    tlt_returns = _reindex_ffill(tlt_returns_raw, spy.index, max_gap=1)
    features["spy_tlt_corr_20d"] = _rolling_corr(spy_returns, tlt_returns, window=20)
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
    # Clamp the rolling-mean divisor away from zero to avoid +inf
    # contamination when a half-day or data glitch zeros the volume window.
    # +inf would survive the final replace([inf,-inf], NaN) but a single
    # zero in the rolling window also drags subsequent ratios upward
    # nonsensically; min_periods=1 + epsilon keeps the feature numerically
    # stable from day one of fresh history.
    _vol_mean = spy["volume"].rolling(20, min_periods=1).mean().clip(lower=1)
    features["volume_change"] = spy["volume"] / _vol_mean
    features["gap_pct"] = (spy["open"] - spy["close"].shift(1)) / spy["close"].shift(1)
    features["sma_20_ratio"] = spy["close"] / SMAIndicator(spy["close"], window=20).sma_indicator()
    features["rsi_14"] = RSIIndicator(spy["close"], window=14).rsi()
    macd = MACD(spy["close"])
    features["macd_signal"] = macd.macd() - macd.macd_signal()

    # --- Regime feature (13) ---
    # Reuse the live regime classifier so training labels and live entries
    # interpret regime the same way. Prior model only used regime as an entry
    # filter; passing it as a feature lets the model learn regime-conditional
    # patterns AND should improve SHAP stability since the model can now
    # directly attribute behavior to regime instead of inferring it from VIX +
    # SMA proxies.
    sma200 = SMAIndicator(spy["close"], window=200).sma_indicator()
    vix_aligned = _reindex_ffill(vix["close"], spy.index)
    # Emit NaN whenever any input is missing rather than substituting 0.0 and
    # silently classifying the bar as "chop". Substituting zeros made data
    # outages indistinguishable from real chop regimes — the model would then
    # train on (and trade off) a fabricated regime label during VIX/SMA outages.
    # NaN here propagates through dropna so the bar is dropped consistently
    # with every other satellite-feed-dependent feature.
    # Align all three series on spy.index BEFORE iterating so a misaligned
    # input (or duplicate index from upstream) raises early instead of being
    # silently truncated by zip. iloc-by-position keeps the assignment safe
    # even if any of the three end up with non-matching index ordering.
    vix_v = vix_aligned.reindex(spy.index)
    close_v = spy["close"]
    sma_v = sma200.reindex(spy.index)
    n = len(spy.index)
    regime_scores = np.full(n, np.nan, dtype=float)
    for i in range(n):
        v = vix_v.iloc[i]
        c = close_v.iloc[i]
        s = sma_v.iloc[i]
        if pd.isna(v) or pd.isna(c) or pd.isna(s):
            continue
        snap = classify(vix=float(v), close=float(c), sma200=float(s))
        regime_scores[i] = _REGIME_SCORE.get(snap.regime, np.nan)
    features["regime_score"] = pd.Series(regime_scores, index=spy.index, dtype=float)

    # --- Derived momentum / volatility / range features (14-18) ---
    # Cheap features from existing tickers — no new data sources required.
    # Each adds a different signal angle: realized vol regime, short-horizon
    # momentum, intraday range expansion, fear-momentum from VIX, and where
    # current price sits in the recent range.

    # 14. Realized vol z-score (60d window). Captures vol regime relative to
    # recent baseline — model learns whether current vol is unusually high
    # vs the past quarter, separately from vix_level (which is absolute).
    # Use min_periods so a recent sequence of identical RVs (e.g. extended
    # halt) doesn't NaN out the entire rolling window; floor the std to a
    # tiny epsilon (1e-8) instead of replacing with NaN so a brief flat block
    # doesn't kill the feature for the next 60 bars.
    log_returns = np.log(spy["close"] / spy["close"].shift(1))
    rv_20 = log_returns.rolling(20).std() * np.sqrt(252)
    rv_mean_60 = rv_20.rolling(60, min_periods=20).mean()
    rv_std_60 = rv_20.rolling(60, min_periods=20).std().clip(lower=1e-8)
    features["vol_zscore_60d"] = (rv_20 - rv_mean_60) / rv_std_60

    # 15. 3-day cumulative momentum. Short-horizon trend signal — distinct
    # from the longer macd_signal and the level-only sma_20_ratio.
    features["mom_3d"] = spy["close"].pct_change(3)

    # 16. Range expansion: today's range vs 20-day average. >1 means
    # widening (often precedes regime shifts); <1 means compression.
    daily_range = spy["high"] - spy["low"]
    # Clamp divisor (see volume_change above for rationale).
    _range_mean = daily_range.rolling(20, min_periods=1).mean().clip(lower=1e-9)
    features["range_expansion"] = daily_range / _range_mean

    # 17. VIX 5-day change — fear momentum, not level. Fast spikes carry
    # different signal than elevated steady-state VIX (already captured by
    # vix_level).
    features["vix_change_5d"] = vix_aligned.pct_change(5)

    # 18. Position of current close within 20-day high-low range. 0 = at low,
    # 1 = at high. Cheap proxy for short-horizon strength/weakness; signals
    # mean-reversion vs continuation context to the model.
    high_20 = spy["high"].rolling(20).max()
    low_20 = spy["low"].rolling(20).min()
    range_20 = (high_20 - low_20).replace(0, np.nan)
    features["close_pos_20d"] = (spy["close"] - low_20) / range_20

    # --- Options-implied features (19-22) ---
    # VVIX (vol-of-VIX) and SKEW (tail-risk premium from OTM put pricing).
    # Both come from CBOE option chains and carry information that's not
    # present in spot/cross-asset features — options markets price-discover
    # uncertainty and tail risk before spot moves. Adding 4 features rather
    # than 6+ to limit feature-count blow-up; chose ones with clearest
    # signal: raw level + a vol-relative or rolling-z transform per source.
    if vvix is not None:
        vvix_close = _reindex_ffill(vvix["close"], spy.index)
        # 19. VVIX level — absolute uncertainty-of-uncertainty.
        features["vvix_level"] = vvix_close
        # 20. VVIX/VIX ratio — high without elevated VIX often precedes
        # vol regime shifts (uncertainty about future vol without current
        # stress). Normalizing by VIX strips out level effects already in
        # vix_level so the feature carries genuinely new info.
        # Compute ratio THEN ffill so an outage on one leg doesn't divide
        # a stale value into a fresh one (same pattern as
        # vix_term_structure). Earlier code ffilled both legs first then
        # divided, producing structurally wrong ratios during one-sided
        # outages.
        features["vvix_to_vix_ratio"] = _ratio_then_ffill(
            vvix["close"], vix["close"], spy.index
        )
    else:
        features["vvix_level"] = np.nan
        features["vvix_to_vix_ratio"] = np.nan

    if skew is not None:
        skew_close = _reindex_ffill(skew["close"], spy.index)
        # 21. SKEW level (typically 110-160). 100 = no skew; >130 = elevated
        # tail-risk demand. Persistent high SKEW historically precedes
        # selloffs — but isolated spikes can be noise. Letting the model
        # decide via interaction with regime + vol features.
        features["skew_level"] = skew_close
        # 22. SKEW 60d z-score — captures regime-relative extremes.
        # Absolute SKEW can drift with structural changes in option-buyer
        # composition (pension hedging vs. retail puts); the z-score keeps
        # the feature meaningful when the level baseline shifts.
        # Same min_periods + epsilon-floor pattern as vol_zscore_60d so a
        # short stretch of flat SKEW prints doesn't NaN out the next 60 bars.
        skew_mean_60 = skew_close.rolling(60, min_periods=20).mean()
        skew_std_60 = skew_close.rolling(60, min_periods=20).std().clip(lower=1e-8)
        features["skew_zscore_60d"] = (skew_close - skew_mean_60) / skew_std_60
    else:
        features["skew_level"] = np.nan
        features["skew_zscore_60d"] = np.nan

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
