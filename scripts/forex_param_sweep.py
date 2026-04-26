"""Parameter sweep for the forex trend bot.

Pulls daily bars for 5 candidate forex pairs from yfinance, then sweeps
(fast_ma, slow_ma, atr_stop_mult, position_size_pct) using the same
golden-cross backtester used by the BTC strategy.

The output CSV per pair is written to data/forex_sweep_{symbol}.csv and a
summary printout shows the top configs by Sharpe with FTMO-safe drawdown.

Run: python -m scripts.forex_param_sweep
"""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
import yfinance as yf

from src.strategies.btc_trend import backtest_btc_trend

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

PAIRS = ["EURUSD=X", "GBPUSD=X", "USDJPY=X", "AUDJPY=X", "GBPJPY=X"]

# Forex spreads on majors are ~0.5-1 pip ≈ 0.5-1 bp. Bump round-trip to 2 bps
# and slippage to 0.5 bps/side for a conservative ~3 bps total per round trip.
COST_ROUND_TRIP_BPS = 2.0
SLIPPAGE_BPS_PER_SIDE = 0.5

GRID = [
    (fast, slow, atr_mult, size)
    for fast in (20, 30, 50)
    for slow in (100, 150, 200)
    for atr_mult in (3.0, 4.0, 5.0)
    for size in (0.03, 0.05, 0.08)
    if fast < slow
]


def fetch_pair(symbol: str) -> pd.DataFrame:
    """Fetch ~13 years of daily bars from yfinance."""
    ticker = yf.Ticker(symbol)
    df = ticker.history(start="2013-01-01", interval="1d", auto_adjust=False)
    if df is None or len(df) == 0:
        raise RuntimeError(f"yfinance returned no data for {symbol}")
    df = df.reset_index()
    df.columns = [str(c).lower() for c in df.columns]
    if "date" in df.columns:
        df = df.rename(columns={"date": "timestamp"})
    elif "datetime" in df.columns:
        df = df.rename(columns={"datetime": "timestamp"})
    cols = ["timestamp", "open", "high", "low", "close"]
    df = df[cols].dropna()
    return df.reset_index(drop=True)


def sweep_pair(symbol: str, bars: pd.DataFrame) -> pd.DataFrame:
    """Run all GRID configs against bars; return one row per config."""
    rows = []
    for fast, slow, atr_mult, size in GRID:
        r = backtest_btc_trend(
            bars,
            position_size_pct=size,
            fast_window=fast,
            slow_window=slow,
            atr_stop_mult=atr_mult,
            cost_round_trip_bps=COST_ROUND_TRIP_BPS,
            slippage_bps_per_side=SLIPPAGE_BPS_PER_SIDE,
        )
        rows.append({
            "symbol": symbol,
            "fast": fast,
            "slow": slow,
            "atr_mult": atr_mult,
            "size_pct": size,
            "cagr": r["cagr"],
            "sharpe": r["sharpe"],
            "max_dd": r["max_dd"],
            "n_trades": r["n_trades"],
            "wins": r.get("wins", 0),
            "losses": r.get("losses", 0),
            "total_return": r.get("total_return", 0.0),
        })
    return pd.DataFrame(rows)


def main() -> None:
    out_dir = Path("data")
    out_dir.mkdir(exist_ok=True)

    summary_rows = []
    for sym in PAIRS:
        logger.info("=" * 60)
        logger.info("Fetching %s …", sym)
        try:
            bars = fetch_pair(sym)
        except Exception as exc:
            logger.error("Skipping %s: %s", sym, exc)
            continue
        logger.info("%s: %d daily bars (%s → %s)",
                    sym, len(bars), bars["timestamp"].iloc[0], bars["timestamp"].iloc[-1])

        results = sweep_pair(sym, bars)
        clean_sym = sym.replace("=X", "")
        out_path = out_dir / f"forex_sweep_{clean_sym}.csv"
        results.to_csv(out_path, index=False)
        logger.info("Wrote %s (%d configs)", out_path, len(results))

        # FTMO-safe filter: max_dd < 0.07 (7% — leaves margin under FTMO 10%).
        safe = results[results["max_dd"] < 0.07].copy()
        if len(safe) == 0:
            logger.warning("%s: NO configs passed the FTMO-safe filter (max_dd < 7%%)", sym)
            continue

        top = safe.sort_values("sharpe", ascending=False).head(5)
        logger.info("Top 5 configs for %s (max_dd < 7%%):", clean_sym)
        for _, row in top.iterrows():
            logger.info(
                "  fast=%d slow=%d atr=%.1fx size=%.0f%% → "
                "CAGR=%.2f%% Sharpe=%.2f DD=%.2f%% trades=%d",
                row["fast"], row["slow"], row["atr_mult"], row["size_pct"] * 100,
                row["cagr"] * 100, row["sharpe"], row["max_dd"] * 100, row["n_trades"],
            )
        # Capture best for cross-pair summary.
        best = top.iloc[0].to_dict()
        best["symbol"] = clean_sym
        summary_rows.append(best)

    # Cross-pair summary.
    if summary_rows:
        summary = pd.DataFrame(summary_rows)
        summary = summary.sort_values("sharpe", ascending=False)
        logger.info("=" * 60)
        logger.info("CROSS-PAIR SUMMARY (best config per pair, Sharpe desc):")
        for _, row in summary.iterrows():
            logger.info(
                "  %-8s fast=%d slow=%d atr=%.1fx size=%.0f%% → "
                "CAGR=%.2f%% Sharpe=%.2f DD=%.2f%% trades=%d",
                row["symbol"], row["fast"], row["slow"], row["atr_mult"],
                row["size_pct"] * 100, row["cagr"] * 100, row["sharpe"],
                row["max_dd"] * 100, row["n_trades"],
            )
        summary.to_csv(out_dir / "forex_sweep_summary.csv", index=False)
        logger.info("Summary written to %s", out_dir / "forex_sweep_summary.csv")


if __name__ == "__main__":
    main()
