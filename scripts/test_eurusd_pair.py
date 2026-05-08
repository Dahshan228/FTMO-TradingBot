"""EURUSD third-pair evaluation for the forex bot.

Tests whether adding EURUSD as a 3rd forex pair (alongside GBPJPY and
USDJPY) improves combined portfolio Sharpe and live income at $100K.

Background: GBPUSD was removed 2026-05-05 because its contribution
across 16 years was essentially flat. EURUSD has a structurally
different macro driver (Fed/ECB policy spread, not Brexit politics),
so it might behave differently.

Sweeps EURUSD over multiple MA windows and sizes, then runs a 3-pair
combined-portfolio backtest with proper FTMO swap modeling. Compares
2-pair (current) vs 3-pair (proposed) on income, Sharpe, max DD, and
per-year contribution including the canonical 2022 hedge year.

Run: python -m scripts.test_eurusd_pair
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import yfinance as yf

from src.strategies.btc_trend import backtest_btc_trend, golden_cross_signals

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

INITIAL_EQUITY = 100_000.0
LIVE_DEGRADATION = 0.60
TRADER_SPLIT = 0.80
START_YEAR = 2015

FOREX_COSTS = {"cost_round_trip_bps": 2.0, "slippage_bps_per_side": 0.5}

# FTMO long-side swap rates (% of position notional per day).
# EURUSD long is slightly negative because USD short rate >= EUR short rate
# across most of the 2015-2026 window (post-2022 Fed hikes especially).
# JPY pairs carry positive because both GBP and USD short rates exceed JPY.
SWAP_DAILY_LONG = {
    "EURUSD=X": -0.00005,   # -0.005%/day small cost on longs
    "GBPJPY=X": +0.00005,   # +0.005%/day positive carry
    "USDJPY=X": +0.00005,   # +0.005%/day positive carry
}
WEDNESDAY_MULTIPLIER = 1.4  # = (4*1 + 1*3) / 5 averages Wed triple-swap

EXISTING_PAIRS = [
    {"symbol": "GBPJPY=X", "name": "GBPJPY", "fast": 5, "slow": 20, "atr_mult": 2.0},
    {"symbol": "USDJPY=X", "name": "USDJPY", "fast": 5, "slow": 20, "atr_mult": 2.0},
]

# EURUSD parameter grid — test fast through slow trend variants.
EURUSD_CONFIGS = [
    {"fast": 5,  "slow": 20,  "atr_mult": 2.0, "label": "5/20"},
    {"fast": 10, "slow": 30,  "atr_mult": 2.0, "label": "10/30"},
    {"fast": 20, "slow": 50,  "atr_mult": 2.0, "label": "20/50"},
    {"fast": 30, "slow": 100, "atr_mult": 2.0, "label": "30/100"},
]
EURUSD_SIZES = [0.05, 0.10]


def fetch(symbol: str, start: str = "2010-01-01") -> pd.DataFrame:
    df = yf.Ticker(symbol).history(start=start, interval="1d", auto_adjust=False)
    df = df.reset_index()
    df.columns = [str(c).lower() for c in df.columns]
    if "date" in df.columns:
        df = df.rename(columns={"date": "timestamp"})
    elif "datetime" in df.columns:
        df = df.rename(columns={"datetime": "timestamp"})
    df["timestamp"] = pd.to_datetime(df["timestamp"]).dt.tz_localize(None)
    return df[["timestamp", "open", "high", "low", "close"]].dropna().reset_index(drop=True)


def backtest_pair_with_swap(
    bars: pd.DataFrame, symbol: str,
    fast: int, slow: int, atr_mult: float, size: float,
    start_year: int = START_YEAR,
) -> dict:
    """Run trend backtest then add per-position-day swap drag/credit.

    Mirrors scripts/forex_deep.py's pattern. Returns daily return series
    (with swap baked in) plus standard CAGR/Sharpe/DD aggregates and a
    per-trade-derived swap_pnl line item.
    """
    r = backtest_btc_trend(
        bars, position_size_pct=size,
        fast_window=fast, slow_window=slow, atr_stop_mult=atr_mult,
        cost_round_trip_bps=FOREX_COSTS["cost_round_trip_bps"],
        slippage_bps_per_side=FOREX_COSTS["slippage_bps_per_side"],
    )
    eq = np.asarray(r["equity_curve"], dtype=float)
    if len(eq) < 2:
        return {"cagr_no_swap": 0, "cagr_with_swap": 0, "sharpe": 0,
                "max_dd": 0, "n_trades": 0, "swap_pnl": 0, "rets": pd.Series(dtype=float),
                "wins": 0, "n_trades_pos": 0, "worst_year": 0, "worst_year_idx": 0}

    rets = pd.Series(np.diff(eq) / eq[:-1],
                     index=pd.DatetimeIndex(bars["timestamp"])[: len(eq) - 1])

    # Use signal as proxy for in-position days — same approach as forex_deep
    # since btc_trend doesn't expose an in-position mask directly.
    sig = golden_cross_signals(bars, fast, slow).fillna(0).astype(int).values[: len(rets)]
    swap_per_day = SWAP_DAILY_LONG.get(symbol, 0) * WEDNESDAY_MULTIPLIER
    swap_adjustment = pd.Series(sig * swap_per_day * size, index=rets.index)
    rets_with_swap = rets + swap_adjustment

    # Window to start_year for comparability with forex_redeploy_backtest.
    rets_with_swap = rets_with_swap[rets_with_swap.index.year >= start_year]
    rets = rets[rets.index.year >= start_year]
    swap_adjustment = swap_adjustment[swap_adjustment.index.year >= start_year]

    if len(rets_with_swap) < 2:
        return {"cagr_no_swap": 0, "cagr_with_swap": 0, "sharpe": 0,
                "max_dd": 0, "n_trades": 0, "swap_pnl": 0, "rets": pd.Series(dtype=float),
                "wins": 0, "n_trades_pos": 0, "worst_year": 0, "worst_year_idx": 0}

    n_years = len(rets_with_swap) / 252
    eq_no_swap = (1 + rets).cumprod()
    eq_with_swap = (1 + rets_with_swap).cumprod()
    cagr_no = float(eq_no_swap.iloc[-1]) ** (1 / max(n_years, 1e-9)) - 1
    cagr_with = float(eq_with_swap.iloc[-1]) ** (1 / max(n_years, 1e-9)) - 1
    sharpe = (rets_with_swap.mean() / rets_with_swap.std() * np.sqrt(252)
              if rets_with_swap.std() > 0 else 0)
    peak = eq_with_swap.cummax()
    max_dd = float(((peak - eq_with_swap) / peak).max())

    # Per-year worst stat for the standalone sweep.
    yearly = rets_with_swap.groupby(rets_with_swap.index.year).apply(lambda s: (1 + s).prod() - 1)
    worst_year = float(yearly.min()) if len(yearly) else 0.0
    worst_year_idx = int(yearly.idxmin()) if len(yearly) else 0

    # Approx trade count and win rate from filtered trades list.
    trades = [t for t in r.get("trades", [])
              if int(bars.iloc[t["entry_idx"]]["timestamp"].year) >= start_year]
    n_trades = len(trades)
    wins = sum(1 for t in trades if t["pnl_pct"] > 0)

    return {
        "cagr_no_swap": cagr_no,
        "cagr_with_swap": cagr_with,
        "sharpe": float(sharpe),
        "max_dd": max_dd,
        "n_trades": n_trades,
        "swap_pnl_pct": float(swap_adjustment.sum()) * 100,
        "rets": rets_with_swap,
        "wins": wins,
        "win_rate": (wins / n_trades) if n_trades else 0.0,
        "worst_year": worst_year,
        "worst_year_idx": worst_year_idx,
    }


def sweep_eurusd(bars: pd.DataFrame) -> list[dict]:
    """Run the EURUSD parameter sweep. Returns a list of per-config result dicts."""
    rows = []
    for size in EURUSD_SIZES:
        for cfg in EURUSD_CONFIGS:
            r = backtest_pair_with_swap(
                bars, "EURUSD=X",
                cfg["fast"], cfg["slow"], cfg["atr_mult"], size,
            )
            rows.append({
                "size": size,
                "label": cfg["label"],
                "fast": cfg["fast"],
                "slow": cfg["slow"],
                "n_trades": r["n_trades"],
                "win_rate": r["win_rate"],
                "cagr": r["cagr_with_swap"],
                "sharpe": r["sharpe"],
                "max_dd": r["max_dd"],
                "swap_pnl_pct": r["swap_pnl_pct"],
                "worst_year": r["worst_year"],
                "worst_year_idx": r["worst_year_idx"],
                "result": r,
            })
    return rows


def print_sweep(rows: list[dict]) -> None:
    print("\n" + "=" * 130)
    print("STANDALONE EURUSD SWEEP (2015-2026, with FTMO swap)")
    print("=" * 130)
    print(f"  {'Size':>5} {'Cfg':>8} | {'Trades':>6} {'WinR':>6} | {'CAGR':>8} {'Sharpe':>7} {'MaxDD':>7} {'SwapPnL':>8} {'WorstYr':>13} {'$/yr_live':>10}")
    print(f"  {'-'*5} {'-'*8} | {'-'*6} {'-'*6} | {'-'*8} {'-'*7} {'-'*7} {'-'*8} {'-'*13} {'-'*10}")
    for r in rows:
        annual_d = r["cagr"] * INITIAL_EQUITY * LIVE_DEGRADATION * TRADER_SPLIT
        worst_str = f"{r['worst_year']*100:+5.2f}% ({r['worst_year_idx']})"
        print(f"  {r['size']*100:>4.0f}% {r['label']:>8} | {r['n_trades']:>6d} {r['win_rate']*100:>5.1f}% | "
              f"{r['cagr']*100:>+6.2f}% {r['sharpe']:>7.2f} {r['max_dd']*100:>6.2f}% "
              f"{r['swap_pnl_pct']:>+7.2f}% {worst_str:>13} ${annual_d:>8,.0f}")


def combine_pair_returns(pair_results: dict[str, dict]) -> pd.DataFrame:
    """Align daily returns across pairs and produce a combined DataFrame.

    Returns df with columns per pair plus 'combined' = sum across pairs.
    """
    idx = sorted(set().union(*[r["rets"].index for r in pair_results.values()]))
    df = pd.DataFrame({k: r["rets"].reindex(idx).fillna(0.0) for k, r in pair_results.items()})
    df["combined"] = df.sum(axis=1)
    df["year"] = pd.DatetimeIndex(df.index).year
    return df


def portfolio_stats(combined: pd.Series) -> dict:
    n_years = len(combined) / 252
    eq = (1 + combined).cumprod()
    cagr = float(eq.iloc[-1]) ** (1 / max(n_years, 1e-9)) - 1
    sharpe = (combined.mean() / combined.std() * np.sqrt(252)) if combined.std() > 0 else 0.0
    peak = eq.cummax()
    max_dd = float(((peak - eq) / peak).max())
    return {"cagr": cagr, "sharpe": float(sharpe), "max_dd": max_dd, "eq_final": float(eq.iloc[-1])}


def run_combined(eurusd_size: float, eurusd_cfg: dict, eurusd_bars: pd.DataFrame,
                 jpy_size: float = 0.10) -> dict:
    """Backtest 2-pair (current) and 3-pair (with EURUSD) combined forex portfolios."""
    pair_results = {}
    for cfg in EXISTING_PAIRS:
        bars = fetch(cfg["symbol"])
        r = backtest_pair_with_swap(bars, cfg["symbol"],
                                     cfg["fast"], cfg["slow"], cfg["atr_mult"], jpy_size)
        pair_results[cfg["name"]] = r

    eurusd_r = backtest_pair_with_swap(
        eurusd_bars, "EURUSD=X",
        eurusd_cfg["fast"], eurusd_cfg["slow"], eurusd_cfg["atr_mult"], eurusd_size,
    )

    df_2pair = combine_pair_returns(pair_results)
    stats_2pair = portfolio_stats(df_2pair["combined"])

    pair_results_3 = dict(pair_results)
    pair_results_3["EURUSD"] = eurusd_r
    df_3pair = combine_pair_returns(pair_results_3)
    stats_3pair = portfolio_stats(df_3pair["combined"])

    return {
        "df_2pair": df_2pair,
        "df_3pair": df_3pair,
        "stats_2pair": stats_2pair,
        "stats_3pair": stats_3pair,
        "eurusd_r": eurusd_r,
        "pair_results_3": pair_results_3,
    }


def per_year_table(df_3pair: pd.DataFrame) -> pd.DataFrame:
    """Build per-year contribution table for the 3-pair portfolio."""
    rows = []
    pair_cols = [c for c in df_3pair.columns if c not in ("combined", "year")]
    for year, g in df_3pair.groupby("year"):
        row = {"year": int(year)}
        for col in pair_cols:
            row[col] = (1 + g[col]).prod() - 1
        row["combined"] = (1 + g["combined"]).prod() - 1
        rows.append(row)
    return pd.DataFrame(rows).set_index("year")


def main() -> None:
    logger.info("Fetching EURUSD daily bars 2010-2026...")
    eurusd_bars = fetch("EURUSD=X")
    logger.info(f"Fetched {len(eurusd_bars)} bars; first {eurusd_bars['timestamp'].min()}, "
                f"last {eurusd_bars['timestamp'].max()}")

    sweep_rows = sweep_eurusd(eurusd_bars)
    print_sweep(sweep_rows)

    # Pick best config by Sharpe (tiebreak on CAGR), conditional on n_trades >= 5
    # to filter out configs that barely traded.
    valid = [r for r in sweep_rows if r["n_trades"] >= 5]
    if not valid:
        valid = sweep_rows
    best = max(valid, key=lambda r: (r["sharpe"], r["cagr"]))
    print(f"\nBest standalone EURUSD: {best['label']} @ {best['size']*100:.0f}% "
          f"(Sharpe {best['sharpe']:.2f}, CAGR {best['cagr']*100:+.2f}%, "
          f"${best['cagr']*INITIAL_EQUITY*LIVE_DEGRADATION*TRADER_SPLIT:,.0f}/yr live)")

    print("\n" + "=" * 130)
    print("COMBINED PORTFOLIO: 2-PAIR (current GBPJPY+USDJPY @ 10%) vs 3-PAIR (+EURUSD)")
    print("=" * 130)

    eurusd_cfg = {"fast": best["fast"], "slow": best["slow"], "atr_mult": 2.0}

    # Test EURUSD addition at both 5% and 10% sizing.
    for eurusd_size in [0.05, 0.10]:
        print(f"\n--- EURUSD added at {eurusd_size*100:.0f}% sizing "
              f"(combined exposure: 30% equity + 15% BTC + {(2*0.10 + eurusd_size)*100:.0f}% forex "
              f"= {(0.30 + 0.15 + 2*0.10 + eurusd_size)*100:.0f}%) ---")

        out = run_combined(eurusd_size, eurusd_cfg, eurusd_bars, jpy_size=0.10)
        s2 = out["stats_2pair"]
        s3 = out["stats_3pair"]

        annual_2 = s2["cagr"] * INITIAL_EQUITY * LIVE_DEGRADATION * TRADER_SPLIT
        annual_3 = s3["cagr"] * INITIAL_EQUITY * LIVE_DEGRADATION * TRADER_SPLIT
        lift = annual_3 - annual_2

        print(f"  {'Metric':<18}  {'2-pair':>14}  {'3-pair':>14}  {'Delta':>14}")
        print(f"  {'-'*18}  {'-'*14}  {'-'*14}  {'-'*14}")
        print(f"  {'CAGR (gross)':<18}  {s2['cagr']*100:>+13.3f}%  {s3['cagr']*100:>+13.3f}%  "
              f"{(s3['cagr']-s2['cagr'])*100:>+13.3f}%")
        print(f"  {'Sharpe':<18}  {s2['sharpe']:>14.3f}  {s3['sharpe']:>14.3f}  "
              f"{s3['sharpe']-s2['sharpe']:>+14.3f}")
        print(f"  {'Max DD':<18}  {s2['max_dd']*100:>13.2f}%  {s3['max_dd']*100:>13.2f}%  "
              f"{(s3['max_dd']-s2['max_dd'])*100:>+13.2f}%")
        print(f"  {'$/yr live (80%)':<18}  ${annual_2:>13,.0f}  ${annual_3:>13,.0f}  "
              f"${lift:>+13,.0f}")

        # Per-year contribution table.
        yt = per_year_table(out["df_3pair"])
        print(f"\n  Per-year contribution (gross %), EURUSD column shows its standalone yr return:")
        print(f"  {'Year':>4} | {'GBPJPY':>8} {'USDJPY':>8} {'EURUSD':>8} | {'3-pair':>8} | "
              f"{'2-pair':>8} | {'EUR_lift':>8}")
        print(f"  {'-'*4} | {'-'*8} {'-'*8} {'-'*8} | {'-'*8} | {'-'*8} | {'-'*8}")
        df2 = out["df_2pair"]
        helped = 0
        hurt = 0
        eur_2022 = None
        for year, row in yt.iterrows():
            two_pair_yr = (1 + df2[df2["year"] == year]["combined"]).prod() - 1
            eur_lift = row["combined"] - two_pair_yr
            if row.get("EURUSD", 0) > 0:
                helped += 1
            elif row.get("EURUSD", 0) < 0:
                hurt += 1
            if int(year) == 2022:
                eur_2022 = row.get("EURUSD", 0)
            print(f"  {int(year):>4} | {row.get('GBPJPY', 0)*100:>+7.2f}% "
                  f"{row.get('USDJPY', 0)*100:>+7.2f}% {row.get('EURUSD', 0)*100:>+7.2f}% | "
                  f"{row['combined']*100:>+7.2f}% | {two_pair_yr*100:>+7.2f}% | {eur_lift*100:>+7.2f}%")

        print(f"\n  EURUSD helped (positive year): {helped} years")
        print(f"  EURUSD hurt   (negative year): {hurt} years")
        if eur_2022 is not None:
            print(f"  2022 hedge year — EURUSD contribution: {eur_2022*100:+.2f}% "
                  f"({'HELPED' if eur_2022 > 0 else 'HURT'} hedge)")

    # Combined-exposure cap sanity check.
    print("\n" + "=" * 130)
    print("EXPOSURE CAP CHECK (current cap: 75%)")
    print("=" * 130)
    print("  3-pair @ 10% each: 30% equity + 15% BTC + 30% forex = 75%   AT THE CAP — no headroom")
    print("  3-pair @ 5% EUR  : 30% equity + 15% BTC + 25% forex = 70%   5% headroom")
    print("  2-pair @ 10% (current): 30% equity + 15% BTC + 20% forex = 65%   10% headroom (current)")


if __name__ == "__main__":
    main()
