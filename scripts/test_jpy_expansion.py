"""JPY-carry expansion test: AUDJPY, NZDJPY, CHFJPY.

Hypothesis: JPY-cross pairs share the carry mechanism that makes GBPJPY
and USDJPY profitable. AUDJPY/NZDJPY add commodity-currency carry beta;
CHFJPY adds safe-haven cross beta. Different base currencies provide
diversification within the JPY-carry sleeve.

Tests:
1. Per-pair config sweep for each candidate pair
2. Best config per pair with proper FTMO swap modeling
3. Combined-portfolio impact: 2-pair (current GBPJPY/USDJPY baseline) vs
   adding 1, 2, or 3 of the new pairs
4. Per-pair correlation with existing JPY pairs
5. 2022 hedge-year contribution per pair (the year forex saved the books)

FTMO swap rates (long side, % of position notional / day):
  - AUDJPY long: ~+0.006%/day (RBA > BoJ; commodity carry)
  - NZDJPY long: ~+0.007%/day (RBNZ > BoJ; highest G10 carry)
  - CHFJPY long: ~+0.002%/day (SNB neutral, BoJ ultra-loose)
  - GBPJPY long: ~+0.005%/day (existing reference)
  - USDJPY long: ~+0.005%/day (existing reference)

Wednesday triple swap = effective 1.4x average daily.

Run: python -m scripts.test_jpy_expansion
"""
from __future__ import annotations

import logging
from itertools import product

import numpy as np
import pandas as pd
import yfinance as yf

from src.strategies.btc_trend import backtest_btc_trend, golden_cross_signals

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

INITIAL_EQUITY = 100_000.0
LIVE_DEGRADATION = 0.60
TRADER_SPLIT = 0.80

# Production cost model — forex spreads tighter than equity.
FOREX_COSTS = {"cost_round_trip_bps": 2.0, "slippage_bps_per_side": 0.5}

# FTMO swap rates per pair, long side (% of position notional per day).
SWAP_DAILY_LONG = {
    # Existing baseline pairs
    "GBPJPY=X": +0.00005,   # +0.005%/day positive carry
    "USDJPY=X": +0.00005,   # +0.005%/day positive carry
    # Candidate new pairs
    "AUDJPY=X": +0.00006,   # +0.006%/day RBA > BoJ
    "NZDJPY=X": +0.00007,   # +0.007%/day highest G10 carry
    "CHFJPY=X": +0.00002,   # +0.002%/day modest, SNB ~ BoJ
}
WEDNESDAY_MULTIPLIER = 1.4

# Sweep grid — fast/slow MA pairs, ATR multiples, sizing.
MA_CONFIGS = [(5, 20), (5, 30), (10, 30), (20, 50)]
ATR_MULTS = [2.0, 3.0]
SIZES = [0.05, 0.10]

# History window: 2015-01-01 onwards (≈11 years to 2026).
HISTORY_START = "2015-01-01"

# Existing production pairs for combined-portfolio comparison.
BASELINE_PAIRS = [
    {"symbol": "GBPJPY=X", "name": "GBPJPY", "fast": 5, "slow": 20,
     "atr_mult": 2.0, "size": 0.10},
    {"symbol": "USDJPY=X", "name": "USDJPY", "fast": 5, "slow": 20,
     "atr_mult": 2.0, "size": 0.10},
]

CANDIDATE_PAIRS = [
    {"symbol": "AUDJPY=X", "name": "AUDJPY"},
    {"symbol": "NZDJPY=X", "name": "NZDJPY"},
    {"symbol": "CHFJPY=X", "name": "CHFJPY"},
]


def fetch(symbol: str, start: str = HISTORY_START) -> pd.DataFrame:
    df = yf.Ticker(symbol).history(start=start, interval="1d", auto_adjust=False)
    df = df.reset_index()
    df.columns = [str(c).lower() for c in df.columns]
    if "date" in df.columns:
        df = df.rename(columns={"date": "timestamp"})
    df["timestamp"] = pd.to_datetime(df["timestamp"]).dt.tz_localize(None)
    return df[["timestamp", "open", "high", "low", "close"]].dropna().reset_index(drop=True)


def backtest_pair_with_swap(
    bars: pd.DataFrame, symbol: str,
    fast: int, slow: int, atr_mult: float, size: float,
) -> dict:
    """Run trend backtest then layer in FTMO swap on every in-position day."""
    r = backtest_btc_trend(
        bars, position_size_pct=size,
        fast_window=fast, slow_window=slow, atr_stop_mult=atr_mult,
        cost_round_trip_bps=FOREX_COSTS["cost_round_trip_bps"],
        slippage_bps_per_side=FOREX_COSTS["slippage_bps_per_side"],
    )
    eq = np.asarray(r["equity_curve"], dtype=float)
    if len(eq) < 2:
        return {"cagr_no_swap": 0.0, "cagr_with_swap": 0.0, "sharpe": 0.0,
                "max_dd": 0.0, "n_trades": 0, "swap_pnl": 0.0,
                "win_rate": 0.0, "rets": pd.Series(dtype=float),
                "trades_per_yr": 0.0}

    rets = pd.Series(np.diff(eq) / eq[:-1],
                     index=pd.DatetimeIndex(bars["timestamp"])[: len(eq) - 1])

    sig = golden_cross_signals(bars, fast, slow).fillna(0).astype(int).values[: len(rets)]
    swap_per_day = SWAP_DAILY_LONG.get(symbol, 0) * WEDNESDAY_MULTIPLIER
    swap_adjustment = pd.Series(sig * swap_per_day * size, index=rets.index)
    rets_with_swap = rets + swap_adjustment

    n_years = len(rets) / 252
    eq_no_swap = (1 + rets).cumprod()
    eq_with_swap = (1 + rets_with_swap).cumprod()
    cagr_no = float(eq_no_swap.iloc[-1]) ** (1 / max(n_years, 1e-9)) - 1
    cagr_with = float(eq_with_swap.iloc[-1]) ** (1 / max(n_years, 1e-9)) - 1
    sharpe = (rets_with_swap.mean() / rets_with_swap.std() * np.sqrt(252)
              if rets_with_swap.std() > 0 else 0.0)
    peak = eq_with_swap.cummax()
    max_dd = float(((peak - eq_with_swap) / peak).max())
    wins = sum(1 for t in r["trades"] if t["pnl_pct"] > 0)
    win_rate = wins / max(r["n_trades"], 1)

    return {
        "n_trades": r["n_trades"],
        "trades_per_yr": r["n_trades"] / max(n_years, 1),
        "cagr_no_swap": cagr_no,
        "cagr_with_swap": cagr_with,
        "swap_pnl": float(swap_adjustment.sum()) * 100,
        "sharpe": sharpe,
        "max_dd": max_dd,
        "win_rate": win_rate,
        "rets": rets_with_swap,
    }


def sweep_pair(symbol: str, name: str) -> tuple[dict, list[dict]]:
    """Sweep all configs for one pair. Returns (best_by_sharpe, all_results)."""
    bars = fetch(symbol)
    if bars.empty:
        logger.warning("No data for %s", symbol)
        return {}, []

    results = []
    for (fast, slow), atr_mult, size in product(MA_CONFIGS, ATR_MULTS, SIZES):
        if fast >= slow:
            continue
        r = backtest_pair_with_swap(bars, symbol, fast, slow, atr_mult, size)
        results.append({
            "pair": name,
            "config": f"{fast}/{slow}/{atr_mult:.0f}x@{int(size*100)}%",
            "fast": fast, "slow": slow, "atr_mult": atr_mult, "size": size,
            "n_trades": r["n_trades"],
            "trades_per_yr": r["trades_per_yr"],
            "cagr_no_swap": r["cagr_no_swap"],
            "cagr_with_swap": r["cagr_with_swap"],
            "sharpe": r["sharpe"],
            "max_dd": r["max_dd"],
            "win_rate": r["win_rate"],
            "annual_$": r["cagr_with_swap"] * INITIAL_EQUITY * LIVE_DEGRADATION * TRADER_SPLIT,
        })

    # Pick best by Sharpe with at least 5 trades over the window — tiny-sample
    # Sharpes are unreliable. With fast configs we should easily clear this.
    valid = [r for r in results if r["n_trades"] >= 5]
    if not valid:
        valid = results
    best = max(valid, key=lambda r: r["sharpe"])
    return best, results


def hedge_2022_contribution(symbol: str, name: str, best: dict) -> float:
    """Re-run best config and return 2022 calendar-year return %.

    2022 was the equity-bot hedge year — forex carried the books while
    SPY drew down. Pairs that didn't contribute meaningfully in 2022 add
    little hedging value even if their full-history numbers look good.
    """
    bars = fetch(symbol)
    r = backtest_pair_with_swap(bars, symbol, best["fast"], best["slow"],
                                best["atr_mult"], best["size"])
    rets = r["rets"]
    if rets.empty:
        return 0.0
    rets_2022 = rets[pd.DatetimeIndex(rets.index).year == 2022]
    if rets_2022.empty:
        return 0.0
    return float((1 + rets_2022).prod() - 1)


def combined_portfolio(pair_specs: list[dict]) -> dict:
    """Run combined daily-return-sum portfolio of arbitrary pair list."""
    pair_rets = {}
    for cfg in pair_specs:
        bars = fetch(cfg["symbol"])
        r = backtest_pair_with_swap(bars, cfg["symbol"], cfg["fast"], cfg["slow"],
                                     cfg["atr_mult"], cfg["size"])
        pair_rets[cfg["name"]] = r["rets"]

    if not pair_rets:
        return {}
    idx = sorted(set().union(*[r.index for r in pair_rets.values()]))
    df = pd.DataFrame({k: r.reindex(idx).fillna(0) for k, r in pair_rets.items()})
    combined = df.sum(axis=1)
    eq = (1 + combined).cumprod()
    n_years = len(combined) / 252
    cagr = float(eq.iloc[-1]) ** (1 / max(n_years, 1e-9)) - 1
    sharpe = (combined.mean() / combined.std() * np.sqrt(252)
              if combined.std() > 0 else 0.0)
    peak = eq.cummax()
    max_dd = float(((peak - eq) / peak).max())
    annual_d = cagr * INITIAL_EQUITY * LIVE_DEGRADATION * TRADER_SPLIT

    # 2022 hedge year for the combined portfolio
    rets_2022 = combined[pd.DatetimeIndex(combined.index).year == 2022]
    ret_2022 = float((1 + rets_2022).prod() - 1) if not rets_2022.empty else 0.0
    hedge_d_2022 = ret_2022 * INITIAL_EQUITY * LIVE_DEGRADATION * TRADER_SPLIT

    return {
        "cagr": cagr, "sharpe": sharpe, "max_dd": max_dd,
        "annual_$": annual_d, "ret_2022": ret_2022,
        "hedge_$_2022": hedge_d_2022, "df": df, "combined": combined,
    }


def test_1_per_pair_sweep():
    print("\n" + "=" * 110)
    print("TEST 1: PER-PAIR CONFIG SWEEP — AUDJPY / NZDJPY / CHFJPY")
    print(f"  Window: {HISTORY_START} -> 2026 | MA grid: {MA_CONFIGS} | "
          f"ATR: {ATR_MULTS} | Size: {SIZES}")
    print("=" * 110)

    bests = {}
    for cand in CANDIDATE_PAIRS:
        print(f"\n--- {cand['name']} ---")
        best, all_r = sweep_pair(cand["symbol"], cand["name"])
        if not best:
            print("  no data")
            continue
        bests[cand["name"]] = {**best, "symbol": cand["symbol"]}

        # Print top 5 by Sharpe
        ranked = sorted([r for r in all_r if r["n_trades"] >= 5],
                        key=lambda r: r["sharpe"], reverse=True)
        print(f"  Top 5 configs by Sharpe (>=5 trades):")
        print(f"  {'config':<18} {'n_tr':>5} {'tpy':>5} {'cagr_w_swap':>13} "
              f"{'sharpe':>7} {'max_dd':>7} {'wr':>6} {'$/yr':>10}")
        for r in ranked[:5]:
            print(f"  {r['config']:<18} {r['n_trades']:>5d} {r['trades_per_yr']:>5.1f} "
                  f"{r['cagr_with_swap']*100:>+12.3f}% {r['sharpe']:>7.2f} "
                  f"{r['max_dd']*100:>6.2f}% {r['win_rate']*100:>5.1f}% "
                  f"${r['annual_$']:>9,.0f}")
        print(f"\n  BEST: {best['config']}  Sharpe {best['sharpe']:.2f}  "
              f"CAGR {best['cagr_with_swap']*100:+.3f}%  DD {best['max_dd']*100:.2f}%  "
              f"trades {best['n_trades']} ({best['trades_per_yr']:.1f}/yr)  "
              f"WR {best['win_rate']*100:.1f}%  ${best['annual_$']:,.0f}/yr live")
    return bests


def test_2_hedge_2022(bests: dict):
    print("\n" + "=" * 110)
    print("TEST 2: 2022 HEDGE-YEAR CONTRIBUTION (best config per pair)")
    print(f"  Reference (existing prod): GBPJPY +0.7% in 2022, USDJPY +9.3% (5/20/2x@10%)")
    print("=" * 110)

    rows = []
    for name, b in bests.items():
        ret = hedge_2022_contribution(b["symbol"], name, b)
        # Live degradation/split applied for fair comparison vs the live-$ table
        live_dollars = ret * INITIAL_EQUITY * LIVE_DEGRADATION * TRADER_SPLIT
        rows.append({"pair": name, "config": b["config"],
                     "2022_ret": f"{ret*100:+.2f}%",
                     "2022_$_live": f"${live_dollars:+,.0f}"})
    print(pd.DataFrame(rows).to_string(index=False))


def test_3_correlations(bests: dict):
    print("\n" + "=" * 110)
    print("TEST 3: PER-PAIR DAILY-RETURN CORRELATION (best config each)")
    print(f"  All 5 pairs (existing 2 + 3 candidates) — diversification check")
    print("=" * 110)

    all_specs = list(BASELINE_PAIRS)
    for name, b in bests.items():
        all_specs.append({"symbol": b["symbol"], "name": name,
                          "fast": b["fast"], "slow": b["slow"],
                          "atr_mult": b["atr_mult"], "size": b["size"]})

    pair_rets = {}
    for cfg in all_specs:
        bars = fetch(cfg["symbol"])
        r = backtest_pair_with_swap(bars, cfg["symbol"], cfg["fast"], cfg["slow"],
                                     cfg["atr_mult"], cfg["size"])
        pair_rets[cfg["name"]] = r["rets"]
    idx = sorted(set().union(*[r.index for r in pair_rets.values()]))
    df = pd.DataFrame({k: r.reindex(idx).fillna(0) for k, r in pair_rets.items()})
    print("\n" + df.corr().round(2).to_string())
    return df


def test_4_combined_portfolio(bests: dict):
    print("\n" + "=" * 110)
    print("TEST 4: COMBINED PORTFOLIO IMPACT")
    print("  Compare 2-pair baseline (current prod) vs adding 1/2/3 candidate(s)")
    print("=" * 110)

    # Sort candidates by their best-config Sharpe so "add 1" picks the strongest
    ranked_candidates = sorted(bests.items(), key=lambda kv: kv[1]["sharpe"],
                                reverse=True)

    scenarios = []

    # Baseline 2-pair
    scenarios.append(("2-pair baseline (GBPJPY+USDJPY)", BASELINE_PAIRS))

    # Add best 1
    if ranked_candidates:
        best_one = ranked_candidates[0]
        spec = [{"symbol": best_one[1]["symbol"], "name": best_one[0],
                 "fast": best_one[1]["fast"], "slow": best_one[1]["slow"],
                 "atr_mult": best_one[1]["atr_mult"],
                 "size": best_one[1]["size"]}]
        scenarios.append((f"3-pair (+ {best_one[0]} @ {best_one[1]['size']*100:.0f}%)",
                          BASELINE_PAIRS + spec))

    # Add best 2
    if len(ranked_candidates) >= 2:
        specs = []
        names = []
        for nm, b in ranked_candidates[:2]:
            specs.append({"symbol": b["symbol"], "name": nm,
                          "fast": b["fast"], "slow": b["slow"],
                          "atr_mult": b["atr_mult"], "size": b["size"]})
            names.append(nm)
        scenarios.append((f"4-pair (+ {'+'.join(names)})",
                          BASELINE_PAIRS + specs))

    # Add all 3
    if len(ranked_candidates) == 3:
        specs = []
        names = []
        for nm, b in ranked_candidates:
            specs.append({"symbol": b["symbol"], "name": nm,
                          "fast": b["fast"], "slow": b["slow"],
                          "atr_mult": b["atr_mult"], "size": b["size"]})
            names.append(nm)
        scenarios.append((f"5-pair (+ {'+'.join(names)})",
                          BASELINE_PAIRS + specs))

    # Reduced-size variant: add 3 at 5% each (under-cap option)
    if len(ranked_candidates) == 3:
        specs = []
        names = []
        for nm, b in ranked_candidates:
            specs.append({"symbol": b["symbol"], "name": nm,
                          "fast": b["fast"], "slow": b["slow"],
                          "atr_mult": b["atr_mult"], "size": 0.05})
            names.append(nm)
        scenarios.append((f"5-pair @ 5% new ({'+'.join(names)})",
                          BASELINE_PAIRS + specs))

    print(f"\n  {'scenario':<55} {'CAGR':>7} {'Sharpe':>7} {'MaxDD':>7} "
          f"{'$/yr live':>11} {'2022 hedge $':>13}")
    print("  " + "-" * 105)
    rows = []
    for label, specs in scenarios:
        forex_size = sum(s["size"] for s in specs)
        combined_exposure = 0.30 + 0.15 + forex_size  # equity + BTC + forex
        r = combined_portfolio(specs)
        if not r:
            continue
        rows.append({"label": label, "specs": specs, "result": r,
                     "exposure": combined_exposure})
        print(f"  {label:<55} {r['cagr']*100:>+6.2f}% {r['sharpe']:>7.2f} "
              f"{r['max_dd']*100:>6.2f}% ${r['annual_$']:>10,.0f} "
              f"${r['hedge_$_2022']:>+12,.0f}  exp={combined_exposure*100:.0f}%")

    return rows


def test_5_beats_usdjpy(bests: dict):
    print("\n" + "=" * 110)
    print("TEST 5: DOES ANY CANDIDATE BEAT USDJPY STANDALONE?")
    print(f"  USDJPY is the strongest existing pair — bar to clear for slot priority")
    print("=" * 110)

    bars = fetch("USDJPY=X")
    r = backtest_pair_with_swap(bars, "USDJPY=X", 5, 20, 2.0, 0.10)
    annual_d = r["cagr_with_swap"] * INITIAL_EQUITY * LIVE_DEGRADATION * TRADER_SPLIT
    print(f"\n  USDJPY (5/20/2x@10%): Sharpe {r['sharpe']:.2f}  "
          f"CAGR {r['cagr_with_swap']*100:+.3f}%  DD {r['max_dd']*100:.2f}%  "
          f"${annual_d:,.0f}/yr live")
    print(f"  Best per candidate (best config, sized 10% for fair comparison):")
    for name, b in bests.items():
        # Re-run at 10% sizing to compare apples-to-apples
        bars_c = fetch(b["symbol"])
        r10 = backtest_pair_with_swap(bars_c, b["symbol"], b["fast"], b["slow"],
                                       b["atr_mult"], 0.10)
        annual_d_10 = r10["cagr_with_swap"] * INITIAL_EQUITY * LIVE_DEGRADATION * TRADER_SPLIT
        beat = "BEATS USDJPY" if r10["sharpe"] > r["sharpe"] else "below USDJPY"
        print(f"    {name} ({b['fast']}/{b['slow']}/{b['atr_mult']:.0f}x@10%): "
              f"Sharpe {r10['sharpe']:.2f}  CAGR {r10['cagr_with_swap']*100:+.3f}%  "
              f"DD {r10['max_dd']*100:.2f}%  ${annual_d_10:,.0f}/yr  -> {beat}")


def main():
    print("\n" + "#" * 110)
    print("# JPY-CARRY EXPANSION: AUDJPY / NZDJPY / CHFJPY")
    print(f"# Initial equity ${INITIAL_EQUITY:,.0f} | "
          f"Live degradation {LIVE_DEGRADATION*100:.0f}% | "
          f"Trader split {TRADER_SPLIT*100:.0f}%")
    print(f"# Cost: {FOREX_COSTS} | Swap: {SWAP_DAILY_LONG} | "
          f"Wed multiplier: {WEDNESDAY_MULTIPLIER}x")
    print("#" * 110)

    bests = test_1_per_pair_sweep()
    if not bests:
        print("\nNo candidate data — aborting.")
        return
    test_2_hedge_2022(bests)
    test_3_correlations(bests)
    test_4_combined_portfolio(bests)
    test_5_beats_usdjpy(bests)


if __name__ == "__main__":
    main()
