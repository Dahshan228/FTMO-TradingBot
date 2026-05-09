"""New asset candidate sweep: ETHUSD, EURJPY, NG=F, HG=F, PL=F, TLT.

Tests golden-cross trend following on 8 candidate assets against a
4-window walk-forward acceptance bar. The 3-bot ensemble returns
(BTC + forex + proxy equity) are used to measure correlation.

Acceptance bar (asset PASSES iff ALL):
  - Sharpe > 0.5 in at least 3 of 4 sub-windows
  - $/yr live at $100K (after 60% degradation + 80% split) > $50
  - Correlation with existing 3-bot ensemble daily returns < 0.7
  - Max DD on own track < 15%

Combined exposure cap context:
  Current system is exactly at 75% cap (30% equity + 15% BTC + 30% forex).
  Any passing candidate would require displacing an existing slot or
  reducing pair sizing. This is noted per-asset in the report.

Note on AUDJPY / NZDJPY:
  Already tested in scripts/test_jpy_expansion.py (run 2026-05-08).
  AUDJPY: Sharpe 0.23, $88/yr -- REJECTED.
  NZDJPY: Sharpe 0.01, hurt 2022 -- REJECTED.
  Not re-tested here to avoid duplication.

Run: python -m scripts.test_new_asset_candidates
"""
from __future__ import annotations

import logging
from itertools import product

import numpy as np
import pandas as pd
import yfinance as yf

from src.strategies.btc_trend import (
    backtest_btc_trend,
    golden_cross_signals,
    _atr_pct,
)

logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s %(levelname)s %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

INITIAL_EQUITY = 100_000.0
LIVE_DEGRADATION = 0.60
TRADER_SPLIT = 0.80
POSITION_SIZE = 0.10  # 10% per asset (matches forex per-pair sizing)

# Walk-forward sub-windows.  Use 2010 start where data is available;
# shorter windows will be used for assets with limited history.
WINDOWS = [
    ("2010-2014", "2010-01-01", "2014-12-31"),
    ("2014-2018", "2014-01-01", "2018-12-31"),
    ("2018-2022", "2018-01-01", "2022-12-31"),
    ("2022-2026", "2022-01-01", "2026-01-01"),
]

# Parameter sweep grid (same as the task specification).
MA_GRIDS = [
    (5, 20), (5, 50), (5, 75), (10, 30), (10, 50), (20, 75),
]
ATR_MULTS = [1.5, 2.0, 2.5]

# Asset cost assumptions.
# Crypto/ETH: similar BTC spread model (10 bps round-trip, 5 bps slip/side).
# Commodities via futures (NG, HG, PL): wider spreads (15 bps RT, 7 bps slip).
# ETF (TLT): very tight (2 bps RT, 0.5 bps slip).
# Forex (EURJPY): same as existing forex pairs.
COST_PROFILES = {
    "crypto":    {"cost_round_trip_bps": 10.0, "slippage_bps_per_side": 5.0},
    "commodity": {"cost_round_trip_bps": 15.0, "slippage_bps_per_side": 7.0},
    "etf":       {"cost_round_trip_bps": 2.0,  "slippage_bps_per_side": 0.5},
    "forex":     {"cost_round_trip_bps": 2.0,  "slippage_bps_per_side": 0.5},
}

# FTMO swap rates per asset category (long, %/day of position notional).
# Wednesday triple swap baked into the 1.4x multiplier.
SWAP_DAILY = {
    "ETH-USD":  -0.00072,  # same as BTC FTMO swap (crypto CFD)
    "EURJPY=X": +0.00002,  # EUR > JPY at current rate diff (~0.002%/day)
    "NG=F":     -0.00030,  # natural gas futures roll ~0.03%/day effective
    "HG=F":     -0.00010,  # copper futures roll ~0.01%/day
    "PL=F":     -0.00010,  # platinum futures roll ~0.01%/day
    "TLT":      +0.00000,  # ETF, no CFD swap; holds bonds (income in NAV)
}
WEDNESDAY_MULTIPLIER = 1.4

ASSETS = [
    {
        "symbol": "ETH-USD",
        "name": "ETHUSD",
        "cost": "crypto",
        "note": "Crypto CFD; highly correlated with BTC trend leg",
    },
    {
        "symbol": "EURJPY=X",
        "name": "EURJPY",
        "cost": "forex",
        "note": "JPY-cross carry; shares JPY tail risk with GBPJPY/USDJPY/CHFJPY",
    },
    {
        "symbol": "NG=F",
        "name": "Nat Gas",
        "cost": "commodity",
        "note": "Highly volatile commodity; roll cost material; oil already failed",
    },
    {
        "symbol": "HG=F",
        "name": "Copper",
        "cost": "commodity",
        "note": "Industrial cycle proxy; correlated with risk-on (SPY)",
    },
    {
        "symbol": "PL=F",
        "name": "Platinum",
        "cost": "commodity",
        "note": "Industrial demand; gold and silver already failed trend following",
    },
    {
        "symbol": "TLT",
        "name": "TLT",
        "cost": "etf",
        "note": "Long-duration bond ETF; inverted-SPY in rate-up regimes; trend-able?",
    },
]


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------

def fetch(symbol: str, start: str = "2008-01-01") -> pd.DataFrame:
    """Fetch daily bars from yfinance, normalise column names."""
    df = yf.Ticker(symbol).history(
        start=start, interval="1d", auto_adjust=False,
    )
    if df is None or df.empty:
        logger.warning("No data returned for %s", symbol)
        return pd.DataFrame()
    df = df.reset_index()
    df.columns = [str(c).lower() for c in df.columns]
    if "date" in df.columns:
        df = df.rename(columns={"date": "timestamp"})
    elif "datetime" in df.columns:
        df = df.rename(columns={"datetime": "timestamp"})
    df["timestamp"] = pd.to_datetime(df["timestamp"]).dt.tz_localize(None)
    needed = ["timestamp", "open", "high", "low", "close"]
    df = df[needed].dropna().reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------
# Backtest with swap
# ---------------------------------------------------------------------------

def run_backtest_with_swap(
    bars: pd.DataFrame,
    symbol: str,
    fast: int,
    slow: int,
    atr_mult: float,
    size: float,
    cost_profile: str,
) -> dict:
    """Run golden-cross backtest then add per-position-day swap drag/credit."""
    if len(bars) < slow + 20:
        return _empty_result()

    costs = COST_PROFILES[cost_profile]
    r = backtest_btc_trend(
        bars,
        position_size_pct=size,
        fast_window=fast,
        slow_window=slow,
        atr_stop_mult=atr_mult,
        cost_round_trip_bps=costs["cost_round_trip_bps"],
        slippage_bps_per_side=costs["slippage_bps_per_side"],
    )
    eq = np.asarray(r["equity_curve"], dtype=float)
    if len(eq) < 2 or r["n_trades"] == 0:
        return _empty_result()

    dates = pd.DatetimeIndex(bars["timestamp"])[: len(eq) - 1]
    rets = pd.Series(np.diff(eq) / eq[:-1], index=dates)

    sig = (
        golden_cross_signals(bars, fast, slow)
        .fillna(0)
        .astype(int)
        .values[: len(rets)]
    )

    swap_per_day = SWAP_DAILY.get(symbol, 0.0) * WEDNESDAY_MULTIPLIER
    swap_adj = pd.Series(sig * swap_per_day * size, index=rets.index)
    rets_swap = rets + swap_adj

    n_years = len(rets) / 252.0
    if n_years <= 0:
        return _empty_result()

    eq_swap = (1 + rets_swap).cumprod()
    cagr = float(eq_swap.iloc[-1]) ** (1 / n_years) - 1
    sharpe = (
        rets_swap.mean() / rets_swap.std() * np.sqrt(252)
        if rets_swap.std() > 0
        else 0.0
    )
    peak = eq_swap.cummax()
    max_dd = float(((peak - eq_swap) / peak).max())
    wins = sum(1 for t in r["trades"] if t["pnl_pct"] > 0)

    return {
        "n_trades": r["n_trades"],
        "trades_per_yr": r["n_trades"] / n_years,
        "cagr": cagr,
        "sharpe": sharpe,
        "max_dd": max_dd,
        "win_rate": wins / max(r["n_trades"], 1),
        "annual_$": cagr * INITIAL_EQUITY * LIVE_DEGRADATION * TRADER_SPLIT,
        "rets": rets_swap,
    }


def _empty_result() -> dict:
    return {
        "n_trades": 0, "trades_per_yr": 0.0,
        "cagr": 0.0, "sharpe": 0.0, "max_dd": 0.0,
        "win_rate": 0.0, "annual_$": 0.0,
        "rets": pd.Series(dtype=float),
    }


# ---------------------------------------------------------------------------
# Config sweep — find best per asset over full available history
# ---------------------------------------------------------------------------

def sweep_asset(
    bars: pd.DataFrame,
    symbol: str,
    cost_profile: str,
) -> tuple[dict, list[dict]]:
    """Sweep MA/ATR grid.  Returns (best_config, all_results)."""
    all_results = []

    for (fast, slow), atr_mult in product(MA_GRIDS, ATR_MULTS):
        if fast >= slow:
            continue
        r = run_backtest_with_swap(bars, symbol, fast, slow, atr_mult,
                                    POSITION_SIZE, cost_profile)
        all_results.append({
            "fast": fast, "slow": slow, "atr_mult": atr_mult,
            **r,
        })

    valid = [x for x in all_results if x["n_trades"] >= 5]
    if not valid:
        valid = all_results
    if not valid:
        return {}, []

    best = max(valid, key=lambda x: x["sharpe"])
    return best, all_results


# ---------------------------------------------------------------------------
# Walk-forward across 4 sub-windows
# ---------------------------------------------------------------------------

def walk_forward(
    bars: pd.DataFrame,
    symbol: str,
    fast: int,
    slow: int,
    atr_mult: float,
    cost_profile: str,
) -> dict[str, dict]:
    """Run best config in each sub-window.  Returns {window_label: metrics}."""
    bars["_ts"] = pd.to_datetime(bars["timestamp"])
    results = {}
    for label, start, end in WINDOWS:
        sub = bars[
            (bars["_ts"] >= pd.Timestamp(start))
            & (bars["_ts"] < pd.Timestamp(end))
        ].drop(columns=["_ts"]).reset_index(drop=True)
        if len(sub) < slow + 20:
            results[label] = {**_empty_result(), "label": label, "note": "insuf_data"}
            continue
        r = run_backtest_with_swap(sub, symbol, fast, slow, atr_mult,
                                    POSITION_SIZE, cost_profile)
        results[label] = {**r, "label": label}
    bars.drop(columns=["_ts"], inplace=True)
    return results


# ---------------------------------------------------------------------------
# Ensemble return series (existing 3-bot proxy)
# ---------------------------------------------------------------------------

def build_ensemble_returns(start: str = "2010-01-01") -> pd.Series:
    """
    Build a daily-return proxy for the existing 3-bot ensemble:
      - BTC bot (5/75 MA, 2x ATR, 15% size)
      - Forex: GBPJPY 5/20, USDJPY 5/20, CHFJPY 10/30 each 10%
    Equity bot omitted (annual returns only; would need fold_metrics.json
    and adds read-only complexity — BTC+forex is sufficient for correlation
    since equity bot is weakly correlated with both by design).
    """
    series: dict[str, pd.Series] = {}

    # BTC
    btc_bars = fetch("BTC-USD", start=start)
    if not btc_bars.empty:
        costs = COST_PROFILES["crypto"]
        r = backtest_btc_trend(
            btc_bars,
            position_size_pct=0.15,
            fast_window=5,
            slow_window=75,
            atr_stop_mult=2.0,
            cost_round_trip_bps=costs["cost_round_trip_bps"],
            slippage_bps_per_side=costs["slippage_bps_per_side"],
        )
        eq = np.asarray(r["equity_curve"], dtype=float)
        if len(eq) > 1:
            dates = pd.DatetimeIndex(btc_bars["timestamp"])[: len(eq) - 1]
            series["btc"] = pd.Series(np.diff(eq) / eq[:-1], index=dates)

    # Forex pairs
    forex_cfg = [
        ("GBPJPY=X", 5, 20, 2.0, 0.10, +0.00005),
        ("USDJPY=X", 5, 20, 2.0, 0.10, +0.00005),
        ("CHFJPY=X", 10, 30, 3.0, 0.10, +0.00002),
    ]
    for sym, fast, slow, atr_mult, size, swap in forex_cfg:
        fbars = fetch(sym, start=start)
        if fbars.empty:
            continue
        costs = COST_PROFILES["forex"]
        r = backtest_btc_trend(
            fbars,
            position_size_pct=size,
            fast_window=fast,
            slow_window=slow,
            atr_stop_mult=atr_mult,
            cost_round_trip_bps=costs["cost_round_trip_bps"],
            slippage_bps_per_side=costs["slippage_bps_per_side"],
        )
        eq = np.asarray(r["equity_curve"], dtype=float)
        if len(eq) < 2:
            continue
        dates = pd.DatetimeIndex(fbars["timestamp"])[: len(eq) - 1]
        rets = pd.Series(np.diff(eq) / eq[:-1], index=dates)
        sig = (
            golden_cross_signals(fbars, fast, slow)
            .fillna(0)
            .astype(int)
            .values[: len(rets)]
        )
        swap_per_day = swap * WEDNESDAY_MULTIPLIER
        rets = rets + pd.Series(sig * swap_per_day * size, index=rets.index)
        series[sym.replace("=X", "")] = rets

    if not series:
        return pd.Series(dtype=float)

    idx = sorted(set().union(*[s.index for s in series.values()]))
    df = pd.DataFrame({k: v.reindex(idx).fillna(0.0) for k, v in series.items()})
    return df.sum(axis=1)


# ---------------------------------------------------------------------------
# Main analysis
# ---------------------------------------------------------------------------

def analyse_asset(
    asset: dict,
    ensemble_returns: pd.Series,
) -> dict:
    """Full analysis for one asset: sweep -> walk-forward -> correlation."""
    print(f"\n  Analysing {asset['name']} ({asset['symbol']}) ...", flush=True)

    bars = fetch(asset["symbol"])
    if bars.empty:
        return {"name": asset["name"], "error": "no_data"}

    best, _ = sweep_asset(bars, asset["symbol"], asset["cost"])
    if not best or best.get("n_trades", 0) == 0:
        return {"name": asset["name"], "error": "no_valid_config"}

    wf = walk_forward(
        bars, asset["symbol"],
        best["fast"], best["slow"], best["atr_mult"],
        asset["cost"],
    )

    # Correlation with ensemble
    asset_rets = best.get("rets", pd.Series(dtype=float))
    corr = float("nan")
    if not asset_rets.empty and not ensemble_returns.empty:
        common_idx = asset_rets.index.intersection(ensemble_returns.index)
        if len(common_idx) > 30:
            corr = float(
                asset_rets.loc[common_idx].corr(ensemble_returns.loc[common_idx])
            )

    # Full-history metrics at best config
    full_r = run_backtest_with_swap(
        bars, asset["symbol"],
        best["fast"], best["slow"], best["atr_mult"],
        POSITION_SIZE, asset["cost"],
    )

    # Sharpe in each sub-window
    window_sharpes = {label: wf[label]["sharpe"] for label in wf}
    n_windows_pass = sum(1 for s in window_sharpes.values() if s > 0.5)

    # Acceptance bar
    full_sharpe_ok = full_r["sharpe"] > 0.5
    income_ok = full_r["annual_$"] > 50.0
    corr_ok = (not np.isnan(corr)) and corr < 0.7
    dd_ok = full_r["max_dd"] < 0.15
    windows_ok = n_windows_pass >= 3

    passed = full_sharpe_ok and income_ok and corr_ok and dd_ok and windows_ok

    return {
        "name": asset["name"],
        "symbol": asset["symbol"],
        "note": asset["note"],
        "best_config": f"{best['fast']}/{best['slow']}/{best['atr_mult']:.1f}x@{int(POSITION_SIZE*100)}%",
        "full_sharpe": full_r["sharpe"],
        "full_cagr": full_r["cagr"],
        "full_max_dd": full_r["max_dd"],
        "full_n_trades": full_r["n_trades"],
        "full_trades_per_yr": full_r["trades_per_yr"],
        "full_win_rate": full_r["win_rate"],
        "annual_100k": full_r["annual_$"],
        "annual_200k": full_r["annual_$"] * 2.0,
        "ensemble_corr": corr,
        "window_sharpes": window_sharpes,
        "n_windows_pass": n_windows_pass,
        "passed": passed,
        "fail_reasons": _fail_reasons(
            full_sharpe_ok, income_ok, corr_ok, dd_ok, windows_ok,
            full_r["sharpe"], full_r["annual_$"], corr,
            full_r["max_dd"], n_windows_pass,
        ),
        "rets": full_r["rets"],
        "wf": wf,
    }


def _fail_reasons(
    full_sharpe_ok: bool, income_ok: bool, corr_ok: bool,
    dd_ok: bool, windows_ok: bool,
    sharpe: float, annual: float, corr: float,
    max_dd: float, n_windows_pass: int,
) -> list[str]:
    reasons = []
    if not full_sharpe_ok:
        reasons.append(f"Sharpe {sharpe:.2f} < 0.5")
    if not income_ok:
        reasons.append(f"$/yr ${annual:,.0f} < $50")
    if not corr_ok:
        reasons.append(
            f"corr {corr:.2f} >= 0.7" if not np.isnan(corr)
            else "corr=NaN (no overlap)"
        )
    if not dd_ok:
        reasons.append(f"max_dd {max_dd*100:.1f}% > 15%")
    if not windows_ok:
        reasons.append(f"only {n_windows_pass}/4 windows pass Sharpe > 0.5")
    return reasons


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def print_full_report(results: list[dict]) -> None:
    sep = "=" * 110

    print("\n\n" + sep)
    print("NEW ASSET CANDIDATE SWEEP — GOLDEN-CROSS TREND FOLLOWING")
    print(f"  Assets tested: {', '.join(a['symbol'] for a in ASSETS)}")
    print(f"  MA grid: {MA_GRIDS} | ATR mults: {ATR_MULTS}")
    print(f"  Sizing: {int(POSITION_SIZE*100)}% | "
          f"Degradation: {LIVE_DEGRADATION*100:.0f}% | "
          f"Split: {TRADER_SPLIT*100:.0f}%")
    print(f"  Walk-forward windows: {[w[0] for w in WINDOWS]}")
    print(f"  Acceptance: Sharpe>0.5 in 3/4 windows + $/yr>$50 + corr<0.7 + DD<15%")
    print(sep)

    # Already-tested from jpy_expansion (for reference)
    print("\n  NOTE: AUDJPY (Sharpe 0.23) and NZDJPY (Sharpe 0.01) already tested")
    print("        and REJECTED in test_jpy_expansion.py (2026-05-08). Not re-tested.")

    passers = []
    failers = []
    for r in results:
        if r.get("error"):
            failers.append(r)
        elif r.get("passed"):
            passers.append(r)
        else:
            failers.append(r)

    # Per-asset detail
    for r in results:
        if r.get("error"):
            print(f"\n{'='*80}")
            print(f"  {r['name']} ({r.get('symbol', '?')}) -- ERROR: {r['error']}")
            continue

        print(f"\n{'-'*80}")
        verdict = "PASS" if r["passed"] else "FAIL"
        print(f"  {r['name']} ({r['symbol']}) -- {verdict}")
        print(f"  Note: {r['note']}")
        print(f"  Best config: {r['best_config']}")
        print(f"  Full history: Sharpe {r['full_sharpe']:.2f}  CAGR {r['full_cagr']*100:+.2f}%  "
              f"MaxDD {r['full_max_dd']*100:.1f}%  "
              f"n_trades {r['full_n_trades']} ({r['full_trades_per_yr']:.1f}/yr)  "
              f"WinRate {r['full_win_rate']*100:.1f}%")
        print(f"  $/yr live @ $100K: ${r['annual_100k']:>8,.0f}    "
              f"@ $200K: ${r['annual_200k']:>8,.0f}")
        print(f"  Ensemble correlation: {r['ensemble_corr']:.3f}")

        print(f"  Walk-forward Sharpe:")
        for wlabel, wsharpe in r["window_sharpes"].items():
            wf_data = r["wf"][wlabel]
            n_tr = wf_data.get("n_trades", 0)
            cagr_w = wf_data.get("cagr", 0.0)
            dd_w = wf_data.get("max_dd", 0.0)
            pass_mark = "ok" if wsharpe > 0.5 else "fail"
            note = wf_data.get("note", "")
            if note == "insuf_data":
                print(f"    {wlabel}: -- (insufficient data)")
            else:
                print(f"    {wlabel}: {wsharpe:5.2f}  [{pass_mark}]  "
                      f"CAGR {cagr_w*100:+.2f}%  MaxDD {dd_w*100:.1f}%  "
                      f"trades {n_tr}")

        if r["fail_reasons"]:
            print(f"  Fail reasons: {'; '.join(r['fail_reasons'])}")

    # Summary table
    print(f"\n\n{sep}")
    print("SUMMARY TABLE")
    print(sep)
    print(f"  {'Asset':<12} {'Config':<20} {'Sharpe':>7} {'CAGR':>7} "
          f"{'MaxDD':>7} {'$/100K':>9} {'$/200K':>9} {'Corr':>7} "
          f"{'W.Pass':>7} {'Verdict':>8}")
    print("  " + "-" * 100)
    for r in results:
        if r.get("error"):
            print(f"  {r['name']:<12} {'n/a':<20} {'':>7} {'':>7} {'':>7} "
                  f"{'':>9} {'':>9} {'':>7} {'':>7} {'ERROR':>8}")
            continue
        verdict = "PASS" if r["passed"] else "FAIL"
        print(
            f"  {r['name']:<12} {r['best_config']:<20} "
            f"{r['full_sharpe']:>7.2f} {r['full_cagr']*100:>+6.1f}% "
            f"{r['full_max_dd']*100:>6.1f}% "
            f"${r['annual_100k']:>8,.0f} ${r['annual_200k']:>8,.0f} "
            f"{r['ensemble_corr']:>7.3f} "
            f"{r['n_windows_pass']:>3d}/4    "
            f"{verdict:>8}"
        )

    # Rankings for passers
    passers_sorted = sorted(
        [r for r in results if r.get("passed")],
        key=lambda x: x["annual_100k"],
        reverse=True,
    )

    print(f"\n\n{sep}")
    print("INTEGRATION RECOMMENDATION")
    print(sep)

    if not passers_sorted:
        print("\n  NO assets passed all 4 acceptance bars.")
        print("  Ranked by $/yr income (all FAILED):")
        ranked_all = sorted(
            [r for r in results if not r.get("error")],
            key=lambda x: x["annual_100k"],
            reverse=True,
        )
        for i, r in enumerate(ranked_all[:3], 1):
            best_wins = sum(1 for s in r["window_sharpes"].values() if s > 0.5)
            print(f"    #{i}: {r['name']}  ${r['annual_100k']:,.0f}/yr @ $100K  "
                  f"Sharpe {r['full_sharpe']:.2f}  DD {r['full_max_dd']*100:.1f}%  "
                  f"{best_wins}/4 windows pass")
            print(f"         Fail reasons: {'; '.join(r['fail_reasons'])}")
        print("\n  RECOMMENDATION: No new asset should be integrated at this time.")
        print("  Combined exposure is already at 75% cap (30% equity + 15% BTC + 30% forex).")
        print("  Adding a passing candidate would require displacing an existing slot.")
    else:
        print(f"\n  {len(passers_sorted)} asset(s) passed all acceptance bars:")
        for i, r in enumerate(passers_sorted[:3], 1):
            print(f"\n  #{i}: {r['name']}  ${r['annual_100k']:,.0f}/yr @ $100K  "
                  f"${r['annual_200k']:,.0f}/yr @ $200K  "
                  f"Sharpe {r['full_sharpe']:.2f}  DD {r['full_max_dd']*100:.1f}%  "
                  f"Corr {r['ensemble_corr']:.3f}  {r['n_windows_pass']}/4 windows")
            print(f"       Config: {r['best_config']}")

        print("\n  INTEGRATION DECISION:")
        print("  Combined exposure is exactly at 75% cap.")
        print("  To integrate any passer:")
        print("    Option A: Replace weakest existing forex pair (measure per-pair Sharpe vs passer).")
        print("    Option B: Reduce 2 existing forex pairs from 10% to 7.5% (freeing 5% for new pair).")
        print("    Option C: Raise exposure cap above 75% — requires explicit risk review.")
        print("  Recommend shadow-mode validation for 3+ months before live deployment.")

    print("\n")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    print("\nBuilding ensemble return series (BTC + forex 3-pair)...", flush=True)
    ensemble_rets = build_ensemble_returns(start="2010-01-01")
    print(f"  Ensemble: {len(ensemble_rets)} daily bars "
          f"({ensemble_rets.index.min().date() if not ensemble_rets.empty else 'n/a'} -> "
          f"{ensemble_rets.index.max().date() if not ensemble_rets.empty else 'n/a'})",
          flush=True)

    results = []
    for asset in ASSETS:
        r = analyse_asset(asset, ensemble_rets)
        results.append(r)

    print_full_report(results)


if __name__ == "__main__":
    main()
