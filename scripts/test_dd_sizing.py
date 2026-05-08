"""Drawdown-conditional sizing state-machine sweep.

Day-1 backtest-only research. Reuses the FX_DBL_BTC15 combined-portfolio
simulator from forex_redeploy_backtest.py (BTC 15% + 3 forex pairs at 10%
per pair: GBPJPY, USDJPY, CHFJPY) and applies a YTD-DD state machine
on top of the joint daily-return series. Sweeps reduced/freeze thresholds
and recovery multipliers, then reports whether the architecture is worth
implementing.

State machine:
  Normal     DD <= reduced_thr YTD             multiplier 1.00
  Reduced    reduced_thr < DD <= freeze_thr    multiplier 0.50
  Freeze     DD > freeze_thr                   multiplier 0.00 (no entries)
  Recovery   peak DD healed to <2% from ATH    multiplier rec_mult for 10 days

Run:
    python -m scripts.test_dd_sizing
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

from src.strategies.btc_trend import backtest_btc_trend

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

INITIAL_EQUITY = 100_000.0
LIVE_DEGRADATION = 0.60
TRADER_SPLIT = 0.80
FTMO_DAILY_LOSS_PCT = 0.05
FTMO_OVERALL_LOSS_PCT = 0.10
START_YEAR = 2015

BTC_COSTS = {"cost_round_trip_bps": 10.0, "slippage_bps_per_side": 5.0}
FOREX_COSTS = {"cost_round_trip_bps": 2.0, "slippage_bps_per_side": 0.5}

# FX_DBL_BTC15 production config + CHFJPY 3rd pair (just added).
BTC_STRAT = {"fast": 5, "slow": 75, "atr_mult": 2.0, "size": 0.15}
FOREX_PAIRS = [
    {"name": "GBPJPY", "yf": "GBPJPY=X", "fast": 5, "slow": 20, "atr_mult": 2.0, "size": 0.10},
    {"name": "USDJPY", "yf": "USDJPY=X", "fast": 5, "slow": 20, "atr_mult": 2.0, "size": 0.10},
    {"name": "CHFJPY", "yf": "CHFJPY=X", "fast": 5, "slow": 20, "atr_mult": 2.0, "size": 0.10},
]
EQUITY_FOLD_METRICS_PATH = Path("models_gspc_full_kelly/fold_metrics.json")

RECOVERY_HEAL_THR = 0.02  # peak-DD recovery threshold (2% from ATH)
RECOVERY_DAYS = 10


def fetch(symbol: str, start: str = "2013-01-01") -> pd.DataFrame:
    df = yf.Ticker(symbol).history(start=start, interval="1d", auto_adjust=False)
    df = df.reset_index()
    df.columns = [str(c).lower() for c in df.columns]
    if "date" in df.columns:
        df = df.rename(columns={"date": "timestamp"})
    elif "datetime" in df.columns:
        df = df.rename(columns={"datetime": "timestamp"})
    df["timestamp"] = pd.to_datetime(df["timestamp"]).dt.tz_localize(None)
    return df[["timestamp", "open", "high", "low", "close"]].dropna().reset_index(drop=True)


def run_btc(size_pct: float) -> pd.Series:
    bars = fetch("BTC-USD")
    r = backtest_btc_trend(
        bars,
        position_size_pct=size_pct,
        fast_window=BTC_STRAT["fast"],
        slow_window=BTC_STRAT["slow"],
        atr_stop_mult=BTC_STRAT["atr_mult"],
        cost_round_trip_bps=BTC_COSTS["cost_round_trip_bps"],
        slippage_bps_per_side=BTC_COSTS["slippage_bps_per_side"],
    )
    eq = np.asarray(r["equity_curve"], dtype=float)
    rets = np.diff(eq) / eq[:-1]
    dates = pd.DatetimeIndex(bars["timestamp"])[: len(rets)]
    return pd.Series(rets, index=dates)


def run_forex(size_pct_per_pair: float) -> pd.Series:
    pair_rets = []
    for cfg in FOREX_PAIRS:
        bars = fetch(cfg["yf"])
        r = backtest_btc_trend(
            bars,
            position_size_pct=size_pct_per_pair,
            fast_window=cfg["fast"],
            slow_window=cfg["slow"],
            atr_stop_mult=cfg["atr_mult"],
            cost_round_trip_bps=FOREX_COSTS["cost_round_trip_bps"],
            slippage_bps_per_side=FOREX_COSTS["slippage_bps_per_side"],
        )
        eq = np.asarray(r["equity_curve"], dtype=float)
        rets = np.diff(eq) / eq[:-1]
        dates = pd.DatetimeIndex(bars["timestamp"])[: len(rets)]
        pair_rets.append(pd.Series(rets, index=dates))
    idx = sorted(set().union(*[r.index for r in pair_rets]))
    aligned = pd.DataFrame({i: r.reindex(idx).fillna(0.0) for i, r in enumerate(pair_rets)})
    return aligned.sum(axis=1)


def equity_daily_returns(cal: pd.DatetimeIndex) -> pd.Series:
    folds = json.loads(EQUITY_FOLD_METRICS_PATH.read_text())
    annual = {int(f["test_year"]): float(f["net_return"]) for f in folds}
    rets = pd.Series(0.0, index=cal)
    for year, ann in annual.items():
        mask = cal.year == year
        n = int(mask.sum())
        if n == 0:
            continue
        daily = -1.0 if 1 + ann <= 0 else (1.0 + ann) ** (1.0 / n) - 1.0
        rets.loc[mask] = daily
    return rets


@dataclass
class DDSizingConfig:
    name: str
    reduced_thr: float    # entry to Reduced state when YTD DD exceeds this
    freeze_thr: float     # entry to Freeze state when YTD DD exceeds this
    rec_mult: float       # multiplier during Recovery
    rec_days: int = RECOVERY_DAYS


def apply_dd_sizing(combined_raw: pd.Series, cfg: DDSizingConfig | None) -> dict:
    """Walk day-by-day applying DD-state multipliers to combined_raw daily returns.

    Returns dict with: equity (Series), multiplier (Series), state (Series),
    daily_return (Series — post-multiplier, post-FTMO clip).
    """
    eq_val = INITIAL_EQUITY
    floor = INITIAL_EQUITY * (1 - FTMO_OVERALL_LOSS_PCT)
    halt = None

    ytd_high = INITIAL_EQUITY
    ath = INITIAL_EQUITY
    state = "Normal"
    recovery_remaining = 0
    last_year = None

    eq_curve = []
    mult_log = []
    state_log = []
    ret_log = []

    for date, raw in combined_raw.items():
        if last_year is None or date.year != last_year:
            ytd_high = eq_val
            last_year = date.year

        if halt is not None:
            eq_curve.append(eq_val)
            mult_log.append(0.0)
            state_log.append("Halted")
            ret_log.append(0.0)
            continue

        if cfg is None:
            mult = 1.0
        else:
            ytd_dd = (eq_val / ytd_high) - 1.0 if ytd_high > 0 else 0.0
            peak_dd = (eq_val / ath) - 1.0 if ath > 0 else 0.0

            if state == "Recovery":
                if recovery_remaining > 0:
                    mult = cfg.rec_mult
                    recovery_remaining -= 1
                else:
                    state = "Normal"
                    mult = 1.0
            elif state == "Freeze":
                mult = 0.0
                if peak_dd > -RECOVERY_HEAL_THR:
                    state = "Recovery"
                    recovery_remaining = cfg.rec_days
                    mult = cfg.rec_mult
                elif ytd_dd > -cfg.freeze_thr:
                    state = "Reduced" if ytd_dd <= -cfg.reduced_thr else "Normal"
                    mult = 0.5 if state == "Reduced" else 1.0
            elif state == "Reduced":
                mult = 0.5
                if peak_dd > -RECOVERY_HEAL_THR:
                    state = "Recovery"
                    recovery_remaining = cfg.rec_days
                    mult = cfg.rec_mult
                elif ytd_dd <= -cfg.freeze_thr:
                    state = "Freeze"
                    mult = 0.0
                elif ytd_dd > -cfg.reduced_thr:
                    state = "Normal"
                    mult = 1.0
            else:  # Normal
                mult = 1.0
                if ytd_dd <= -cfg.freeze_thr:
                    state = "Freeze"
                    mult = 0.0
                elif ytd_dd <= -cfg.reduced_thr:
                    state = "Reduced"
                    mult = 0.5

        scaled = raw * mult
        clipped = max(scaled, -FTMO_DAILY_LOSS_PCT)
        eq_val *= 1 + clipped
        if eq_val > ath:
            ath = eq_val
        if eq_val > ytd_high:
            ytd_high = eq_val
        if eq_val < floor:
            halt = date

        eq_curve.append(eq_val)
        mult_log.append(mult)
        state_log.append(state)
        ret_log.append(clipped)

    idx = combined_raw.index
    return {
        "equity": pd.Series(eq_curve, index=idx),
        "multiplier": pd.Series(mult_log, index=idx),
        "state": pd.Series(state_log, index=idx),
        "daily_return": pd.Series(ret_log, index=idx),
        "halt": halt,
    }


def metrics(daily: pd.Series, equity: pd.Series, label: str) -> dict:
    df = pd.DataFrame({"r": daily, "eq": equity})
    df["year"] = df.index.year
    n_years = len(df) / 365.25
    final = float(df["eq"].iloc[-1])
    cagr_g = (final / INITIAL_EQUITY) ** (1 / max(n_years, 1e-9)) - 1 if final > 0 else -1.0
    cagr_l = cagr_g * LIVE_DEGRADATION
    income_l = INITIAL_EQUITY * cagr_l * TRADER_SPLIT
    sharpe = (df["r"].mean() / df["r"].std() * np.sqrt(252)) if df["r"].std() > 0 else 0.0
    peak = df["eq"].cummax()
    max_dd = float(((peak - df["eq"]) / peak).max())
    worst_day = float(df["r"].min())
    yearly = df.groupby("year")["r"].apply(lambda g: (1 + g).prod() - 1)
    worst_year = float(yearly.min())
    worst_year_idx = int(yearly.idxmin())
    near_miss_days = int((df["r"] < -0.045).sum())
    near_miss_years = int((yearly < -0.09).sum())
    return {
        "label": label,
        "cagr_gross": cagr_g,
        "cagr_live": cagr_l,
        "income_live": income_l,
        "sharpe": sharpe,
        "max_dd": max_dd,
        "worst_day": worst_day,
        "worst_year": worst_year,
        "worst_year_idx": worst_year_idx,
        "near_miss_days": near_miss_days,
        "near_miss_years": near_miss_years,
        "yearly": yearly,
        "final_equity": final,
    }


def state_distribution(state_series: pd.Series) -> dict:
    counts = state_series.value_counts()
    total = max(int(counts.sum()), 1)
    return {s: 100.0 * counts.get(s, 0) / total for s in
            ("Normal", "Reduced", "Freeze", "Recovery", "Halted")}


def synthetic_worst_path(seed: int = 7) -> pd.Series:
    """Stress test: synthetic equity curve at worst-case CPCV realizations.

    The CPCV report's left tail showed Sharpe -0.93 with mean DD ~4-6% on
    out-of-sample paths. We approximate that path by drawing daily returns
    from a normal distribution calibrated to 11 years of trading days
    (~2772) with negative annual drift and elevated vol — so the
    state-machine has to react to multiple drawdown bursts in series.
    """
    rng = np.random.default_rng(seed)
    n = 2772  # ~11 years of trading days
    mu_daily = -0.0005   # -12.6% annualized
    sigma_daily = 0.012  # 19% annualized vol
    rets = rng.normal(mu_daily, sigma_daily, n)
    # Inject 3 drawdown clusters (5-day vol bursts) to mimic chop bursts.
    for cluster_start in (200, 1100, 2100):
        rets[cluster_start:cluster_start + 5] -= 0.015
    cal = pd.bdate_range("2015-01-01", periods=n)
    return pd.Series(rets, index=cal)


SWEEP_GRID: list[DDSizingConfig] = [
    DDSizingConfig("3/6 r050", 0.03, 0.06, 0.50),
    DDSizingConfig("3/6 r060", 0.03, 0.06, 0.60),
    DDSizingConfig("3/6 r075", 0.03, 0.06, 0.75),
    DDSizingConfig("4/7 r050", 0.04, 0.07, 0.50),
    DDSizingConfig("4/7 r060", 0.04, 0.07, 0.60),
    DDSizingConfig("4/7 r075", 0.04, 0.07, 0.75),
    DDSizingConfig("5/8 r050", 0.05, 0.08, 0.50),
    DDSizingConfig("5/8 r060", 0.05, 0.08, 0.60),
    DDSizingConfig("5/8 r075", 0.05, 0.08, 0.75),
]


def main() -> None:
    logger.info("Building FX_DBL_BTC15 + CHFJPY combined daily series ...")
    btc = run_btc(BTC_STRAT["size"])
    fx = run_forex(0.10)
    cal = pd.DatetimeIndex(sorted(set(btc.index) | set(fx.index)))
    eq_bot = equity_daily_returns(cal)

    df = pd.DataFrame({
        "btc": btc.reindex(cal).fillna(0.0),
        "fx": fx.reindex(cal).fillna(0.0),
        "eq": eq_bot.reindex(cal).fillna(0.0),
    })
    df = df[df.index.year >= START_YEAR]
    combined_raw = df.sum(axis=1)

    base = apply_dd_sizing(combined_raw, None)
    base_m = metrics(base["daily_return"], base["equity"], "BASELINE")

    rows = [{
        "Config": base_m["label"],
        "CAGR_g": f"{base_m['cagr_gross']*100:+.2f}%",
        "CAGR_l": f"{base_m['cagr_live']*100:+.2f}%",
        "$/yr_live": f"${base_m['income_live']:>7,.0f}",
        "Sharpe": f"{base_m['sharpe']:.2f}",
        "MaxDD": f"{base_m['max_dd']*100:.2f}%",
        "WorstYr": f"{base_m['worst_year']*100:+.2f}% ({base_m['worst_year_idx']})",
        "WorstDay": f"{base_m['worst_day']*100:+.2f}%",
        "FreezeDays": 0,
        "NearMissDay": base_m["near_miss_days"],
        "NearMissYr": base_m["near_miss_years"],
    }]

    sweep_results = {}
    for cfg in SWEEP_GRID:
        out = apply_dd_sizing(combined_raw, cfg)
        m = metrics(out["daily_return"], out["equity"], cfg.name)
        sweep_results[cfg.name] = {"cfg": cfg, "metrics": m, "out": out}
        freeze_days = int((out["state"] == "Freeze").sum())
        rows.append({
            "Config": cfg.name,
            "CAGR_g": f"{m['cagr_gross']*100:+.2f}%",
            "CAGR_l": f"{m['cagr_live']*100:+.2f}%",
            "$/yr_live": f"${m['income_live']:>7,.0f}",
            "Sharpe": f"{m['sharpe']:.2f}",
            "MaxDD": f"{m['max_dd']*100:.2f}%",
            "WorstYr": f"{m['worst_year']*100:+.2f}% ({m['worst_year_idx']})",
            "WorstDay": f"{m['worst_day']*100:+.2f}%",
            "FreezeDays": freeze_days,
            "NearMissDay": m["near_miss_days"],
            "NearMissYr": m["near_miss_years"],
        })

    print("\n" + "=" * 130)
    print("DD-SIZING SWEEP — FX_DBL_BTC15 + CHFJPY (2015-2026, $100K, FTMO)")
    print("=" * 130)
    print(pd.DataFrame(rows).to_string(index=False))

    base_dd = base_m["max_dd"]
    base_inc = base_m["income_live"]

    def score(m: dict) -> float:
        dd_red = (base_dd - m["max_dd"]) / base_dd if base_dd > 0 else 0.0
        inc_pres = m["income_live"] / base_inc if base_inc > 0 else 0.0
        return dd_red * inc_pres

    scored = [
        (name, score(r["metrics"]), r) for name, r in sweep_results.items()
    ]
    scored.sort(key=lambda t: t[1], reverse=True)
    best_name, best_score, best = scored[0]

    pass_dd = (base_dd - best["metrics"]["max_dd"]) / base_dd >= 0.20
    pass_inc = best["metrics"]["income_live"] / base_inc >= 0.90
    pass_safety = best["metrics"]["near_miss_days"] == 0 and best["metrics"]["near_miss_years"] == 0
    verdict = "PASS" if (pass_dd and pass_inc and pass_safety) else "FAIL"

    print("\n" + "=" * 130)
    print(f"BEST CONFIG: {best_name}  (score = DD_reduction x income_preservation = {best_score:.3f})")
    print("=" * 130)
    print(f"  DD reduction       : {(base_dd - best['metrics']['max_dd'])/base_dd*100:+.1f}%  "
          f"(baseline {base_dd*100:.2f}% -> {best['metrics']['max_dd']*100:.2f}%)  "
          f"PASS>=20%: {pass_dd}")
    print(f"  Income preserved   : {best['metrics']['income_live']/base_inc*100:.1f}%  "
          f"(baseline ${base_inc:,.0f} -> ${best['metrics']['income_live']:,.0f})  "
          f"PASS>=90%: {pass_inc}")
    print(f"  Near-misses (day/yr): {best['metrics']['near_miss_days']}/{best['metrics']['near_miss_years']}  "
          f"PASS=0: {pass_safety}")

    print("\n--- Per-year baseline vs DD-sized ---")
    print(f"  {'Year':>4} | {'Baseline':>9} | {'DD-sized':>9} | {'Delta':>8}")
    for year in sorted(base_m["yearly"].index):
        b = float(base_m["yearly"].get(year, 0.0)) * 100
        d = float(best["metrics"]["yearly"].get(year, 0.0)) * 100
        print(f"  {year:>4} | {b:+7.2f}%  | {d:+7.2f}%  | {d-b:+7.2f}%")

    dist = state_distribution(best["out"]["state"])
    print("\n--- State distribution (best) ---")
    for s in ("Normal", "Reduced", "Freeze", "Recovery"):
        print(f"  {s:9s}: {dist[s]:5.2f}%")

    yr2018_b = float(base_m["yearly"].get(2018, 0.0)) * 100
    yr2018_d = float(best["metrics"]["yearly"].get(2018, 0.0)) * 100
    yr2017_b = float(base_m["yearly"].get(2017, 0.0)) * 100
    yr2017_d = float(best["metrics"]["yearly"].get(2017, 0.0)) * 100
    yr2020_b = float(base_m["yearly"].get(2020, 0.0)) * 100
    yr2020_d = float(best["metrics"]["yearly"].get(2020, 0.0)) * 100
    print("\n--- Year-specific impact ---")
    print(f"  2018 (chop):       baseline {yr2018_b:+.2f}% -> DD-sized {yr2018_d:+.2f}%   delta {yr2018_d-yr2018_b:+.2f}%")
    print(f"  2017 (BTC bull):   baseline {yr2017_b:+.2f}% -> DD-sized {yr2017_d:+.2f}%   delta {yr2017_d-yr2017_b:+.2f}%")
    print(f"  2020 (BTC bull):   baseline {yr2020_b:+.2f}% -> DD-sized {yr2020_d:+.2f}%   delta {yr2020_d-yr2020_b:+.2f}%")

    print("\n--- Synthetic worst CPCV path stress test ---")
    synth = synthetic_worst_path()
    base_synth = apply_dd_sizing(synth, None)
    bm = metrics(base_synth["daily_return"], base_synth["equity"], "synth_base")
    cfg_obj = best["cfg"]
    dd_synth = apply_dd_sizing(synth, cfg_obj)
    dm = metrics(dd_synth["daily_return"], dd_synth["equity"], "synth_DD")
    print(f"  baseline: CAGR_g={bm['cagr_gross']*100:+.2f}%  MaxDD={bm['max_dd']*100:.2f}%  "
          f"WorstDay={bm['worst_day']*100:+.2f}%  Halt={base_synth['halt']}")
    print(f"  DD-sized: CAGR_g={dm['cagr_gross']*100:+.2f}%  MaxDD={dm['max_dd']*100:.2f}%  "
          f"WorstDay={dm['worst_day']*100:+.2f}%  Halt={dd_synth['halt']}")

    print("\n" + "=" * 130)
    print(f"VERDICT: {verdict}")
    print("=" * 130)
    if verdict == "PASS":
        print(f"  Implement: {best_name}")
    else:
        print("  Architecture not justified at the configured criteria.")
        print(f"  Best-attainable trade-off: DD {(base_dd - best['metrics']['max_dd'])/base_dd*100:+.1f}% / "
              f"income {best['metrics']['income_live']/base_inc*100:+.1f}%")


if __name__ == "__main__":
    main()
