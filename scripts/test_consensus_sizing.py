"""Cross-bot directional-consensus sizing test.

Hypothesis: when all 3 bots (equity LightGBM, BTC trend, forex multi-pair)
agree on direction, the macro picture is unambiguous and new entries have
higher expected return; when they dissent, the regime is ambiguous and new
entries should be smaller. A read-only consensus signal becomes a
portfolio-level conviction modulator.

Critically different from prior cross-bot test (Test #17, 2026-05-07):
  - READ-ONLY: no bot resizes existing positions or fires new entries it
    wouldn't otherwise fire. Multiplier ONLY shrinks new-entry size.
  - DEFENSIVE: ceiling at 1.0x (full Kelly). No leverage induction.
  - Applies to NEW entries only — positions opened pre-consensus retain
    their original size for the duration of the trade.

Sizing schedule (size multiplier on entry day, by |consensus|):
  |c|=3 -> 1.00x    (rare unanimous agreement)
  |c|=2 -> 0.85x    (typical, most days)
  |c|=1 -> 0.65x    (mostly dissent)
  |c|=0 -> 0.50x    (full dissent / ambiguous regime)

Where consensus = sum of {-1, 0, +1} per bot, range [-3, +3].

Per-bot direction definitions:
  - Equity bot: sign of fold_metrics annualized return spread daily
    (CAVEAT: this collapses an entire year to a single direction; real
    daily LightGBM direction would be substantially more dispersed).
  - BTC bot: golden_cross_signals(5, 75) — 1 if long, 0 if flat.
  - Forex bot: vote across 3 pairs (GBPJPY 5/20, USDJPY 5/20, CHFJPY 10/30);
    1 if 2+ pairs long, 0 otherwise.

Config: FX_DBL_BTC15 + CHFJPY (BTC 15%, forex 10% per pair x 3 pairs).

Run:  python -m scripts.test_consensus_sizing
"""
from __future__ import annotations

import json
import logging
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

from src.strategies.btc_trend import _atr_pct, golden_cross_signals

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

INITIAL_EQUITY = 100_000.0
LIVE_DEGRADATION = 0.60
TRADER_SPLIT = 0.80
FTMO_DAILY_LOSS_PCT = 0.05
FTMO_OVERALL_LOSS_PCT = 0.10
START_YEAR = 2015

# FX_DBL_BTC15 + CHFJPY config
BTC_CFG = {
    "fast": 5, "slow": 75, "atr_mult": 2.0, "size_pct": 0.15,
    "cost_rt_bps": 10.0, "slip_bps": 5.0,
}
FOREX_PAIRS = [
    {"yf": "GBPJPY=X", "name": "GBPJPY", "fast": 5, "slow": 20,
     "atr_mult": 2.0, "size_pct": 0.10},
    {"yf": "USDJPY=X", "name": "USDJPY", "fast": 5, "slow": 20,
     "atr_mult": 2.0, "size_pct": 0.10},
    {"yf": "CHFJPY=X", "name": "CHFJPY", "fast": 10, "slow": 30,
     "atr_mult": 2.0, "size_pct": 0.10},
]
FOREX_COSTS = {"cost_rt_bps": 2.0, "slip_bps": 0.5}

EQUITY_FOLDS = Path("models_gspc_full_kelly/fold_metrics.json")

CONSENSUS_MULT = {3: 1.00, 2: 0.85, 1: 0.65, 0: 0.50}

# 2017 BTC bull and 2018 chop are diagnostic windows
DIAGNOSTIC_YEARS = [2017, 2018, 2020, 2022]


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


def backtest_with_entry_multiplier(
    bars: pd.DataFrame,
    base_size_pct: float,
    fast: int, slow: int, atr_mult: float,
    cost_rt_bps: float, slip_bps: float,
    entry_multiplier: pd.Series | None = None,
) -> tuple[pd.Series, pd.Series, pd.DataFrame]:
    """Backtest a golden-cross strategy where each NEW ENTRY can be sized by a
    per-day multiplier. Existing positions retain their original size.

    Returns:
        daily_returns: pd.Series indexed by date.
        in_position_flag: pd.Series of 1/0 indexed by date (was the bot in a
            position that day).
        trades: DataFrame of entry/exit metadata.
    """
    bars = bars.reset_index(drop=True)
    n = len(bars)
    close = bars["close"].values
    high = bars["high"].values
    low = bars["low"].values
    timestamps = pd.DatetimeIndex(bars["timestamp"])
    atr = _atr_pct(bars["close"], bars["high"], bars["low"]).values
    sigs = golden_cross_signals(bars, fast, slow).values

    if entry_multiplier is None:
        mult_vals = np.ones(n)
    else:
        mult_vals = entry_multiplier.reindex(timestamps).fillna(1.0).values

    cost_one_way = (cost_rt_bps / 2 + slip_bps) / 1e4
    pos_size = 0.0  # 0 = flat, else current trade's size_pct
    entry_price = 0.0
    entry_idx = 0
    rets = np.zeros(n)
    in_pos = np.zeros(n, dtype=int)
    trades = []

    for i in range(slow, n):
        new_sig = sigs[i] if not np.isnan(sigs[i]) else 0
        prev_close = close[i - 1]
        cur_close = close[i]

        if pos_size == 0.0:
            if new_sig == 1:
                # New entry today -> size by today's multiplier
                pos_size = base_size_pct * mult_vals[i]
                entry_price = cur_close
                entry_idx = i
                rets[i] = -cost_one_way * pos_size
                in_pos[i] = 1
        else:
            stop_price = entry_price * (1 - atr_mult * atr[entry_idx])
            if low[i] < stop_price:
                marginal_ret = (stop_price - prev_close) / prev_close
                rets[i] = (marginal_ret * pos_size) - (cost_one_way * pos_size)
                trades.append({
                    "entry_idx": entry_idx, "exit_idx": i,
                    "entry_date": timestamps[entry_idx],
                    "exit_date": timestamps[i],
                    "entry_size_pct": pos_size,
                    "pnl_pct": (stop_price - entry_price) / entry_price,
                    "exit_reason": "stop",
                })
                pos_size = 0.0
                in_pos[i] = 1  # we were in position when stopped
            elif new_sig == 0:
                marginal_ret = (cur_close - prev_close) / prev_close
                rets[i] = (marginal_ret * pos_size) - (cost_one_way * pos_size)
                trades.append({
                    "entry_idx": entry_idx, "exit_idx": i,
                    "entry_date": timestamps[entry_idx],
                    "exit_date": timestamps[i],
                    "entry_size_pct": pos_size,
                    "pnl_pct": (cur_close - entry_price) / entry_price,
                    "exit_reason": "death_cross",
                })
                pos_size = 0.0
                in_pos[i] = 1
            else:
                daily_ret = (cur_close - prev_close) / prev_close
                rets[i] = daily_ret * pos_size
                in_pos[i] = 1

    rets_s = pd.Series(rets, index=timestamps)
    in_pos_s = pd.Series(in_pos, index=timestamps)
    trades_df = pd.DataFrame(trades) if trades else pd.DataFrame()
    return rets_s, in_pos_s, trades_df


def equity_daily_returns(cal: pd.DatetimeIndex) -> pd.Series:
    """Spread fold_metrics annual returns uniformly across each year."""
    folds = json.loads(EQUITY_FOLDS.read_text())
    annual = {int(f["test_year"]): float(f["net_return"]) for f in folds}
    rets = pd.Series(0.0, index=cal)
    for year, ann in annual.items():
        mask = cal.year == year
        n = int(mask.sum())
        if n == 0:
            continue
        if 1 + ann <= 0:
            daily = -1.0
        else:
            daily = (1.0 + ann) ** (1.0 / n) - 1.0
        rets.loc[mask] = daily
    return rets


def equity_direction_signal(cal: pd.DatetimeIndex) -> pd.Series:
    """Directional signal {-1,0,+1} for the equity bot, per day.

    Approximation: the per-fold annual net_return sign is held constant for
    every day in that year. CAVEAT: real daily LightGBM signal direction
    would be more dispersed; this overstates correlation within years.
    """
    folds = json.loads(EQUITY_FOLDS.read_text())
    annual = {int(f["test_year"]): float(f["net_return"]) for f in folds}
    sig = pd.Series(0, index=cal, dtype=int)
    for year, ann in annual.items():
        mask = cal.year == year
        if ann > 0:
            sig.loc[mask] = 1
        elif ann < 0:
            sig.loc[mask] = -1
    return sig


def btc_direction_signal(bars: pd.DataFrame) -> pd.Series:
    """1 when BTC bot is long (golden cross), 0 otherwise. Long-only -> never -1."""
    sig = golden_cross_signals(bars, BTC_CFG["fast"], BTC_CFG["slow"]).fillna(0).astype(int)
    return pd.Series(sig.values, index=pd.DatetimeIndex(bars["timestamp"]))


def forex_direction_signal(pair_signals: dict[str, pd.Series],
                           cal: pd.DatetimeIndex) -> pd.Series:
    """1 if 2+ of the 3 forex pairs are long that day, 0 otherwise."""
    aligned = pd.DataFrame(
        {name: s.reindex(cal).fillna(0).astype(int) for name, s in pair_signals.items()}
    )
    return (aligned.sum(axis=1) >= 2).astype(int)


def build_consensus(equity_sig: pd.Series, btc_sig: pd.Series,
                    forex_sig: pd.Series) -> pd.DataFrame:
    """consensus = sum of per-bot directional signs. magnitude = |consensus|.

    BTC and forex are long-only (0 or +1), so they only contribute on the
    bullish side. Bears come purely from equity.
    """
    df = pd.DataFrame({"equity": equity_sig, "btc": btc_sig, "forex": forex_sig})
    df = df.fillna(0).astype(int)
    df["consensus"] = df.sum(axis=1)
    df["magnitude"] = df["consensus"].abs()
    df["multiplier"] = df["magnitude"].map(CONSENSUS_MULT).fillna(1.0)
    return df


def simulate_combined(btc_rets: pd.Series, forex_rets: pd.Series,
                      equity_rets: pd.Series) -> dict:
    """Day-by-day combined equity walk with FTMO daily clip + 10% halt."""
    idx = sorted(set(btc_rets.index) | set(forex_rets.index) | set(equity_rets.index))
    df = pd.DataFrame({
        "btc": btc_rets.reindex(idx).fillna(0.0),
        "forex": forex_rets.reindex(idx).fillna(0.0),
        "equity_bot": equity_rets.reindex(idx).fillna(0.0),
    })
    df = df[df.index.year >= START_YEAR]
    df["combined_raw"] = df.sum(axis=1)
    df["combined"] = df["combined_raw"].clip(lower=-FTMO_DAILY_LOSS_PCT)
    df["clipped"] = df["combined_raw"] < -FTMO_DAILY_LOSS_PCT
    # Near-miss: daily loss within 1pp of the FTMO 5% cap.
    df["near_5pct"] = (df["combined_raw"] < -0.04) & (df["combined_raw"] >= -FTMO_DAILY_LOSS_PCT)

    eq = INITIAL_EQUITY
    floor = INITIAL_EQUITY * (1 - FTMO_OVERALL_LOSS_PCT)
    near_10pct = 0
    halt = None
    curve = []
    for date, row in df.iterrows():
        if halt is not None:
            curve.append(eq)
            continue
        eq *= (1 + row["combined"])
        # Near-miss on overall: equity within 1pp of 10% floor.
        if eq < INITIAL_EQUITY * (1 - 0.09) and eq >= floor:
            near_10pct += 1
        if eq < floor:
            halt = date
        curve.append(eq)
    df["equity"] = curve

    df["year"] = df.index.year
    yearly = df.groupby("year", group_keys=False).apply(
        lambda g: (1 + g["combined"]).prod() - 1, include_groups=False,
    )
    yearly_dd = df.groupby("year", group_keys=False).apply(
        lambda g: ((g["equity"] / g["equity"].cummax()) - 1).min(),
        include_groups=False,
    )

    n_years = len(df) / 365.25
    cagr_g = (eq / INITIAL_EQUITY) ** (1 / max(n_years, 1e-9)) - 1
    sharpe = (df["combined"].mean() / df["combined"].std() * np.sqrt(252)
              if df["combined"].std() > 0 else 0.0)
    peak = df["equity"].cummax()
    max_dd = float(((peak - df["equity"]) / peak).max())
    worst_day = float(df["combined"].min())

    return {
        "df": df,
        "yearly": yearly,
        "yearly_dd": yearly_dd,
        "final_equity": eq,
        "cagr_gross": cagr_g,
        "sharpe": sharpe,
        "max_dd": max_dd,
        "worst_day": worst_day,
        "n_clipped": int(df["clipped"].sum()),
        "n_near_5pct": int(df["near_5pct"].sum()),
        "n_near_10pct": near_10pct,
        "halt": halt,
        "n_years": n_years,
    }


def run_mode(label: str, multiplier: pd.Series | None) -> dict:
    """Run the 3-bot combined sim. multiplier=None means baseline (1.0x)."""
    logger.info("Running mode: %s", label)
    btc_bars = fetch("BTC-USD")
    btc_rets, _, _ = backtest_with_entry_multiplier(
        btc_bars, BTC_CFG["size_pct"],
        BTC_CFG["fast"], BTC_CFG["slow"], BTC_CFG["atr_mult"],
        BTC_CFG["cost_rt_bps"], BTC_CFG["slip_bps"],
        entry_multiplier=multiplier,
    )

    forex_pair_rets = {}
    for cfg in FOREX_PAIRS:
        bars = fetch(cfg["yf"])
        rets, _, _ = backtest_with_entry_multiplier(
            bars, cfg["size_pct"],
            cfg["fast"], cfg["slow"], cfg["atr_mult"],
            FOREX_COSTS["cost_rt_bps"], FOREX_COSTS["slip_bps"],
            entry_multiplier=multiplier,
        )
        forex_pair_rets[cfg["name"]] = rets

    fx_idx = sorted(set().union(*[r.index for r in forex_pair_rets.values()]))
    fx_combined = pd.DataFrame(
        {n: r.reindex(fx_idx).fillna(0.0) for n, r in forex_pair_rets.items()}
    ).sum(axis=1)

    cal = pd.DatetimeIndex(sorted(set(btc_rets.index) | set(fx_combined.index)))

    if multiplier is not None:
        # Equity bot's daily return uniform; multiplier scales NEW ENTRIES only.
        # Approximation: equity bot fires roughly daily (high cadence — ~25-30
        # trades/yr per the README), so we apply a blended multiplier:
        # new-entry days take the multiplier, hold days don't. With ~30
        # entries/yr / 250 trading days = 12% of days are new-entry days. We
        # approximate equity-bot direct exposure by scaling 12% of each year's
        # daily return by the multiplier, leaving 88% unchanged.
        equity_base = equity_daily_returns(cal)
        # Uniform fold-spread already baked in; per-day mult averaged across the
        # ~12% of new-entry days.
        avg_mult_per_day = (multiplier.reindex(cal).fillna(1.0) * 0.12 + 0.88)
        equity_rets = equity_base * avg_mult_per_day
    else:
        equity_rets = equity_daily_returns(cal)

    sim = simulate_combined(btc_rets, fx_combined, equity_rets)
    sim["label"] = label
    return sim


def consensus_distribution(consensus_df: pd.DataFrame) -> dict:
    """Return distribution of |consensus| values within the test window."""
    in_window = consensus_df[consensus_df.index.year >= START_YEAR]
    counts = Counter(in_window["magnitude"].values)
    total = sum(counts.values())
    return {int(k): (counts[k], counts[k] / total * 100) for k in sorted(counts)}


def yearly_breakdown_table(sims: dict[str, dict]) -> pd.DataFrame:
    rows = {}
    for year in sorted(sims["baseline"]["yearly"].index):
        row = {}
        for label, sim in sims.items():
            row[f"{label}_ret"] = sim["yearly"].get(year, 0.0) * 100
            row[f"{label}_dd"] = sim["yearly_dd"].get(year, 0.0) * 100
        rows[int(year)] = row
    return pd.DataFrame.from_dict(rows, orient="index")


def main() -> None:
    logger.info("Building per-bot direction signals 2013-2026...")
    btc_bars = fetch("BTC-USD")
    btc_sig_full = btc_direction_signal(btc_bars)

    forex_pair_sigs = {}
    for cfg in FOREX_PAIRS:
        bars = fetch(cfg["yf"])
        forex_pair_sigs[cfg["name"]] = golden_cross_signals(
            bars, cfg["fast"], cfg["slow"]
        ).fillna(0).astype(int).set_axis(pd.DatetimeIndex(bars["timestamp"]))

    cal = pd.DatetimeIndex(sorted(
        set(btc_sig_full.index)
        | set().union(*[s.index for s in forex_pair_sigs.values()])
    ))
    cal = cal[cal.year >= 2013]

    eq_sig = equity_direction_signal(cal)
    btc_sig = btc_sig_full.reindex(cal).fillna(0).astype(int)
    fx_sig = forex_direction_signal(forex_pair_sigs, cal)

    consensus = build_consensus(eq_sig, btc_sig, fx_sig)
    multiplier_series = consensus["multiplier"].copy()

    logger.info("Running BASELINE (no consensus modulation)...")
    sim_base = run_mode("baseline", multiplier=None)
    logger.info("Running CONSENSUS_SIZED (multiplier on new entries)...")
    sim_cons = run_mode("consensus_sized", multiplier=multiplier_series)

    sims = {"baseline": sim_base, "consensus_sized": sim_cons}

    # ---------------- Reporting ----------------
    print("\n" + "=" * 110)
    print("CONSENSUS SIZING TEST — 3-bot portfolio (FX_DBL_BTC15 + CHFJPY)")
    print(f"  Window: {START_YEAR}-2026 | Initial $100K | Live mult 60% | Trader split 80%")
    print(f"  Sizing schedule: |c|=3 -> 1.00x  |c|=2 -> 0.85x  |c|=1 -> 0.65x  |c|=0 -> 0.50x")
    print("=" * 110)

    # Top-level comparison table
    rows = []
    for label, sim in sims.items():
        cagr_g = sim["cagr_gross"]
        cagr_l = cagr_g * LIVE_DEGRADATION
        annual_l = INITIAL_EQUITY * cagr_l * TRADER_SPLIT
        median_g = float(sim["yearly"].median())
        worst_y = float(sim["yearly"].min())
        worst_y_idx = int(sim["yearly"].idxmin())
        rows.append({
            "Mode": label,
            "CAGR_g":  f"{cagr_g*100:+.2f}%",
            "CAGR_l":  f"{cagr_l*100:+.2f}%",
            "Annual$": f"${annual_l:>7,.0f}",
            "Median$_l": f"${INITIAL_EQUITY*median_g*LIVE_DEGRADATION*TRADER_SPLIT:>7,.0f}",
            "Sharpe":  f"{sim['sharpe']:.2f}",
            "MaxDD":   f"{sim['max_dd']*100:.2f}%",
            "WorstDay": f"{sim['worst_day']*100:+.2f}%",
            "WorstYr": f"{worst_y*100:+.2f}% ({worst_y_idx})",
            "FTMOclips": sim["n_clipped"],
            "Near5%":  sim["n_near_5pct"],
            "Near10%": sim["n_near_10pct"],
            "Halt":    "YES" if sim["halt"] else "no",
        })
    print("\n--- 2-config comparison ---")
    print(pd.DataFrame(rows).to_string(index=False))

    # Per-year breakdown
    print("\n--- Per-year returns (gross %) and per-year max DD (%) ---")
    yt = yearly_breakdown_table(sims)
    print(yt.round(2).to_string())

    # Consensus state distribution
    print("\n--- |Consensus| distribution across test window ---")
    dist = consensus_distribution(consensus)
    total_days = sum(c for c, _ in dist.values())
    for k, (c, pct) in dist.items():
        mult = CONSENSUS_MULT[k]
        print(f"  |c|={k} : {c:>4d} days ({pct:5.2f}%)  ->  {mult:.2f}x  size mult")
    print(f"  Total : {total_days} bars")

    # 2017 BTC bull and 2018 chop diagnostics
    print("\n--- Diagnostic years ---")
    for year in DIAGNOSTIC_YEARS:
        b = sim_base["yearly"].get(year, float("nan")) * 100
        c = sim_cons["yearly"].get(year, float("nan")) * 100
        b_dd = sim_base["yearly_dd"].get(year, float("nan")) * 100
        c_dd = sim_cons["yearly_dd"].get(year, float("nan")) * 100
        delta = c - b
        delta_dd = c_dd - b_dd
        print(f"  {year}: baseline {b:+6.2f}% (DD {b_dd:5.2f}%) | "
              f"consensus {c:+6.2f}% (DD {c_dd:5.2f}%) | "
              f"deltaR {delta:+5.2f}pp deltaDD {delta_dd:+5.2f}pp")

    # Decision
    dd_change = (sim_cons["max_dd"] - sim_base["max_dd"]) / sim_base["max_dd"]
    inc_change = (
        (sim_cons["cagr_gross"] - sim_base["cagr_gross"])
        / sim_base["cagr_gross"]
    )

    print("\n--- VERDICT ---")
    print(f"  Max DD change vs baseline      : {dd_change*100:+.2f}%  "
          f"(target: <= -10%)")
    print(f"  Income (CAGR) change vs base   : {inc_change*100:+.2f}%  "
          f"(target: >= -5%)")

    # PASS criteria: DD reduction >=10% AND income loss <=5%.
    pass_dd = dd_change <= -0.10
    pass_inc = inc_change >= -0.05
    if pass_dd and pass_inc:
        print(f"  RESULT: PASS — defensive trade satisfied.")
    else:
        miss = []
        if not pass_dd:
            miss.append(f"DD only {dd_change*100:+.2f}% (need <=-10%)")
        if not pass_inc:
            miss.append(f"Income {inc_change*100:+.2f}% (need >=-5%)")
        print(f"  RESULT: FAIL — {' ; '.join(miss)}")

    print()


if __name__ == "__main__":
    main()
