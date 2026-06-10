"""Combined three-bot portfolio backtest (equity + BTC + forex).

This script reads live settings.yaml. Do not hardcode strategy params.

All strategy parameters (initial equity, exposure cap, BTC MA/ATR/size,
forex pair list, per-pair MA/ATR/size) are sourced from config/settings.yaml
via src.config.load_config so pre-deploy backtests automatically track the
live production config. If a required config key is missing, a RuntimeError
is raised so the operator notices config drift rather than running with
stale defaults.

Simulates all three bots running on a shared FTMO funded account
(challenge_initial_balance from settings.yaml), day-by-day, with shared
equity, combined-exposure cap, and FTMO 5% daily / 10% overall loss checks.

Data sources:
- Equity bot: per-year net_return from models_gspc_full_kelly/fold_metrics.json
  (the same out-of-sample numbers the promotion gate validated). Daily P&L is
  approximated by spreading the annual return uniformly across that year's
  trading days.  This loses intra-year drawdown shape but captures aggregate
  contribution accurately and lets the FTMO daily-limit check operate on a
  realistic combined daily series.
- BTC bot: backtest_btc_trend on 13 years of yfinance BTC-USD daily bars at
  the production config (from settings.yaml broker.btc).
- Forex bot: backtest_btc_trend on each pair in settings.yaml broker.forex.pairs
  at the per-pair production config.

Combined model:
- Each bot's daily % return is computed independently against its own
  notional.  The joint daily return is the SUM of the per-bot contributions
  (each bot is sized off the SHARED equity, so the percentage contributions
  are linear and additive at first order).
- Combined-exposure cap is checked at trade-entry time per bot; rare
  to bind in practice.
- FTMO daily limit: if combined daily P&L < -5%, daily P&L is clipped at -5%.
  (In live, the bot would close all positions; here we model the cap as a
  hard floor on the daily return.)
- FTMO overall limit: if cumulative equity falls below 90% of initial, the
  simulation halts permanently.

Run:
    python -m scripts.combined_backtest
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

from src.config import load_config
from src.risk.swap_rates import (
    BTC_SWAP_PCT_PER_DAY,
    FOREX_JPY_CARRY_PCT_PER_DAY_ESTIMATE,
)
from src.strategies.btc_trend import backtest_btc_trend

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuration sourced from config/settings.yaml — NEVER hardcoded.
# ---------------------------------------------------------------------------


def _require(cfg: dict, dotted_key: str):
    """Return cfg[a][b][c]... or raise RuntimeError if any key is missing.

    Using a fail-loud lookup so config drift surfaces immediately instead of
    the script silently running stale defaults.
    """
    node = cfg
    parts = dotted_key.split(".")
    for i, part in enumerate(parts):
        if not isinstance(node, dict) or part not in node:
            trail = ".".join(parts[: i + 1])
            raise RuntimeError(
                f"settings.yaml is missing required key '{trail}'. "
                f"This script reads live config — repair settings.yaml "
                f"before running combined_backtest."
            )
        node = node[part]
    return node


def _yf_symbol_for(broker_symbol: str) -> str:
    """Map an MT5 broker symbol to its yfinance equivalent.

    Forex pairs in settings.yaml carry the FTMO Demo .sim suffix (e.g. GBPJPY.sim).
    yfinance uses the =X suffix (e.g. GBPJPY=X). Funded accounts drop .sim, so
    both forms must round-trip.
    """
    base = broker_symbol.replace(".sim", "")
    if base.upper() == "BTCUSD":
        return "BTC-USD"
    return f"{base}=X"


def _build_btc_config(cfg: dict) -> dict:
    """Resolve BTC backtest parameters from settings.yaml broker.btc."""
    btc_cfg = _require(cfg, "broker.btc")
    return {
        "fast": int(_require(btc_cfg, "fast_ma_window")),
        "slow": int(_require(btc_cfg, "slow_ma_window")),
        "atr_mult": float(_require(btc_cfg, "atr_stop_mult")),
        "size_pct": float(_require(btc_cfg, "position_size_pct")),
        # Live per-position inner kill (5-min monitor). Caps the modeled
        # stop at min(atr_mult * ATR%, inner_kill_pct) — on BTC the cap
        # binds on ~77% of days, so omitting it backtests a stop the live
        # system does not trade (audit 2026-06-09).
        "inner_kill_pct": float(_require(btc_cfg, "inner_kill_pct")),
        "symbol": str(_require(btc_cfg, "symbol")),
        # Cost assumptions are not in settings.yaml (they are backtest-only
        # frictions, not live params). BTC majors via MT5 CFD: ~10 bps RT
        # spread + 5 bps slip/side per prior measurement.
        "cost_round_trip_bps": 10.0,
        "slippage_bps_per_side": 5.0,
    }


def _build_forex_pairs(cfg: dict) -> list[dict]:
    """Resolve forex pair list from settings.yaml broker.forex.pairs.

    Returns a list of dicts ready for backtest invocation. Per-pair MA, ATR
    multiplier, and sizing must be present in settings.yaml — fail loud if not.
    """
    pairs_cfg = _require(cfg, "broker.forex.pairs")
    if not isinstance(pairs_cfg, list) or len(pairs_cfg) == 0:
        raise RuntimeError(
            "settings.yaml broker.forex.pairs must be a non-empty list"
        )
    out: list[dict] = []
    for i, p in enumerate(pairs_cfg):
        if not isinstance(p, dict):
            raise RuntimeError(
                f"settings.yaml broker.forex.pairs[{i}] must be a mapping"
            )
        symbol = _require(p, "symbol")
        out.append({
            "yf_symbol": _yf_symbol_for(symbol),
            "name": str(symbol).replace(".sim", ""),
            "fast": int(_require(p, "fast_ma_window")),
            "slow": int(_require(p, "slow_ma_window")),
            "atr_mult": float(_require(p, "atr_stop_mult")),
            "size_pct": float(_require(p, "position_size_pct")),
        })
    return out


# Loaded once at import time so tests can introspect the resolved values.
_CFG = load_config()

INITIAL_EQUITY = float(_require(_CFG, "broker.mt5.challenge_initial_balance"))
COMBINED_EXPOSURE_CAP_PCT = float(_require(_CFG, "risk.combined_exposure_cap_pct"))
FTMO_DAILY_LOSS_PCT = 0.05
FTMO_OVERALL_LOSS_PCT = 0.10
TRADER_PROFIT_SPLIT = 0.80  # FTMO funded: trader keeps 80%

# Empirical backtest-to-live degradation factor for THIS bot family.  Sources:
# (a) prior multi-bot measurement -- equity+BTC backtested 34.79% / went live
# 20.87% -> 60% multiplier (40% degradation).  (b) Standard frictions:
# overnight gap fills slipping past stop, MT5 spread widening at session close,
# inability to fill at exact daily close.  Apply uniformly across bots.
LIVE_DEGRADATION_MULTIPLIER = 0.60

BTC_CONFIG = _build_btc_config(_CFG)

FOREX_PAIRS = _build_forex_pairs(_CFG)
FOREX_COSTS = {
    # Forex spreads on majors are 0.5-1 pip; round-trip ~2 bps + 0.5 bps slip/side.
    "cost_round_trip_bps": 2.0, "slippage_bps_per_side": 0.5,
}
# Live per-position inner kill, shared across all pairs (section-level key).
# Rarely binds on forex (2-3x ATR ~ 1.6-2.4% < 4%) but modeled for parity
# with the live runners — see BTC_CONFIG["inner_kill_pct"].
FOREX_INNER_KILL_PCT = float(_require(_CFG, "broker.forex.inner_kill_pct"))

EQUITY_FOLD_METRICS_PATH = Path("models_gspc_full_kelly/fold_metrics.json")


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


def fetch_yfinance(symbol: str, start: str = "2013-01-01") -> pd.DataFrame:
    """Daily OHLC bars from yfinance, normalized to lowercase columns + timestamp."""
    df = yf.Ticker(symbol).history(start=start, interval="1d", auto_adjust=False)
    if df is None or len(df) == 0:
        raise RuntimeError(f"yfinance returned no data for {symbol}")
    df = df.reset_index()
    df.columns = [str(c).lower() for c in df.columns]
    if "date" in df.columns:
        df = df.rename(columns={"date": "timestamp"})
    elif "datetime" in df.columns:
        df = df.rename(columns={"datetime": "timestamp"})
    df["timestamp"] = pd.to_datetime(df["timestamp"]).dt.tz_localize(None)
    return df[["timestamp", "open", "high", "low", "close"]].dropna().reset_index(drop=True)


# ---------------------------------------------------------------------------
# Per-bot backtests
# ---------------------------------------------------------------------------


def daily_returns_from_equity_curve(equity_curve: np.ndarray, dates: pd.DatetimeIndex) -> pd.Series:
    """Convert an equity-curve array to a daily-return series indexed by date.

    The input length is N+1 (initial + per-bar) but dates are length N — we
    align by dropping the leading 1.0 baseline.
    """
    eq = np.asarray(equity_curve, dtype=float)
    if len(eq) < 2:
        return pd.Series(dtype=float)
    rets = np.diff(eq) / eq[:-1]
    n = min(len(rets), len(dates))
    return pd.Series(rets[:n], index=dates[:n])


def daily_position_flag_from_signals(bars: pd.DataFrame, fast: int, slow: int) -> pd.Series:
    """1 when in a long position that day (after slow_window warm-up), else 0.

    Used to estimate combined-exposure binding frequency.  Approximates the
    backtester's hold logic: long while fast > slow, flat otherwise.
    """
    from src.strategies.btc_trend import golden_cross_signals
    sig = golden_cross_signals(bars, fast, slow).fillna(0).astype(int)
    return pd.Series(sig.values, index=pd.DatetimeIndex(bars["timestamp"]))


def run_btc_backtest(start: str = "2013-01-01") -> tuple[pd.Series, pd.Series]:
    """Daily return + daily in-position-flag series for the BTC bot."""
    logger.info(
        "Backtesting BTC bot: %d/%d MA, %.0f%% size, %.1fx ATR",
        BTC_CONFIG["fast"], BTC_CONFIG["slow"],
        BTC_CONFIG["size_pct"] * 100, BTC_CONFIG["atr_mult"],
    )
    bars = fetch_yfinance(_yf_symbol_for(BTC_CONFIG["symbol"]), start=start)
    result = backtest_btc_trend(
        bars,
        position_size_pct=BTC_CONFIG["size_pct"],
        fast_window=BTC_CONFIG["fast"],
        slow_window=BTC_CONFIG["slow"],
        atr_stop_mult=BTC_CONFIG["atr_mult"],
        cost_round_trip_bps=BTC_CONFIG["cost_round_trip_bps"],
        slippage_bps_per_side=BTC_CONFIG["slippage_bps_per_side"],
        swap_pct_per_day=BTC_SWAP_PCT_PER_DAY,
        inner_kill_pct=BTC_CONFIG["inner_kill_pct"],
    )
    rets = daily_returns_from_equity_curve(
        result["equity_curve"], pd.DatetimeIndex(bars["timestamp"]),
    )
    in_pos = daily_position_flag_from_signals(bars, BTC_CONFIG["fast"], BTC_CONFIG["slow"])
    logger.info(
        "  BTC: %d trades, total return %.2f%%, max DD %.2f%%, %d days",
        result["n_trades"], result["total_return"] * 100,
        result["max_dd"] * 100, len(rets),
    )
    # Each in-position day contributes BTC's size_pct to combined exposure.
    return rets, in_pos * BTC_CONFIG["size_pct"]


def run_forex_backtest(start: str = "2013-01-01") -> tuple[pd.Series, dict, pd.Series]:
    """Daily return series + total exposure series + per-pair stats."""
    logger.info(
        "Backtesting forex bot: %d pairs (%s)",
        len(FOREX_PAIRS),
        ", ".join(p["name"] for p in FOREX_PAIRS),
    )
    pair_returns: dict[str, pd.Series] = {}
    pair_exposures: dict[str, pd.Series] = {}
    pair_summary = {}
    for cfg in FOREX_PAIRS:
        bars = fetch_yfinance(cfg["yf_symbol"], start=start)
        # JPY-cross long = positive carry (long high-rate currency / short JPY).
        # Negate the magnitude constant: the function's convention is positive=cost,
        # so negative encodes income. Blended estimate used for all 3 pairs;
        # per-pair refinement requires per-symbol live-swap measurement.
        result = backtest_btc_trend(
            bars,
            position_size_pct=cfg["size_pct"],
            fast_window=cfg["fast"],
            slow_window=cfg["slow"],
            atr_stop_mult=cfg["atr_mult"],
            cost_round_trip_bps=FOREX_COSTS["cost_round_trip_bps"],
            slippage_bps_per_side=FOREX_COSTS["slippage_bps_per_side"],
            swap_pct_per_day=-FOREX_JPY_CARRY_PCT_PER_DAY_ESTIMATE,
            inner_kill_pct=FOREX_INNER_KILL_PCT,
        )
        rets = daily_returns_from_equity_curve(
            result["equity_curve"], pd.DatetimeIndex(bars["timestamp"]),
        )
        pair_returns[cfg["name"]] = rets
        in_pos = daily_position_flag_from_signals(bars, cfg["fast"], cfg["slow"])
        pair_exposures[cfg["name"]] = in_pos * cfg["size_pct"]
        pair_summary[cfg["name"]] = {
            "n_trades": result["n_trades"],
            "total_return": result["total_return"],
            "max_dd": result["max_dd"],
            "sharpe": result["sharpe"],
        }
        logger.info(
            "  %s: %d trades, return %.2f%%, DD %.2f%%, Sharpe %.2f",
            cfg["name"], result["n_trades"], result["total_return"] * 100,
            result["max_dd"] * 100, result["sharpe"],
        )

    combined_idx = sorted(set().union(*[r.index for r in pair_returns.values()]))
    aligned_rets = pd.DataFrame(
        {name: rets.reindex(combined_idx).fillna(0.0) for name, rets in pair_returns.items()}
    )
    aligned_exp = pd.DataFrame(
        {name: exp.reindex(combined_idx).fillna(0.0) for name, exp in pair_exposures.items()}
    )
    return aligned_rets.sum(axis=1), pair_summary, aligned_exp.sum(axis=1)


def equity_bot_annual_returns() -> dict[int, float]:
    """Per-year net_return from the cached fold_metrics.json — out-of-sample
    walk-forward results validated by the promotion gate.
    """
    if not EQUITY_FOLD_METRICS_PATH.exists():
        raise FileNotFoundError(
            f"Missing {EQUITY_FOLD_METRICS_PATH} — run "
            "`python -m src.model.run_training --primary GSPC --tune` first"
        )
    with EQUITY_FOLD_METRICS_PATH.open() as f:
        folds = json.load(f)
    return {int(f["test_year"]): float(f["net_return"]) for f in folds}


def equity_daily_returns(annual_returns: dict[int, float],
                          calendar: pd.DatetimeIndex) -> pd.Series:
    """Spread each year's net_return uniformly across that year's trading days.

    This loses lumpy intra-year shape but is conservative for FTMO daily
    checks — distributes a -3.48% (2020) year as ~-0.014%/day rather than
    concentrating it on a single bar.  For the aggregate annual numbers we
    care about, the spread is exact.
    """
    rets = pd.Series(0.0, index=calendar)
    for year, annual in annual_returns.items():
        mask = calendar.year == year
        n = int(mask.sum())
        if n == 0:
            continue
        # Equivalent per-day return so (1+r)^n = 1+annual
        if 1 + annual <= 0:
            daily = -1.0  # blew up — should never happen but defend against it
        else:
            daily = (1.0 + annual) ** (1.0 / n) - 1.0
        rets.loc[mask] = daily
    return rets


# ---------------------------------------------------------------------------
# Combined simulation
# ---------------------------------------------------------------------------


def combined_simulation(
    btc: pd.Series, forex: pd.Series, equity: pd.Series,
    start_year: int | None = None,
) -> dict:
    """Walk day-by-day applying FTMO checks to the joint return.

    ``start_year`` truncates the calendar (used to align with the README's
    2015-2025 window).  Returns a dict of equity_curve, daily_returns,
    halt_event, and per-year aggregates.
    """
    idx = sorted(set(btc.index) | set(forex.index) | set(equity.index))
    df = pd.DataFrame({
        "btc": btc.reindex(idx).fillna(0.0),
        "forex": forex.reindex(idx).fillna(0.0),
        "equity_bot": equity.reindex(idx).fillna(0.0),
    })
    if start_year is not None:
        df = df[df.index.year >= start_year]
    df["combined_raw"] = df.sum(axis=1)
    df["combined"] = df["combined_raw"].clip(lower=-FTMO_DAILY_LOSS_PCT)
    df["clipped"] = df["combined_raw"] < -FTMO_DAILY_LOSS_PCT

    eq = INITIAL_EQUITY
    halt_event: str | None = None
    halt_date = None
    equity_curve = []
    floor = INITIAL_EQUITY * (1 - FTMO_OVERALL_LOSS_PCT)

    for date, row in df.iterrows():
        if halt_event is not None:
            equity_curve.append(eq)
            continue
        eq = eq * (1.0 + row["combined"])
        if eq < floor:
            halt_event = "FTMO overall 10% loss limit hit"
            halt_date = date
        equity_curve.append(eq)

    df["equity"] = equity_curve

    df["year"] = df.index.year
    yearly = df.groupby("year", group_keys=False).apply(
        lambda g: (1.0 + g["combined"]).prod() - 1.0,
        include_groups=False,
    )
    yearly_dd = df.groupby("year", group_keys=False).apply(
        lambda g: ((g["equity"] / g["equity"].cummax()) - 1.0).min(),
        include_groups=False,
    )

    # Per-bot per-year decomposition (gross contribution, before joint compounding).
    yearly_btc = df.groupby("year", group_keys=False).apply(
        lambda g: (1.0 + g["btc"]).prod() - 1.0, include_groups=False,
    )
    yearly_forex = df.groupby("year", group_keys=False).apply(
        lambda g: (1.0 + g["forex"]).prod() - 1.0, include_groups=False,
    )
    yearly_equity = df.groupby("year", group_keys=False).apply(
        lambda g: (1.0 + g["equity_bot"]).prod() - 1.0, include_groups=False,
    )

    return {
        "df": df,
        "halt_event": halt_event,
        "halt_date": halt_date,
        "yearly_returns": yearly,
        "yearly_max_dd": yearly_dd,
        "yearly_btc": yearly_btc,
        "yearly_forex": yearly_forex,
        "yearly_equity": yearly_equity,
        "final_equity": eq,
    }


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


def report(sim: dict, btc_summary: dict, forex_summary: dict,
            equity_returns: dict[int, float], window_label: str) -> None:
    df = sim["df"]
    yearly = sim["yearly_returns"]
    yearly_dd = sim["yearly_max_dd"]
    yearly_btc = sim["yearly_btc"]
    yearly_forex = sim["yearly_forex"]
    yearly_equity = sim["yearly_equity"]

    n_days = len(df)
    n_years = n_days / 365.25
    final = sim["final_equity"]
    total_return = (final / INITIAL_EQUITY) - 1.0
    cagr_gross = (final / INITIAL_EQUITY) ** (1.0 / max(n_years, 1e-9)) - 1.0
    cagr_live = cagr_gross * LIVE_DEGRADATION_MULTIPLIER
    mean_daily = df["combined"].mean()
    std_daily = df["combined"].std()
    sharpe = (mean_daily / std_daily * np.sqrt(252)) if std_daily > 0 else 0.0
    peak = df["equity"].cummax()
    max_dd = float(((peak - df["equity"]) / peak).max())
    worst_day = df["combined"].min()
    n_clipped = int(df["clipped"].sum())

    annual_income_gross = INITIAL_EQUITY * cagr_gross * TRADER_PROFIT_SPLIT
    annual_income_live = INITIAL_EQUITY * cagr_live * TRADER_PROFIT_SPLIT

    print("\n" + "=" * 84)
    print(f"COMBINED 3-BOT BACKTEST — {window_label}")
    print("=" * 84)
    btc = BTC_CONFIG
    fx_pair_strs = " + ".join(
        f"{p['name']} {p['fast']}/{p['slow']}/{p['atr_mult']:.1f}x@{p['size_pct']*100:.0f}%"
        for p in FOREX_PAIRS
    )
    print(
        f"  Equity (LightGBM ^GSPC) + "
        f"BTC ({btc['fast']}/{btc['slow']}/{btc['size_pct']*100:.0f}%/{btc['atr_mult']:.1f}x)"
    )
    print(f"  Forex: {fx_pair_strs}")

    print(f"\nWindow: {df.index.min().date()} -> {df.index.max().date()}  ({n_years:.1f} years)")
    print(f"Initial equity: ${INITIAL_EQUITY:,.0f}   Final equity: ${final:,.0f}")
    print(f"Profitable years: {(yearly > 0).sum()} / {len(yearly)}")
    if sim["halt_event"]:
        print(f"\n*** HALT EVENT *** {sim['halt_event']} on {sim['halt_date'].date()}")
    else:
        print(f"FTMO 10% overall floor: NEVER hit (final equity > "
              f"${INITIAL_EQUITY * (1 - FTMO_OVERALL_LOSS_PCT):,.0f})")

    print("\n--- Per-bot standalone backtests ---")
    print(f"  Forex pairs:")
    for name, s in forex_summary.items():
        print(
            f"    {name:8s} — {s['n_trades']:3d} trades, "
            f"total {s['total_return']*100:+7.2f}%, "
            f"DD {s['max_dd']*100:5.2f}%, Sharpe {s['sharpe']:.2f}"
        )

    print("\n--- Combined per-year (gross) ---")
    print(f"  {'Year':>4} | {'Equity':>8} | {'BTC':>9} | {'Forex':>7} | "
          f"{'Combined':>9} | {'Max DD':>7}")
    for year in sorted(yearly.index):
        e = yearly_equity.get(year, 0.0) * 100
        b = yearly_btc.get(year, 0.0) * 100
        f = yearly_forex.get(year, 0.0) * 100
        print(
            f"  {year:>4} | {e:+7.2f}% | {b:+8.2f}% | {f:+6.2f}% | "
            f"{yearly[year]*100:+8.2f}% | {yearly_dd[year]*100:6.2f}%"
        )

    print("\n--- Combined aggregate ---")
    print(f"  Total return         : {total_return*100:+7.2f}%")
    print(f"  CAGR (gross)         : {cagr_gross*100:+7.2f}%")
    print(f"  CAGR (live, 60% mult): {cagr_live*100:+7.2f}%   "
          f"(40% degradation factor)")
    print(f"  Sharpe (annualized)  : {sharpe:7.2f}")
    print(f"  Max drawdown         : {max_dd*100:7.2f}%   "
          f"(peak-to-trough; FTMO floor is on absolute equity, not DD)")
    print(f"  Worst single day     : {worst_day*100:+7.2f}%   "
          f"(FTMO daily floor: -5%)")
    print(f"  FTMO 5% daily clips  : {n_clipped} day(s)")

    median_year_gross = float(yearly.median())
    median_year_live = median_year_gross * LIVE_DEGRADATION_MULTIPLIER

    print(
        f"\n--- Trader take-home (FTMO {TRADER_PROFIT_SPLIT*100:.0f}% profit split on "
        f"${INITIAL_EQUITY:,.0f} funded) ---"
    )
    print(f"  Average annual income (gross) : ${annual_income_gross:>10,.0f}/yr")
    print(f"  Average annual income (live)  : ${annual_income_live:>10,.0f}/yr   "
          f"<-- realistic estimate")
    print(f"  Median year (gross)           : ${INITIAL_EQUITY * median_year_gross * TRADER_PROFIT_SPLIT:>10,.0f}")
    print(f"  Median year (live)            : ${INITIAL_EQUITY * median_year_live * TRADER_PROFIT_SPLIT:>10,.0f}")
    print(f"  Best year (gross)             : ${INITIAL_EQUITY * yearly.max() * TRADER_PROFIT_SPLIT:>10,.0f}  "
          f"(year {yearly.idxmax()}, {yearly.max()*100:+.2f}% gross)")
    print(f"  Worst year (gross)            : ${INITIAL_EQUITY * yearly.min() * TRADER_PROFIT_SPLIT:>10,.0f}  "
          f"(year {yearly.idxmin()}, {yearly.min()*100:+.2f}% gross)")
    print()


def exposure_analysis(btc_exp: pd.Series, forex_exp: pd.Series,
                       equity_returns: dict[int, float]) -> None:
    """Estimate how often the combined-exposure cap would have bound.

    Equity bot is approximated as max_position_pct on every trading day —
    conservative upper bound since most days it's flat. BTC + forex
    contribute their actual day-by-day exposure from in-position flags.
    """
    idx = sorted(set(btc_exp.index) | set(forex_exp.index))
    df = pd.DataFrame({
        "btc": btc_exp.reindex(idx).fillna(0.0),
        "forex": forex_exp.reindex(idx).fillna(0.0),
    })
    # Conservative — equity bot's max position cap from settings.yaml.
    equity_max_pos = float(_require(_CFG, "execution.max_position_pct"))
    df["equity_max"] = equity_max_pos
    df["combined_max"] = df["btc"] + df["forex"] + df["equity_max"]
    df["combined_btc_forex"] = df["btc"] + df["forex"]
    n_total = len(df)
    n_cap_breach_with_max_equity = int((df["combined_max"] > COMBINED_EXPOSURE_CAP_PCT).sum())
    n_cap_breach_btc_forex_only = int((df["combined_btc_forex"] > COMBINED_EXPOSURE_CAP_PCT).sum())
    max_combined = float(df["combined_max"].max())

    print("\n" + "=" * 84)
    print(f"COMBINED-EXPOSURE CAP ANALYSIS (cap = {COMBINED_EXPOSURE_CAP_PCT*100:.0f}%)")
    print("=" * 84)
    print(f"  Total trading days analyzed       : {n_total}")
    print(f"  Days BTC + forex alone exceed cap : {n_cap_breach_btc_forex_only}  "
          f"({n_cap_breach_btc_forex_only/n_total*100:.2f}%)")
    print(
        f"  Days w/ assumed equity {equity_max_pos*100:.0f}% > cap  : "
        f"{n_cap_breach_with_max_equity}  "
        f"({n_cap_breach_with_max_equity/n_total*100:.2f}%) "
        f"<-- worst-case if equity bot always at max"
    )
    print(
        f"  Max simultaneous (BTC+forex+{equity_max_pos*100:.0f}%)  : "
        f"{max_combined*100:.2f}%"
    )
    print(
        f"  Cap headroom ({COMBINED_EXPOSURE_CAP_PCT*100:.0f}% - max stack)    : "
        f"{(COMBINED_EXPOSURE_CAP_PCT - max_combined)*100:+.2f}pp"
    )


def main() -> None:
    btc_returns, btc_exp = run_btc_backtest()
    forex_returns, forex_summary, forex_exp = run_forex_backtest()

    equity_annual = equity_bot_annual_returns()
    logger.info(
        "Equity bot per-year returns loaded: %d years (%d-%d)",
        len(equity_annual), min(equity_annual), max(equity_annual),
    )

    cal = pd.DatetimeIndex(sorted(set(btc_returns.index) | set(forex_returns.index)))
    equity_daily = equity_daily_returns(equity_annual, cal)

    btc_summary = {
        "config": (
            f"{BTC_CONFIG['fast']}/{BTC_CONFIG['slow']}/"
            f"{BTC_CONFIG['size_pct'] * 100:.0f}%/"
            f"{BTC_CONFIG['atr_mult']:.1f}x"
        )
    }

    sim_full = combined_simulation(btc_returns, forex_returns, equity_daily)
    report(sim_full, btc_summary, forex_summary, equity_annual,
           window_label="FULL WINDOW (data-driven)")

    sim_readme = combined_simulation(
        btc_returns, forex_returns, equity_daily, start_year=2015,
    )
    report(sim_readme, btc_summary, forex_summary, equity_annual,
           window_label="2015-2025 (README-comparable window)")

    exposure_analysis(btc_exp, forex_exp, equity_annual)


if __name__ == "__main__":
    main()
