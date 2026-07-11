"""Walk-forward stability check for the live BTC + forex configs.

This script reads live settings.yaml. Do not hardcode strategy params.

The NEW config block per symbol is built from config/settings.yaml so
pre-deploy walk-forward validation tracks the live production config
automatically. Required keys must be present — RuntimeError is raised on
missing keys so config drift surfaces immediately.

Critical question: are the live BTC and forex configs genuinely robust,
or curve-fit to the 13-year window?

Test:
  Split 2013-2025 into non-overlapping sub-windows. For each (symbol, config)
  combination, report Sharpe / CAGR / max DD / n_trades in each window. If
  the new config underperforms the OLD config in any single window, the
  single-window result was misleading.

Sub-windows chosen for regime diversity:
  2013-2016 — BTC bull run + recovery
  2017-2019 — BTC bull blowoff -> bear
  2020-2022 — COVID / tightening cycle
  2023-2025 — current era

If a config has positive Sharpe in 3 of 4 windows AND beats the old config in
at least 3 of 4 windows, we keep the new config. Otherwise we revert.

Run: python -m scripts.walk_forward_validation
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import yfinance as yf

from src.config import load_config
from src.strategies.btc_trend import backtest_btc_trend

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# Sub-windows. Boundaries chosen to capture distinct market regimes.
WINDOWS = [
    ("2013-2016", "2013-01-01", "2016-12-31"),
    ("2017-2019", "2017-01-01", "2019-12-31"),
    ("2020-2022", "2020-01-01", "2022-12-31"),
    ("2023-2025", "2023-01-01", "2025-12-31"),
]


def _require(cfg: dict, dotted_key: str):
    """Strict nested-dict accessor — fail loud on missing keys."""
    node = cfg
    parts = dotted_key.split(".")
    for i, part in enumerate(parts):
        if not isinstance(node, dict) or part not in node:
            trail = ".".join(parts[: i + 1])
            raise RuntimeError(
                f"settings.yaml is missing required key '{trail}'. "
                f"This script reads live config — repair settings.yaml "
                f"before running walk_forward_validation."
            )
        node = node[part]
    return node


def _yf_symbol_for(broker_symbol: str) -> str:
    """Map MT5 broker symbol (.sim suffix optional) to yfinance ticker."""
    base = broker_symbol.replace(".sim", "")
    if base.upper() == "BTCUSD":
        return "BTC-USD"
    return f"{base}=X"


# Historical "OLD" baseline configs — frozen for comparison. These are the
# pre-2026-04-26 slow configs that the live (NEW) configs replaced. Not
# read from settings.yaml because they are intentionally a fixed historical
# reference; the NEW side is what tracks live config.
_OLD_BASELINES: dict[str, dict] = {
    "BTC-USD":  {"fast": 30, "slow": 150, "atr_mult": 4.0},
    "GBPJPY=X": {"fast": 50, "slow": 200, "atr_mult": 3.0},
    "USDJPY=X": {"fast": 50, "slow": 150, "atr_mult": 4.0},
    "GBPUSD=X": {"fast": 20, "slow": 100, "atr_mult": 5.0},
    "CHFJPY=X": {"fast": 50, "slow": 200, "atr_mult": 4.0},
}
_BTC_COSTS = {"cost_round_trip_bps": 10.0, "slippage_bps_per_side": 5.0}
_FOREX_COSTS = {"cost_round_trip_bps": 2.0, "slippage_bps_per_side": 0.5}


def _build_tests(cfg: dict) -> list[tuple[str, dict, dict, dict]]:
    """Build the (symbol, OLD, NEW, costs) test tuples from settings.yaml.

    Symbols not currently present in settings.yaml (e.g. GBPUSD, removed
    2026-05-05) are intentionally skipped — only LIVE pairs are walk-forwarded.
    """
    tests: list[tuple[str, dict, dict, dict]] = []

    # BTC
    btc_cfg = _require(cfg, "broker.btc")
    btc_symbol = _yf_symbol_for(_require(btc_cfg, "symbol"))
    btc_new = {
        "fast": int(_require(btc_cfg, "fast_ma_window")),
        "slow": int(_require(btc_cfg, "slow_ma_window")),
        "atr_mult": float(_require(btc_cfg, "atr_stop_mult")),
        "size_pct": float(_require(btc_cfg, "position_size_pct")),
    }
    btc_old = dict(_OLD_BASELINES.get(btc_symbol, _OLD_BASELINES["BTC-USD"]))
    btc_old["size_pct"] = btc_new["size_pct"]
    tests.append((btc_symbol, btc_old, btc_new, _BTC_COSTS))

    # Forex pairs (only those currently in settings.yaml; GBPUSD removed
    # 2026-05-05 is intentionally dropped here).
    pairs_cfg = _require(cfg, "broker.forex.pairs")
    if not isinstance(pairs_cfg, list) or len(pairs_cfg) == 0:
        raise RuntimeError(
            "settings.yaml broker.forex.pairs must be a non-empty list"
        )
    for i, p in enumerate(pairs_cfg):
        if not isinstance(p, dict):
            raise RuntimeError(
                f"settings.yaml broker.forex.pairs[{i}] must be a mapping"
            )
        yf_sym = _yf_symbol_for(_require(p, "symbol"))
        new_cfg = {
            "fast": int(_require(p, "fast_ma_window")),
            "slow": int(_require(p, "slow_ma_window")),
            "atr_mult": float(_require(p, "atr_stop_mult")),
            "size_pct": float(_require(p, "position_size_pct")),
        }
        old_cfg = dict(_OLD_BASELINES.get(yf_sym, {
            "fast": 50, "slow": 200, "atr_mult": 4.0,
        }))
        old_cfg["size_pct"] = new_cfg["size_pct"]
        tests.append((yf_sym, old_cfg, new_cfg, _FOREX_COSTS))

    return tests


_CFG = load_config()
TESTS = _build_tests(_CFG)


def fetch(symbol: str) -> pd.DataFrame:
    df = yf.Ticker(symbol).history(start="2012-01-01", interval="1d", auto_adjust=False)
    df = df.reset_index()
    df.columns = [str(c).lower() for c in df.columns]
    if "date" in df.columns:
        df = df.rename(columns={"date": "timestamp"})
    elif "datetime" in df.columns:
        df = df.rename(columns={"datetime": "timestamp"})
    df["timestamp"] = pd.to_datetime(df["timestamp"]).dt.tz_localize(None)
    return df[["timestamp", "open", "high", "low", "close"]].dropna().reset_index(drop=True)


def backtest_window(bars_full: pd.DataFrame, start: str, end: str,
                     cfg: dict, costs: dict) -> dict:
    """Slice bars to [start, end], run backtest, return summary."""
    mask = (bars_full["timestamp"] >= start) & (bars_full["timestamp"] <= end)
    bars = bars_full[mask].reset_index(drop=True)
    if len(bars) < cfg["slow"] + 30:
        return None  # not enough data after MA warmup

    r = backtest_btc_trend(
        bars, position_size_pct=cfg["size_pct"],
        fast_window=cfg["fast"], slow_window=cfg["slow"],
        atr_stop_mult=cfg["atr_mult"],
        cost_round_trip_bps=costs["cost_round_trip_bps"],
        slippage_bps_per_side=costs["slippage_bps_per_side"],
    )
    return {
        "sharpe": r["sharpe"], "cagr": r["cagr"], "max_dd": r["max_dd"],
        "n_trades": r["n_trades"], "total_return": r["total_return"],
    }


def main() -> None:
    print("\n" + "=" * 110)
    print("WALK-FORWARD STABILITY CHECK — fast configs vs old configs across 4 sub-windows")
    print("=" * 110)
    print("Verdict: 'OK' if NEW config has positive Sharpe AND beats OLD config in this window.")

    overall: dict[str, dict[str, str]] = {}

    for symbol, old_cfg, new_cfg, costs in TESTS:
        bars = fetch(symbol)
        print(f"\n--- {symbol} ---")
        print(f"  OLD: {old_cfg['fast']}/{old_cfg['slow']}/{old_cfg['atr_mult']:.1f}x   "
              f"NEW: {new_cfg['fast']}/{new_cfg['slow']}/{new_cfg['atr_mult']:.1f}x")
        print(f"  {'Window':>10} | {'OLD Sharpe':>10} {'OLD CAGR':>9} {'OLD DD':>7} {'OLD trd':>8} | "
              f"{'NEW Sharpe':>10} {'NEW CAGR':>9} {'NEW DD':>7} {'NEW trd':>8} | "
              f"{'Verdict':>9}")

        sym_results = {}
        for label, start, end in WINDOWS:
            old = backtest_window(bars, start, end, old_cfg, costs)
            new = backtest_window(bars, start, end, new_cfg, costs)
            if old is None or new is None:
                sym_results[label] = "skip"
                print(f"  {label:>10} | {'(insufficient data)':>50}")
                continue

            new_positive_sharpe = new["sharpe"] > 0.0
            new_beats_old = new["sharpe"] > old["sharpe"]
            verdict = "OK" if (new_positive_sharpe and new_beats_old) else "FAIL"
            sym_results[label] = verdict

            print(
                f"  {label:>10} | "
                f"{old['sharpe']:>10.2f} {old['cagr']*100:>+8.2f}% "
                f"{old['max_dd']*100:>6.2f}% {old['n_trades']:>8d} | "
                f"{new['sharpe']:>10.2f} {new['cagr']*100:>+8.2f}% "
                f"{new['max_dd']*100:>6.2f}% {new['n_trades']:>8d} | "
                f"{verdict:>9}"
            )

        overall[symbol] = sym_results

    # Summary verdict.
    print("\n" + "=" * 110)
    print("SUMMARY — robustness check")
    print("=" * 110)
    print(f"  {'Symbol':>10} | {'  '.join(f'{w[0]:>10}' for w in WINDOWS)} | {'OK count':>8} | {'Verdict':>15}")
    for symbol, results in overall.items():
        oks = sum(1 for v in results.values() if v == "OK")
        skips = sum(1 for v in results.values() if v == "skip")
        n_real = len(WINDOWS) - skips
        if oks >= n_real - 1:  # allow 1 failing window out of N
            verdict = "ROBUST"
        elif oks >= n_real // 2:
            verdict = "MIXED"
        else:
            verdict = "CURVE-FIT"
        window_cells = "  ".join(f"{results.get(w[0], '?'):>10}" for w in WINDOWS)
        print(f"  {symbol:>10} | {window_cells} | "
              f"{oks}/{n_real:>5} | {verdict:>15}")

    print("\nInterpretation:")
    print("  ROBUST    — new config beats old in 3+ windows. Keep the switch.")
    print("  MIXED     — new wins some, loses some. Decision depends on which years matter most.")
    print("  CURVE-FIT — new config is in-sample-only. Revert this symbol's config.")


if __name__ == "__main__":
    main()
