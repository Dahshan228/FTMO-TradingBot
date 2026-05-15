"""Shadow validation framework — strategy registry + signal evaluation.

A shadow strategy is a function that takes a DataFrame of bars and emits a
target position state in {-1, 0, +1}. The shadow runner imports this module,
loads strategies from YAML, and feeds them live bars; emitted trades are
written to the `shadow_trades` table.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import pandas as pd
import yaml


@dataclass(frozen=True)
class ShadowStrategy:
    name: str
    symbol: str
    bar_source: str  # "mt5" | "yfinance"
    position_size_pct: float
    compute_signal: Callable[[pd.DataFrame], int]
    atr_window: int
    atr_stop_mult: float
    cost_round_trip_bps: float
    slippage_bps_per_side: float
    swap_pct_per_day: float
    addon_enabled: bool
    addon_trigger_atr: float
    addon_fraction: float
    lock_main_at_be: bool
    raw_yaml: dict = field(default_factory=dict)


def _golden_cross_signal_factory(fast: int, slow: int) -> Callable[[pd.DataFrame], int]:
    def _signal(bars: pd.DataFrame) -> int:
        if len(bars) < slow:
            return 0
        close = bars["close"]
        f = close.rolling(fast).mean().iloc[-1]
        s = close.rolling(slow).mean().iloc[-1]
        if pd.isna(f) or pd.isna(s):
            return 0
        return 1 if f > s else 0
    return _signal


def build_strategy_from_yaml(d: dict) -> ShadowStrategy:
    sig_cfg = d["signal"]
    if sig_cfg["type"] == "golden_cross":
        compute = _golden_cross_signal_factory(
            int(sig_cfg["fast"]), int(sig_cfg["slow"])
        )
    else:
        raise ValueError(f"unknown signal.type: {sig_cfg['type']}")
    addon = d.get("addon") or {}
    return ShadowStrategy(
        name=str(d["name"]),
        symbol=str(d["symbol"]),
        bar_source=str(d["bar_source"]),
        position_size_pct=float(d["position_size_pct"]),
        compute_signal=compute,
        atr_window=int(sig_cfg.get("atr_window", 14)),
        atr_stop_mult=float(sig_cfg.get("atr_stop_mult", 2.0)),
        cost_round_trip_bps=float(d.get("cost_round_trip_bps", 10.0)),
        slippage_bps_per_side=float(d.get("slippage_bps_per_side", 5.0)),
        swap_pct_per_day=float(d.get("swap_pct_per_day", 0.0)),
        addon_enabled=bool(addon.get("enabled", False)),
        addon_trigger_atr=float(addon.get("trigger_atr", 1.0)),
        addon_fraction=float(addon.get("addon_fraction", 0.5)),
        lock_main_at_be=bool(addon.get("lock_main_at_be", False)),
        raw_yaml=d,
    )


def load_strategies(path: str) -> list[ShadowStrategy]:
    with open(path) as fh:
        data = yaml.safe_load(fh) or {}
    return [build_strategy_from_yaml(d) for d in data.get("strategies", [])]


def atr_pct(bars: pd.DataFrame, window: int = 14) -> float:
    """Most recent ATR as percent of close. 0.0 on insufficient data."""
    if len(bars) < window + 1:
        return 0.0
    close = bars["close"]
    high = bars["high"]
    low = bars["low"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=window, min_periods=window).mean()
    last_close = float(close.iloc[-1])
    last_atr = atr.iloc[-1]
    if pd.isna(last_atr) or last_close <= 0:
        return 0.0
    return float(last_atr) / last_close
