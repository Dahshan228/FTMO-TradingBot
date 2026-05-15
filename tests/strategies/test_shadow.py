from __future__ import annotations
import pandas as pd
import pytest


def test_build_golden_cross_strategy_from_yaml(tmp_path):
    from src.strategies.shadow import load_strategies
    yaml_text = """
strategies:
  - name: test_eth
    symbol: ETH-USD
    bar_source: yfinance
    position_size_pct: 0.10
    signal:
      type: golden_cross
      fast: 5
      slow: 20
      atr_window: 14
      atr_stop_mult: 2.0
    addon:
      enabled: false
      trigger_atr: 1.0
      addon_fraction: 0.5
      lock_main_at_be: false
    cost_round_trip_bps: 10.0
    slippage_bps_per_side: 5.0
    swap_pct_per_day: 0.0
"""
    p = tmp_path / "shadow.yaml"
    p.write_text(yaml_text)
    strats = load_strategies(str(p))
    assert len(strats) == 1
    s = strats[0]
    assert s.name == "test_eth"
    assert s.symbol == "ETH-USD"
    assert s.bar_source == "yfinance"


def test_golden_cross_signal_uptrend_returns_one():
    from src.strategies.shadow import build_strategy_from_yaml
    s = build_strategy_from_yaml({
        "name": "ut", "symbol": "X", "bar_source": "yfinance",
        "position_size_pct": 0.10,
        "signal": {"type": "golden_cross", "fast": 5, "slow": 20,
                   "atr_window": 14, "atr_stop_mult": 2.0},
        "addon": {"enabled": False},
        "cost_round_trip_bps": 10.0, "slippage_bps_per_side": 5.0,
        "swap_pct_per_day": 0.0,
    })
    bars = pd.DataFrame({
        "timestamp": pd.date_range("2026-01-01", periods=30, freq="D"),
        "open":  [100.0 + i for i in range(30)],
        "high":  [101.0 + i for i in range(30)],
        "low":   [99.0 + i for i in range(30)],
        "close": [100.0 + i for i in range(30)],
    })
    assert s.compute_signal(bars) == 1


def test_golden_cross_signal_insufficient_history_returns_zero():
    from src.strategies.shadow import build_strategy_from_yaml
    s = build_strategy_from_yaml({
        "name": "x", "symbol": "X", "bar_source": "yfinance",
        "position_size_pct": 0.10,
        "signal": {"type": "golden_cross", "fast": 5, "slow": 20,
                   "atr_window": 14, "atr_stop_mult": 2.0},
        "addon": {"enabled": False},
        "cost_round_trip_bps": 10.0, "slippage_bps_per_side": 5.0,
        "swap_pct_per_day": 0.0,
    })
    bars = pd.DataFrame({
        "timestamp": pd.date_range("2026-01-01", periods=10, freq="D"),
        "open": [100.0]*10, "high": [101.0]*10,
        "low": [99.0]*10, "close": [100.0]*10,
    })
    assert s.compute_signal(bars) == 0


def test_unknown_signal_type_raises():
    from src.strategies.shadow import build_strategy_from_yaml
    with pytest.raises(ValueError, match="unknown signal.type"):
        build_strategy_from_yaml({
            "name": "x", "symbol": "X", "bar_source": "yfinance",
            "position_size_pct": 0.10,
            "signal": {"type": "foo", "fast": 5, "slow": 20},
            "addon": {"enabled": False},
        })


def test_atr_pct_insufficient_returns_zero():
    from src.strategies.shadow import atr_pct
    bars = pd.DataFrame({
        "close": [100.0]*5, "high": [101.0]*5, "low": [99.0]*5,
    })
    assert atr_pct(bars, window=14) == 0.0


def test_atr_pct_simple_value():
    from src.strategies.shadow import atr_pct
    n = 30
    bars = pd.DataFrame({
        "close": [100.0]*n, "high": [102.0]*n, "low": [98.0]*n,
    })
    val = atr_pct(bars, window=14)
    assert val > 0.0
    assert val == pytest.approx(0.04, rel=0.5)
