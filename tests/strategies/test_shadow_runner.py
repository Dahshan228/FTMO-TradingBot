from __future__ import annotations
import sqlite3
from pathlib import Path

import pandas as pd
import pytest


def _bars_uptrend(n: int = 80) -> pd.DataFrame:
    return pd.DataFrame({
        "timestamp": pd.date_range("2026-01-01", periods=n, freq="D"),
        "open":  [100.0 + i for i in range(n)],
        "high":  [101.0 + i for i in range(n)],
        "low":   [99.0 + i for i in range(n)],
        "close": [100.0 + i for i in range(n)],
    })


def _strategy():
    from src.strategies.shadow import build_strategy_from_yaml
    return build_strategy_from_yaml({
        "name": "uptrend_test",
        "symbol": "ETH-USD",
        "bar_source": "yfinance",
        "position_size_pct": 0.10,
        "signal": {"type": "golden_cross", "fast": 3, "slow": 20,
                   "atr_window": 14, "atr_stop_mult": 2.0},
        "addon": {"enabled": False},
        "cost_round_trip_bps": 10.0,
        "slippage_bps_per_side": 5.0,
        "swap_pct_per_day": 0.0,
    })


def test_evaluate_opens_position_on_golden_cross(tmp_db):
    from src.data.database import Database
    from src.strategies.shadow_runner import ShadowState, evaluate_strategy_step
    db = Database(tmp_db)
    db.create_tables()
    s = _strategy()
    bars = _bars_uptrend(80)

    state = ShadowState(in_position=False)
    new_state, trade = evaluate_strategy_step(
        strategy=s, bars=bars, state=state, db=db,
    )
    assert new_state.in_position is True
    assert new_state.entry_price > 0
    assert trade is None

    new_state2, trade2 = evaluate_strategy_step(
        strategy=s, bars=bars, state=new_state, db=db,
    )
    assert new_state2.in_position is True
    assert trade2 is None
    db.close()


def test_evaluate_closes_on_signal_flip(tmp_db):
    from src.data.database import Database
    from src.strategies.shadow_runner import ShadowState, evaluate_strategy_step
    db = Database(tmp_db)
    db.create_tables()
    s = _strategy()
    up_bars = _bars_uptrend(80)
    state = ShadowState(in_position=False)
    state, _ = evaluate_strategy_step(
        strategy=s, bars=up_bars, state=state, db=db,
    )
    assert state.in_position

    down_bars = up_bars.copy()
    new_close = list(up_bars["close"])
    for i in range(70, 80):
        new_close[i] = 50.0
    down_bars["close"] = new_close
    down_bars["high"] = pd.Series(new_close) + 1.0
    down_bars["low"] = pd.Series(new_close) - 1.0
    down_bars["open"] = pd.Series(new_close)

    new_state, trade = evaluate_strategy_step(
        strategy=s, bars=down_bars, state=state, db=db,
    )
    assert new_state.in_position is False
    assert trade is not None
    rows = db.conn.execute(
        "SELECT strategy_name, exit_reason FROM shadow_trades"
    ).fetchall()
    assert len(rows) == 1
    assert rows[0][0] == "uptrend_test"
    assert rows[0][1] in ("signal_flip", "main_stop")
    db.close()


def test_evaluate_stop_hit_writes_trade(tmp_db):
    from src.data.database import Database
    from src.strategies.shadow_runner import ShadowState, evaluate_strategy_step
    db = Database(tmp_db)
    db.create_tables()
    s = _strategy()
    bars = _bars_uptrend(80)

    # Open
    state, _ = evaluate_strategy_step(
        strategy=s, bars=bars, state=ShadowState(in_position=False), db=db,
    )
    assert state.in_position

    # Inject a sharp low that breaches the stop on the next bar
    next_bars = bars.copy()
    next_row = pd.DataFrame({
        "timestamp": [pd.Timestamp("2026-03-22")],
        "open": [80.0], "high": [180.0],
        "low": [50.0], "close": [180.0],
    })
    breach_bars = pd.concat([next_bars, next_row], ignore_index=True)
    new_state, trade = evaluate_strategy_step(
        strategy=s, bars=breach_bars, state=state, db=db,
    )
    assert new_state.in_position is False
    assert trade is not None
    assert trade["exit_reason"] == "main_stop"
    db.close()


def test_short_bars_no_op(tmp_db):
    from src.data.database import Database
    from src.strategies.shadow_runner import ShadowState, evaluate_strategy_step
    db = Database(tmp_db)
    db.create_tables()
    s = _strategy()
    state = ShadowState(in_position=False)
    bars = pd.DataFrame({
        "timestamp": [pd.Timestamp("2026-01-01")],
        "open": [100.0], "high": [101.0], "low": [99.0], "close": [100.0],
    })
    new_state, trade = evaluate_strategy_step(
        strategy=s, bars=bars, state=state, db=db,
    )
    assert new_state == state
    assert trade is None
    db.close()
