"""Shadow runner — evaluates registered shadow strategies on live bars.

Pure function `evaluate_strategy_step` advances one strategy by one bar:
opens a simulated position on signal entry, closes on signal flip or stop
hit, writes closed shadow trades to the `shadow_trades` table.

The long-running supervisor in `src/broker/shadow_main.py` calls this in a
loop for each registered strategy.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime
from typing import Optional

import pandas as pd

from src.data.database import Database
from src.strategies.shadow import ShadowStrategy, atr_pct


@dataclass(frozen=True)
class ShadowState:
    in_position: bool = False
    entry_price: float = 0.0
    entry_time: str = ""
    entry_atr_pct: float = 0.0
    main_stop_price: float = 0.0
    addon_fired: bool = False
    addon_entry_price: float = 0.0
    main_be_fired: bool = False


def _slippage_factor(bps: float) -> float:
    return bps / 1e4


def _parse_iso(t: str) -> datetime:
    if "T" in t:
        return datetime.fromisoformat(t.replace("Z", "+00:00"))
    return datetime.fromisoformat(t)


def _close_trade(*, strategy: ShadowStrategy, state: ShadowState,
                 fill_price: float, fill_time: str, exit_reason: str,
                 db: Database) -> dict:
    open_dt = _parse_iso(state.entry_time)
    close_dt = _parse_iso(fill_time)
    days_held = max(int((close_dt - open_dt).total_seconds() // 86400), 1)
    raw_pct = (fill_price - state.entry_price) / state.entry_price
    cost = strategy.cost_round_trip_bps / 1e4 * strategy.position_size_pct
    swap = strategy.swap_pct_per_day * strategy.position_size_pct * days_held
    net = raw_pct * strategy.position_size_pct - cost - swap
    trade = {
        "strategy_name": strategy.name,
        "symbol": strategy.symbol,
        "side": "long",
        "open_time": state.entry_time,
        "close_time": fill_time,
        "open_price": state.entry_price,
        "close_price": fill_price,
        "volume": strategy.position_size_pct,
        "simulated_pnl": net,
        "cost_paid": cost,
        "swap_paid": swap,
        "days_held": days_held,
        "exit_reason": exit_reason,
    }
    db.conn.execute(
        "INSERT INTO shadow_trades (strategy_name, symbol, side, open_time, "
        "close_time, open_price, close_price, volume, simulated_pnl, cost_paid, "
        "swap_paid, days_held, exit_reason) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (trade["strategy_name"], trade["symbol"], trade["side"],
         trade["open_time"], trade["close_time"], trade["open_price"],
         trade["close_price"], trade["volume"], trade["simulated_pnl"],
         trade["cost_paid"], trade["swap_paid"], trade["days_held"],
         trade["exit_reason"]),
    )
    return trade


def evaluate_strategy_step(*, strategy: ShadowStrategy, bars: pd.DataFrame,
                           state: ShadowState, db: Database
                           ) -> tuple[ShadowState, Optional[dict]]:
    """Advance one shadow strategy by one bar.

    Returns (new_state, closed_trade_or_None).
    """
    if len(bars) < 2:
        return state, None
    last = bars.iloc[-1]
    last_ts = str(last["timestamp"])
    last_close = float(last["close"])
    last_low = float(last["low"])

    sig = strategy.compute_signal(bars)
    cur_atr_pct = atr_pct(bars, window=strategy.atr_window)

    if not state.in_position:
        if sig == 1 and cur_atr_pct > 0:
            entry_fill = last_close * (
                1.0 + _slippage_factor(strategy.slippage_bps_per_side))
            stop = entry_fill * (1.0 - strategy.atr_stop_mult * cur_atr_pct)
            return (
                ShadowState(
                    in_position=True, entry_price=entry_fill,
                    entry_time=last_ts, entry_atr_pct=cur_atr_pct,
                    main_stop_price=stop,
                ),
                None,
            )
        return state, None

    if last_low < state.main_stop_price:
        trade = _close_trade(
            strategy=strategy, state=state,
            fill_price=state.main_stop_price, fill_time=last_ts,
            exit_reason="main_stop", db=db,
        )
        return ShadowState(in_position=False), trade
    if sig == 0:
        exit_fill = last_close * (
            1.0 - _slippage_factor(strategy.slippage_bps_per_side))
        trade = _close_trade(
            strategy=strategy, state=state,
            fill_price=exit_fill, fill_time=last_ts,
            exit_reason="signal_flip", db=db,
        )
        return ShadowState(in_position=False), trade

    if (strategy.lock_main_at_be and not state.main_be_fired
            and state.entry_atr_pct > 0):
        unrealized_atr = (last_close - state.entry_price) / (
            state.entry_price * state.entry_atr_pct)
        if (unrealized_atr >= strategy.addon_trigger_atr
                and state.main_stop_price < state.entry_price):
            return (
                replace(state, main_stop_price=state.entry_price,
                        main_be_fired=True),
                None,
            )
    return state, None
