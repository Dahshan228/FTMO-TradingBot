from __future__ import annotations

"""Core execution engine — orchestrates entry/exit decisions each bar."""

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Optional

from src.execution.sizing import kelly_size
from src.execution.stops import StopState, check_stops
from src.risk.risk_manager import RiskManager


@dataclass
class TradeAction:
    action: str   # "buy", "sell", "close"
    size: float   # fraction of equity
    reason: str   # "signal_long", "signal_short", "stop_loss", "signal_reversal", etc.
    price: float


@dataclass
class Position:
    side: str          # "long" or "short"
    entry_price: float
    entry_bar: int
    entry_time: datetime
    size: float
    stop_state: StopState


class ExecutionEngine:
    """Orchestrates entry/exit decisions on each bar."""

    def __init__(self, config: dict, win_rate: float, avg_win: float, avg_loss: float) -> None:
        exec_cfg = config["execution"]
        model_cfg = config["model"]
        risk_cfg = config["risk"]

        self._kelly_fraction = exec_cfg["kelly_fraction"]
        self._max_position_pct = exec_cfg["max_position_pct"]
        self._atr_stop_loss_mult = exec_cfg["atr_stop_loss_mult"]
        self._atr_take_profit_mult = exec_cfg["atr_take_profit_mult"]
        self._trailing_stop_pct = exec_cfg["trailing_stop_pct"]
        self._partial_profit_pct = exec_cfg["partial_profit_pct"]
        self._partial_profit_threshold = exec_cfg["partial_profit_threshold"]
        self._cooldown_bars = exec_cfg["cooldown_bars"]
        self._cooldown_minutes = exec_cfg["cooldown_minutes"]
        self._time_stop_bars = exec_cfg.get("time_stop_bars", 20)

        self._signal_threshold = model_cfg["signal_threshold"]

        self._risk_manager = RiskManager(
            circuit_breaker_count=risk_cfg["circuit_breaker_count"],
            circuit_breaker_window_min=risk_cfg["circuit_breaker_window_min"],
            kill_switch_pct=risk_cfg["kill_switch_pct"],
            daily_loss_limit_pct=risk_cfg["daily_loss_limit_pct"],
        )

        self._win_rate = win_rate
        self._avg_win = avg_win
        self._avg_loss = avg_loss

        # State
        self.position: Optional[Position] = None
        self._last_trade_bar: int = -999999
        self._last_trade_time: Optional[datetime] = None
        self.trade_log: list[dict] = []

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def on_bar(
        self,
        bar_idx: int,
        timestamp: datetime,
        open_: float,
        high: float,
        low: float,
        close: float,
        signal: float,
        atr: float,
    ) -> list[TradeAction]:
        actions: list[TradeAction] = []

        # --- 1. Handle open position: check exits ---
        if self.position is not None:
            exit_actions = self._check_exits(bar_idx, timestamp, high, low, close, signal)
            actions.extend(exit_actions)

        # --- 2. If now flat, check entry ---
        if self.position is None:
            entry_action = self._check_entry(bar_idx, timestamp, close, signal, atr)
            if entry_action is not None:
                actions.append(entry_action)

        return actions

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _check_exits(
        self,
        bar_idx: int,
        timestamp: datetime,
        high: float,
        low: float,
        close: float,
        signal: float,
    ) -> list[TradeAction]:
        pos = self.position
        actions: list[TradeAction] = []

        # 1. Signal reversal (highest priority among exit checks)
        if pos.side == "long" and signal < 0:
            action = self._close_position(bar_idx, timestamp, close, "signal_reversal")
            actions.append(action)
            return actions

        if pos.side == "short" and signal > 0:
            action = self._close_position(bar_idx, timestamp, close, "signal_reversal")
            actions.append(action)
            return actions

        # 2. Stop checks
        result = check_stops(pos.stop_state, bar_idx, high, low, close)
        if result is not None:
            if result.reason == "partial_profit":
                # Partial close — reduce size, do NOT set position to None
                close_size = result.close_fraction * pos.size
                pos.size -= close_size
                actions.append(
                    TradeAction(
                        action="close",
                        size=result.close_fraction,
                        reason="partial_profit",
                        price=result.exit_price,
                    )
                )
            else:
                # Full close
                action = self._close_position(bar_idx, timestamp, result.exit_price, result.reason)
                actions.append(action)

        return actions

    def _close_position(
        self,
        bar_idx: int,
        timestamp: datetime,
        exit_price: float,
        reason: str,
    ) -> TradeAction:
        pos = self.position

        # Compute PnL
        if pos.side == "long":
            pnl = (exit_price - pos.entry_price) / pos.entry_price
        else:
            pnl = (pos.entry_price - exit_price) / pos.entry_price

        # Record in trade log
        self.trade_log.append(
            {
                "side": pos.side,
                "entry_bar": pos.entry_bar,
                "exit_bar": bar_idx,
                "entry_price": pos.entry_price,
                "exit_price": exit_price,
                "entry_time": pos.entry_time,
                "exit_time": timestamp,
                "pnl": pnl,
                "size": pos.size,
                "exit_reason": reason,
            }
        )

        self._risk_manager.record_exit(pnl, reason, timestamp)
        self._last_trade_bar = bar_idx
        self._last_trade_time = timestamp
        self.position = None

        return TradeAction(action="close", size=1.0, reason=reason, price=exit_price)

    def _check_entry(
        self,
        bar_idx: int,
        timestamp: datetime,
        close: float,
        signal: float,
        atr: float,
    ) -> Optional[TradeAction]:
        # 1. Signal threshold
        if abs(signal) <= self._signal_threshold:
            return None

        # 2. Cooldown: bars elapsed
        bars_elapsed = bar_idx - self._last_trade_bar
        if bars_elapsed < self._cooldown_bars:
            return None

        # Cooldown: minutes elapsed
        if self._last_trade_time is not None:
            minutes_elapsed = (timestamp - self._last_trade_time).total_seconds() / 60.0
            if minutes_elapsed < self._cooldown_minutes:
                return None

        # 3. Risk manager
        allowed, _reason = self._risk_manager.can_trade(timestamp)
        if not allowed:
            return None

        # 4. No open position (already guaranteed by caller, but guard anyway)
        if self.position is not None:
            return None

        # 5. Kelly size
        size = kelly_size(
            self._win_rate,
            self._avg_win,
            self._avg_loss,
            self._kelly_fraction,
            self._max_position_pct,
        )
        if size <= 0:
            return None

        # Determine side
        side = "long" if signal > 0 else "short"
        action_str = "buy" if side == "long" else "sell"
        reason = "signal_long" if side == "long" else "signal_short"

        # Build stop state — use a large time_stop_bars so it doesn't interfere in tests
        stop_state = StopState.from_entry(
            side=side,
            entry_price=close,
            atr=atr,
            atr_stop_loss_mult=self._atr_stop_loss_mult,
            atr_take_profit_mult=self._atr_take_profit_mult,
            trailing_stop_pct=self._trailing_stop_pct,
            partial_profit_pct=self._partial_profit_pct,
            partial_profit_threshold=self._partial_profit_threshold,
            time_stop_bars=self._time_stop_bars,
            entry_bar=bar_idx,
        )

        self.position = Position(
            side=side,
            entry_price=close,
            entry_bar=bar_idx,
            entry_time=timestamp,
            size=size,
            stop_state=stop_state,
        )

        return TradeAction(action=action_str, size=size, reason=reason, price=close)
