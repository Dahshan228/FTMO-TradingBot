# Phase 3: Execution Engine Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the execution engine and risk manager that turn LightGBM signal scores into sized, stop-managed trade actions — validated by a full backtest harness.

**Architecture:** Four modules (sizing, stops, risk_manager, engine) plus a backtest harness. The engine orchestrates: each bar it checks exits (stops) on open positions, then checks entries (signal + risk filters). The backtest feeds historical bars+signals through the real engine to produce an equity curve and trade log.

**Tech Stack:** Python 3.11+, pandas, numpy, dataclasses. No new dependencies.

---

## File Map

| Action | Path | Responsibility |
|--------|------|---------------|
| Create | `src/execution/__init__.py` | Package init |
| Create | `src/execution/sizing.py` | Kelly position sizing |
| Create | `src/execution/stops.py` | Stop loss, take profit, trailing, partial, time stop |
| Create | `src/execution/engine.py` | Entry/exit orchestration, cooldown, signal filtering |
| Create | `src/risk/__init__.py` | Package init |
| Create | `src/risk/risk_manager.py` | Circuit breaker, kill switch, daily loss limit |
| Create | `src/execution/backtest.py` | Backtest harness using real engine |
| Create | `tests/test_sizing.py` | Sizing unit tests |
| Create | `tests/test_stops.py` | Stops unit tests |
| Create | `tests/test_risk_manager.py` | Risk manager unit tests |
| Create | `tests/test_engine.py` | Engine unit tests |
| Create | `tests/test_execution_backtest.py` | Backtest integration tests |

---

### Task 1: Position Sizing (`src/execution/sizing.py`)

**Files:**
- Create: `src/execution/__init__.py`
- Create: `src/execution/sizing.py`
- Create: `tests/test_sizing.py`

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_sizing.py
import pytest
from src.execution.sizing import kelly_size


class TestKellySize:
    """Test Kelly criterion position sizing."""

    def test_positive_edge_returns_positive_size(self):
        """Win rate 60%, avg_win > avg_loss -> positive size."""
        size = kelly_size(
            win_rate=0.60, avg_win=0.02, avg_loss=0.01,
            kelly_fraction=0.10, max_position_pct=0.10
        )
        assert size > 0

    def test_no_edge_returns_zero(self):
        """Win rate 50%, equal win/loss -> zero size (no edge)."""
        size = kelly_size(
            win_rate=0.50, avg_win=0.01, avg_loss=0.01,
            kelly_fraction=0.10, max_position_pct=0.10
        )
        assert size == 0.0

    def test_negative_edge_returns_zero(self):
        """Win rate 30% -> negative Kelly, clamp to 0."""
        size = kelly_size(
            win_rate=0.30, avg_win=0.01, avg_loss=0.02,
            kelly_fraction=0.10, max_position_pct=0.10
        )
        assert size == 0.0

    def test_capped_at_max_position(self):
        """Even with huge edge, size capped at max_position_pct."""
        size = kelly_size(
            win_rate=0.90, avg_win=0.10, avg_loss=0.001,
            kelly_fraction=1.0, max_position_pct=0.10
        )
        assert size == pytest.approx(0.10)

    def test_kelly_fraction_scales_down(self):
        """kelly_fraction=0.10 means tenth-Kelly."""
        full = kelly_size(
            win_rate=0.60, avg_win=0.02, avg_loss=0.01,
            kelly_fraction=1.0, max_position_pct=1.0
        )
        tenth = kelly_size(
            win_rate=0.60, avg_win=0.02, avg_loss=0.01,
            kelly_fraction=0.10, max_position_pct=1.0
        )
        assert tenth == pytest.approx(full * 0.10, rel=1e-9)

    def test_zero_avg_loss_returns_max(self):
        """If avg_loss is 0 (all winners), return max_position_pct."""
        size = kelly_size(
            win_rate=1.0, avg_win=0.01, avg_loss=0.0,
            kelly_fraction=0.10, max_position_pct=0.10
        )
        assert size == pytest.approx(0.10)

    def test_zero_win_rate_returns_zero(self):
        """0% win rate -> 0 size."""
        size = kelly_size(
            win_rate=0.0, avg_win=0.0, avg_loss=0.01,
            kelly_fraction=0.10, max_position_pct=0.10
        )
        assert size == 0.0
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_sizing.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'src.execution'`

- [ ] **Step 3: Write the implementation**

```python
# src/execution/__init__.py
```

```python
# src/execution/sizing.py
from __future__ import annotations


def kelly_size(
    win_rate: float,
    avg_win: float,
    avg_loss: float,
    kelly_fraction: float,
    max_position_pct: float,
) -> float:
    """Compute position size as fraction of equity using Kelly criterion.

    f* = (W * R - (1 - W)) / R  where R = avg_win / avg_loss
    Applied: f* * kelly_fraction, clamped to [0, max_position_pct].

    Args:
        win_rate: Historical win rate (0-1).
        avg_win: Average winning trade return (e.g. 0.02 = 2%).
        avg_loss: Average losing trade return magnitude (positive, e.g. 0.01 = 1%).
        kelly_fraction: Fraction of full Kelly to use (e.g. 0.10 = tenth-Kelly).
        max_position_pct: Hard cap on position size as fraction of equity.

    Returns:
        Position size as fraction of equity, in [0, max_position_pct].
    """
    if avg_loss <= 0:
        return max_position_pct if win_rate > 0 else 0.0

    R = avg_win / avg_loss
    if R <= 0:
        return 0.0

    f_star = (win_rate * R - (1 - win_rate)) / R
    sized = f_star * kelly_fraction
    return max(0.0, min(sized, max_position_pct))
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_sizing.py -v`
Expected: all 7 PASS

- [ ] **Step 5: Commit**

```bash
git add src/execution/__init__.py src/execution/sizing.py tests/test_sizing.py
git commit -m "feat(execution): Kelly position sizing with fraction and hard cap"
```

---

### Task 2: Stop Management (`src/execution/stops.py`)

**Files:**
- Create: `src/execution/stops.py`
- Create: `tests/test_stops.py`

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_stops.py
import pytest
from src.execution.stops import StopState, StopResult, check_stops


class TestStopLoss:
    """ATR-based stop loss."""

    def test_long_stop_loss_triggers(self):
        """Price drops below entry - ATR*mult -> stop loss."""
        state = StopState.from_entry(
            side="long", entry_price=100.0, atr=2.0,
            atr_stop_loss_mult=1.5, atr_take_profit_mult=3.0,
            trailing_stop_pct=0.015,
            partial_profit_pct=0.50, partial_profit_threshold=0.04,
            time_stop_bars=20,
        )
        result = check_stops(state, bar_idx=5, high=98.0, low=96.0, close=96.5)
        assert result is not None
        assert result.reason == "stop_loss"
        assert result.exit_price == state.stop_loss_price

    def test_long_stop_loss_not_triggered(self):
        """Price stays above stop -> no trigger."""
        state = StopState.from_entry(
            side="long", entry_price=100.0, atr=2.0,
            atr_stop_loss_mult=1.5, atr_take_profit_mult=3.0,
            trailing_stop_pct=0.015,
            partial_profit_pct=0.50, partial_profit_threshold=0.04,
            time_stop_bars=20,
        )
        result = check_stops(state, bar_idx=5, high=102.0, low=99.0, close=101.0)
        assert result is None

    def test_short_stop_loss_triggers(self):
        """Price rises above entry + ATR*mult -> stop loss for short."""
        state = StopState.from_entry(
            side="short", entry_price=100.0, atr=2.0,
            atr_stop_loss_mult=1.5, atr_take_profit_mult=3.0,
            trailing_stop_pct=0.015,
            partial_profit_pct=0.50, partial_profit_threshold=0.04,
            time_stop_bars=20,
        )
        result = check_stops(state, bar_idx=5, high=104.0, low=102.0, close=103.5)
        assert result is not None
        assert result.reason == "stop_loss"


class TestTakeProfit:
    """ATR-based take profit."""

    def test_long_take_profit_triggers(self):
        """Price rises above entry + ATR*tp_mult -> take profit."""
        state = StopState.from_entry(
            side="long", entry_price=100.0, atr=2.0,
            atr_stop_loss_mult=1.5, atr_take_profit_mult=3.0,
            trailing_stop_pct=0.015,
            partial_profit_pct=0.50, partial_profit_threshold=0.04,
            time_stop_bars=20,
        )
        result = check_stops(state, bar_idx=5, high=107.0, low=105.0, close=106.5)
        assert result is not None
        assert result.reason == "take_profit"

    def test_short_take_profit_triggers(self):
        """Price drops below entry - ATR*tp_mult -> take profit for short."""
        state = StopState.from_entry(
            side="short", entry_price=100.0, atr=2.0,
            atr_stop_loss_mult=1.5, atr_take_profit_mult=3.0,
            trailing_stop_pct=0.015,
            partial_profit_pct=0.50, partial_profit_threshold=0.04,
            time_stop_bars=20,
        )
        result = check_stops(state, bar_idx=5, high=95.0, low=93.0, close=93.5)
        assert result is not None
        assert result.reason == "take_profit"


class TestTrailingStop:
    """Trailing stop activates and trails."""

    def test_trailing_activates_and_triggers(self):
        """Trail activates at profit, then triggers on pullback."""
        state = StopState.from_entry(
            side="long", entry_price=100.0, atr=2.0,
            atr_stop_loss_mult=1.5, atr_take_profit_mult=10.0,  # high TP so trail triggers first
            trailing_stop_pct=0.015,
            partial_profit_pct=0.50, partial_profit_threshold=0.10,  # high so partial doesn't trigger
            time_stop_bars=100,
        )
        # Bar 1: price runs up, trail activates
        result = check_stops(state, bar_idx=1, high=104.5, low=103.0, close=104.0)
        assert result is None  # trail activated but not hit
        assert state.trailing_active

        # Bar 2: price drops back, hits trail
        trail_level = state.trailing_stop_price
        result = check_stops(state, bar_idx=2, high=103.0, low=trail_level - 0.5, close=trail_level - 0.3)
        assert result is not None
        assert result.reason == "trailing_stop"


class TestPartialProfit:
    """Partial profit taking at threshold."""

    def test_partial_triggers_at_threshold(self):
        """At +4% gain, partial profit fires (close 50%)."""
        state = StopState.from_entry(
            side="long", entry_price=100.0, atr=2.0,
            atr_stop_loss_mult=1.5, atr_take_profit_mult=10.0,
            trailing_stop_pct=0.015,
            partial_profit_pct=0.50, partial_profit_threshold=0.04,
            time_stop_bars=100,
        )
        result = check_stops(state, bar_idx=5, high=104.5, low=103.5, close=104.2)
        assert result is not None
        assert result.reason == "partial_profit"
        assert result.close_fraction == pytest.approx(0.50)

    def test_partial_only_fires_once(self):
        """Partial profit should not fire again after already triggered."""
        state = StopState.from_entry(
            side="long", entry_price=100.0, atr=2.0,
            atr_stop_loss_mult=1.5, atr_take_profit_mult=10.0,
            trailing_stop_pct=0.015,
            partial_profit_pct=0.50, partial_profit_threshold=0.04,
            time_stop_bars=100,
        )
        # First: partial triggers
        check_stops(state, bar_idx=5, high=104.5, low=103.5, close=104.2)
        # Second: same price level, should not trigger partial again
        result = check_stops(state, bar_idx=6, high=104.5, low=103.5, close=104.2)
        # Either None (no stop hit) or a different stop, not partial
        assert result is None or result.reason != "partial_profit"


class TestTimeStop:
    """Time-based exit."""

    def test_time_stop_at_max_bars(self):
        """Position closes after time_stop_bars."""
        state = StopState.from_entry(
            side="long", entry_price=100.0, atr=2.0,
            atr_stop_loss_mult=1.5, atr_take_profit_mult=3.0,
            trailing_stop_pct=0.015,
            partial_profit_pct=0.50, partial_profit_threshold=0.04,
            time_stop_bars=20,
        )
        # bar_idx = entry_bar (0) + 20 = 20
        result = check_stops(state, bar_idx=20, high=101.0, low=99.5, close=100.5)
        assert result is not None
        assert result.reason == "time_stop"


class TestStopPriority:
    """When multiple stops trigger on same bar, priority matters."""

    def test_stop_loss_beats_time_stop(self):
        """Stop loss has higher priority than time stop."""
        state = StopState.from_entry(
            side="long", entry_price=100.0, atr=2.0,
            atr_stop_loss_mult=1.5, atr_take_profit_mult=3.0,
            trailing_stop_pct=0.015,
            partial_profit_pct=0.50, partial_profit_threshold=0.04,
            time_stop_bars=20,
        )
        # Both time stop (bar 20) and stop loss (low < 97) on same bar
        result = check_stops(state, bar_idx=20, high=98.0, low=96.0, close=96.5)
        assert result.reason == "stop_loss"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_stops.py -v`
Expected: FAIL — `ImportError`

- [ ] **Step 3: Write the implementation**

```python
# src/execution/stops.py
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class StopResult:
    """Result when a stop is triggered."""
    reason: str  # "stop_loss", "take_profit", "trailing_stop", "partial_profit", "time_stop"
    exit_price: float
    close_fraction: float = 1.0  # 1.0 = full close, 0.5 = partial


@dataclass
class StopState:
    """Mutable state tracking all stop levels for a position."""
    side: str  # "long" or "short"
    entry_price: float
    entry_bar: int

    stop_loss_price: float
    take_profit_price: float

    trailing_stop_pct: float
    trailing_active: bool = False
    trailing_stop_price: float = 0.0
    highest_price: float = 0.0  # for long
    lowest_price: float = float("inf")  # for short

    partial_profit_pct: float = 0.50
    partial_profit_threshold: float = 0.04
    partial_taken: bool = False

    time_stop_bars: int = 20

    @classmethod
    def from_entry(
        cls,
        side: str,
        entry_price: float,
        atr: float,
        atr_stop_loss_mult: float,
        atr_take_profit_mult: float,
        trailing_stop_pct: float,
        partial_profit_pct: float,
        partial_profit_threshold: float,
        time_stop_bars: int,
        entry_bar: int = 0,
    ) -> StopState:
        if side == "long":
            sl = entry_price - atr * atr_stop_loss_mult
            tp = entry_price + atr * atr_take_profit_mult
        else:
            sl = entry_price + atr * atr_stop_loss_mult
            tp = entry_price - atr * atr_take_profit_mult

        return cls(
            side=side,
            entry_price=entry_price,
            entry_bar=entry_bar,
            stop_loss_price=sl,
            take_profit_price=tp,
            trailing_stop_pct=trailing_stop_pct,
            highest_price=entry_price,
            lowest_price=entry_price,
            partial_profit_pct=partial_profit_pct,
            partial_profit_threshold=partial_profit_threshold,
            time_stop_bars=time_stop_bars,
        )


def check_stops(
    state: StopState,
    bar_idx: int,
    high: float,
    low: float,
    close: float,
) -> StopResult | None:
    """Check all stop conditions for current bar. Mutates state (trailing updates).

    Priority: stop_loss > take_profit > trailing_stop > partial_profit > time_stop.

    Returns StopResult if triggered, None otherwise.
    """
    # --- Stop Loss ---
    if state.side == "long" and low <= state.stop_loss_price:
        return StopResult("stop_loss", state.stop_loss_price)
    if state.side == "short" and high >= state.stop_loss_price:
        return StopResult("stop_loss", state.stop_loss_price)

    # --- Take Profit ---
    if state.side == "long" and high >= state.take_profit_price:
        return StopResult("take_profit", state.take_profit_price)
    if state.side == "short" and low <= state.take_profit_price:
        return StopResult("take_profit", state.take_profit_price)

    # --- Update trailing state ---
    if state.side == "long":
        if high > state.highest_price:
            state.highest_price = high
        # Activate when profit >= 2x ATR (approximated via trailing_stop_pct * 2)
        unrealized_pct = (state.highest_price - state.entry_price) / state.entry_price
        if unrealized_pct >= state.trailing_stop_pct * 2:
            state.trailing_active = True
            state.trailing_stop_price = state.highest_price * (1 - state.trailing_stop_pct)
    else:
        if low < state.lowest_price:
            state.lowest_price = low
        unrealized_pct = (state.entry_price - state.lowest_price) / state.entry_price
        if unrealized_pct >= state.trailing_stop_pct * 2:
            state.trailing_active = True
            state.trailing_stop_price = state.lowest_price * (1 + state.trailing_stop_pct)

    # --- Trailing Stop ---
    if state.trailing_active:
        if state.side == "long" and low <= state.trailing_stop_price:
            return StopResult("trailing_stop", state.trailing_stop_price)
        if state.side == "short" and high >= state.trailing_stop_price:
            return StopResult("trailing_stop", state.trailing_stop_price)

    # --- Partial Profit ---
    if not state.partial_taken:
        if state.side == "long":
            gain_pct = (close - state.entry_price) / state.entry_price
        else:
            gain_pct = (state.entry_price - close) / state.entry_price
        if gain_pct >= state.partial_profit_threshold:
            state.partial_taken = True
            return StopResult("partial_profit", close, close_fraction=state.partial_profit_pct)

    # --- Time Stop ---
    bars_held = bar_idx - state.entry_bar
    if bars_held >= state.time_stop_bars:
        return StopResult("time_stop", close)

    return None
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_stops.py -v`
Expected: all 11 PASS

- [ ] **Step 5: Commit**

```bash
git add src/execution/stops.py tests/test_stops.py
git commit -m "feat(execution): ATR-based stops — SL, TP, trailing, partial, time"
```

---

### Task 3: Risk Manager (`src/risk/risk_manager.py`)

**Files:**
- Create: `src/risk/__init__.py`
- Create: `src/risk/risk_manager.py`
- Create: `tests/test_risk_manager.py`

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_risk_manager.py
from datetime import datetime, timedelta

import pytest
from src.risk.risk_manager import RiskManager


class TestCircuitBreaker:
    """3 stop-losses in 60 min -> block trading for 2 hours."""

    def test_allows_after_two_stops(self):
        rm = RiskManager(
            circuit_breaker_count=3, circuit_breaker_window_min=60,
            kill_switch_pct=0.06, daily_loss_limit_pct=0.03,
        )
        t = datetime(2024, 1, 15, 10, 0)
        rm.record_exit(pnl=-0.01, exit_reason="stop_loss", exit_time=t)
        rm.record_exit(pnl=-0.01, exit_reason="stop_loss", exit_time=t + timedelta(minutes=10))
        allowed, _ = rm.can_trade(current_time=t + timedelta(minutes=15))
        assert allowed

    def test_blocks_after_three_stops_in_window(self):
        rm = RiskManager(
            circuit_breaker_count=3, circuit_breaker_window_min=60,
            kill_switch_pct=0.06, daily_loss_limit_pct=0.03,
        )
        t = datetime(2024, 1, 15, 10, 0)
        rm.record_exit(pnl=-0.01, exit_reason="stop_loss", exit_time=t)
        rm.record_exit(pnl=-0.01, exit_reason="stop_loss", exit_time=t + timedelta(minutes=20))
        rm.record_exit(pnl=-0.01, exit_reason="stop_loss", exit_time=t + timedelta(minutes=40))
        allowed, reason = rm.can_trade(current_time=t + timedelta(minutes=45))
        assert not allowed
        assert "circuit_breaker" in reason

    def test_unblocks_after_cooldown(self):
        rm = RiskManager(
            circuit_breaker_count=3, circuit_breaker_window_min=60,
            kill_switch_pct=0.06, daily_loss_limit_pct=0.03,
        )
        t = datetime(2024, 1, 15, 10, 0)
        rm.record_exit(pnl=-0.01, exit_reason="stop_loss", exit_time=t)
        rm.record_exit(pnl=-0.01, exit_reason="stop_loss", exit_time=t + timedelta(minutes=20))
        rm.record_exit(pnl=-0.01, exit_reason="stop_loss", exit_time=t + timedelta(minutes=40))
        # 2 hours later
        allowed, _ = rm.can_trade(current_time=t + timedelta(minutes=160))
        assert allowed

    def test_take_profit_doesnt_trigger_breaker(self):
        rm = RiskManager(
            circuit_breaker_count=3, circuit_breaker_window_min=60,
            kill_switch_pct=0.06, daily_loss_limit_pct=0.03,
        )
        t = datetime(2024, 1, 15, 10, 0)
        rm.record_exit(pnl=0.01, exit_reason="take_profit", exit_time=t)
        rm.record_exit(pnl=0.01, exit_reason="take_profit", exit_time=t + timedelta(minutes=20))
        rm.record_exit(pnl=0.01, exit_reason="take_profit", exit_time=t + timedelta(minutes=40))
        allowed, _ = rm.can_trade(current_time=t + timedelta(minutes=45))
        assert allowed


class TestKillSwitch:
    """6% cumulative drawdown -> halt all trading."""

    def test_allows_under_limit(self):
        rm = RiskManager(
            circuit_breaker_count=3, circuit_breaker_window_min=60,
            kill_switch_pct=0.06, daily_loss_limit_pct=0.03,
        )
        t = datetime(2024, 1, 15, 10, 0)
        rm.record_exit(pnl=-0.05, exit_reason="stop_loss", exit_time=t)
        allowed, _ = rm.can_trade(current_time=t + timedelta(hours=3))
        assert allowed

    def test_blocks_at_limit(self):
        rm = RiskManager(
            circuit_breaker_count=3, circuit_breaker_window_min=60,
            kill_switch_pct=0.06, daily_loss_limit_pct=0.03,
        )
        t = datetime(2024, 1, 15, 10, 0)
        rm.record_exit(pnl=-0.04, exit_reason="stop_loss", exit_time=t)
        rm.record_exit(pnl=-0.03, exit_reason="stop_loss", exit_time=t + timedelta(hours=3))
        allowed, reason = rm.can_trade(current_time=t + timedelta(hours=4))
        assert not allowed
        assert "kill_switch" in reason

    def test_kill_switch_not_reset_by_daily(self):
        rm = RiskManager(
            circuit_breaker_count=3, circuit_breaker_window_min=60,
            kill_switch_pct=0.06, daily_loss_limit_pct=0.03,
        )
        t = datetime(2024, 1, 15, 10, 0)
        rm.record_exit(pnl=-0.07, exit_reason="stop_loss", exit_time=t)
        rm.reset_daily()
        allowed, reason = rm.can_trade(current_time=t + timedelta(days=1))
        assert not allowed
        assert "kill_switch" in reason


class TestDailyLossLimit:
    """3% daily loss -> no new trades until next session."""

    def test_allows_under_daily_limit(self):
        rm = RiskManager(
            circuit_breaker_count=3, circuit_breaker_window_min=60,
            kill_switch_pct=0.06, daily_loss_limit_pct=0.03,
        )
        t = datetime(2024, 1, 15, 10, 0)
        rm.record_exit(pnl=-0.02, exit_reason="stop_loss", exit_time=t)
        allowed, _ = rm.can_trade(current_time=t + timedelta(hours=3))
        assert allowed

    def test_blocks_at_daily_limit(self):
        rm = RiskManager(
            circuit_breaker_count=3, circuit_breaker_window_min=60,
            kill_switch_pct=0.06, daily_loss_limit_pct=0.03,
        )
        t = datetime(2024, 1, 15, 10, 0)
        rm.record_exit(pnl=-0.02, exit_reason="stop_loss", exit_time=t)
        rm.record_exit(pnl=-0.02, exit_reason="stop_loss", exit_time=t + timedelta(hours=1))
        allowed, reason = rm.can_trade(current_time=t + timedelta(hours=2))
        assert not allowed
        assert "daily_loss" in reason

    def test_reset_daily_clears_daily_pnl(self):
        rm = RiskManager(
            circuit_breaker_count=3, circuit_breaker_window_min=60,
            kill_switch_pct=0.06, daily_loss_limit_pct=0.03,
        )
        t = datetime(2024, 1, 15, 10, 0)
        rm.record_exit(pnl=-0.035, exit_reason="stop_loss", exit_time=t)
        rm.reset_daily()
        allowed, _ = rm.can_trade(current_time=t + timedelta(days=1))
        assert allowed  # daily reset, but cumulative still only -3.5% < 6%


class TestCanTrade:
    """Integration: multiple checks at once."""

    def test_fresh_manager_allows(self):
        rm = RiskManager(
            circuit_breaker_count=3, circuit_breaker_window_min=60,
            kill_switch_pct=0.06, daily_loss_limit_pct=0.03,
        )
        allowed, reason = rm.can_trade(current_time=datetime(2024, 1, 15, 10, 0))
        assert allowed
        assert reason == ""
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_risk_manager.py -v`
Expected: FAIL — `ModuleNotFoundError`

- [ ] **Step 3: Write the implementation**

```python
# src/risk/__init__.py
```

```python
# src/risk/risk_manager.py
from __future__ import annotations

from datetime import datetime, timedelta


class RiskManager:
    """Stateful risk checks: circuit breaker, kill switch, daily loss limit."""

    def __init__(
        self,
        circuit_breaker_count: int,
        circuit_breaker_window_min: int,
        kill_switch_pct: float,
        daily_loss_limit_pct: float,
    ):
        self._cb_count = circuit_breaker_count
        self._cb_window = timedelta(minutes=circuit_breaker_window_min)
        self._cb_cooldown = timedelta(hours=2)
        self._kill_switch_pct = kill_switch_pct
        self._daily_loss_limit_pct = daily_loss_limit_pct

        self._stop_loss_times: list[datetime] = []
        self._cumulative_pnl: float = 0.0
        self._daily_pnl: float = 0.0
        self._circuit_breaker_until: datetime | None = None

    def can_trade(self, current_time: datetime) -> tuple[bool, str]:
        """Check if trading is allowed. Returns (allowed, reason)."""
        # Kill switch — cumulative loss exceeds threshold
        if self._cumulative_pnl <= -self._kill_switch_pct:
            return False, "kill_switch"

        # Daily loss limit
        if self._daily_pnl <= -self._daily_loss_limit_pct:
            return False, "daily_loss_limit"

        # Circuit breaker — active cooldown
        if self._circuit_breaker_until and current_time < self._circuit_breaker_until:
            return False, "circuit_breaker"

        # Circuit breaker — check recent stop losses
        cutoff = current_time - self._cb_window
        recent = [t for t in self._stop_loss_times if t >= cutoff]
        if len(recent) >= self._cb_count:
            self._circuit_breaker_until = current_time + self._cb_cooldown
            return False, "circuit_breaker"

        return True, ""

    def record_exit(self, pnl: float, exit_reason: str, exit_time: datetime):
        """Update internal state after a trade closes."""
        self._cumulative_pnl += pnl
        self._daily_pnl += pnl

        if exit_reason == "stop_loss":
            self._stop_loss_times.append(exit_time)

    def reset_daily(self):
        """Called at start of each trading day. Resets daily P&L and circuit breaker."""
        self._daily_pnl = 0.0
        self._stop_loss_times.clear()
        self._circuit_breaker_until = None
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_risk_manager.py -v`
Expected: all 11 PASS

- [ ] **Step 5: Commit**

```bash
git add src/risk/__init__.py src/risk/risk_manager.py tests/test_risk_manager.py
git commit -m "feat(risk): circuit breaker, kill switch, daily loss limit"
```

---

### Task 4: Execution Engine (`src/execution/engine.py`)

**Files:**
- Create: `src/execution/engine.py`
- Create: `tests/test_engine.py`

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_engine.py
from datetime import datetime, timedelta

import pytest
from src.execution.engine import ExecutionEngine, TradeAction, Position


def _make_engine(**overrides) -> ExecutionEngine:
    """Create engine with default config, allowing overrides."""
    config = {
        "execution": {
            "kelly_fraction": 0.10,
            "max_position_pct": 0.10,
            "atr_stop_loss_mult": 1.5,
            "atr_take_profit_mult": 3.0,
            "trailing_stop_pct": 0.015,
            "partial_profit_pct": 0.50,
            "partial_profit_threshold": 0.04,
            "cooldown_bars": 8,
            "cooldown_minutes": 120,
        },
        "model": {
            "signal_threshold": 0.3,
        },
        "risk": {
            "circuit_breaker_count": 3,
            "circuit_breaker_window_min": 60,
            "kill_switch_pct": 0.06,
            "daily_loss_limit_pct": 0.03,
            "max_open_orders": 1,
        },
    }
    for k, v in overrides.items():
        section, key = k.rsplit(".", 1)
        config[section][key] = v
    return ExecutionEngine(config, win_rate=0.55, avg_win=0.02, avg_loss=0.015)


class TestEntrySignals:
    """Engine entry logic."""

    def test_long_entry_on_strong_signal(self):
        engine = _make_engine()
        t = datetime(2024, 1, 15, 10, 0)
        actions = engine.on_bar(
            bar_idx=0, timestamp=t,
            open_=100.0, high=101.0, low=99.5, close=100.5,
            signal=0.6, atr=2.0,
        )
        assert len(actions) == 1
        assert actions[0].action == "buy"
        assert actions[0].reason == "signal_long"

    def test_short_entry_on_negative_signal(self):
        engine = _make_engine()
        t = datetime(2024, 1, 15, 10, 0)
        actions = engine.on_bar(
            bar_idx=0, timestamp=t,
            open_=100.0, high=101.0, low=99.5, close=100.5,
            signal=-0.6, atr=2.0,
        )
        assert len(actions) == 1
        assert actions[0].action == "sell"
        assert actions[0].reason == "signal_short"

    def test_no_entry_in_flat_zone(self):
        engine = _make_engine()
        t = datetime(2024, 1, 15, 10, 0)
        actions = engine.on_bar(
            bar_idx=0, timestamp=t,
            open_=100.0, high=101.0, low=99.5, close=100.5,
            signal=0.1, atr=2.0,
        )
        assert len(actions) == 0


class TestCooldown:
    """Cooldown prevents rapid re-entry."""

    def test_cooldown_blocks_immediate_reentry(self):
        engine = _make_engine()
        t = datetime(2024, 1, 15, 10, 0)
        # Entry
        engine.on_bar(bar_idx=0, timestamp=t, open_=100.0, high=101.0, low=99.5, close=100.5, signal=0.6, atr=2.0)
        # Force close via signal reversal
        engine.on_bar(bar_idx=1, timestamp=t + timedelta(minutes=15), open_=100.5, high=101.0, low=99.0, close=99.5, signal=-0.6, atr=2.0)
        # Try entry again immediately — should be blocked by cooldown
        actions = engine.on_bar(
            bar_idx=2, timestamp=t + timedelta(minutes=30),
            open_=99.5, high=100.0, low=99.0, close=99.5, signal=-0.6, atr=2.0,
        )
        assert len(actions) == 0

    def test_cooldown_allows_after_elapsed(self):
        engine = _make_engine()
        t = datetime(2024, 1, 15, 10, 0)
        engine.on_bar(bar_idx=0, timestamp=t, open_=100.0, high=101.0, low=99.5, close=100.5, signal=0.6, atr=2.0)
        # Force close
        engine.on_bar(bar_idx=1, timestamp=t + timedelta(minutes=15), open_=100.5, high=101.0, low=99.0, close=99.5, signal=-0.6, atr=2.0)
        # After cooldown (8 bars and 120 min)
        actions = engine.on_bar(
            bar_idx=10, timestamp=t + timedelta(minutes=150),
            open_=99.5, high=100.0, low=99.0, close=99.5, signal=-0.6, atr=2.0,
        )
        assert len(actions) == 1


class TestExits:
    """Engine exit logic."""

    def test_signal_reversal_exit(self):
        engine = _make_engine()
        t = datetime(2024, 1, 15, 10, 0)
        # Enter long
        engine.on_bar(bar_idx=0, timestamp=t, open_=100.0, high=101.0, low=99.5, close=100.5, signal=0.6, atr=2.0)
        assert engine.position is not None
        # Signal reverses
        actions = engine.on_bar(
            bar_idx=1, timestamp=t + timedelta(minutes=15),
            open_=100.5, high=101.0, low=99.0, close=99.5, signal=-0.5, atr=2.0,
        )
        close_actions = [a for a in actions if a.action == "close"]
        assert len(close_actions) >= 1
        assert close_actions[0].reason == "signal_reversal"

    def test_stop_loss_exit(self):
        engine = _make_engine()
        t = datetime(2024, 1, 15, 10, 0)
        # Enter long at 100, ATR=2, SL mult=1.5 -> SL at 97
        engine.on_bar(bar_idx=0, timestamp=t, open_=100.0, high=101.0, low=99.5, close=100.5, signal=0.6, atr=2.0)
        # Price crashes below stop
        actions = engine.on_bar(
            bar_idx=1, timestamp=t + timedelta(minutes=15),
            open_=98.0, high=98.5, low=96.0, close=96.5, signal=0.3, atr=2.0,
        )
        close_actions = [a for a in actions if a.action == "close"]
        assert len(close_actions) >= 1
        assert close_actions[0].reason == "stop_loss"

    def test_no_double_position(self):
        engine = _make_engine()
        t = datetime(2024, 1, 15, 10, 0)
        engine.on_bar(bar_idx=0, timestamp=t, open_=100.0, high=101.0, low=99.5, close=100.5, signal=0.6, atr=2.0)
        # Another strong signal while already in position
        actions = engine.on_bar(
            bar_idx=1, timestamp=t + timedelta(minutes=15),
            open_=101.0, high=102.0, low=100.5, close=101.5, signal=0.8, atr=2.0,
        )
        # Should not enter again
        buy_actions = [a for a in actions if a.action == "buy"]
        assert len(buy_actions) == 0


class TestTradeLog:
    """Engine maintains a trade log."""

    def test_completed_trades_recorded(self):
        engine = _make_engine()
        t = datetime(2024, 1, 15, 10, 0)
        engine.on_bar(bar_idx=0, timestamp=t, open_=100.0, high=101.0, low=99.5, close=100.5, signal=0.6, atr=2.0)
        engine.on_bar(bar_idx=1, timestamp=t + timedelta(minutes=15), open_=100.5, high=101.0, low=99.0, close=99.5, signal=-0.6, atr=2.0)
        assert len(engine.trade_log) == 1
        trade = engine.trade_log[0]
        assert "entry_price" in trade
        assert "exit_price" in trade
        assert "pnl" in trade
        assert "exit_reason" in trade
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_engine.py -v`
Expected: FAIL — `ImportError`

- [ ] **Step 3: Write the implementation**

```python
# src/execution/engine.py
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta

from src.execution.sizing import kelly_size
from src.execution.stops import StopState, check_stops
from src.risk.risk_manager import RiskManager


@dataclass
class TradeAction:
    """A trade action to execute."""
    action: str  # "buy", "sell", "close"
    size: float  # fraction of equity
    reason: str  # "signal_long", "signal_short", "stop_loss", "signal_reversal", etc.
    price: float


@dataclass
class Position:
    """An open position."""
    side: str  # "long" or "short"
    entry_price: float
    entry_bar: int
    entry_time: datetime
    size: float
    stop_state: StopState


class ExecutionEngine:
    """Orchestrates entry/exit decisions each bar.

    Call on_bar() for each new bar. Returns list of TradeActions to execute.
    """

    def __init__(self, config: dict, win_rate: float, avg_win: float, avg_loss: float):
        ex = config["execution"]
        self._signal_threshold = config["model"]["signal_threshold"]
        self._kelly_fraction = ex["kelly_fraction"]
        self._max_position_pct = ex["max_position_pct"]
        self._atr_sl_mult = ex["atr_stop_loss_mult"]
        self._atr_tp_mult = ex["atr_take_profit_mult"]
        self._trailing_stop_pct = ex["trailing_stop_pct"]
        self._partial_profit_pct = ex["partial_profit_pct"]
        self._partial_profit_threshold = ex["partial_profit_threshold"]
        self._cooldown_bars = ex["cooldown_bars"]
        self._cooldown_minutes = ex["cooldown_minutes"]

        self._win_rate = win_rate
        self._avg_win = avg_win
        self._avg_loss = avg_loss

        risk = config["risk"]
        self.risk_manager = RiskManager(
            circuit_breaker_count=risk["circuit_breaker_count"],
            circuit_breaker_window_min=risk["circuit_breaker_window_min"],
            kill_switch_pct=risk["kill_switch_pct"],
            daily_loss_limit_pct=risk["daily_loss_limit_pct"],
        )

        self.position: Position | None = None
        self._last_trade_bar: int | None = None
        self._last_trade_time: datetime | None = None
        self.trade_log: list[dict] = []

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
        """Process one bar. Returns actions to execute."""
        actions: list[TradeAction] = []

        # --- Check exits first ---
        if self.position is not None:
            exit_action = self._check_exits(bar_idx, timestamp, high, low, close, signal)
            if exit_action is not None:
                actions.append(exit_action)

        # --- Check entries (only if flat after exits) ---
        if self.position is None:
            entry_action = self._check_entry(bar_idx, timestamp, close, signal, atr)
            if entry_action is not None:
                actions.append(entry_action)

        return actions

    def _check_exits(
        self, bar_idx: int, timestamp: datetime, high: float, low: float, close: float, signal: float,
    ) -> TradeAction | None:
        pos = self.position
        assert pos is not None

        # Signal reversal
        if pos.side == "long" and signal < 0:
            return self._close_position(close, "signal_reversal", bar_idx, timestamp)
        if pos.side == "short" and signal > 0:
            return self._close_position(close, "signal_reversal", bar_idx, timestamp)

        # Stop checks
        result = check_stops(pos.stop_state, bar_idx, high, low, close)
        if result is not None:
            if result.reason == "partial_profit":
                return self._partial_close(result, bar_idx, timestamp)
            return self._close_position(result.exit_price, result.reason, bar_idx, timestamp)

        return None

    def _check_entry(
        self, bar_idx: int, timestamp: datetime, close: float, signal: float, atr: float,
    ) -> TradeAction | None:
        # Signal threshold
        if abs(signal) <= self._signal_threshold:
            return None

        # Cooldown: bars
        if self._last_trade_bar is not None and (bar_idx - self._last_trade_bar) < self._cooldown_bars:
            return None

        # Cooldown: time
        if self._last_trade_time is not None:
            elapsed = (timestamp - self._last_trade_time).total_seconds() / 60
            if elapsed < self._cooldown_minutes:
                return None

        # Risk checks
        allowed, _ = self.risk_manager.can_trade(timestamp)
        if not allowed:
            return None

        # Determine side
        side = "long" if signal > 0 else "short"
        action = "buy" if side == "long" else "sell"
        reason = "signal_long" if side == "long" else "signal_short"

        # Position sizing
        size = kelly_size(
            self._win_rate, self._avg_win, self._avg_loss,
            self._kelly_fraction, self._max_position_pct,
        )
        if size <= 0:
            return None

        # Create position
        stop_state = StopState.from_entry(
            side=side,
            entry_price=close,
            atr=atr,
            atr_stop_loss_mult=self._atr_sl_mult,
            atr_take_profit_mult=self._atr_tp_mult,
            trailing_stop_pct=self._trailing_stop_pct,
            partial_profit_pct=self._partial_profit_pct,
            partial_profit_threshold=self._partial_profit_threshold,
            time_stop_bars=20,
            entry_bar=bar_idx,
        )
        self.position = Position(
            side=side, entry_price=close, entry_bar=bar_idx,
            entry_time=timestamp, size=size, stop_state=stop_state,
        )
        return TradeAction(action=action, size=size, reason=reason, price=close)

    def _close_position(
        self, exit_price: float, reason: str, bar_idx: int, timestamp: datetime,
    ) -> TradeAction:
        pos = self.position
        assert pos is not None

        if pos.side == "long":
            pnl = (exit_price - pos.entry_price) / pos.entry_price
        else:
            pnl = (pos.entry_price - exit_price) / pos.entry_price

        self.trade_log.append({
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
        })

        self.risk_manager.record_exit(pnl, reason, timestamp)
        self._last_trade_bar = bar_idx
        self._last_trade_time = timestamp
        self.position = None

        return TradeAction(action="close", size=pos.size, reason=reason, price=exit_price)

    def _partial_close(
        self, result, bar_idx: int, timestamp: datetime,
    ) -> TradeAction:
        pos = self.position
        assert pos is not None
        close_size = pos.size * result.close_fraction
        pos.size -= close_size
        return TradeAction(action="close", size=close_size, reason="partial_profit", price=result.exit_price)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_engine.py -v`
Expected: all 9 PASS

- [ ] **Step 5: Commit**

```bash
git add src/execution/engine.py tests/test_engine.py
git commit -m "feat(execution): engine — entry/exit orchestration with cooldown and risk checks"
```

---

### Task 5: Backtest Harness (`src/execution/backtest.py`)

**Files:**
- Create: `src/execution/backtest.py`
- Create: `tests/test_execution_backtest.py`

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_execution_backtest.py
import numpy as np
import pandas as pd
import pytest
from src.execution.backtest import run_backtest, BacktestResult


def _make_config():
    return {
        "execution": {
            "kelly_fraction": 0.10,
            "max_position_pct": 0.10,
            "atr_stop_loss_mult": 1.5,
            "atr_take_profit_mult": 3.0,
            "trailing_stop_pct": 0.015,
            "partial_profit_pct": 0.50,
            "partial_profit_threshold": 0.04,
            "cooldown_bars": 8,
            "cooldown_minutes": 120,
        },
        "model": {"signal_threshold": 0.3},
        "risk": {
            "circuit_breaker_count": 3,
            "circuit_breaker_window_min": 60,
            "kill_switch_pct": 0.06,
            "daily_loss_limit_pct": 0.03,
            "max_open_orders": 1,
        },
    }


def _trending_up_data(n=100):
    """Synthetic uptrending data with clear long signals."""
    np.random.seed(42)
    dates = pd.bdate_range("2024-01-02", periods=n)
    close = 100 + np.cumsum(np.random.randn(n) * 0.5 + 0.1)
    high = close + np.abs(np.random.randn(n))
    low = close - np.abs(np.random.randn(n))
    open_ = close + np.random.randn(n) * 0.3
    volume = np.random.randint(50_000_000, 100_000_000, n)

    prices = pd.DataFrame({
        "timestamp": dates, "open": open_, "high": high,
        "low": low, "close": close, "volume": volume,
    })
    # Strong long signals
    signals = pd.Series([0.6] * n, index=dates)
    # ATR approximation
    atr = pd.Series(np.full(n, 1.5), index=dates)
    return prices, signals, atr


def _flat_data(n=100):
    """Synthetic flat data with no signals."""
    np.random.seed(42)
    dates = pd.bdate_range("2024-01-02", periods=n)
    close = np.full(n, 100.0) + np.random.randn(n) * 0.1
    prices = pd.DataFrame({
        "timestamp": dates, "open": close, "high": close + 0.5,
        "low": close - 0.5, "close": close,
        "volume": np.random.randint(50_000_000, 100_000_000, n),
    })
    signals = pd.Series([0.1] * n, index=dates)
    atr = pd.Series(np.full(n, 0.5), index=dates)
    return prices, signals, atr


class TestRunBacktest:
    """Backtest harness integration tests."""

    def test_returns_backtest_result(self):
        prices, signals, atr = _trending_up_data()
        result = run_backtest(prices, signals, atr, _make_config())
        assert isinstance(result, BacktestResult)
        assert isinstance(result.equity_curve, pd.Series)
        assert isinstance(result.trades, list)
        assert "total_return" in result.summary

    def test_no_trades_on_flat_signal(self):
        prices, signals, atr = _flat_data()
        result = run_backtest(prices, signals, atr, _make_config())
        assert len(result.trades) == 0
        assert result.summary["num_trades"] == 0

    def test_trades_generated_on_signal(self):
        prices, signals, atr = _trending_up_data()
        result = run_backtest(prices, signals, atr, _make_config())
        assert len(result.trades) > 0

    def test_equity_curve_length_matches_bars(self):
        prices, signals, atr = _trending_up_data()
        result = run_backtest(prices, signals, atr, _make_config())
        assert len(result.equity_curve) == len(prices)

    def test_initial_equity_default(self):
        prices, signals, atr = _trending_up_data()
        result = run_backtest(prices, signals, atr, _make_config())
        assert result.equity_curve.iloc[0] == pytest.approx(100_000)

    def test_custom_initial_equity(self):
        prices, signals, atr = _trending_up_data()
        result = run_backtest(prices, signals, atr, _make_config(), initial_equity=50_000)
        assert result.equity_curve.iloc[0] == pytest.approx(50_000)

    def test_summary_has_required_keys(self):
        prices, signals, atr = _trending_up_data()
        result = run_backtest(prices, signals, atr, _make_config())
        required = {"total_return", "sharpe", "max_drawdown", "win_rate",
                     "profit_factor", "num_trades"}
        assert required.issubset(set(result.summary.keys()))
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_execution_backtest.py -v`
Expected: FAIL — `ImportError`

- [ ] **Step 3: Write the implementation**

```python
# src/execution/backtest.py
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.execution.engine import ExecutionEngine


@dataclass
class BacktestResult:
    """Results from a backtest run."""
    equity_curve: pd.Series
    trades: list[dict]
    summary: dict


def run_backtest(
    prices: pd.DataFrame,
    signals: pd.Series,
    atr: pd.Series,
    config: dict,
    initial_equity: float = 100_000,
    win_rate: float = 0.55,
    avg_win: float = 0.02,
    avg_loss: float = 0.015,
) -> BacktestResult:
    """Run backtest using the real ExecutionEngine over historical data.

    Args:
        prices: DataFrame with columns: timestamp, open, high, low, close, volume.
        signals: Series of signal scores, aligned with prices rows.
        atr: Series of ATR values, aligned with prices rows.
        config: Full config dict with execution, model, risk sections.
        initial_equity: Starting equity.
        win_rate: Historical win rate for Kelly sizing.
        avg_win: Historical average win for Kelly sizing.
        avg_loss: Historical average loss for Kelly sizing.

    Returns:
        BacktestResult with equity curve, trade list, and summary stats.
    """
    engine = ExecutionEngine(config, win_rate, avg_win, avg_loss)
    equity = initial_equity
    equity_values = []
    timestamps = prices["timestamp"].values

    for i in range(len(prices)):
        row = prices.iloc[i]
        sig = signals.iloc[i] if i < len(signals) else 0.0
        atr_val = atr.iloc[i] if i < len(atr) else 1.0
        ts = pd.Timestamp(timestamps[i]).to_pydatetime()

        actions = engine.on_bar(
            bar_idx=i, timestamp=ts,
            open_=row["open"], high=row["high"], low=row["low"], close=row["close"],
            signal=sig, atr=atr_val,
        )

        # Update equity based on closed trades
        for action in actions:
            if action.action == "close":
                # Find the most recent trade log entry
                if engine.trade_log:
                    last_trade = engine.trade_log[-1]
                    pnl_dollars = last_trade["pnl"] * last_trade["size"] * equity
                    equity += pnl_dollars

        equity_values.append(equity)

    # Close any remaining position at last bar's close
    if engine.position is not None:
        last = prices.iloc[-1]
        ts = pd.Timestamp(timestamps[-1]).to_pydatetime()
        engine.on_bar(
            bar_idx=len(prices), timestamp=ts,
            open_=last["close"], high=last["close"], low=last["close"], close=last["close"],
            signal=0.0, atr=1.0,
        )

    trades = engine.trade_log
    equity_curve = pd.Series(equity_values, index=pd.DatetimeIndex(timestamps))

    summary = _compute_summary(trades, equity_curve, initial_equity)

    return BacktestResult(equity_curve=equity_curve, trades=trades, summary=summary)


def _compute_summary(trades: list[dict], equity_curve: pd.Series, initial_equity: float) -> dict:
    """Compute summary statistics from trade log and equity curve."""
    if not trades:
        return {
            "total_return": 0.0, "sharpe": 0.0, "max_drawdown": 0.0,
            "win_rate": 0.0, "profit_factor": 0.0, "num_trades": 0,
        }

    pnls = [t["pnl"] for t in trades]
    winners = [p for p in pnls if p > 0]
    losers = [p for p in pnls if p <= 0]

    total_return = (equity_curve.iloc[-1] - initial_equity) / initial_equity
    win_rate = len(winners) / len(pnls)

    gross_profit = sum(winners) if winners else 0.0
    gross_loss = abs(sum(losers)) if losers else 0.0
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else float("inf")

    # Daily returns for Sharpe
    daily_returns = equity_curve.pct_change().dropna()
    if len(daily_returns) > 1 and daily_returns.std() > 0:
        sharpe = (daily_returns.mean() / daily_returns.std()) * np.sqrt(252)
    else:
        sharpe = 0.0

    # Max drawdown
    rolling_max = equity_curve.cummax()
    drawdowns = (equity_curve - rolling_max) / rolling_max
    max_drawdown = abs(drawdowns.min()) if len(drawdowns) > 0 else 0.0

    return {
        "total_return": total_return,
        "sharpe": sharpe,
        "max_drawdown": max_drawdown,
        "win_rate": win_rate,
        "profit_factor": profit_factor,
        "num_trades": len(trades),
    }
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_execution_backtest.py -v`
Expected: all 7 PASS

- [ ] **Step 5: Commit**

```bash
git add src/execution/backtest.py tests/test_execution_backtest.py
git commit -m "feat(execution): backtest harness using real engine over historical data"
```

---

### Task 6: Full regression — all tests pass

- [ ] **Step 1: Run full test suite**

Run: `pytest tests/ -v --tb=short`
Expected: all tests PASS (86 existing + ~45 new ≈ 131 total)

- [ ] **Step 2: Fix any failures**

If any existing tests broke, diagnose and fix.

- [ ] **Step 3: Final commit if fixes needed**

```bash
git commit -m "fix: resolve test regressions from Phase 3"
```
