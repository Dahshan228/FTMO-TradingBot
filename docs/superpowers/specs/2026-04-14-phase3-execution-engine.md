# Phase 3 — Execution Engine & Risk Management

**Date:** 2026-04-14
**Status:** Approved
**Depends on:** Phase 2 (model training) — merged to main

---

## Goal

Turn the LightGBM signal score (−1.0 to +1.0) into position decisions with proper sizing, stop management, and risk controls. Everything testable without a broker — pure logic, no API calls.

---

## Components

### 1. Position Sizing (`src/execution/sizing.py`)

Kelly criterion with conservative fraction and hard caps.

```python
def kelly_size(win_rate: float, avg_win: float, avg_loss: float, config: dict) -> float:
    """
    Returns position size as fraction of account equity.
    
    f* = (W * R - (1-W)) / R   where R = avg_win / avg_loss
    Applied fraction: f* * kelly_fraction (0.10 = tenth-Kelly)
    
    Hard caps:
      - max_position_pct (0.10 = 10% of account)
      - Never negative (clamp to 0)
    """
```

Inputs: historical win rate and avg win/loss from walk-forward results.
Config: `execution.kelly_fraction`, `execution.max_position_pct`.

### 2. Stop Management (`src/execution/stops.py`)

All stops computed at entry time based on ATR. Trailing stop updates each bar.

| Stop Type | Logic | Config Key |
|---|---|---|
| Stop loss | entry ∓ ATR × `atr_stop_loss_mult` | `execution.atr_stop_loss_mult: 1.5` |
| Take profit | entry ± ATR × `atr_take_profit_mult` | `execution.atr_take_profit_mult: 3.0` |
| Trailing stop | Activates at 2× ATR profit, trails at 1× ATR | `execution.trailing_stop_pct: 0.015` |
| Partial profit | Close 50% at +4% gain | `execution.partial_profit_pct/threshold` |
| Time stop | Close after 5 trading days | hardcoded (20 bars at daily) |

Direction-aware: long stops below entry, short stops above entry.

A `StopState` dataclass tracks per-position stop levels and updates each bar:
- `check_stops(position, current_bar) -> StopResult | None`
- Returns which stop triggered (or None), with exit price

### 3. Execution Engine (`src/execution/engine.py`)

Core orchestrator. Each bar, the engine:

1. **Check exits** — evaluate stops on open positions
2. **Check entries** — if flat, evaluate signal + filters
3. **Return actions** — list of `TradeAction` (BUY/SELL/CLOSE + size + reason)

Entry filters (ALL must pass):
- Signal exceeds threshold (±0.3)
- Cooldown elapsed (8 bars / 120 min since last trade)
- Risk manager approves (no circuit breaker, no daily limit hit, no kill switch)
- No open position (max 1 position)

Signal reversal exit: if holding long and signal < 0 (or short and signal > 0), close.

Key types:
```python
@dataclass
class Position:
    side: Literal["long", "short"]
    entry_price: float
    entry_bar: int
    entry_time: datetime
    size: float  # number of shares/contracts
    stop_state: StopState

@dataclass  
class TradeAction:
    action: Literal["buy", "sell", "close"]
    size: float
    reason: str  # "signal_long", "stop_loss", "trailing_stop", "signal_reversal", etc.
    price: float  # execution price (current bar's price)

@dataclass
class EngineState:
    position: Position | None
    last_trade_bar: int | None
    last_trade_time: datetime | None
    daily_pnl: float
    trades_today: list[TradeAction]
```

### 4. Risk Manager (`src/risk/risk_manager.py`)

Stateful risk checks. The engine calls `risk_manager.can_trade()` before entry and `risk_manager.record_trade()` after exit.

| Rule | Config | Logic |
|---|---|---|
| Circuit breaker | 3 stop-losses in 60 min | Track recent stop-loss exits with timestamps. If count >= 3 within window, block trading for 2 hours |
| Kill switch | 6% account drawdown | Track cumulative P&L from session start. If loss >= 6%, halt all trading |
| Daily loss limit | 3% | Track daily P&L. If loss >= 3%, no new trades until next session |
| Max open orders | 1 | Only 1 position at a time (enforced by engine, validated by risk manager) |

```python
class RiskManager:
    def can_trade(self) -> tuple[bool, str]:
        """Returns (allowed, reason). Reason explains why blocked."""
    
    def record_exit(self, pnl: float, exit_reason: str, exit_time: datetime):
        """Update internal state after a trade closes."""
    
    def reset_daily(self):
        """Called at start of each trading day."""
```

### 5. Backtest Harness (`src/execution/backtest.py`)

Simulates the engine over historical data to validate execution logic before broker integration.

```python
def run_backtest(
    prices: pd.DataFrame,      # OHLCV bars
    signals: pd.Series,        # signal scores per bar
    features: pd.DataFrame,    # for ATR computation
    config: dict,
    initial_equity: float = 100_000
) -> BacktestResult:
```

`BacktestResult` contains:
- Equity curve (pd.Series)
- List of all trades with entry/exit/pnl/reason
- Summary stats: total return, Sharpe, max drawdown, win rate, profit factor
- Per-trade breakdown for analysis

The backtest uses the real `ExecutionEngine` and `RiskManager` — no separate simulation logic. This ensures what we backtest is what we deploy.

---

## What This Phase Does NOT Include

- Broker API integration (Phase 4)
- News/event gate (Phase 4)  
- Live trading loop (Phase 4)
- Dashboard updates (later)
- Discord notifications (later)

---

## Testing Strategy

- **Unit tests per module:** sizing edge cases, each stop type, risk manager state transitions
- **Integration test:** full backtest over synthetic price data with known outcomes
- **Regression test:** backtest over real historical data, verify metrics are reasonable (not curve-fitted)

Target: ~30-40 new tests across the 4 modules.
