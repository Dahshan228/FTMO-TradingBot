# Phase 4 — Broker Integration & Live Trading

**Date:** 2026-04-15
**Status:** Approved
**Depends on:** Phase 3 (execution engine) — merged to main

---

## Goal

Connect the ExecutionEngine to live markets via Alpaca. Paper trading first, then live. Add news/event filtering, state persistence, and Discord notifications. No dashboard yet — monitor via Discord + logs.

---

## Architecture Decision

**Alpaca for both data and brokerage.** One SDK, one auth, one failure domain. Paper trading gives free real-time data. Live data subscription is cheap relative to capital at risk. No yfinance dependency for real-time bars.

---

## Components

### 1. BrokerAdapter Interface (`src/broker/adapter.py`)

Abstract base class defining the broker contract:

```python
class BrokerAdapter(ABC):
    def submit_order(self, side: str, qty: int, symbol: str,
                     order_type: str = "market",
                     time_in_force: str = "day") -> Order

    def cancel_order(self, order_id: str) -> None

    def get_position(self, symbol: str) -> BrokerPosition | None

    def get_account(self) -> AccountInfo

    def get_bars(self, symbol: str, timeframe: str,
                 start: datetime, end: datetime | None = None,
                 limit: int | None = None) -> pd.DataFrame
```

Return types are simple dataclasses (`Order`, `BrokerPosition`, `AccountInfo`) — no leaking Alpaca SDK types.

**AlpacaAdapter** (`src/broker/adapter.py`):
- Wraps `alpaca-py` SDK (`TradingClient`, `StockHistoricalDataClient`)
- Auth via env vars: `ALPACA_API_KEY`, `ALPACA_SECRET_KEY`
- Paper vs live controlled by `broker.base_url` in config (already exists)
- `get_bars()` returns DataFrame with columns: `timestamp, open, high, low, close, volume` — same schema as existing `fetcher.py` output

**MockAdapter** (`src/broker/mock_adapter.py`):
- In-memory, deterministic, for testing
- Pre-load bars, account balance, positions
- Records all submitted orders for assertions
- Simulates fills immediately at market price (no partial fills in mock)

### 2. News/Event Gate (`src/broker/news_gate.py`)

Static calendar approach — no third-party API dependency.

```python
class NewsGate:
    def __init__(self, calendar_path: str, block_before_min: int, block_after_min: int)

    def should_block(self, timestamp: datetime) -> tuple[bool, str]:
        """Returns (blocked, event_name). event_name is '' if not blocked."""
```

- Reads `config/economic_calendar.json` — list of `{date, time, event, impact}` entries
- Only "high" impact events trigger blocks: FOMC, CPI, NFP, GDP, PCE, FOMC minutes
- Block window: `block_minutes_before` (30) to `block_minutes_after` (15)
- Engine calls this in the entry path, same pattern as `risk_manager.can_trade()`
- Calendar file updated manually each month — these dates are published well in advance

Calendar format:
```json
[
  {"date": "2026-05-07", "time": "14:00", "event": "FOMC", "impact": "high"},
  {"date": "2026-05-13", "time": "08:30", "event": "CPI", "impact": "high"}
]
```

### 3. Live Trading Loop (`src/broker/live_loop.py`)

APScheduler-based loop running during market hours:

```python
class LiveTradingLoop:
    def __init__(self, config: dict, broker: BrokerAdapter,
                 engine: ExecutionEngine, news_gate: NewsGate,
                 state_manager: StateManager, notifier: DiscordNotifier)

    def start(self) -> None     # Start scheduler, block until shutdown
    def stop(self) -> None      # Graceful shutdown

    def on_bar_tick(self) -> None  # Called every 15 min by scheduler
```

**Each tick (`on_bar_tick`):**

1. Check market hours (9:30-16:00 ET). Skip if outside.
2. Fetch latest bars from Alpaca — enough history for feature computation (60 days lookback).
3. Compute features using existing `compute_features()`.
4. Run `predict_signal()` with the latest feature row.
5. Compute ATR from the bar data.
6. Call `engine.on_bar()` with current bar + signal + ATR.
7. If engine returns TradeActions:
   - Convert TradeAction size (fraction) to share quantity using account equity
   - Submit orders via BrokerAdapter
   - Persist state to SQLite
   - Send Discord notification
8. Log everything.

**Scheduling:**
- APScheduler `CronTrigger`: every 15 min (minute='0,15,30,45'), Mon-Fri
- Bar alignment: tick at :00, :15, :30, :45 — fetch the bar that just closed
- First tick at 9:45 (first complete 15-min bar after 9:30 open)
- Last tick at 16:00 (closing bar)

**Daily lifecycle:**
- 9:30 ET: `risk_manager.reset_daily()`, restore state from DB
- 16:00 ET: Force-close any open position (day trading, no overnight holds for now)
- 16:15 ET: Send daily summary via Discord

**Shutdown:**
- SIGINT/SIGTERM handler → `stop()`
- Cancel pending orders, persist state, send Discord alert

### 4. State Persistence (`src/broker/state.py`)

Leverage existing SQLite `state` and `trades` tables:

```python
class StateManager:
    def __init__(self, db: Database)

    def save_position(self, position: Position | None) -> None
    def load_position(self) -> Position | None

    def save_risk_state(self, cumulative_pnl: float, daily_pnl: float) -> None
    def load_risk_state(self) -> tuple[float, float]

    def save_last_trade_time(self, timestamp: datetime | None) -> None
    def load_last_trade_time(self) -> datetime | None
```

- State stored as JSON in the existing `state` table (key-value)
- Trades logged to existing `trades` table on every close
- On startup: load state from DB, reconcile with Alpaca position
  - If DB says flat but Alpaca has a position → adopt Alpaca position, log warning
  - If DB says position but Alpaca is flat → clear DB position, log warning
- State saved after every trade action — crash-safe

### 5. Discord Notifications (`src/broker/discord.py`)

Simple webhook, no bot framework needed:

```python
class DiscordNotifier:
    def __init__(self, webhook_url: str | None)

    def send_trade(self, trade: dict) -> None
    def send_error(self, error: str, context: str = "") -> None
    def send_daily_summary(self, stats: dict) -> None
    def send_startup(self, mode: str) -> None
    def send_shutdown(self, reason: str) -> None
```

- `DISCORD_WEBHOOK_URL` env var — if not set, notifications are no-ops (logging only)
- Fire-and-forget with 5s timeout — never block trading on notification failure
- Embed formatting: color-coded (green = profit, red = loss, yellow = warning)
- Rate limit: max 1 message per 2 seconds (Discord webhook limit is 30/min)

### 6. Retry & Error Handling

| Scenario | Strategy |
|---|---|
| Broker API timeout/5xx | 3 retries, exponential backoff (1s, 2s, 4s) |
| Order rejection (insufficient funds, etc.) | Log + Discord alert, do NOT retry |
| Partial fill | Treat as filled for filled qty, adjust position size |
| Connection loss | Pause trading, Discord alert, retry every 30s |
| Unrecoverable error | Kill switch, Discord alert, graceful exit |
| Feature computation fails | Skip bar, log warning, Discord alert |
| Model prediction fails | Skip bar, log warning, Discord alert |

### 7. Entry Point (`src/broker/main.py`)

```python
def main():
    """Entry point for live trading. Handles setup, signal handling, and shutdown."""
```

- Loads config, initializes all components
- Validates env vars (API keys, Discord webhook)
- Prints startup banner (mode, symbol, timeframe, risk limits)
- Starts live loop
- CLI args: `--paper` (default), `--live` (requires confirmation prompt)

Run with: `python -m src.broker.main` or `python -m src.broker.main --live`

---

## Config Changes

### New keys in `settings.yaml`

```yaml
broker:
  provider: alpaca
  base_url: https://paper-api.alpaca.markets  # existing
  timeframe: 15Min                             # existing
  symbol: SPY                                  # existing
  retry_attempts: 3
  retry_backoff_base: 1.0

news:
  enabled: true
  block_minutes_before: 30
  block_minutes_after: 15
  calendar_path: config/economic_calendar.json

live:
  bar_interval_minutes: 15
  market_open: "09:30"
  market_close: "16:00"
  timezone: "US/Eastern"
  feature_lookback_days: 60
  force_close_eod: true
```

### New environment variables

- `ALPACA_API_KEY` — required
- `ALPACA_SECRET_KEY` — required
- `DISCORD_WEBHOOK_URL` — optional (notifications disabled if missing)

---

## Dependencies

New pip packages:
- `alpaca-py` — Alpaca SDK for trading + data
- `APScheduler>=3.10` — cron-style scheduling
- `requests` — Discord webhooks (likely already available)

---

## What This Phase Does NOT Include

- Web dashboard (monitor via Discord + logs)
- Multi-symbol support
- Limit orders (market orders only — SPY has tight spreads)
- Options trading
- Automated calendar updates
- Overnight position holding (force-close at EOD)
- WebSocket streaming (polling every 15 min is sufficient for 15-min bars)

---

## Testing Strategy

- **MockAdapter tests:** Order submission, fill handling, position tracking, rejection scenarios, account queries
- **NewsGate tests:** Block/allow timing, edge cases at event boundaries, missing calendar file, empty calendar
- **State persistence tests:** Save/restore round-trip, crash recovery, reconciliation with broker state
- **Live loop tests:** Bar alignment, feature computation pipeline, end-to-end mock session
- **Discord tests:** Webhook formatting (mock HTTP), failure doesn't block trading, disabled mode
- **Retry tests:** Backoff timing, max retries, different error types
- **Integration test:** Full mock session — startup → bars flow in → trades execute → state persists → shutdown

Target: ~40-50 new tests.
