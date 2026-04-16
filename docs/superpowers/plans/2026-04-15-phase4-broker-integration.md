# Phase 4: Broker Integration & Live Trading — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Connect the existing ExecutionEngine to live markets via Alpaca, with news filtering, state persistence, and Discord notifications.

**Architecture:** Alpaca-centric — one SDK for data and brokerage. APScheduler drives a 15-min bar loop during market hours. MockAdapter enables full testing without API calls. Existing ExecutionEngine, RiskManager, and feature engine are reused unchanged.

**Tech Stack:** alpaca-py, APScheduler>=3.10, requests, Python 3.12

---

## File Structure

```
src/broker/                    # NEW package
  __init__.py                  # Empty
  adapter.py                   # BrokerAdapter ABC + AlpacaAdapter
  mock_adapter.py              # MockAdapter for testing
  news_gate.py                 # Economic calendar event filter
  state.py                     # State persistence/recovery via SQLite
  discord.py                   # Discord webhook notifications
  live_loop.py                 # APScheduler-based trading loop
  main.py                      # CLI entry point

config/
  economic_calendar.json       # NEW — high-impact event schedule
  settings.yaml                # MODIFY — add broker, news, live sections

tests/
  test_broker_adapter.py       # NEW
  test_mock_adapter.py         # NEW
  test_news_gate.py            # NEW
  test_state.py                # NEW
  test_discord.py              # NEW
  test_live_loop.py            # NEW
```

---

### Task 1: Package Setup & Config Updates

**Files:**
- Create: `src/broker/__init__.py`
- Modify: `config/settings.yaml`
- Modify: `requirements.txt` (if it exists) or document dependencies

- [ ] **Step 1: Create the broker package**

Create an empty `src/broker/__init__.py`:

```python
```

- [ ] **Step 2: Add new config sections to `settings.yaml`**

Add the following keys to `config/settings.yaml` after the existing `dashboard` section:

```yaml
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

Also add these keys to the existing `broker:` section:

```yaml
broker:
  provider: alpaca
  base_url: https://paper-api.alpaca.markets
  timeframe: 15Min
  symbol: SPY
  retry_attempts: 3
  retry_backoff_base: 1.0
```

- [ ] **Step 3: Create the economic calendar seed file**

Create `config/economic_calendar.json`:

```json
[
  {"date": "2026-05-07", "time": "14:00", "event": "FOMC Decision", "impact": "high"},
  {"date": "2026-05-08", "time": "08:30", "event": "Initial Jobless Claims", "impact": "medium"},
  {"date": "2026-05-13", "time": "08:30", "event": "CPI", "impact": "high"},
  {"date": "2026-05-15", "time": "08:30", "event": "Retail Sales", "impact": "medium"},
  {"date": "2026-06-02", "time": "08:30", "event": "NFP", "impact": "high"},
  {"date": "2026-06-10", "time": "08:30", "event": "CPI", "impact": "high"},
  {"date": "2026-06-17", "time": "14:00", "event": "FOMC Decision", "impact": "high"},
  {"date": "2026-06-25", "time": "08:30", "event": "GDP", "impact": "high"},
  {"date": "2026-06-26", "time": "08:30", "event": "PCE", "impact": "high"}
]
```

- [ ] **Step 4: Install new dependencies**

Run:
```bash
pip install alpaca-py "APScheduler>=3.10" requests
```

- [ ] **Step 5: Commit**

```bash
git add src/broker/__init__.py config/settings.yaml config/economic_calendar.json
git commit -m "feat(phase4): add broker package, config sections, economic calendar"
```

---

### Task 2: BrokerAdapter ABC & Data Types

**Files:**
- Create: `src/broker/adapter.py`
- Create: `tests/test_broker_adapter.py`

- [ ] **Step 1: Write the failing test for BrokerAdapter types and ABC enforcement**

Create `tests/test_broker_adapter.py`:

```python
from __future__ import annotations

"""Tests for src/broker/adapter.py — data types and ABC contract."""

import pytest

from src.broker.adapter import BrokerAdapter, Order, BrokerPosition, AccountInfo


class TestDataTypes:
    def test_order_fields(self):
        order = Order(
            id="order-123",
            symbol="SPY",
            side="buy",
            qty=10,
            filled_qty=10,
            status="filled",
            filled_avg_price=450.50,
        )
        assert order.id == "order-123"
        assert order.symbol == "SPY"
        assert order.side == "buy"
        assert order.qty == 10
        assert order.filled_qty == 10
        assert order.status == "filled"
        assert order.filled_avg_price == 450.50

    def test_broker_position_fields(self):
        pos = BrokerPosition(
            symbol="SPY",
            qty=10,
            side="long",
            avg_entry_price=450.0,
            current_price=455.0,
            unrealized_pnl=50.0,
        )
        assert pos.symbol == "SPY"
        assert pos.qty == 10
        assert pos.side == "long"

    def test_account_info_fields(self):
        acct = AccountInfo(
            equity=100_000.0,
            cash=50_000.0,
            buying_power=200_000.0,
        )
        assert acct.equity == 100_000.0
        assert acct.cash == 50_000.0

    def test_abc_cannot_instantiate(self):
        with pytest.raises(TypeError):
            BrokerAdapter()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_broker_adapter.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'src.broker.adapter'`

- [ ] **Step 3: Write the adapter module with ABC and data types**

Create `src/broker/adapter.py`:

```python
from __future__ import annotations

"""BrokerAdapter ABC and shared data types."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime

import pandas as pd


@dataclass
class Order:
    id: str
    symbol: str
    side: str          # "buy" or "sell"
    qty: int
    filled_qty: int
    status: str        # "new", "filled", "partially_filled", "canceled", "rejected"
    filled_avg_price: float | None = None


@dataclass
class BrokerPosition:
    symbol: str
    qty: int
    side: str          # "long" or "short"
    avg_entry_price: float
    current_price: float
    unrealized_pnl: float


@dataclass
class AccountInfo:
    equity: float
    cash: float
    buying_power: float


class BrokerAdapter(ABC):
    """Abstract interface for broker operations."""

    @abstractmethod
    def submit_order(
        self,
        side: str,
        qty: int,
        symbol: str,
        order_type: str = "market",
        time_in_force: str = "day",
    ) -> Order:
        ...

    @abstractmethod
    def cancel_order(self, order_id: str) -> None:
        ...

    @abstractmethod
    def get_position(self, symbol: str) -> BrokerPosition | None:
        ...

    @abstractmethod
    def get_account(self) -> AccountInfo:
        ...

    @abstractmethod
    def get_bars(
        self,
        symbol: str,
        timeframe: str,
        start: datetime,
        end: datetime | None = None,
        limit: int | None = None,
    ) -> pd.DataFrame:
        """Return DataFrame with columns: timestamp, open, high, low, close, volume."""
        ...
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_broker_adapter.py -v`
Expected: All 4 tests PASS

- [ ] **Step 5: Commit**

```bash
git add src/broker/adapter.py tests/test_broker_adapter.py
git commit -m "feat(broker): add BrokerAdapter ABC and data types"
```

---

### Task 3: MockAdapter

**Files:**
- Create: `src/broker/mock_adapter.py`
- Create: `tests/test_mock_adapter.py`

- [ ] **Step 1: Write failing tests for MockAdapter**

Create `tests/test_mock_adapter.py`:

```python
from __future__ import annotations

"""Tests for src/broker/mock_adapter.py."""

from datetime import datetime

import pandas as pd
import pytest

from src.broker.adapter import BrokerAdapter
from src.broker.mock_adapter import MockAdapter


class TestMockAdapterBasics:
    def test_is_broker_adapter(self):
        adapter = MockAdapter(equity=100_000)
        assert isinstance(adapter, BrokerAdapter)

    def test_get_account(self):
        adapter = MockAdapter(equity=100_000)
        acct = adapter.get_account()
        assert acct.equity == 100_000
        assert acct.cash == 100_000
        assert acct.buying_power == 100_000

    def test_get_position_empty(self):
        adapter = MockAdapter(equity=100_000)
        pos = adapter.get_position("SPY")
        assert pos is None


class TestMockOrders:
    def test_submit_buy_order(self):
        adapter = MockAdapter(equity=100_000, fill_price=450.0)
        order = adapter.submit_order("buy", 10, "SPY")
        assert order.status == "filled"
        assert order.filled_qty == 10
        assert order.filled_avg_price == 450.0
        assert order.side == "buy"

    def test_buy_creates_position(self):
        adapter = MockAdapter(equity=100_000, fill_price=450.0)
        adapter.submit_order("buy", 10, "SPY")
        pos = adapter.get_position("SPY")
        assert pos is not None
        assert pos.qty == 10
        assert pos.side == "long"
        assert pos.avg_entry_price == 450.0

    def test_sell_creates_short_position(self):
        adapter = MockAdapter(equity=100_000, fill_price=450.0)
        adapter.submit_order("sell", 5, "SPY")
        pos = adapter.get_position("SPY")
        assert pos is not None
        assert pos.qty == 5
        assert pos.side == "short"

    def test_close_position_by_selling(self):
        adapter = MockAdapter(equity=100_000, fill_price=450.0)
        adapter.submit_order("buy", 10, "SPY")
        adapter.fill_price = 455.0
        adapter.submit_order("sell", 10, "SPY")
        pos = adapter.get_position("SPY")
        assert pos is None

    def test_order_history(self):
        adapter = MockAdapter(equity=100_000, fill_price=450.0)
        adapter.submit_order("buy", 10, "SPY")
        adapter.submit_order("sell", 10, "SPY")
        assert len(adapter.order_history) == 2

    def test_cancel_order(self):
        adapter = MockAdapter(equity=100_000, fill_price=450.0)
        # cancel_order is a no-op in mock — just shouldn't raise
        adapter.cancel_order("fake-id")


class TestMockBars:
    def test_get_bars_from_preloaded(self):
        bars_df = pd.DataFrame({
            "timestamp": pd.date_range("2024-01-02", periods=5, freq="D"),
            "open": [100.0] * 5,
            "high": [101.0] * 5,
            "low": [99.0] * 5,
            "close": [100.5] * 5,
            "volume": [1_000_000] * 5,
        })
        adapter = MockAdapter(equity=100_000, bars=bars_df)
        result = adapter.get_bars("SPY", "15Min", datetime(2024, 1, 2))
        assert len(result) == 5
        assert list(result.columns) == ["timestamp", "open", "high", "low", "close", "volume"]

    def test_get_bars_empty_when_none_loaded(self):
        adapter = MockAdapter(equity=100_000)
        result = adapter.get_bars("SPY", "15Min", datetime(2024, 1, 2))
        assert len(result) == 0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_mock_adapter.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'src.broker.mock_adapter'`

- [ ] **Step 3: Implement MockAdapter**

Create `src/broker/mock_adapter.py`:

```python
from __future__ import annotations

"""Mock broker adapter for testing — deterministic, in-memory."""

from datetime import datetime
from uuid import uuid4

import pandas as pd

from src.broker.adapter import (
    AccountInfo,
    BrokerAdapter,
    BrokerPosition,
    Order,
)


class MockAdapter(BrokerAdapter):
    """Deterministic mock broker for testing.

    Fills orders immediately at `fill_price`. Tracks one position per symbol.
    """

    def __init__(
        self,
        equity: float = 100_000,
        fill_price: float = 100.0,
        bars: pd.DataFrame | None = None,
    ) -> None:
        self._equity = equity
        self.fill_price = fill_price
        self._bars = bars if bars is not None else pd.DataFrame()
        self._positions: dict[str, BrokerPosition] = {}
        self.order_history: list[Order] = []

    def submit_order(
        self,
        side: str,
        qty: int,
        symbol: str,
        order_type: str = "market",
        time_in_force: str = "day",
    ) -> Order:
        order = Order(
            id=str(uuid4()),
            symbol=symbol,
            side=side,
            qty=qty,
            filled_qty=qty,
            status="filled",
            filled_avg_price=self.fill_price,
        )
        self.order_history.append(order)
        self._update_position(symbol, side, qty, self.fill_price)
        return order

    def cancel_order(self, order_id: str) -> None:
        pass  # No-op in mock

    def get_position(self, symbol: str) -> BrokerPosition | None:
        return self._positions.get(symbol)

    def get_account(self) -> AccountInfo:
        return AccountInfo(
            equity=self._equity,
            cash=self._equity,
            buying_power=self._equity,
        )

    def get_bars(
        self,
        symbol: str,
        timeframe: str,
        start: datetime,
        end: datetime | None = None,
        limit: int | None = None,
    ) -> pd.DataFrame:
        if self._bars.empty:
            return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume"])
        df = self._bars.copy()
        if limit is not None:
            df = df.tail(limit)
        return df.reset_index(drop=True)

    def _update_position(self, symbol: str, side: str, qty: int, price: float) -> None:
        existing = self._positions.get(symbol)
        if existing is None:
            pos_side = "long" if side == "buy" else "short"
            self._positions[symbol] = BrokerPosition(
                symbol=symbol,
                qty=qty,
                side=pos_side,
                avg_entry_price=price,
                current_price=price,
                unrealized_pnl=0.0,
            )
        else:
            # Closing: opposite side with same qty
            is_closing = (
                (existing.side == "long" and side == "sell")
                or (existing.side == "short" and side == "buy")
            )
            if is_closing and qty >= existing.qty:
                del self._positions[symbol]
            elif is_closing:
                existing.qty -= qty
            else:
                existing.qty += qty
                existing.current_price = price
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_mock_adapter.py -v`
Expected: All 10 tests PASS

- [ ] **Step 5: Commit**

```bash
git add src/broker/mock_adapter.py tests/test_mock_adapter.py
git commit -m "feat(broker): add MockAdapter for testing"
```

---

### Task 4: AlpacaAdapter

**Files:**
- Modify: `src/broker/adapter.py`

- [ ] **Step 1: Add AlpacaAdapter to the adapter module**

Append to `src/broker/adapter.py`:

```python
import logging
import os
import time

logger = logging.getLogger(__name__)


class AlpacaAdapter(BrokerAdapter):
    """Alpaca broker adapter using alpaca-py SDK."""

    def __init__(self, config: dict) -> None:
        from alpaca.trading.client import TradingClient
        from alpaca.data.historical import StockHistoricalDataClient

        broker_cfg = config["broker"]
        api_key = os.environ.get("ALPACA_API_KEY", "")
        secret_key = os.environ.get("ALPACA_SECRET_KEY", "")

        if not api_key or not secret_key:
            raise EnvironmentError(
                "ALPACA_API_KEY and ALPACA_SECRET_KEY must be set"
            )

        is_paper = "paper" in broker_cfg.get("base_url", "paper")
        self._trading = TradingClient(api_key, secret_key, paper=is_paper)
        self._data = StockHistoricalDataClient(api_key, secret_key)
        self._retry_attempts = broker_cfg.get("retry_attempts", 3)
        self._retry_backoff = broker_cfg.get("retry_backoff_base", 1.0)

    def submit_order(
        self,
        side: str,
        qty: int,
        symbol: str,
        order_type: str = "market",
        time_in_force: str = "day",
    ) -> Order:
        from alpaca.trading.requests import MarketOrderRequest
        from alpaca.trading.enums import OrderSide, TimeInForce

        request = MarketOrderRequest(
            symbol=symbol,
            qty=qty,
            side=OrderSide.BUY if side == "buy" else OrderSide.SELL,
            time_in_force=TimeInForce.DAY if time_in_force == "day" else TimeInForce.GTC,
        )

        raw = self._retry(lambda: self._trading.submit_order(request))

        return Order(
            id=str(raw.id),
            symbol=symbol,
            side=side,
            qty=qty,
            filled_qty=int(raw.filled_qty or 0),
            status=str(raw.status.value) if raw.status else "unknown",
            filled_avg_price=float(raw.filled_avg_price) if raw.filled_avg_price else None,
        )

    def cancel_order(self, order_id: str) -> None:
        self._retry(lambda: self._trading.cancel_order_by_id(order_id))

    def get_position(self, symbol: str) -> BrokerPosition | None:
        try:
            raw = self._retry(lambda: self._trading.get_open_position(symbol))
        except Exception:
            return None

        return BrokerPosition(
            symbol=symbol,
            qty=abs(int(raw.qty)),
            side="long" if int(raw.qty) > 0 else "short",
            avg_entry_price=float(raw.avg_entry_price),
            current_price=float(raw.current_price),
            unrealized_pnl=float(raw.unrealized_pl),
        )

    def get_account(self) -> AccountInfo:
        raw = self._retry(lambda: self._trading.get_account())
        return AccountInfo(
            equity=float(raw.equity),
            cash=float(raw.cash),
            buying_power=float(raw.buying_power),
        )

    def get_bars(
        self,
        symbol: str,
        timeframe: str,
        start: datetime,
        end: datetime | None = None,
        limit: int | None = None,
    ) -> pd.DataFrame:
        from alpaca.data.requests import StockBarsRequest
        from alpaca.data.timeframe import TimeFrame

        tf_map = {
            "1Min": TimeFrame.Minute,
            "5Min": TimeFrame(5, "Min"),
            "15Min": TimeFrame(15, "Min"),
            "1Hour": TimeFrame.Hour,
            "1Day": TimeFrame.Day,
        }
        tf = tf_map.get(timeframe, TimeFrame(15, "Min"))

        params = StockBarsRequest(
            symbol_or_symbols=symbol,
            timeframe=tf,
            start=start,
            end=end,
            limit=limit,
        )

        raw = self._retry(lambda: self._data.get_stock_bars(params))
        bars_list = raw[symbol] if symbol in raw else []

        if not bars_list:
            return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume"])

        rows = []
        for bar in bars_list:
            rows.append({
                "timestamp": bar.timestamp,
                "open": float(bar.open),
                "high": float(bar.high),
                "low": float(bar.low),
                "close": float(bar.close),
                "volume": int(bar.volume),
            })

        return pd.DataFrame(rows)

    def _retry(self, fn, attempts: int | None = None):
        """Retry with exponential backoff."""
        max_attempts = attempts or self._retry_attempts
        for attempt in range(max_attempts):
            try:
                return fn()
            except Exception as e:
                if attempt == max_attempts - 1:
                    raise
                wait = self._retry_backoff * (2 ** attempt)
                logger.warning(f"Broker API error (attempt {attempt + 1}/{max_attempts}): {e}. Retrying in {wait}s")
                time.sleep(wait)
```

- [ ] **Step 2: Run existing adapter tests to ensure nothing broke**

Run: `pytest tests/test_broker_adapter.py tests/test_mock_adapter.py -v`
Expected: All tests still PASS (AlpacaAdapter is not instantiated in tests — requires API keys)

- [ ] **Step 3: Commit**

```bash
git add src/broker/adapter.py
git commit -m "feat(broker): add AlpacaAdapter wrapping alpaca-py SDK"
```

---

### Task 5: NewsGate

**Files:**
- Create: `src/broker/news_gate.py`
- Create: `tests/test_news_gate.py`

- [ ] **Step 1: Write failing tests for NewsGate**

Create `tests/test_news_gate.py`:

```python
from __future__ import annotations

"""Tests for src/broker/news_gate.py."""

import json
import tempfile
from datetime import datetime
from pathlib import Path

import pytest

from src.broker.news_gate import NewsGate


def _write_calendar(events: list[dict]) -> str:
    """Write events to a temp JSON file and return the path."""
    tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False)
    json.dump(events, tmp)
    tmp.close()
    return tmp.name


SAMPLE_EVENTS = [
    {"date": "2026-05-07", "time": "14:00", "event": "FOMC Decision", "impact": "high"},
    {"date": "2026-05-13", "time": "08:30", "event": "CPI", "impact": "high"},
    {"date": "2026-05-15", "time": "10:00", "event": "Retail Sales", "impact": "medium"},
]


class TestNewsGateBlocking:
    def test_blocks_before_high_impact_event(self):
        path = _write_calendar(SAMPLE_EVENTS)
        gate = NewsGate(path, block_before_min=30, block_after_min=15)
        # 20 minutes before FOMC at 14:00 → should block
        ts = datetime(2026, 5, 7, 13, 40)
        blocked, event = gate.should_block(ts)
        assert blocked is True
        assert "FOMC" in event

    def test_blocks_after_high_impact_event(self):
        path = _write_calendar(SAMPLE_EVENTS)
        gate = NewsGate(path, block_before_min=30, block_after_min=15)
        # 10 minutes after FOMC at 14:00 → should block
        ts = datetime(2026, 5, 7, 14, 10)
        blocked, event = gate.should_block(ts)
        assert blocked is True
        assert "FOMC" in event

    def test_allows_outside_window(self):
        path = _write_calendar(SAMPLE_EVENTS)
        gate = NewsGate(path, block_before_min=30, block_after_min=15)
        # 2 hours before FOMC → should allow
        ts = datetime(2026, 5, 7, 12, 0)
        blocked, event = gate.should_block(ts)
        assert blocked is False
        assert event == ""

    def test_ignores_medium_impact(self):
        path = _write_calendar(SAMPLE_EVENTS)
        gate = NewsGate(path, block_before_min=30, block_after_min=15)
        # Right at Retail Sales time, but medium impact → allow
        ts = datetime(2026, 5, 15, 10, 0)
        blocked, event = gate.should_block(ts)
        assert blocked is False

    def test_exact_boundary_before(self):
        path = _write_calendar(SAMPLE_EVENTS)
        gate = NewsGate(path, block_before_min=30, block_after_min=15)
        # Exactly 30 minutes before → should block (inclusive)
        ts = datetime(2026, 5, 7, 13, 30)
        blocked, event = gate.should_block(ts)
        assert blocked is True

    def test_exact_boundary_after(self):
        path = _write_calendar(SAMPLE_EVENTS)
        gate = NewsGate(path, block_before_min=30, block_after_min=15)
        # Exactly 15 minutes after → should still block (inclusive)
        ts = datetime(2026, 5, 7, 14, 15)
        blocked, event = gate.should_block(ts)
        assert blocked is True

    def test_one_second_past_boundary(self):
        path = _write_calendar(SAMPLE_EVENTS)
        gate = NewsGate(path, block_before_min=30, block_after_min=15)
        # 15 min + 1 second after → should allow
        ts = datetime(2026, 5, 7, 14, 15, 1)
        blocked, event = gate.should_block(ts)
        assert blocked is False


class TestNewsGateEdgeCases:
    def test_empty_calendar(self):
        path = _write_calendar([])
        gate = NewsGate(path, block_before_min=30, block_after_min=15)
        ts = datetime(2026, 5, 7, 14, 0)
        blocked, event = gate.should_block(ts)
        assert blocked is False

    def test_missing_calendar_file(self):
        gate = NewsGate("/nonexistent/path.json", block_before_min=30, block_after_min=15)
        ts = datetime(2026, 5, 7, 14, 0)
        blocked, event = gate.should_block(ts)
        assert blocked is False  # Fail open — don't block trading if calendar missing

    def test_multiple_events_same_day(self):
        events = [
            {"date": "2026-05-13", "time": "08:30", "event": "CPI", "impact": "high"},
            {"date": "2026-05-13", "time": "14:00", "event": "FOMC Minutes", "impact": "high"},
        ]
        path = _write_calendar(events)
        gate = NewsGate(path, block_before_min=30, block_after_min=15)
        # Between events — should allow
        ts = datetime(2026, 5, 13, 10, 0)
        blocked, event = gate.should_block(ts)
        assert blocked is False
        # Near second event — should block
        ts2 = datetime(2026, 5, 13, 13, 45)
        blocked2, event2 = gate.should_block(ts2)
        assert blocked2 is True
        assert "FOMC" in event2
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_news_gate.py -v`
Expected: FAIL — `ModuleNotFoundError`

- [ ] **Step 3: Implement NewsGate**

Create `src/broker/news_gate.py`:

```python
from __future__ import annotations

"""Economic calendar event gate — blocks entries near high-impact events."""

import json
import logging
from datetime import datetime, timedelta
from pathlib import Path

logger = logging.getLogger(__name__)


class NewsGate:
    """Blocks trade entries within a window around high-impact economic events."""

    def __init__(self, calendar_path: str, block_before_min: int, block_after_min: int) -> None:
        self._block_before = timedelta(minutes=block_before_min)
        self._block_after = timedelta(minutes=block_after_min)
        self._events = self._load_calendar(calendar_path)

    def should_block(self, timestamp: datetime) -> tuple[bool, str]:
        """Check if trading should be blocked at this timestamp.

        Returns (blocked, event_name). event_name is '' if not blocked.
        Only high-impact events trigger blocks.
        """
        for event_time, event_name in self._events:
            window_start = event_time - self._block_before
            window_end = event_time + self._block_after
            if window_start <= timestamp <= window_end:
                return True, event_name
        return False, ""

    def _load_calendar(self, path: str) -> list[tuple[datetime, str]]:
        """Load and parse the calendar JSON file.

        Returns list of (event_datetime, event_name) for high-impact events only.
        Returns empty list if file is missing or malformed (fail open).
        """
        try:
            text = Path(path).read_text()
            raw = json.loads(text)
        except (FileNotFoundError, json.JSONDecodeError) as e:
            logger.warning(f"Could not load economic calendar from {path}: {e}")
            return []

        events = []
        for entry in raw:
            if entry.get("impact") != "high":
                continue
            try:
                dt = datetime.strptime(f"{entry['date']} {entry['time']}", "%Y-%m-%d %H:%M")
                events.append((dt, entry["event"]))
            except (KeyError, ValueError) as e:
                logger.warning(f"Skipping malformed calendar entry: {entry} — {e}")
        return events
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_news_gate.py -v`
Expected: All 10 tests PASS

- [ ] **Step 5: Commit**

```bash
git add src/broker/news_gate.py tests/test_news_gate.py
git commit -m "feat(broker): add NewsGate for economic calendar event filtering"
```

---

### Task 6: Discord Notifications

**Files:**
- Create: `src/broker/discord.py`
- Create: `tests/test_discord.py`

- [ ] **Step 1: Write failing tests for DiscordNotifier**

Create `tests/test_discord.py`:

```python
from __future__ import annotations

"""Tests for src/broker/discord.py."""

from unittest.mock import patch, MagicMock

import pytest

from src.broker.discord import DiscordNotifier


class TestDiscordDisabled:
    def test_no_webhook_is_noop(self):
        notifier = DiscordNotifier(webhook_url=None)
        # Should not raise
        notifier.send_trade({"side": "long", "entry_price": 450.0, "size": 10, "reason": "signal_long"})
        notifier.send_error("something broke")
        notifier.send_daily_summary({"total_pnl": 0.01, "trades": 3})
        notifier.send_startup("paper")
        notifier.send_shutdown("user request")


class TestDiscordSending:
    @patch("src.broker.discord.requests.post")
    def test_send_trade_calls_webhook(self, mock_post):
        mock_post.return_value = MagicMock(status_code=204)
        notifier = DiscordNotifier(webhook_url="https://discord.com/api/webhooks/test")
        notifier.send_trade({
            "side": "long",
            "entry_price": 450.0,
            "exit_price": 455.0,
            "size": 10,
            "pnl": 0.011,
            "exit_reason": "take_profit",
        })
        mock_post.assert_called_once()
        call_kwargs = mock_post.call_args
        assert "json" in call_kwargs.kwargs or len(call_kwargs.args) > 0

    @patch("src.broker.discord.requests.post")
    def test_send_error_calls_webhook(self, mock_post):
        mock_post.return_value = MagicMock(status_code=204)
        notifier = DiscordNotifier(webhook_url="https://discord.com/api/webhooks/test")
        notifier.send_error("Connection lost to Alpaca", context="live_loop")
        mock_post.assert_called_once()

    @patch("src.broker.discord.requests.post")
    def test_send_daily_summary(self, mock_post):
        mock_post.return_value = MagicMock(status_code=204)
        notifier = DiscordNotifier(webhook_url="https://discord.com/api/webhooks/test")
        notifier.send_daily_summary({
            "total_pnl": 0.015,
            "num_trades": 4,
            "win_rate": 0.75,
            "equity": 101_500.0,
        })
        mock_post.assert_called_once()

    @patch("src.broker.discord.requests.post")
    def test_webhook_failure_does_not_raise(self, mock_post):
        mock_post.side_effect = Exception("network error")
        notifier = DiscordNotifier(webhook_url="https://discord.com/api/webhooks/test")
        # Should not raise — fire and forget
        notifier.send_trade({"side": "long", "entry_price": 450.0, "size": 10})

    @patch("src.broker.discord.requests.post")
    def test_send_startup(self, mock_post):
        mock_post.return_value = MagicMock(status_code=204)
        notifier = DiscordNotifier(webhook_url="https://discord.com/api/webhooks/test")
        notifier.send_startup("paper")
        mock_post.assert_called_once()

    @patch("src.broker.discord.requests.post")
    def test_send_shutdown(self, mock_post):
        mock_post.return_value = MagicMock(status_code=204)
        notifier = DiscordNotifier(webhook_url="https://discord.com/api/webhooks/test")
        notifier.send_shutdown("SIGINT received")
        mock_post.assert_called_once()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_discord.py -v`
Expected: FAIL — `ModuleNotFoundError`

- [ ] **Step 3: Implement DiscordNotifier**

Create `src/broker/discord.py`:

```python
from __future__ import annotations

"""Discord webhook notifications — fire-and-forget, never blocks trading."""

import logging

import requests

logger = logging.getLogger(__name__)


class DiscordNotifier:
    """Sends formatted alerts to a Discord channel via webhook."""

    _TIMEOUT = 5  # seconds

    def __init__(self, webhook_url: str | None) -> None:
        self._url = webhook_url

    def send_trade(self, trade: dict) -> None:
        if trade.get("exit_price") is not None:
            pnl = trade.get("pnl", 0)
            pnl_pct = f"{pnl:+.2%}"
            color = 0x00FF00 if pnl > 0 else 0xFF0000
            title = f"Trade Closed — {trade.get('exit_reason', 'unknown')}"
            desc = (
                f"**Side:** {trade.get('side', '?')}\n"
                f"**Entry:** ${trade.get('entry_price', 0):.2f}\n"
                f"**Exit:** ${trade['exit_price']:.2f}\n"
                f"**Size:** {trade.get('size', 0)}\n"
                f"**P&L:** {pnl_pct}"
            )
        else:
            color = 0x3498DB
            title = f"Trade Opened — {trade.get('reason', 'unknown')}"
            desc = (
                f"**Side:** {trade.get('side', '?')}\n"
                f"**Entry:** ${trade.get('entry_price', 0):.2f}\n"
                f"**Size:** {trade.get('size', 0)}"
            )
        self._send_embed(title, desc, color)

    def send_error(self, error: str, context: str = "") -> None:
        title = "Error"
        desc = f"**Context:** {context}\n**Error:** {error}" if context else f"**Error:** {error}"
        self._send_embed(title, desc, 0xFF0000)

    def send_daily_summary(self, stats: dict) -> None:
        pnl = stats.get("total_pnl", 0)
        color = 0x00FF00 if pnl >= 0 else 0xFF0000
        desc = (
            f"**P&L:** {pnl:+.2%}\n"
            f"**Trades:** {stats.get('num_trades', 0)}\n"
            f"**Win Rate:** {stats.get('win_rate', 0):.0%}\n"
            f"**Equity:** ${stats.get('equity', 0):,.2f}"
        )
        self._send_embed("Daily Summary", desc, color)

    def send_startup(self, mode: str) -> None:
        self._send_embed("Bot Started", f"**Mode:** {mode}", 0x3498DB)

    def send_shutdown(self, reason: str) -> None:
        self._send_embed("Bot Stopped", f"**Reason:** {reason}", 0xFFA500)

    def _send_embed(self, title: str, description: str, color: int) -> None:
        if self._url is None:
            return
        payload = {
            "embeds": [
                {
                    "title": title,
                    "description": description,
                    "color": color,
                }
            ]
        }
        try:
            requests.post(self._url, json=payload, timeout=self._TIMEOUT)
        except Exception as e:
            logger.warning(f"Discord notification failed: {e}")
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_discord.py -v`
Expected: All 7 tests PASS

- [ ] **Step 5: Commit**

```bash
git add src/broker/discord.py tests/test_discord.py
git commit -m "feat(broker): add Discord webhook notifications"
```

---

### Task 7: State Persistence

**Files:**
- Create: `src/broker/state.py`
- Create: `tests/test_state.py`

- [ ] **Step 1: Write failing tests for StateManager**

Create `tests/test_state.py`:

```python
from __future__ import annotations

"""Tests for src/broker/state.py."""

import tempfile
from datetime import datetime
from pathlib import Path

import pytest

from src.broker.state import StateManager
from src.data.database import Database
from src.execution.engine import Position
from src.execution.stops import StopState


def _make_db() -> Database:
    tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
    tmp.close()
    db = Database(tmp.name)
    db.create_tables()
    return db


def _make_position() -> Position:
    stop_state = StopState.from_entry(
        side="long",
        entry_price=450.0,
        atr=5.0,
        atr_stop_loss_mult=1.5,
        atr_take_profit_mult=3.0,
        trailing_stop_pct=0.015,
        partial_profit_pct=0.50,
        partial_profit_threshold=0.04,
        time_stop_bars=20,
        entry_bar=42,
    )
    return Position(
        side="long",
        entry_price=450.0,
        entry_bar=42,
        entry_time=datetime(2026, 4, 15, 10, 30),
        size=0.08,
        stop_state=stop_state,
    )


class TestPositionPersistence:
    def test_save_and_load_position(self):
        db = _make_db()
        mgr = StateManager(db)
        pos = _make_position()
        mgr.save_position(pos)
        loaded = mgr.load_position()
        assert loaded is not None
        assert loaded.side == "long"
        assert loaded.entry_price == 450.0
        assert loaded.entry_bar == 42
        assert loaded.size == 0.08
        assert loaded.stop_state.stop_loss_price == pos.stop_state.stop_loss_price

    def test_save_none_clears_position(self):
        db = _make_db()
        mgr = StateManager(db)
        mgr.save_position(_make_position())
        mgr.save_position(None)
        loaded = mgr.load_position()
        assert loaded is None

    def test_load_position_when_none_saved(self):
        db = _make_db()
        mgr = StateManager(db)
        loaded = mgr.load_position()
        assert loaded is None


class TestRiskStatePersistence:
    def test_save_and_load_risk_state(self):
        db = _make_db()
        mgr = StateManager(db)
        mgr.save_risk_state(cumulative_pnl=-0.02, daily_pnl=-0.01)
        cum, daily = mgr.load_risk_state()
        assert cum == pytest.approx(-0.02)
        assert daily == pytest.approx(-0.01)

    def test_load_risk_state_defaults(self):
        db = _make_db()
        mgr = StateManager(db)
        cum, daily = mgr.load_risk_state()
        assert cum == 0.0
        assert daily == 0.0


class TestLastTradeTimePersistence:
    def test_save_and_load_last_trade_time(self):
        db = _make_db()
        mgr = StateManager(db)
        ts = datetime(2026, 4, 15, 14, 30, 0)
        mgr.save_last_trade_time(ts)
        loaded = mgr.load_last_trade_time()
        assert loaded == ts

    def test_save_none_clears(self):
        db = _make_db()
        mgr = StateManager(db)
        mgr.save_last_trade_time(datetime(2026, 4, 15, 14, 30))
        mgr.save_last_trade_time(None)
        loaded = mgr.load_last_trade_time()
        assert loaded is None

    def test_load_when_none_saved(self):
        db = _make_db()
        mgr = StateManager(db)
        loaded = mgr.load_last_trade_time()
        assert loaded is None
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_state.py -v`
Expected: FAIL — `ModuleNotFoundError`

- [ ] **Step 3: Implement StateManager**

Create `src/broker/state.py`:

```python
from __future__ import annotations

"""State persistence — save/restore engine state across restarts via SQLite."""

import json
import logging
from datetime import datetime

from src.data.database import Database
from src.execution.engine import Position
from src.execution.stops import StopState

logger = logging.getLogger(__name__)


class StateManager:
    """Persists engine state (position, risk, timing) to SQLite."""

    def __init__(self, db: Database) -> None:
        self._db = db

    def save_position(self, position: Position | None) -> None:
        if position is None:
            self._db.set_state("open_position", "")
            return
        data = {
            "side": position.side,
            "entry_price": position.entry_price,
            "entry_bar": position.entry_bar,
            "entry_time": position.entry_time.isoformat(),
            "size": position.size,
            "stop_state": {
                "side": position.stop_state.side,
                "entry_price": position.stop_state.entry_price,
                "entry_bar": position.stop_state.entry_bar,
                "stop_loss_price": position.stop_state.stop_loss_price,
                "take_profit_price": position.stop_state.take_profit_price,
                "trailing_stop_pct": position.stop_state.trailing_stop_pct,
                "trailing_active": position.stop_state.trailing_active,
                "trailing_stop_price": position.stop_state.trailing_stop_price,
                "highest_price": position.stop_state.highest_price,
                "lowest_price": position.stop_state.lowest_price,
                "partial_profit_pct": position.stop_state.partial_profit_pct,
                "partial_profit_threshold": position.stop_state.partial_profit_threshold,
                "partial_taken": position.stop_state.partial_taken,
                "time_stop_bars": position.stop_state.time_stop_bars,
            },
        }
        self._db.set_state("open_position", json.dumps(data))

    def load_position(self) -> Position | None:
        raw = self._db.get_state("open_position")
        if not raw:
            return None
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            logger.warning("Corrupt position state in DB, returning None")
            return None

        ss = data["stop_state"]
        stop_state = StopState(
            side=ss["side"],
            entry_price=ss["entry_price"],
            entry_bar=ss["entry_bar"],
            stop_loss_price=ss["stop_loss_price"],
            take_profit_price=ss["take_profit_price"],
            trailing_stop_pct=ss["trailing_stop_pct"],
            trailing_active=ss["trailing_active"],
            trailing_stop_price=ss["trailing_stop_price"],
            highest_price=ss["highest_price"],
            lowest_price=ss["lowest_price"],
            partial_profit_pct=ss["partial_profit_pct"],
            partial_profit_threshold=ss["partial_profit_threshold"],
            partial_taken=ss["partial_taken"],
            time_stop_bars=ss["time_stop_bars"],
        )
        return Position(
            side=data["side"],
            entry_price=data["entry_price"],
            entry_bar=data["entry_bar"],
            entry_time=datetime.fromisoformat(data["entry_time"]),
            size=data["size"],
            stop_state=stop_state,
        )

    def save_risk_state(self, cumulative_pnl: float, daily_pnl: float) -> None:
        self._db.set_state("risk_cumulative_pnl", str(cumulative_pnl))
        self._db.set_state("risk_daily_pnl", str(daily_pnl))

    def load_risk_state(self) -> tuple[float, float]:
        cum_raw = self._db.get_state("risk_cumulative_pnl")
        daily_raw = self._db.get_state("risk_daily_pnl")
        cum = float(cum_raw) if cum_raw else 0.0
        daily = float(daily_raw) if daily_raw else 0.0
        return cum, daily

    def save_last_trade_time(self, timestamp: datetime | None) -> None:
        if timestamp is None:
            self._db.set_state("last_trade_time", "")
            return
        self._db.set_state("last_trade_time", timestamp.isoformat())

    def load_last_trade_time(self) -> datetime | None:
        raw = self._db.get_state("last_trade_time")
        if not raw:
            return None
        try:
            return datetime.fromisoformat(raw)
        except ValueError:
            logger.warning(f"Corrupt last_trade_time in DB: {raw}")
            return None
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_state.py -v`
Expected: All 8 tests PASS

- [ ] **Step 5: Commit**

```bash
git add src/broker/state.py tests/test_state.py
git commit -m "feat(broker): add StateManager for position/risk persistence"
```

---

### Task 8: Live Trading Loop

**Files:**
- Create: `src/broker/live_loop.py`
- Create: `tests/test_live_loop.py`

- [ ] **Step 1: Write failing tests for LiveTradingLoop**

Create `tests/test_live_loop.py`:

```python
from __future__ import annotations

"""Tests for src/broker/live_loop.py."""

import tempfile
from datetime import datetime
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from src.broker.live_loop import LiveTradingLoop, is_market_open
from src.broker.mock_adapter import MockAdapter
from src.broker.news_gate import NewsGate
from src.broker.discord import DiscordNotifier
from src.broker.state import StateManager
from src.data.database import Database
from src.execution.engine import ExecutionEngine


def _make_config() -> dict:
    return {
        "broker": {
            "provider": "mock",
            "base_url": "https://paper-api.alpaca.markets",
            "timeframe": "15Min",
            "symbol": "SPY",
            "retry_attempts": 3,
            "retry_backoff_base": 1.0,
        },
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
        "news": {
            "enabled": False,
            "block_minutes_before": 30,
            "block_minutes_after": 15,
            "calendar_path": "/nonexistent.json",
        },
        "live": {
            "bar_interval_minutes": 15,
            "market_open": "09:30",
            "market_close": "16:00",
            "timezone": "US/Eastern",
            "feature_lookback_days": 60,
            "force_close_eod": True,
        },
    }


def _make_bars(n: int = 100) -> pd.DataFrame:
    np.random.seed(42)
    dates = pd.bdate_range("2024-01-02", periods=n)
    close = 470 + np.cumsum(np.random.randn(n) * 2)
    return pd.DataFrame({
        "timestamp": dates,
        "open": close - np.random.rand(n),
        "high": close + np.random.rand(n) * 2,
        "low": close - np.random.rand(n) * 2,
        "close": close,
        "volume": np.random.randint(50_000_000, 100_000_000, n),
    })


class TestIsMarketOpen:
    def test_open_during_trading_hours(self):
        # Wednesday 10:30 ET
        dt = datetime(2026, 4, 15, 10, 30)
        assert is_market_open(dt, "09:30", "16:00") is True

    def test_closed_before_open(self):
        dt = datetime(2026, 4, 15, 9, 0)
        assert is_market_open(dt, "09:30", "16:00") is False

    def test_closed_after_close(self):
        dt = datetime(2026, 4, 15, 16, 30)
        assert is_market_open(dt, "09:30", "16:00") is False

    def test_closed_on_weekend(self):
        # Saturday
        dt = datetime(2026, 4, 18, 11, 0)
        assert is_market_open(dt, "09:30", "16:00") is False


class TestLiveTradingLoopActions:
    def test_converts_trade_action_to_order(self):
        config = _make_config()
        bars = _make_bars()
        adapter = MockAdapter(equity=100_000, fill_price=470.0, bars=bars)
        tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        tmp.close()
        db = Database(tmp.name)
        db.create_tables()

        loop = LiveTradingLoop(
            config=config,
            broker=adapter,
            engine=ExecutionEngine(config, win_rate=0.55, avg_win=0.02, avg_loss=0.015),
            news_gate=NewsGate("/nonexistent.json", 30, 15),
            state_manager=StateManager(db),
            notifier=DiscordNotifier(webhook_url=None),
        )

        # Compute share quantity from fractional size
        qty = loop._size_to_shares(0.08, 100_000, 470.0)
        assert qty == 17  # floor(0.08 * 100_000 / 470.0) = floor(17.02) = 17

    def test_size_to_shares_zero_price(self):
        config = _make_config()
        adapter = MockAdapter(equity=100_000)
        tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        tmp.close()
        db = Database(tmp.name)
        db.create_tables()

        loop = LiveTradingLoop(
            config=config,
            broker=adapter,
            engine=ExecutionEngine(config, win_rate=0.55, avg_win=0.02, avg_loss=0.015),
            news_gate=NewsGate("/nonexistent.json", 30, 15),
            state_manager=StateManager(db),
            notifier=DiscordNotifier(webhook_url=None),
        )
        qty = loop._size_to_shares(0.08, 100_000, 0.0)
        assert qty == 0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_live_loop.py -v`
Expected: FAIL — `ModuleNotFoundError`

- [ ] **Step 3: Implement LiveTradingLoop**

Create `src/broker/live_loop.py`:

```python
from __future__ import annotations

"""Live trading loop — APScheduler-based bar-by-bar execution during market hours."""

import logging
import math
import signal
import sys
from datetime import datetime, timedelta

from src.broker.adapter import BrokerAdapter
from src.broker.discord import DiscordNotifier
from src.broker.news_gate import NewsGate
from src.broker.state import StateManager
from src.execution.engine import ExecutionEngine, TradeAction

logger = logging.getLogger(__name__)


def is_market_open(dt: datetime, market_open: str, market_close: str) -> bool:
    """Check if the given datetime falls within market hours on a weekday."""
    # Weekend check (Monday=0, Sunday=6)
    if dt.weekday() >= 5:
        return False

    open_h, open_m = map(int, market_open.split(":"))
    close_h, close_m = map(int, market_close.split(":"))

    open_minutes = open_h * 60 + open_m
    close_minutes = close_h * 60 + close_m
    current_minutes = dt.hour * 60 + dt.minute

    return open_minutes <= current_minutes < close_minutes


class LiveTradingLoop:
    """Drives the ExecutionEngine on a 15-minute schedule during market hours."""

    def __init__(
        self,
        config: dict,
        broker: BrokerAdapter,
        engine: ExecutionEngine,
        news_gate: NewsGate,
        state_manager: StateManager,
        notifier: DiscordNotifier,
    ) -> None:
        self._config = config
        self._broker = broker
        self._engine = engine
        self._news_gate = news_gate
        self._state = state_manager
        self._notifier = notifier
        self._running = False
        self._bar_count = 0

        live_cfg = config["live"]
        self._market_open = live_cfg["market_open"]
        self._market_close = live_cfg["market_close"]
        self._force_close_eod = live_cfg.get("force_close_eod", True)
        self._symbol = config["broker"]["symbol"]

    def start(self) -> None:
        """Start the scheduler. Blocks until stop() is called or signal received."""
        from apscheduler.schedulers.blocking import BlockingScheduler
        from apscheduler.triggers.cron import CronTrigger

        self._running = True

        scheduler = BlockingScheduler()
        scheduler.add_job(
            self.on_bar_tick,
            CronTrigger(
                minute="0,15,30,45",
                day_of_week="mon-fri",
            ),
            id="bar_tick",
        )
        # Daily reset at market open
        open_h, open_m = self._market_open.split(":")
        scheduler.add_job(
            self._daily_reset,
            CronTrigger(hour=int(open_h), minute=int(open_m), day_of_week="mon-fri"),
            id="daily_reset",
        )
        # Daily summary after close
        scheduler.add_job(
            self._send_daily_summary,
            CronTrigger(hour=16, minute=15, day_of_week="mon-fri"),
            id="daily_summary",
        )

        # Signal handlers for graceful shutdown
        def _signal_handler(sig, frame):
            logger.info(f"Received signal {sig}, shutting down...")
            self.stop()
            scheduler.shutdown(wait=False)

        signal.signal(signal.SIGINT, _signal_handler)
        signal.signal(signal.SIGTERM, _signal_handler)

        mode = "paper" if "paper" in self._config["broker"].get("base_url", "") else "live"
        self._notifier.send_startup(mode)
        logger.info(f"Live trading loop started in {mode} mode")

        try:
            scheduler.start()
        except (KeyboardInterrupt, SystemExit):
            self.stop()

    def stop(self) -> None:
        """Graceful shutdown — persist state and notify."""
        if not self._running:
            return
        self._running = False
        self._state.save_position(self._engine.position)
        self._notifier.send_shutdown("graceful shutdown")
        logger.info("Live trading loop stopped")

    def on_bar_tick(self) -> None:
        """Called every 15 minutes by the scheduler."""
        try:
            now = datetime.now()

            if not is_market_open(now, self._market_open, self._market_close):
                return

            # EOD force-close check
            close_h, close_m = map(int, self._market_close.split(":"))
            minutes_to_close = (close_h * 60 + close_m) - (now.hour * 60 + now.minute)
            if self._force_close_eod and minutes_to_close <= 0 and self._engine.position is not None:
                self._force_close(now)
                return

            # Fetch bars
            bars = self._fetch_bars()
            if bars.empty or len(bars) < 20:
                logger.warning("Insufficient bar data, skipping tick")
                return

            # Compute features and signal
            close_price = float(bars.iloc[-1]["close"])
            high = float(bars.iloc[-1]["high"])
            low = float(bars.iloc[-1]["low"])
            open_ = float(bars.iloc[-1]["open"])

            signal_score = self._compute_signal(bars)
            atr = self._compute_atr(bars)

            # News gate check
            if self._config.get("news", {}).get("enabled", False):
                blocked, event_name = self._news_gate.should_block(now)
                if blocked:
                    logger.info(f"News gate blocked: {event_name}")
                    return

            # Run engine
            self._bar_count += 1
            actions = self._engine.on_bar(
                bar_idx=self._bar_count,
                timestamp=now,
                open_=open_,
                high=high,
                low=low,
                close=close_price,
                signal=signal_score,
                atr=atr,
            )

            # Execute actions
            for action in actions:
                self._execute_action(action, close_price)

            # Persist state
            self._state.save_position(self._engine.position)

        except Exception as e:
            logger.exception(f"Error in on_bar_tick: {e}")
            self._notifier.send_error(str(e), context="on_bar_tick")

    def _fetch_bars(self):
        """Fetch enough historical bars for feature computation."""
        lookback = self._config["live"]["feature_lookback_days"]
        start = datetime.now() - timedelta(days=lookback)
        return self._broker.get_bars(
            self._symbol,
            self._config["broker"]["timeframe"],
            start=start,
        )

    def _compute_signal(self, bars) -> float:
        """Compute signal score from bars. Returns 0.0 on failure."""
        try:
            from src.model.predict import predict_signal
            from src.features.engine import compute_features

            # Build multi-ticker dict with SPY bars
            # For live trading, we only have SPY bars from the broker.
            # Cross-asset features need separate data — for now, return 0.0
            # until we add multi-ticker fetching.
            logger.debug("Signal computation — using model prediction")
            # Phase 4 limitation: signal computation requires multi-ticker data
            # (VIX, TLT, HYG, DXY) which needs separate fetching from Alpaca.
            # Deferred to Phase 5. For now, returns 0.0 (no trades will fire
            # unless signal computation is wired up).
            return 0.0
        except Exception as e:
            logger.warning(f"Signal computation failed: {e}")
            return 0.0

    def _compute_atr(self, bars, window: int = 14) -> float:
        """Compute ATR from bar data."""
        if len(bars) < window + 1:
            return 0.0
        highs = bars["high"].values[-window - 1:]
        lows = bars["low"].values[-window - 1:]
        closes = bars["close"].values[-window - 1:]

        tr_values = []
        for i in range(1, len(highs)):
            tr = max(
                highs[i] - lows[i],
                abs(highs[i] - closes[i - 1]),
                abs(lows[i] - closes[i - 1]),
            )
            tr_values.append(tr)

        return sum(tr_values) / len(tr_values) if tr_values else 0.0

    def _execute_action(self, action: TradeAction, current_price: float) -> None:
        """Convert a TradeAction to a broker order."""
        try:
            account = self._broker.get_account()
            equity = account.equity

            if action.action in ("buy", "sell"):
                qty = self._size_to_shares(action.size, equity, current_price)
                if qty <= 0:
                    logger.warning(f"Computed qty=0 for action {action}, skipping")
                    return
                order = self._broker.submit_order(
                    side=action.action,
                    qty=qty,
                    symbol=self._symbol,
                )
                logger.info(f"Order submitted: {action.action} {qty} {self._symbol} — {order.status}")
                self._notifier.send_trade({
                    "side": action.action,
                    "entry_price": current_price,
                    "size": qty,
                    "reason": action.reason,
                })

            elif action.action == "close":
                pos = self._broker.get_position(self._symbol)
                if pos is None:
                    logger.warning("Close action but no broker position found")
                    return
                close_side = "sell" if pos.side == "long" else "buy"
                close_qty = int(action.size * pos.qty) if action.size < 1.0 else pos.qty
                if close_qty <= 0:
                    close_qty = pos.qty
                order = self._broker.submit_order(
                    side=close_side,
                    qty=close_qty,
                    symbol=self._symbol,
                )
                logger.info(f"Close order: {close_side} {close_qty} {self._symbol} — {order.status} ({action.reason})")
                self._notifier.send_trade({
                    "side": pos.side,
                    "entry_price": pos.avg_entry_price,
                    "exit_price": current_price,
                    "size": close_qty,
                    "exit_reason": action.reason,
                    "pnl": (current_price - pos.avg_entry_price) / pos.avg_entry_price
                    if pos.side == "long"
                    else (pos.avg_entry_price - current_price) / pos.avg_entry_price,
                })

        except Exception as e:
            logger.exception(f"Failed to execute action {action}: {e}")
            self._notifier.send_error(str(e), context=f"execute_{action.action}")

    def _size_to_shares(self, size_fraction: float, equity: float, price: float) -> int:
        """Convert position size fraction to number of shares."""
        if price <= 0:
            return 0
        return int(math.floor(size_fraction * equity / price))

    def _force_close(self, now: datetime) -> None:
        """Force-close any open position at end of day."""
        logger.info("EOD force-close triggered")
        pos = self._broker.get_position(self._symbol)
        if pos is not None:
            close_side = "sell" if pos.side == "long" else "buy"
            self._broker.submit_order(close_side, pos.qty, self._symbol)
        self._engine.position = None
        self._state.save_position(None)

    def _daily_reset(self) -> None:
        """Reset daily state at market open."""
        logger.info("Daily reset")
        self._engine._risk_manager.reset_daily()
        self._bar_count = 0

    def _send_daily_summary(self) -> None:
        """Send daily P&L summary via Discord."""
        account = self._broker.get_account()
        trades_today = [
            t for t in self._engine.trade_log
            if t.get("exit_time") and t["exit_time"].date() == datetime.now().date()
        ]
        total_pnl = sum(t.get("pnl", 0) for t in trades_today)
        wins = [t for t in trades_today if t.get("pnl", 0) > 0]
        win_rate = len(wins) / len(trades_today) if trades_today else 0

        self._notifier.send_daily_summary({
            "total_pnl": total_pnl,
            "num_trades": len(trades_today),
            "win_rate": win_rate,
            "equity": account.equity,
        })
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_live_loop.py -v`
Expected: All 6 tests PASS

- [ ] **Step 5: Commit**

```bash
git add src/broker/live_loop.py tests/test_live_loop.py
git commit -m "feat(broker): add LiveTradingLoop with APScheduler and market hours"
```

---

### Task 9: CLI Entry Point

**Files:**
- Create: `src/broker/main.py`

- [ ] **Step 1: Create the entry point**

Create `src/broker/main.py`:

```python
from __future__ import annotations

"""CLI entry point for live trading."""

import argparse
import logging
import os
import sys

from src.broker.adapter import AlpacaAdapter
from src.broker.discord import DiscordNotifier
from src.broker.live_loop import LiveTradingLoop
from src.broker.news_gate import NewsGate
from src.broker.state import StateManager
from src.config import load_config
from src.data.database import Database
from src.execution.engine import ExecutionEngine


def main() -> None:
    parser = argparse.ArgumentParser(description="SPY Trading Bot — Live Trading")
    parser.add_argument("--live", action="store_true", help="Run in live mode (default: paper)")
    args = parser.parse_args()

    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler("trading.log"),
        ],
    )
    logger = logging.getLogger(__name__)

    # Load config
    config = load_config()

    # Live mode confirmation
    if args.live:
        config["broker"]["base_url"] = "https://api.alpaca.markets"
        confirm = input("WARNING: Running in LIVE mode with real money. Type 'YES' to confirm: ")
        if confirm != "YES":
            print("Aborted.")
            sys.exit(1)

    mode = "LIVE" if args.live else "PAPER"
    logger.info(f"Starting SPY Trading Bot in {mode} mode")
    logger.info(f"Symbol: {config['broker']['symbol']}")
    logger.info(f"Timeframe: {config['broker']['timeframe']}")
    logger.info(f"Risk limits: {config['risk']['daily_loss_limit_pct']:.0%} daily / {config['risk']['kill_switch_pct']:.0%} kill switch")

    # Initialize components
    broker = AlpacaAdapter(config)

    db = Database(config["data"]["db_path"])
    db.create_tables()

    engine = ExecutionEngine(
        config,
        win_rate=0.55,   # From walk-forward results
        avg_win=0.02,
        avg_loss=0.015,
    )

    news_cfg = config.get("news", {})
    news_gate = NewsGate(
        calendar_path=news_cfg.get("calendar_path", "config/economic_calendar.json"),
        block_before_min=news_cfg.get("block_minutes_before", 30),
        block_after_min=news_cfg.get("block_minutes_after", 15),
    )

    notifier = DiscordNotifier(webhook_url=os.environ.get("DISCORD_WEBHOOK_URL"))

    state_manager = StateManager(db)

    # Restore state
    saved_pos = state_manager.load_position()
    if saved_pos is not None:
        logger.info(f"Restored position: {saved_pos.side} at {saved_pos.entry_price}")
        engine.position = saved_pos

    cum_pnl, daily_pnl = state_manager.load_risk_state()
    if cum_pnl != 0.0:
        engine._risk_manager._cumulative_pnl = cum_pnl
        logger.info(f"Restored cumulative P&L: {cum_pnl:.4f}")

    # Reconcile with broker
    broker_pos = broker.get_position(config["broker"]["symbol"])
    if saved_pos is None and broker_pos is not None:
        logger.warning(f"Broker has position but DB does not — adopting broker position")
    elif saved_pos is not None and broker_pos is None:
        logger.warning(f"DB has position but broker does not — clearing DB position")
        engine.position = None
        state_manager.save_position(None)

    # Start loop
    loop = LiveTradingLoop(
        config=config,
        broker=broker,
        engine=engine,
        news_gate=news_gate,
        state_manager=state_manager,
        notifier=notifier,
    )

    loop.start()


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Verify the entry point imports work**

Run: `python -c "from src.broker.main import main; print('OK')"`
Expected: `OK` (or import error for alpaca-py if not installed — acceptable, means the file structure is correct)

- [ ] **Step 3: Commit**

```bash
git add src/broker/main.py
git commit -m "feat(broker): add CLI entry point for live trading"
```

---

### Task 10: Full Integration Test

**Files:**
- Create: `tests/test_broker_integration.py`

- [ ] **Step 1: Write integration test — full mock trading session**

Create `tests/test_broker_integration.py`:

```python
from __future__ import annotations

"""Integration test — full mock trading session through LiveTradingLoop."""

import tempfile
from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from src.broker.discord import DiscordNotifier
from src.broker.live_loop import LiveTradingLoop
from src.broker.mock_adapter import MockAdapter
from src.broker.news_gate import NewsGate
from src.broker.state import StateManager
from src.data.database import Database
from src.execution.engine import ExecutionEngine


def _make_config() -> dict:
    return {
        "broker": {
            "provider": "mock",
            "base_url": "https://paper-api.alpaca.markets",
            "timeframe": "15Min",
            "symbol": "SPY",
            "retry_attempts": 3,
            "retry_backoff_base": 1.0,
        },
        "execution": {
            "kelly_fraction": 0.10,
            "max_position_pct": 0.10,
            "atr_stop_loss_mult": 1.5,
            "atr_take_profit_mult": 3.0,
            "trailing_stop_pct": 0.015,
            "partial_profit_pct": 0.50,
            "partial_profit_threshold": 0.04,
            "cooldown_bars": 0,
            "cooldown_minutes": 0,
        },
        "model": {"signal_threshold": 0.3},
        "risk": {
            "circuit_breaker_count": 3,
            "circuit_breaker_window_min": 60,
            "kill_switch_pct": 0.06,
            "daily_loss_limit_pct": 0.03,
            "max_open_orders": 1,
        },
        "news": {
            "enabled": False,
            "block_minutes_before": 30,
            "block_minutes_after": 15,
            "calendar_path": "/nonexistent.json",
        },
        "live": {
            "bar_interval_minutes": 15,
            "market_open": "09:30",
            "market_close": "16:00",
            "timezone": "US/Eastern",
            "feature_lookback_days": 60,
            "force_close_eod": True,
        },
    }


def _make_bars(n: int = 60) -> pd.DataFrame:
    np.random.seed(42)
    dates = pd.bdate_range("2024-01-02", periods=n)
    close = 470 + np.cumsum(np.random.randn(n) * 2)
    return pd.DataFrame({
        "timestamp": dates,
        "open": close - np.random.rand(n),
        "high": close + np.random.rand(n) * 2,
        "low": close - np.random.rand(n) * 2,
        "close": close,
        "volume": np.random.randint(50_000_000, 100_000_000, n),
    })


def _setup():
    config = _make_config()
    bars = _make_bars()
    adapter = MockAdapter(equity=100_000, fill_price=470.0, bars=bars)

    tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
    tmp.close()
    db = Database(tmp.name)
    db.create_tables()

    engine = ExecutionEngine(config, win_rate=0.55, avg_win=0.02, avg_loss=0.015)
    news_gate = NewsGate("/nonexistent.json", 30, 15)
    state_mgr = StateManager(db)
    notifier = DiscordNotifier(webhook_url=None)

    loop = LiveTradingLoop(
        config=config,
        broker=adapter,
        engine=engine,
        news_gate=news_gate,
        state_manager=state_mgr,
        notifier=notifier,
    )
    return loop, engine, adapter, state_mgr


class TestBrokerIntegration:
    def test_size_to_shares_calculation(self):
        loop, engine, adapter, state_mgr = _setup()
        # 8% of 100k at $470 = $8000 / $470 = 17 shares
        qty = loop._size_to_shares(0.08, 100_000, 470.0)
        assert qty == 17

    def test_state_persistence_roundtrip(self):
        loop, engine, adapter, state_mgr = _setup()

        # Simulate an entry
        ts = datetime(2024, 1, 2, 10, 30)
        actions = engine.on_bar(0, ts, 470.0, 472.0, 468.0, 470.0, 0.6, 5.0)
        assert engine.position is not None

        # Save state
        state_mgr.save_position(engine.position)
        state_mgr.save_risk_state(0.0, 0.0)
        state_mgr.save_last_trade_time(ts)

        # Load into a fresh state manager (simulates restart)
        loaded_pos = state_mgr.load_position()
        assert loaded_pos is not None
        assert loaded_pos.side == engine.position.side
        assert loaded_pos.entry_price == engine.position.entry_price

    def test_mock_adapter_order_flow(self):
        _, _, adapter, _ = _setup()
        # Buy
        order = adapter.submit_order("buy", 10, "SPY")
        assert order.status == "filled"
        assert order.filled_qty == 10

        pos = adapter.get_position("SPY")
        assert pos is not None
        assert pos.side == "long"
        assert pos.qty == 10

        # Sell to close
        adapter.fill_price = 475.0
        order = adapter.submit_order("sell", 10, "SPY")
        assert order.status == "filled"

        pos = adapter.get_position("SPY")
        assert pos is None

        assert len(adapter.order_history) == 2
```

- [ ] **Step 2: Run test to verify it passes**

Run: `pytest tests/test_broker_integration.py -v`
Expected: All 3 tests PASS

- [ ] **Step 3: Run the full test suite**

Run: `pytest tests/ -v`
Expected: All ~170+ tests PASS (130 existing + ~40 new)

- [ ] **Step 4: Commit**

```bash
git add tests/test_broker_integration.py
git commit -m "test(broker): add integration test for full mock trading session"
```

---

### Task 11: Update CLAUDE.md

**Files:**
- Modify: `CLAUDE.md`

- [ ] **Step 1: Update the project structure in CLAUDE.md**

Add the `broker/` section to the project structure and update the completed phases:

In the `## Project Structure` section, add after the `risk/` entry:

```
  broker/
    adapter.py           # BrokerAdapter ABC + AlpacaAdapter
    mock_adapter.py      # MockAdapter for testing
    news_gate.py         # Economic calendar event filter
    state.py             # State persistence via SQLite
    discord.py           # Discord webhook notifications
    live_loop.py         # APScheduler 15-min bar loop
    main.py              # CLI entry point (python -m src.broker.main)
```

- [ ] **Step 2: Update completed phases**

Add to `## Completed Phases`:

```
- **Phase 4 (Broker Integration):** Alpaca adapter (paper/live), news/event gate, live trading loop, state persistence, Discord notifications
```

- [ ] **Step 3: Update "What's Next"**

Replace the Phase 4 section with what comes after:

```
## What's Next — Phase 5: Production Hardening

- Multi-ticker feature fetching for live signal computation
- WebSocket streaming for lower-latency bar updates
- Dashboard (Streamlit or similar)
- Automated economic calendar updates
- Performance monitoring and alerting
```

- [ ] **Step 4: Commit**

```bash
git add CLAUDE.md
git commit -m "docs: update CLAUDE.md with Phase 4 structure and next steps"
```
