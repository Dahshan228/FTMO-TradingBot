# Phase 1: Foundation — Config, Data Pipeline, Features, Database

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the data foundation — fetch 20 years of SPY/VIX/TLT/HYG/DXY daily bars, store in SQLite, and compute all 12 daily features. This is everything the model needs to start training.

**Architecture:** Single Python package (`src/`) with isolated modules for config, data fetching, database, and feature engineering. Each module has clear interfaces and independent tests.

**Tech Stack:** Python 3.11+, yfinance, SQLite (WAL mode), pandas, ta-lib (via `ta` library), pytest, PyYAML, python-dotenv

---

## File Structure

```
SPY-TradingBot/
├── src/
│   ├── __init__.py
│   ├── config.py              # Load YAML config + .env secrets
│   ├── data/
│   │   ├── __init__.py
│   │   ├── fetcher.py         # yfinance historical + Alpaca live (stub)
│   │   └── database.py        # SQLite WAL — bars, trades, signals, state
│   └── features/
│       ├── __init__.py
│       └── engine.py          # All 12 daily features computed here
├── tests/
│   ├── __init__.py
│   ├── conftest.py            # Shared fixtures (sample bars, temp DB)
│   ├── test_config.py
│   ├── test_fetcher.py
│   ├── test_database.py
│   └── test_features.py
├── config/
│   └── settings.yaml          # All constants
├── .env.example               # Template for secrets
├── requirements.txt
└── pyproject.toml
```

---

### Task 1: Project scaffold + dependencies

**Files:**
- Create: `pyproject.toml`
- Create: `requirements.txt`
- Create: `.env.example`
- Create: `config/settings.yaml`
- Create: `src/__init__.py`
- Create: `tests/__init__.py`

- [ ] **Step 1: Create pyproject.toml**

```toml
[project]
name = "spy-trading-bot"
version = "0.1.0"
description = "SPY-only hybrid trading bot — LightGBM signal + rule-based execution"
requires-python = ">=3.11"

[tool.pytest.ini_options]
testpaths = ["tests"]
pythonpath = ["."]
```

- [ ] **Step 2: Create requirements.txt**

```
yfinance>=0.2.36
alpaca-py>=0.21.0
pandas>=2.1.0
numpy>=1.26.0
ta>=0.11.0
lightgbm>=4.3.0
scikit-learn>=1.4.0
shap>=0.45.0
optuna>=3.5.0
pyyaml>=6.0.1
python-dotenv>=1.0.0
streamlit>=1.31.0
discord-webhook>=1.3.0
apscheduler>=3.10.4
pytest>=8.0.0
```

- [ ] **Step 3: Create .env.example**

```
# Alpaca API (paper trading)
ALPACA_API_KEY=your_key_here
ALPACA_SECRET_KEY=your_secret_here

# Discord alerts
DISCORD_WEBHOOK_URL=your_webhook_here
```

- [ ] **Step 4: Create config/settings.yaml**

```yaml
broker:
  provider: alpaca
  base_url: https://paper-api.alpaca.markets
  timeframe: 15Min
  symbol: SPY

data:
  # Tickers to fetch historical data for
  tickers:
    - SPY
    - ^VIX
    - ^VIX9D
    - ^VIX3M
    - TLT
    - HYG
    - LQD
    - DXY=F
  history_start: "2006-01-01"
  db_path: data/trading.db

model:
  type: lightgbm
  signal_threshold: 0.3
  flat_zone_bps: 10
  lookback_bars: 100
  lookahead_bars: 4
  features:
    - vix_level
    - vix_term_structure
    - rv_iv_spread
    - atr_norm
    - spy_tlt_corr_20d
    - hyg_lqd_spread
    - dxy_momentum_5d
    - volume_change
    - gap_pct
    - sma_20_ratio
    - rsi_14
    - macd_signal

execution:
  kelly_fraction: 0.25
  max_position_pct: 0.10
  atr_stop_loss_mult: 1.5
  atr_take_profit_mult: 3.0
  trailing_stop_pct: 0.015
  partial_profit_pct: 0.50
  partial_profit_threshold: 0.04
  cooldown_bars: 8
  cooldown_minutes: 120

risk:
  circuit_breaker_count: 3
  circuit_breaker_window_min: 60
  kill_switch_pct: 0.06
  daily_loss_limit_pct: 0.03
  max_open_orders: 1

alerts:
  on_trade: true
  on_error: true
  daily_summary: true
  daily_summary_time: "16:15"

dashboard:
  port: 8501
```

- [ ] **Step 5: Create empty init files**

```python
# src/__init__.py — empty
# tests/__init__.py — empty
```

- [ ] **Step 6: Install dependencies and commit**

Run: `python -m pip install -r requirements.txt`

```bash
git add pyproject.toml requirements.txt .env.example config/settings.yaml src/__init__.py tests/__init__.py
git commit -m "feat: project scaffold with dependencies and config"
```

---

### Task 2: Config loader

**Files:**
- Create: `src/config.py`
- Create: `tests/test_config.py`

- [ ] **Step 1: Write failing tests for config loader**

```python
# tests/test_config.py
import os
import tempfile
from pathlib import Path

import pytest


def test_load_config_returns_dict():
    from src.config import load_config
    config = load_config()
    assert isinstance(config, dict)
    assert "broker" in config
    assert "model" in config
    assert "execution" in config
    assert "risk" in config


def test_config_has_expected_values():
    from src.config import load_config
    config = load_config()
    assert config["broker"]["symbol"] == "SPY"
    assert config["model"]["type"] == "lightgbm"
    assert config["execution"]["kelly_fraction"] == 0.25
    assert config["risk"]["kill_switch_pct"] == 0.06


def test_config_loads_custom_path():
    from src.config import load_config

    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
        f.write("broker:\n  symbol: QQQ\n")
        f.flush()
        config = load_config(f.name)
        assert config["broker"]["symbol"] == "QQQ"
    os.unlink(f.name)


def test_get_env_returns_env_var(monkeypatch):
    from src.config import get_env
    monkeypatch.setenv("TEST_KEY_12345", "test_value")
    assert get_env("TEST_KEY_12345") == "test_value"


def test_get_env_raises_on_missing():
    from src.config import get_env
    with pytest.raises(EnvironmentError):
        get_env("DEFINITELY_NOT_SET_EVER_12345")
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_config.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'src.config'`

- [ ] **Step 3: Implement config loader**

```python
# src/config.py
from pathlib import Path
import os

import yaml
from dotenv import load_dotenv

load_dotenv()

_DEFAULT_CONFIG_PATH = Path(__file__).parent.parent / "config" / "settings.yaml"


def load_config(path: str | None = None) -> dict:
    """Load YAML config file. Defaults to config/settings.yaml."""
    config_path = Path(path) if path else _DEFAULT_CONFIG_PATH
    with open(config_path) as f:
        return yaml.safe_load(f)


def get_env(key: str) -> str:
    """Get required environment variable. Raises if missing."""
    value = os.environ.get(key)
    if value is None:
        raise EnvironmentError(f"Required environment variable {key} is not set")
    return value
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_config.py -v`
Expected: All 5 tests PASS

- [ ] **Step 5: Commit**

```bash
git add src/config.py tests/test_config.py
git commit -m "feat: config loader with YAML + env var support"
```

---

### Task 3: Database module

**Files:**
- Create: `src/data/__init__.py`
- Create: `src/data/database.py`
- Create: `tests/conftest.py`
- Create: `tests/test_database.py`
- Create: `data/.gitkeep`

- [ ] **Step 1: Write failing tests for database**

```python
# tests/conftest.py
import tempfile
from pathlib import Path

import pandas as pd
import pytest


@pytest.fixture
def sample_bars():
    """20 rows of realistic SPY daily bars."""
    import numpy as np
    np.random.seed(42)
    dates = pd.bdate_range("2024-01-02", periods=20)
    close = 470 + np.cumsum(np.random.randn(20) * 2)
    return pd.DataFrame({
        "timestamp": dates,
        "ticker": "SPY",
        "open": close - np.random.rand(20),
        "high": close + np.random.rand(20) * 2,
        "low": close - np.random.rand(20) * 2,
        "close": close,
        "volume": np.random.randint(50_000_000, 100_000_000, 20),
        "vwap": close + np.random.randn(20) * 0.1,
    })


@pytest.fixture
def tmp_db():
    """Temporary SQLite database path."""
    with tempfile.TemporaryDirectory() as d:
        yield str(Path(d) / "test.db")
```

```python
# tests/test_database.py
import pandas as pd
import pytest


def test_create_tables(tmp_db):
    from src.data.database import Database
    db = Database(tmp_db)
    db.create_tables()
    # Should not raise on second call
    db.create_tables()
    db.close()


def test_insert_and_get_bars(tmp_db, sample_bars):
    from src.data.database import Database
    db = Database(tmp_db)
    db.create_tables()
    db.insert_bars(sample_bars)

    result = db.get_bars("SPY", limit=10)
    assert len(result) == 10
    assert list(result.columns) == ["timestamp", "ticker", "open", "high", "low", "close", "volume", "vwap"]
    db.close()


def test_insert_bars_no_duplicates(tmp_db, sample_bars):
    from src.data.database import Database
    db = Database(tmp_db)
    db.create_tables()
    db.insert_bars(sample_bars)
    db.insert_bars(sample_bars)  # Insert same data again

    result = db.get_bars("SPY")
    assert len(result) == 20  # Still 20, not 40
    db.close()


def test_get_bars_returns_sorted(tmp_db, sample_bars):
    from src.data.database import Database
    db = Database(tmp_db)
    db.create_tables()
    db.insert_bars(sample_bars)

    result = db.get_bars("SPY")
    timestamps = result["timestamp"].tolist()
    assert timestamps == sorted(timestamps)
    db.close()


def test_get_latest_timestamp_empty(tmp_db):
    from src.data.database import Database
    db = Database(tmp_db)
    db.create_tables()
    assert db.get_latest_timestamp("SPY") is None
    db.close()


def test_get_latest_timestamp(tmp_db, sample_bars):
    from src.data.database import Database
    db = Database(tmp_db)
    db.create_tables()
    db.insert_bars(sample_bars)
    latest = db.get_latest_timestamp("SPY")
    assert latest == sample_bars["timestamp"].max()
    db.close()


def test_state_store_get_set(tmp_db):
    from src.data.database import Database
    db = Database(tmp_db)
    db.create_tables()

    assert db.get_state("last_bar") is None
    db.set_state("last_bar", "2024-01-15")
    assert db.get_state("last_bar") == "2024-01-15"

    db.set_state("last_bar", "2024-01-16")
    assert db.get_state("last_bar") == "2024-01-16"
    db.close()


def test_insert_trade(tmp_db):
    from src.data.database import Database
    db = Database(tmp_db)
    db.create_tables()

    trade = {
        "entry_time": "2024-01-10 10:00:00",
        "exit_time": "2024-01-12 14:30:00",
        "side": "long",
        "entry_price": 470.50,
        "exit_price": 475.20,
        "size": 10,
        "pnl": 47.0,
        "fees": 0.50,
        "signal_class": "UP",
    }
    db.insert_trade(trade)
    trades = db.get_trades()
    assert len(trades) == 1
    assert trades.iloc[0]["pnl"] == 47.0
    db.close()
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_database.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'src.data'`

- [ ] **Step 3: Implement database module**

```python
# src/data/__init__.py — empty
```

```python
# src/data/database.py
import sqlite3
from pathlib import Path

import pandas as pd


class Database:
    """SQLite database with WAL mode for concurrent reads/writes."""

    def __init__(self, db_path: str):
        self.db_path = db_path
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(db_path)
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")

    def create_tables(self):
        self.conn.executescript("""
            CREATE TABLE IF NOT EXISTS bars (
                timestamp TEXT NOT NULL,
                ticker TEXT NOT NULL,
                open REAL NOT NULL,
                high REAL NOT NULL,
                low REAL NOT NULL,
                close REAL NOT NULL,
                volume INTEGER NOT NULL,
                vwap REAL,
                PRIMARY KEY (timestamp, ticker)
            );

            CREATE TABLE IF NOT EXISTS trades (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                entry_time TEXT NOT NULL,
                exit_time TEXT,
                side TEXT NOT NULL,
                entry_price REAL NOT NULL,
                exit_price REAL,
                size INTEGER NOT NULL,
                pnl REAL,
                fees REAL,
                signal_class TEXT
            );

            CREATE TABLE IF NOT EXISTS signals (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                predicted_class TEXT NOT NULL,
                confidence REAL NOT NULL,
                features_json TEXT
            );

            CREATE TABLE IF NOT EXISTS state (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
        """)
        self.conn.commit()

    def insert_bars(self, df: pd.DataFrame):
        records = df.to_records(index=False)
        self.conn.executemany(
            "INSERT OR IGNORE INTO bars (timestamp, ticker, open, high, low, close, volume, vwap) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [(str(r.timestamp), r.ticker, float(r.open), float(r.high),
              float(r.low), float(r.close), int(r.volume),
              float(r.vwap) if pd.notna(r.vwap) else None)
             for r in records],
        )
        self.conn.commit()

    def get_bars(self, ticker: str, limit: int | None = None) -> pd.DataFrame:
        query = "SELECT timestamp, ticker, open, high, low, close, volume, vwap FROM bars WHERE ticker = ? ORDER BY timestamp ASC"
        if limit:
            query += f" LIMIT {limit}"
        df = pd.read_sql_query(query, self.conn, params=(ticker,))
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        return df

    def get_latest_timestamp(self, ticker: str):
        row = self.conn.execute(
            "SELECT MAX(timestamp) FROM bars WHERE ticker = ?", (ticker,)
        ).fetchone()
        if row[0] is None:
            return None
        return pd.Timestamp(row[0])

    def insert_trade(self, trade: dict):
        self.conn.execute(
            "INSERT INTO trades (entry_time, exit_time, side, entry_price, exit_price, size, pnl, fees, signal_class) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (trade["entry_time"], trade.get("exit_time"), trade["side"],
             trade["entry_price"], trade.get("exit_price"), trade["size"],
             trade.get("pnl"), trade.get("fees"), trade.get("signal_class")),
        )
        self.conn.commit()

    def get_trades(self) -> pd.DataFrame:
        return pd.read_sql_query("SELECT * FROM trades ORDER BY entry_time ASC", self.conn)

    def set_state(self, key: str, value: str):
        self.conn.execute(
            "INSERT INTO state (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = ?",
            (key, value, value),
        )
        self.conn.commit()

    def get_state(self, key: str) -> str | None:
        row = self.conn.execute("SELECT value FROM state WHERE key = ?", (key,)).fetchone()
        return row[0] if row else None

    def close(self):
        self.conn.close()
```

- [ ] **Step 4: Create data/.gitkeep**

Empty file at `data/.gitkeep` so git tracks the directory.

- [ ] **Step 5: Run tests to verify they pass**

Run: `pytest tests/test_database.py -v`
Expected: All 8 tests PASS

- [ ] **Step 6: Commit**

```bash
git add src/data/__init__.py src/data/database.py tests/conftest.py tests/test_database.py data/.gitkeep
git commit -m "feat: SQLite database with WAL mode — bars, trades, signals, state"
```

---

### Task 4: Data fetcher (yfinance historical)

**Files:**
- Create: `src/data/fetcher.py`
- Create: `tests/test_fetcher.py`

- [ ] **Step 1: Write failing tests for fetcher**

```python
# tests/test_fetcher.py
from unittest.mock import patch, MagicMock
from datetime import date

import pandas as pd
import numpy as np
import pytest


@pytest.fixture
def mock_yf_data():
    """Fake yfinance download result for SPY."""
    dates = pd.bdate_range("2024-01-02", periods=5)
    return pd.DataFrame({
        "Open": [470.0, 471.0, 472.0, 471.5, 473.0],
        "High": [472.0, 473.0, 474.0, 473.5, 475.0],
        "Low": [469.0, 470.0, 471.0, 470.5, 472.0],
        "Close": [471.0, 472.0, 471.5, 473.0, 474.0],
        "Volume": [80_000_000, 75_000_000, 82_000_000, 78_000_000, 85_000_000],
    }, index=dates)


def test_fetch_historical_returns_dataframe(mock_yf_data):
    from src.data.fetcher import fetch_historical

    with patch("src.data.fetcher.yf.download", return_value=mock_yf_data):
        result = fetch_historical("SPY", start="2024-01-01", end="2024-01-10")

    assert isinstance(result, pd.DataFrame)
    assert len(result) == 5
    assert "ticker" in result.columns
    assert result["ticker"].iloc[0] == "SPY"


def test_fetch_historical_has_correct_columns(mock_yf_data):
    from src.data.fetcher import fetch_historical

    with patch("src.data.fetcher.yf.download", return_value=mock_yf_data):
        result = fetch_historical("SPY", start="2024-01-01", end="2024-01-10")

    expected_cols = ["timestamp", "ticker", "open", "high", "low", "close", "volume", "vwap"]
    assert list(result.columns) == expected_cols


def test_fetch_historical_empty_returns_empty(mock_yf_data):
    from src.data.fetcher import fetch_historical

    empty_df = pd.DataFrame()
    with patch("src.data.fetcher.yf.download", return_value=empty_df):
        result = fetch_historical("SPY", start="2024-01-01", end="2024-01-10")

    assert isinstance(result, pd.DataFrame)
    assert len(result) == 0


def test_fetch_all_tickers(mock_yf_data):
    from src.data.fetcher import fetch_all_historical

    with patch("src.data.fetcher.fetch_historical", return_value=mock_yf_data.assign(ticker="SPY")) as mock_fetch:
        tickers = ["SPY", "^VIX"]
        results = fetch_all_historical(tickers, start="2024-01-01", end="2024-01-10")

    assert mock_fetch.call_count == 2
    assert isinstance(results, dict)
    assert "SPY" in results
    assert "^VIX" in results
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_fetcher.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'src.data.fetcher'`

- [ ] **Step 3: Implement fetcher**

```python
# src/data/fetcher.py
import logging

import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)


def fetch_historical(ticker: str, start: str, end: str | None = None) -> pd.DataFrame:
    """Fetch daily historical bars from yfinance.

    Returns DataFrame with columns: timestamp, ticker, open, high, low, close, volume, vwap
    """
    logger.info(f"Fetching {ticker} from {start} to {end or 'now'}")
    data = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True)

    if data.empty:
        logger.warning(f"No data returned for {ticker}")
        return pd.DataFrame(columns=["timestamp", "ticker", "open", "high", "low", "close", "volume", "vwap"])

    # Handle MultiIndex columns from yfinance (happens with single ticker too sometimes)
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    df = pd.DataFrame({
        "timestamp": data.index,
        "ticker": ticker,
        "open": data["Open"].values,
        "high": data["High"].values,
        "low": data["Low"].values,
        "close": data["Close"].values,
        "volume": data["Volume"].values.astype(int),
        "vwap": ((data["High"] + data["Low"] + data["Close"]) / 3).values,  # Approximation for daily
    })

    df = df.reset_index(drop=True)
    logger.info(f"Fetched {len(df)} bars for {ticker}")
    return df


def fetch_all_historical(tickers: list[str], start: str, end: str | None = None) -> dict[str, pd.DataFrame]:
    """Fetch historical data for all tickers. Returns dict of ticker -> DataFrame."""
    results = {}
    for ticker in tickers:
        results[ticker] = fetch_historical(ticker, start=start, end=end)
    return results
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_fetcher.py -v`
Expected: All 4 tests PASS

- [ ] **Step 5: Commit**

```bash
git add src/data/fetcher.py tests/test_fetcher.py
git commit -m "feat: yfinance historical data fetcher for all tickers"
```

---

### Task 5: Feature engineering — volatility features

**Files:**
- Create: `src/features/__init__.py`
- Create: `src/features/engine.py`
- Create: `tests/test_features.py`

We split feature tests into logical groups. This task covers features 1-4: vix_level, vix_term_structure, rv_iv_spread, atr_norm.

- [ ] **Step 1: Write failing tests for volatility features**

```python
# tests/test_features.py
import pandas as pd
import numpy as np
import pytest


@pytest.fixture
def multi_ticker_bars():
    """Realistic bars for SPY, VIX, VIX9D, VIX3M, TLT, HYG, LQD, DXY — 60 days."""
    np.random.seed(42)
    n = 60
    dates = pd.bdate_range("2024-01-02", periods=n)

    spy_close = 470 + np.cumsum(np.random.randn(n) * 2)
    vix_close = 15 + np.cumsum(np.random.randn(n) * 0.5)
    vix_close = np.clip(vix_close, 10, 40)
    vix9d_close = vix_close - np.random.rand(n) * 2
    vix3m_close = vix_close + np.random.rand(n) * 3

    tlt_close = 95 + np.cumsum(np.random.randn(n) * 0.5)
    hyg_close = 75 + np.cumsum(np.random.randn(n) * 0.3)
    lqd_close = 110 + np.cumsum(np.random.randn(n) * 0.2)
    dxy_close = 103 + np.cumsum(np.random.randn(n) * 0.3)

    def make_bars(ticker, close_arr):
        return pd.DataFrame({
            "timestamp": dates,
            "ticker": ticker,
            "open": close_arr - np.random.rand(n) * 0.5,
            "high": close_arr + np.random.rand(n) * 1.5,
            "low": close_arr - np.random.rand(n) * 1.5,
            "close": close_arr,
            "volume": np.random.randint(1_000_000, 100_000_000, n),
            "vwap": close_arr + np.random.randn(n) * 0.1,
        })

    return {
        "SPY": make_bars("SPY", spy_close),
        "^VIX": make_bars("^VIX", vix_close),
        "^VIX9D": make_bars("^VIX9D", vix9d_close),
        "^VIX3M": make_bars("^VIX3M", vix3m_close),
        "TLT": make_bars("TLT", tlt_close),
        "HYG": make_bars("HYG", hyg_close),
        "LQD": make_bars("LQD", lqd_close),
        "DXY=F": make_bars("DXY=F", dxy_close),
    }


class TestVolatilityFeatures:
    def test_vix_level(self, multi_ticker_bars):
        from src.features.engine import compute_features
        features = compute_features(multi_ticker_bars)
        assert "vix_level" in features.columns
        assert features["vix_level"].notna().sum() > 0
        # VIX should be in reasonable range
        assert features["vix_level"].dropna().between(5, 80).all()

    def test_vix_term_structure(self, multi_ticker_bars):
        from src.features.engine import compute_features
        features = compute_features(multi_ticker_bars)
        assert "vix_term_structure" in features.columns
        assert features["vix_term_structure"].notna().sum() > 0

    def test_rv_iv_spread(self, multi_ticker_bars):
        from src.features.engine import compute_features
        features = compute_features(multi_ticker_bars)
        assert "rv_iv_spread" in features.columns
        # First ~20 rows will be NaN due to rolling window
        assert features["rv_iv_spread"].notna().sum() > 20

    def test_atr_norm(self, multi_ticker_bars):
        from src.features.engine import compute_features
        features = compute_features(multi_ticker_bars)
        assert "atr_norm" in features.columns
        valid = features["atr_norm"].dropna()
        assert len(valid) > 0
        assert (valid > 0).all()  # ATR is always positive
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_features.py::TestVolatilityFeatures -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'src.features'`

- [ ] **Step 3: Implement feature engine with volatility features**

```python
# src/features/__init__.py — empty
```

```python
# src/features/engine.py
import numpy as np
import pandas as pd
from ta.volatility import AverageTrueRange
from ta.momentum import RSIIndicator
from ta.trend import MACD, SMAIndicator


def compute_features(bars: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Compute all 12 daily features from multi-ticker bar data.

    Args:
        bars: dict mapping ticker -> DataFrame with columns:
              timestamp, ticker, open, high, low, close, volume, vwap

    Returns:
        DataFrame indexed by timestamp with one column per feature.
    """
    spy = bars["SPY"].set_index("timestamp").sort_index()
    vix = bars["^VIX"].set_index("timestamp").sort_index()
    vix9d = bars["^VIX9D"].set_index("timestamp").sort_index()
    vix3m = bars["^VIX3M"].set_index("timestamp").sort_index()
    tlt = bars["TLT"].set_index("timestamp").sort_index()
    hyg = bars["HYG"].set_index("timestamp").sort_index()
    lqd = bars["LQD"].set_index("timestamp").sort_index()
    dxy = bars["DXY=F"].set_index("timestamp").sort_index()

    features = pd.DataFrame(index=spy.index)

    # --- Volatility features (1-4) ---
    features["vix_level"] = vix["close"].reindex(spy.index)
    features["vix_term_structure"] = (
        vix9d["close"].reindex(spy.index) / vix3m["close"].reindex(spy.index)
    )
    features["rv_iv_spread"] = _rv_iv_spread(spy, vix)
    features["atr_norm"] = _atr_norm(spy)

    # --- Cross-asset features (5-7) ---
    features["spy_tlt_corr_20d"] = _rolling_corr(spy["close"], tlt["close"].reindex(spy.index), window=20)
    features["hyg_lqd_spread"] = (
        hyg["close"].reindex(spy.index) - lqd["close"].reindex(spy.index)
    )
    features["dxy_momentum_5d"] = dxy["close"].reindex(spy.index).pct_change(5)

    # --- Price/volume features (8-12) ---
    features["volume_change"] = spy["volume"] / spy["volume"].rolling(20).mean()
    features["gap_pct"] = (spy["open"] - spy["close"].shift(1)) / spy["close"].shift(1)
    features["sma_20_ratio"] = spy["close"] / SMAIndicator(spy["close"], window=20).sma_indicator()
    features["rsi_14"] = RSIIndicator(spy["close"], window=14).rsi()
    macd = MACD(spy["close"])
    features["macd_signal"] = macd.macd() - macd.macd_signal()

    features = features.reset_index().rename(columns={"index": "timestamp"})
    return features


def _atr_norm(spy: pd.DataFrame) -> pd.Series:
    """ATR(14) normalized by close price."""
    atr = AverageTrueRange(spy["high"], spy["low"], spy["close"], window=14)
    return atr.average_true_range() / spy["close"]


def _rv_iv_spread(spy: pd.DataFrame, vix: pd.DataFrame) -> pd.Series:
    """Realized volatility (20-day) minus implied volatility (VIX).
    Both annualized as percentages."""
    log_returns = np.log(spy["close"] / spy["close"].shift(1))
    rv_20 = log_returns.rolling(20).std() * np.sqrt(252) * 100
    iv = vix["close"].reindex(spy.index)
    return rv_20 - iv


def _rolling_corr(series_a: pd.Series, series_b: pd.Series, window: int) -> pd.Series:
    """Rolling Pearson correlation between two series."""
    return series_a.rolling(window).corr(series_b)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_features.py::TestVolatilityFeatures -v`
Expected: All 4 tests PASS

- [ ] **Step 5: Commit**

```bash
git add src/features/__init__.py src/features/engine.py tests/test_features.py
git commit -m "feat: feature engine with volatility features (vix, atr_norm, rv_iv_spread)"
```

---

### Task 6: Feature engineering — cross-asset and price/volume features

**Files:**
- Modify: `tests/test_features.py` (add more test classes)

- [ ] **Step 1: Add tests for cross-asset features**

Append to `tests/test_features.py`:

```python
class TestCrossAssetFeatures:
    def test_spy_tlt_corr(self, multi_ticker_bars):
        from src.features.engine import compute_features
        features = compute_features(multi_ticker_bars)
        assert "spy_tlt_corr_20d" in features.columns
        valid = features["spy_tlt_corr_20d"].dropna()
        assert len(valid) > 0
        assert valid.between(-1, 1).all()

    def test_hyg_lqd_spread(self, multi_ticker_bars):
        from src.features.engine import compute_features
        features = compute_features(multi_ticker_bars)
        assert "hyg_lqd_spread" in features.columns
        assert features["hyg_lqd_spread"].notna().sum() > 0

    def test_dxy_momentum(self, multi_ticker_bars):
        from src.features.engine import compute_features
        features = compute_features(multi_ticker_bars)
        assert "dxy_momentum_5d" in features.columns
        assert features["dxy_momentum_5d"].notna().sum() > 0


class TestPriceVolumeFeatures:
    def test_volume_change(self, multi_ticker_bars):
        from src.features.engine import compute_features
        features = compute_features(multi_ticker_bars)
        assert "volume_change" in features.columns
        valid = features["volume_change"].dropna()
        assert (valid > 0).all()

    def test_gap_pct(self, multi_ticker_bars):
        from src.features.engine import compute_features
        features = compute_features(multi_ticker_bars)
        assert "gap_pct" in features.columns
        assert features["gap_pct"].notna().sum() > 0

    def test_sma_20_ratio(self, multi_ticker_bars):
        from src.features.engine import compute_features
        features = compute_features(multi_ticker_bars)
        assert "sma_20_ratio" in features.columns
        valid = features["sma_20_ratio"].dropna()
        assert len(valid) > 0
        assert (valid > 0).all()

    def test_rsi_14(self, multi_ticker_bars):
        from src.features.engine import compute_features
        features = compute_features(multi_ticker_bars)
        assert "rsi_14" in features.columns
        valid = features["rsi_14"].dropna()
        assert valid.between(0, 100).all()

    def test_macd_signal(self, multi_ticker_bars):
        from src.features.engine import compute_features
        features = compute_features(multi_ticker_bars)
        assert "macd_signal" in features.columns
        assert features["macd_signal"].notna().sum() > 0


class TestFeatureCompleteness:
    def test_all_12_features_present(self, multi_ticker_bars):
        from src.features.engine import compute_features
        features = compute_features(multi_ticker_bars)

        expected = [
            "vix_level", "vix_term_structure", "rv_iv_spread", "atr_norm",
            "spy_tlt_corr_20d", "hyg_lqd_spread", "dxy_momentum_5d",
            "volume_change", "gap_pct", "sma_20_ratio", "rsi_14", "macd_signal",
        ]
        for feat in expected:
            assert feat in features.columns, f"Missing feature: {feat}"

    def test_features_aligned_with_spy_timestamps(self, multi_ticker_bars):
        from src.features.engine import compute_features
        features = compute_features(multi_ticker_bars)
        spy_timestamps = multi_ticker_bars["SPY"]["timestamp"].tolist()
        feature_timestamps = features["timestamp"].tolist()
        assert feature_timestamps == spy_timestamps

    def test_no_inf_values(self, multi_ticker_bars):
        from src.features.engine import compute_features
        features = compute_features(multi_ticker_bars)
        numeric_cols = features.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            assert not np.isinf(features[col]).any(), f"Inf found in {col}"
```

- [ ] **Step 2: Run all feature tests**

Run: `pytest tests/test_features.py -v`
Expected: All tests PASS (features already implemented in Task 5)

- [ ] **Step 3: Commit**

```bash
git add tests/test_features.py
git commit -m "test: complete feature test coverage — cross-asset, price/volume, completeness"
```

---

### Task 7: Label generation for training

**Files:**
- Create: `src/features/labels.py`
- Create: `tests/test_labels.py`

- [ ] **Step 1: Write failing tests for label generation**

```python
# tests/test_labels.py
import pandas as pd
import numpy as np
import pytest


@pytest.fixture
def spy_bars_for_labels():
    """SPY bars with known future returns for testing labels."""
    n = 30
    dates = pd.bdate_range("2024-01-02", periods=n)
    # Craft close prices where we know the direction:
    # Bars 0-9: trending up (+0.5% per bar)
    # Bars 10-19: flat (±0.02%)
    # Bars 20-29: trending down (-0.5% per bar)
    close = np.zeros(n)
    close[0] = 470.0
    for i in range(1, 10):
        close[i] = close[i - 1] * 1.005
    for i in range(10, 20):
        close[i] = close[i - 1] * (1 + np.random.uniform(-0.0002, 0.0002))
    for i in range(20, 30):
        close[i] = close[i - 1] * 0.995

    return pd.DataFrame({
        "timestamp": dates,
        "close": close,
    })


def test_generate_labels_returns_series(spy_bars_for_labels):
    from src.features.labels import generate_labels
    labels = generate_labels(spy_bars_for_labels, lookahead=4, flat_zone_bps=10)
    assert isinstance(labels, pd.Series)
    assert labels.name == "label"


def test_labels_are_valid_classes(spy_bars_for_labels):
    from src.features.labels import generate_labels
    labels = generate_labels(spy_bars_for_labels, lookahead=4, flat_zone_bps=10)
    valid_labels = {"UP", "DOWN", "FLAT"}
    non_null = labels.dropna()
    assert set(non_null.unique()).issubset(valid_labels)


def test_last_lookahead_bars_are_nan(spy_bars_for_labels):
    from src.features.labels import generate_labels
    lookahead = 4
    labels = generate_labels(spy_bars_for_labels, lookahead=lookahead, flat_zone_bps=10)
    # Last `lookahead` bars can't have labels (no future data)
    assert labels.iloc[-lookahead:].isna().all()


def test_trending_up_labels_as_up(spy_bars_for_labels):
    from src.features.labels import generate_labels
    labels = generate_labels(spy_bars_for_labels, lookahead=4, flat_zone_bps=10)
    # First few bars should be UP (strong uptrend)
    up_labels = labels.iloc[:5]
    assert (up_labels == "UP").all(), f"Expected UP, got: {up_labels.tolist()}"


def test_trending_down_labels_as_down(spy_bars_for_labels):
    from src.features.labels import generate_labels
    labels = generate_labels(spy_bars_for_labels, lookahead=4, flat_zone_bps=10)
    # Bars 20-25 should be DOWN (strong downtrend)
    down_labels = labels.iloc[20:25]
    assert (down_labels == "DOWN").all(), f"Expected DOWN, got: {down_labels.tolist()}"


def test_flat_zone_produces_flat_labels():
    """Constant prices should produce FLAT labels."""
    from src.features.labels import generate_labels
    n = 20
    dates = pd.bdate_range("2024-01-02", periods=n)
    df = pd.DataFrame({
        "timestamp": dates,
        "close": [470.0] * n,
    })
    labels = generate_labels(df, lookahead=4, flat_zone_bps=10)
    non_null = labels.dropna()
    assert (non_null == "FLAT").all()
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_labels.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'src.features.labels'`

- [ ] **Step 3: Implement label generation**

```python
# src/features/labels.py
import numpy as np
import pandas as pd


def generate_labels(
    bars: pd.DataFrame,
    lookahead: int = 4,
    flat_zone_bps: float = 10,
) -> pd.Series:
    """Generate UP/FLAT/DOWN labels based on forward-looking returns.

    Args:
        bars: DataFrame with 'close' column.
        lookahead: Number of bars to look ahead for return calculation.
        flat_zone_bps: Basis points threshold for FLAT classification.
                       Returns within ±flat_zone_bps are labeled FLAT.

    Returns:
        Series of labels ("UP", "FLAT", "DOWN") with NaN for last `lookahead` rows.
    """
    close = bars["close"].values
    n = len(close)
    labels = pd.Series([np.nan] * n, name="label")

    threshold = flat_zone_bps / 10_000  # Convert bps to decimal

    for i in range(n - lookahead):
        future_return = (close[i + lookahead] - close[i]) / close[i]

        if future_return > threshold:
            labels.iloc[i] = "UP"
        elif future_return < -threshold:
            labels.iloc[i] = "DOWN"
        else:
            labels.iloc[i] = "FLAT"

    return labels
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_labels.py -v`
Expected: All 6 tests PASS

- [ ] **Step 5: Commit**

```bash
git add src/features/labels.py tests/test_labels.py
git commit -m "feat: label generation — UP/FLAT/DOWN from forward-looking returns"
```

---

### Task 8: Data backfill script

**Files:**
- Create: `src/data/backfill.py`
- Create: `tests/test_backfill.py`

- [ ] **Step 1: Write failing test for backfill orchestration**

```python
# tests/test_backfill.py
from unittest.mock import patch, MagicMock

import pandas as pd
import numpy as np
import pytest


@pytest.fixture
def mock_bars():
    """Minimal mock bars for a single ticker."""
    dates = pd.bdate_range("2024-01-02", periods=5)
    return pd.DataFrame({
        "timestamp": dates,
        "ticker": "SPY",
        "open": [470.0] * 5,
        "high": [472.0] * 5,
        "low": [469.0] * 5,
        "close": [471.0] * 5,
        "volume": [80_000_000] * 5,
        "vwap": [470.5] * 5,
    })


def test_backfill_fetches_and_stores(tmp_db, mock_bars):
    from src.data.backfill import run_backfill
    from src.data.database import Database

    mock_results = {
        "SPY": mock_bars,
        "^VIX": mock_bars.assign(ticker="^VIX"),
        "^VIX9D": mock_bars.assign(ticker="^VIX9D"),
        "^VIX3M": mock_bars.assign(ticker="^VIX3M"),
        "TLT": mock_bars.assign(ticker="TLT"),
        "HYG": mock_bars.assign(ticker="HYG"),
        "LQD": mock_bars.assign(ticker="LQD"),
        "DXY=F": mock_bars.assign(ticker="DXY=F"),
    }

    with patch("src.data.backfill.fetch_all_historical", return_value=mock_results):
        run_backfill(
            db_path=tmp_db,
            tickers=list(mock_results.keys()),
            start="2024-01-01",
        )

    db = Database(tmp_db)
    spy_bars = db.get_bars("SPY")
    assert len(spy_bars) == 5

    vix_bars = db.get_bars("^VIX")
    assert len(vix_bars) == 5
    db.close()


def test_backfill_is_idempotent(tmp_db, mock_bars):
    from src.data.backfill import run_backfill

    mock_results = {
        "SPY": mock_bars,
        "^VIX": mock_bars.assign(ticker="^VIX"),
        "^VIX9D": mock_bars.assign(ticker="^VIX9D"),
        "^VIX3M": mock_bars.assign(ticker="^VIX3M"),
        "TLT": mock_bars.assign(ticker="TLT"),
        "HYG": mock_bars.assign(ticker="HYG"),
        "LQD": mock_bars.assign(ticker="LQD"),
        "DXY=F": mock_bars.assign(ticker="DXY=F"),
    }

    with patch("src.data.backfill.fetch_all_historical", return_value=mock_results):
        run_backfill(db_path=tmp_db, tickers=list(mock_results.keys()), start="2024-01-01")
        run_backfill(db_path=tmp_db, tickers=list(mock_results.keys()), start="2024-01-01")

    from src.data.database import Database
    db = Database(tmp_db)
    assert len(db.get_bars("SPY")) == 5  # Not 10
    db.close()
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_backfill.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'src.data.backfill'`

- [ ] **Step 3: Implement backfill script**

```python
# src/data/backfill.py
import logging

from src.data.database import Database
from src.data.fetcher import fetch_all_historical

logger = logging.getLogger(__name__)


def run_backfill(
    db_path: str,
    tickers: list[str],
    start: str,
    end: str | None = None,
):
    """Fetch historical data for all tickers and store in SQLite.

    Idempotent — uses INSERT OR IGNORE so duplicate bars are skipped.
    """
    logger.info(f"Starting backfill: {len(tickers)} tickers from {start}")

    db = Database(db_path)
    db.create_tables()

    results = fetch_all_historical(tickers, start=start, end=end)

    for ticker, bars_df in results.items():
        if bars_df.empty:
            logger.warning(f"No data for {ticker}, skipping")
            continue
        db.insert_bars(bars_df)
        logger.info(f"Stored {len(bars_df)} bars for {ticker}")

    db.close()
    logger.info("Backfill complete")


if __name__ == "__main__":
    import sys
    sys.path.insert(0, ".")
    from src.config import load_config

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")

    config = load_config()
    run_backfill(
        db_path=config["data"]["db_path"],
        tickers=config["data"]["tickers"],
        start=config["data"]["history_start"],
    )
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_backfill.py -v`
Expected: All 2 tests PASS

- [ ] **Step 5: Commit**

```bash
git add src/data/backfill.py tests/test_backfill.py
git commit -m "feat: data backfill script — fetches all tickers to SQLite"
```

---

### Task 9: Integration test — full pipeline smoke test

**Files:**
- Create: `tests/test_integration.py`

- [ ] **Step 1: Write integration test**

```python
# tests/test_integration.py
"""Integration test: config → fetch → store → features → labels.

Uses mock data (no network calls). Validates the full Phase 1 pipeline
produces valid features and labels from raw bars.
"""
from unittest.mock import patch

import pandas as pd
import numpy as np
import pytest


@pytest.fixture
def realistic_bars():
    """60 trading days of realistic multi-ticker data."""
    np.random.seed(123)
    n = 60
    dates = pd.bdate_range("2024-01-02", periods=n)

    spy_close = 470 + np.cumsum(np.random.randn(n) * 2)
    vix_close = np.clip(15 + np.cumsum(np.random.randn(n) * 0.5), 10, 40)
    vix9d_close = vix_close - np.abs(np.random.randn(n)) * 1
    vix3m_close = vix_close + np.abs(np.random.randn(n)) * 2

    tickers_data = {
        "SPY": spy_close,
        "^VIX": vix_close,
        "^VIX9D": vix9d_close,
        "^VIX3M": vix3m_close,
        "TLT": 95 + np.cumsum(np.random.randn(n) * 0.5),
        "HYG": 75 + np.cumsum(np.random.randn(n) * 0.3),
        "LQD": 110 + np.cumsum(np.random.randn(n) * 0.2),
        "DXY=F": 103 + np.cumsum(np.random.randn(n) * 0.3),
    }

    bars = {}
    for ticker, close_arr in tickers_data.items():
        bars[ticker] = pd.DataFrame({
            "timestamp": dates,
            "ticker": ticker,
            "open": close_arr - np.random.rand(n) * 0.5,
            "high": close_arr + np.random.rand(n) * 1.5,
            "low": close_arr - np.random.rand(n) * 1.5,
            "close": close_arr,
            "volume": np.random.randint(1_000_000, 100_000_000, n),
            "vwap": close_arr + np.random.randn(n) * 0.1,
        })

    return bars


def test_full_pipeline_config_to_labels(tmp_db, realistic_bars):
    """End-to-end: config → backfill → features → labels."""
    from src.config import load_config
    from src.data.database import Database
    from src.data.backfill import run_backfill
    from src.features.engine import compute_features
    from src.features.labels import generate_labels

    # 1. Load config
    config = load_config()
    assert config["model"]["type"] == "lightgbm"

    # 2. Store bars in DB (simulating backfill)
    db = Database(tmp_db)
    db.create_tables()
    for ticker, df in realistic_bars.items():
        db.insert_bars(df)

    # 3. Read bars back from DB
    bars_from_db = {}
    for ticker in realistic_bars.keys():
        bars_from_db[ticker] = db.get_bars(ticker)
    db.close()

    # Verify data round-trips correctly
    assert len(bars_from_db["SPY"]) == 60

    # 4. Compute features
    features = compute_features(bars_from_db)
    assert len(features) == 60

    # All 12 features present
    expected_features = config["model"]["features"]
    for feat in expected_features:
        assert feat in features.columns, f"Missing: {feat}"

    # No infinities
    numeric = features.select_dtypes(include=[np.number])
    assert not np.isinf(numeric.values).any()

    # 5. Generate labels
    labels = generate_labels(
        bars_from_db["SPY"],
        lookahead=config["model"]["lookahead_bars"],
        flat_zone_bps=config["model"]["flat_zone_bps"],
    )
    assert len(labels) == 60

    valid_labels = labels.dropna()
    assert len(valid_labels) == 60 - config["model"]["lookahead_bars"]
    assert set(valid_labels.unique()).issubset({"UP", "FLAT", "DOWN"})

    # 6. Features + labels can be joined
    features["label"] = labels.values
    training_data = features.dropna(subset=["label"] + expected_features)
    assert len(training_data) > 0
    assert len(training_data.columns) > 12  # 12 features + timestamp + label
```

- [ ] **Step 2: Run integration test**

Run: `pytest tests/test_integration.py -v`
Expected: PASS

- [ ] **Step 3: Run full test suite**

Run: `pytest tests/ -v`
Expected: All tests PASS (config: 5, database: 8, fetcher: 4, features: 12, labels: 6, integration: 1 = ~36 tests)

- [ ] **Step 4: Commit**

```bash
git add tests/test_integration.py
git commit -m "test: integration test — full Phase 1 pipeline (config→backfill→features→labels)"
```

---

## Summary

After completing all 9 tasks, the foundation is in place:

- **Config:** YAML settings + .env secrets
- **Database:** SQLite WAL with bars, trades, signals, state tables
- **Fetcher:** yfinance historical data for 8 tickers (20 years)
- **Features:** All 12 daily features computed and tested
- **Labels:** UP/FLAT/DOWN from forward returns
- **Backfill:** Script to populate DB from yfinance
- **Tests:** ~36 tests covering every module + integration

**Next phase:** Model training (LightGBM + purged walk-forward validation + promotion gate)
