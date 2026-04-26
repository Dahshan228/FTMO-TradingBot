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


# ---------------------------------------------------------------------------
# BLOCKING-3: busy_timeout
# ---------------------------------------------------------------------------


def test_database_busy_timeout_set_to_5000(tmp_db):
    """PRAGMA busy_timeout must be 5000 ms so concurrent writes block rather than fail."""
    from src.data.database import Database

    db = Database(tmp_db)
    row = db.conn.execute("PRAGMA busy_timeout").fetchone()
    assert row is not None, "PRAGMA busy_timeout returned no rows"
    assert int(row[0]) == 5000, f"Expected 5000 ms busy_timeout, got {row[0]}"
    db.close()
