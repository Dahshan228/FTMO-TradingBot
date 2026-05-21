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


def test_database_runs_in_autocommit_mode(tmp_db):
    """Connection must be opened with isolation_level=None. The previous
    default (implicit BEGIN on first DML) caused races where thread A's
    INSERT was prematurely flushed by thread B's commit() — fixed by
    switching to autocommit. This test pins the configuration so a
    future regression fails CI rather than surfacing as silent state
    corruption under multi-threaded writes.
    """
    from src.data.database import Database

    db = Database(tmp_db)
    assert db.conn.isolation_level is None, (
        "Database connection must use isolation_level=None "
        "(autocommit mode) to prevent cross-thread implicit-tx races"
    )
    # And basic writes still work
    db.create_tables()
    db.set_state("k1", "v1")
    assert db.get_state("k1") == "v1"
    db.close()


def test_set_state_many_atomic_under_autocommit(tmp_db):
    """set_state_many must remain atomic in autocommit mode — uses explicit
    BEGIN IMMEDIATE / COMMIT instead of `with conn:` (which is a no-op in
    autocommit). On exception, the whole batch must roll back; pre-existing
    values must remain intact.
    """
    from unittest.mock import patch
    from src.data.database import Database

    db = Database(tmp_db)
    db.create_tables()
    db.set_state("preserve", "before")

    # Patch the executemany method via attribute monkey-patching on the
    # Database instance's conn attribute (the proxy approach since
    # sqlite3.Connection's methods are read-only). We use unittest.mock
    # which supports patching of read-only descriptors.
    import sqlite3
    real_executemany = db.conn.executemany

    class _Wrapper:
        def __init__(self, conn):
            self._c = conn
        def executemany(self, *args, **kwargs):
            raise sqlite3.OperationalError("simulated mid-batch failure")
        def execute(self, *args, **kwargs):
            return self._c.execute(*args, **kwargs)

    wrapped = _Wrapper(db.conn)
    db.conn = wrapped  # type: ignore[assignment]
    try:
        try:
            db.set_state_many({"a": "ok", "preserve": "should_not_persist"})
        except sqlite3.OperationalError:
            pass
    finally:
        # restore real connection (Wrapper holds a reference)
        db.conn = wrapped._c  # type: ignore[assignment]

    # Pre-existing value must be untouched
    assert db.get_state("preserve") == "before"
    # Failed batch must have written nothing
    assert db.get_state("a") is None
    db.close()


def test_database_exposes_write_lock(tmp_db):
    """Database must expose a re-entrant write lock so callers can
    serialize multi-statement transaction blocks against autocommit
    writes from sibling threads.
    """
    import threading
    from src.data.database import Database
    db = Database(tmp_db)
    assert hasattr(db, "write_lock"), "Database must expose a write_lock"
    # threading.RLock is a factory; isinstance check uses the underlying class
    lock_cls = type(threading.RLock())
    assert isinstance(db.write_lock, lock_cls), (
        f"write_lock must be a threading.RLock, got {type(db.write_lock)}"
    )
    db.close()


def test_concurrent_explicit_tx_and_autocommit_writers_no_race(tmp_db):
    """Reproduce the production 'cannot commit - no transaction is active'
    race deterministically.

    Without the write lock:
      1. Thread A executes BEGIN IMMEDIATE
      2. Thread B calls set_state, which runs INSERT + conn.commit() —
         the commit() prematurely closes A's transaction
      3. Thread A's COMMIT raises OperationalError
    With the lock, B blocks on write_lock until A's COMMIT completes,
    so A's COMMIT always succeeds.
    """
    import threading
    from src.data.database import Database
    db = Database(tmp_db)
    db.create_tables()

    a_inside_tx = threading.Event()
    b_done = threading.Event()
    errors: list[tuple[str, str]] = []

    def thread_a_explicit_tx():
        try:
            with db.write_lock:
                db.conn.execute("BEGIN IMMEDIATE")
                db.conn.execute(
                    "INSERT INTO state (key, value) VALUES (?, ?)",
                    ("a_key", "a_val"),
                )
                a_inside_tx.set()
                # Give thread B a chance to attempt its write. With the
                # lock in place B is blocked here; without it, B would
                # commit A's tx and A's COMMIT below would raise.
                b_done.wait(timeout=1.0)
                db.conn.execute("COMMIT")
        except Exception as e:
            errors.append(("A", repr(e)))

    def thread_b_autocommit_writer():
        try:
            a_inside_tx.wait(timeout=2.0)
            db.set_state("b_key", "b_val")
        except Exception as e:
            errors.append(("B", repr(e)))
        finally:
            b_done.set()

    ta = threading.Thread(target=thread_a_explicit_tx)
    tb = threading.Thread(target=thread_b_autocommit_writer)
    ta.start()
    tb.start()
    ta.join(timeout=5.0)
    tb.join(timeout=5.0)

    assert errors == [], f"Concurrent writers raised: {errors}"
    assert db.get_state("a_key") == "a_val"
    assert db.get_state("b_key") == "b_val"
    db.close()


def test_shadow_trades_schema(tmp_db):
    from src.data.database import Database
    db = Database(tmp_db)
    db.create_tables()
    cols = {
        r[1]
        for r in db.conn.execute("PRAGMA table_info(shadow_trades)").fetchall()
    }
    assert {"strategy_name", "symbol", "side", "open_time", "close_time",
            "open_price", "close_price", "volume", "simulated_pnl",
            "cost_paid", "swap_paid", "days_held", "exit_reason",
            "is_shadow"}.issubset(cols)
    idx = [
        r[0] for r in db.conn.execute(
            "SELECT name FROM sqlite_master WHERE type='index' "
            "AND tbl_name='shadow_trades'"
        ).fetchall()
    ]
    assert "idx_shadow_strategy_close" in idx
    db.close()
