import sqlite3
import threading
from pathlib import Path

import pandas as pd


class Database:
    """SQLite database with WAL mode for concurrent reads/writes."""

    def __init__(self, db_path: str):
        self.db_path = db_path
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        # ``isolation_level=None`` puts the connection into autocommit mode:
        # every statement commits immediately. Default Python sqlite3 mode
        # (``isolation_level=""``) opens an implicit transaction on the
        # first DML and only commits on explicit ``conn.commit()``. With
        # ``check_same_thread=False`` and a connection shared across the
        # APScheduler thread, websocket bar handler, order-stream daemon,
        # heartbeat writer, and position saver, this caused races where
        # thread A's INSERT (implicit BEGIN) was prematurely flushed by
        # thread B's commit() — and rollbacks couldn't undo it.
        # Autocommit eliminates the implicit-tx state entirely; each
        # write is its own atomic statement. Multi-statement atomic
        # batches must use explicit ``BEGIN IMMEDIATE`` / ``COMMIT``
        # (see ``set_state_many`` and ``ControlBus.claim_pending``).
        #
        # ``write_lock`` serializes all writes through the shared connection
        # so a sibling thread's autocommit conn.commit() cannot prematurely
        # close another thread's BEGIN IMMEDIATE transaction. Without the
        # lock, save_position / set_state_many / insert_bars can collide
        # with autocommit writers (set_state, insert_trade, metrics.record_*)
        # and the inner ``COMMIT`` raises "cannot commit - no transaction
        # is active". RLock is re-entrant so a method holding the lock can
        # call another locked method without deadlocking itself.
        self._write_lock = threading.RLock()
        self.conn = sqlite3.connect(
            db_path, check_same_thread=False, isolation_level=None,
        )
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self.conn.execute("PRAGMA busy_timeout=5000")

    @property
    def write_lock(self):
        """Re-entrant lock that serializes writes through ``self.conn``.

        Callers wrapping their own ``BEGIN IMMEDIATE`` / ``COMMIT`` (e.g.
        ``StateManager.save_position``) MUST acquire this lock for the full
        block. Single-statement writers in this class already acquire it
        internally.
        """
        return self._write_lock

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

            CREATE TABLE IF NOT EXISTS positions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                provider TEXT NOT NULL DEFAULT 'alpaca',
                side TEXT NOT NULL,
                entry_price REAL NOT NULL,
                entry_bar INTEGER NOT NULL,
                entry_time TEXT NOT NULL,
                size REAL NOT NULL,
                qty REAL NOT NULL DEFAULT 0.0,
                sl_price REAL NOT NULL,
                tp_price REAL NOT NULL,
                atr REAL NOT NULL,
                broker_ref TEXT,
                stop_state_json TEXT
            );

            CREATE TABLE IF NOT EXISTS ftmo_state (
                provider TEXT NOT NULL DEFAULT 'mt5',
                key TEXT NOT NULL,
                value TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (provider, key)
            );

            CREATE TABLE IF NOT EXISTS daily_snapshots (
                snapshot_date TEXT NOT NULL,
                provider TEXT NOT NULL DEFAULT 'mt5',
                balance REAL NOT NULL,
                equity REAL NOT NULL,
                margin_used REAL,
                margin_free REAL,
                margin_level REAL,
                open_pnl REAL,
                open_positions INTEGER,
                captured_at TEXT NOT NULL,
                PRIMARY KEY (snapshot_date, provider)
            );

            CREATE TABLE IF NOT EXISTS closed_trades (
                position_id INTEGER PRIMARY KEY,
                symbol TEXT NOT NULL,
                side TEXT NOT NULL,
                open_time TEXT NOT NULL,
                close_time TEXT NOT NULL,
                open_price REAL NOT NULL,
                close_price REAL NOT NULL,
                volume REAL NOT NULL,
                profit REAL NOT NULL,
                commission REAL NOT NULL DEFAULT 0.0,
                swap REAL NOT NULL DEFAULT 0.0,
                net_pnl REAL NOT NULL,
                captured_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS shadow_trades (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                strategy_name   TEXT NOT NULL,
                symbol          TEXT NOT NULL,
                side            TEXT NOT NULL,
                open_time       TEXT NOT NULL,
                close_time      TEXT NOT NULL,
                open_price      REAL NOT NULL,
                close_price     REAL NOT NULL,
                volume          REAL NOT NULL,
                simulated_pnl   REAL NOT NULL,
                cost_paid       REAL NOT NULL,
                swap_paid       REAL NOT NULL,
                days_held       INTEGER NOT NULL,
                exit_reason     TEXT NOT NULL,
                is_shadow       INTEGER DEFAULT 1
            );
            CREATE INDEX IF NOT EXISTS idx_shadow_strategy_close
                ON shadow_trades(strategy_name, close_time);
        """)
        self.conn.commit()

    def get_connection(self):
        """Return the underlying SQLite connection as a context manager.

        Callers use ``with db.get_connection() as conn:`` to get an implicit
        BEGIN/COMMIT around their statements (or ROLLBACK on exception), which
        is the standard sqlite3 connection context-manager behaviour.
        """
        return self.conn

    def insert_bars(self, df: pd.DataFrame):
        records = df.to_records(index=False)

        def _norm_ts(ts) -> str:
            """Coerce timestamp to canonical naive-UTC ISO string.

            yfinance returns naive timestamps; MT5 returns tz-aware UTC.
            ``str(tz_aware) == "2026-04-25 00:00:00+00:00"`` while
            ``str(naive) == "2026-04-25 00:00:00"`` — different SQLite
            primary keys for the SAME trading day, defeating
            INSERT OR IGNORE dedup and producing object-dtype indexes
            downstream that crash sort_values/reindex.
            """
            t = pd.Timestamp(ts)
            if t.tzinfo is not None:
                t = t.tz_convert("UTC").tz_localize(None)
            return t.strftime("%Y-%m-%d %H:%M:%S")

        def _norm_volume(v) -> int:
            """Drop NaN volume to 0 to avoid `int(NaN)` ValueError or the
            silent int64-min trap of `astype(int)` upstream."""
            try:
                if pd.isna(v):
                    return 0
                return int(v)
            except (TypeError, ValueError):
                return 0

        # Wrap the bulk insert in an explicit transaction so we don't
        # commit per-row under autocommit. Backfill of 252 daily bars
        # × 11 tickers used to be ~2700 individual commits otherwise.
        with self._write_lock:
            self.conn.execute("BEGIN IMMEDIATE")
            try:
                self.conn.executemany(
                    "INSERT OR IGNORE INTO bars (timestamp, ticker, open, high, low, close, volume, vwap) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    [(_norm_ts(r.timestamp), r.ticker, float(r.open), float(r.high),
                      float(r.low), float(r.close), _norm_volume(r.volume),
                      float(r.vwap) if pd.notna(r.vwap) else None)
                     for r in records],
                )
            except Exception:
                self.conn.execute("ROLLBACK")
                raise
            self.conn.execute("COMMIT")

    def get_bars(self, ticker: str, limit: int | None = None) -> pd.DataFrame:
        if limit:
            query = (
                "SELECT * FROM ("
                "SELECT timestamp, ticker, open, high, low, close, volume, vwap "
                "FROM bars WHERE ticker = ? ORDER BY timestamp DESC LIMIT ?"
                ") ORDER BY timestamp ASC"
            )
            df = pd.read_sql_query(query, self.conn, params=(ticker, limit))
        else:
            query = "SELECT timestamp, ticker, open, high, low, close, volume, vwap FROM bars WHERE ticker = ? ORDER BY timestamp ASC"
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
        with self._write_lock:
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
        with self._write_lock:
            self.conn.execute(
                "INSERT INTO state (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = ?",
                (key, value, value),
            )
            self.conn.commit()

    def set_state_many(self, items: dict[str, str]) -> None:
        """Atomically write a batch of key/value pairs in a single transaction.

        Multi-key state (risk pnl pair, halt flags, circuit breaker pair) needs
        this so a crash mid-batch can't leave half-written state on restart.
        On any error the whole batch rolls back; pre-existing keys are
        unaffected.

        Uses explicit ``BEGIN IMMEDIATE`` / ``COMMIT`` because the connection
        runs in autocommit mode (``isolation_level=None``) — ``with conn:``
        no longer provides automatic transaction wrapping in that mode.
        """
        if not items:
            return
        with self._write_lock:
            self.conn.execute("BEGIN IMMEDIATE")
            try:
                self.conn.executemany(
                    "INSERT INTO state (key, value) VALUES (?, ?) "
                    "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                    list(items.items()),
                )
            except Exception:
                self.conn.execute("ROLLBACK")
                raise
            self.conn.execute("COMMIT")

    def get_state(self, key: str) -> str | None:
        row = self.conn.execute("SELECT value FROM state WHERE key = ?", (key,)).fetchone()
        return row[0] if row else None

    def list_state_keys(self, prefix: str) -> list[str]:
        """Return all state keys starting with ``prefix``.

        Used by the combined-exposure check to scan per-symbol forex position
        rows that aren't held under a single fixed key.
        """
        rows = self.conn.execute(
            "SELECT key FROM state WHERE key LIKE ? ORDER BY key",
            (prefix + "%",),
        ).fetchall()
        return [r[0] for r in rows]

    def close(self):
        self.conn.close()
