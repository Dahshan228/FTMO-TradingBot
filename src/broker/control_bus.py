from __future__ import annotations

"""Control bus — dashboard ↔ live loop command queue backed by SQLite.

Uses its OWN sqlite3 connection (not the shared Database.conn) so the
``BEGIN IMMEDIATE`` in ``claim_pending`` doesn't fight an in-flight
implicit transaction from a sibling thread (heartbeat, state writers).
With the shared connection, our defensive ``conn.commit()`` could split
a heartbeat batch in half, durably committing the first part even on a
rollback path. A separate connection has its own per-connection tx
state, so multiple connections to the same SQLite file coordinate via
the file-level writer lock instead.
"""

import json
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from src.data.database import Database


@dataclass
class Command:
    id: int
    command: str
    args: dict[str, Any]
    status: str
    created_at: datetime
    created_by: str
    executed_at: datetime | None = None
    result: str | None = None
    target: str = "equity"


def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _parse_dt(s: str | None) -> datetime | None:
    if s is None:
        return None
    return datetime.fromisoformat(s)


@dataclass
class ControlBus:
    db: Database
    _conn: sqlite3.Connection | None = field(default=None, init=False, repr=False)

    @property
    def conn(self) -> sqlite3.Connection:
        """Return ControlBus's dedicated SQLite connection.

        Lazy-opens on first access. In-memory DBs (``:memory:``) can't be
        shared across connections, so we fall back to the Database's
        connection in that case — tests use in-memory DBs and don't have
        the cross-thread races that motivated the separate-connection fix.
        """
        if self._conn is not None:
            return self._conn
        path = getattr(self.db, "db_path", None)
        if not path or path == ":memory:":
            # Tests / single-thread paths: share connection.
            return self.db.conn
        self._conn = sqlite3.connect(path, check_same_thread=False)
        # Autocommit mode (isolation_level=None) matches Database's connection:
        # every statement commits immediately, so we never hold the SQLite
        # writer lock between statements. Without this, Python sqlite3's
        # default (``isolation_level=""``) opens an implicit transaction on
        # any DML and only releases the lock on ``commit()`` — blocking
        # sibling bots' ``BEGIN IMMEDIATE`` for up to busy_timeout=5000ms.
        # The explicit ``BEGIN IMMEDIATE`` / ``COMMIT`` block in
        # claim_pending continues to work correctly under autocommit, and the
        # ``conn.commit()`` calls in submit/mark_*/reap_stuck become harmless
        # no-ops (commit on an autocommit connection with no open tx is a
        # documented no-op).
        self._conn.isolation_level = None
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute("PRAGMA busy_timeout=5000")
        return self._conn

    def __post_init__(self) -> None:
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS control_commands (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                command TEXT NOT NULL,
                args TEXT NOT NULL DEFAULT '{}',
                status TEXT NOT NULL DEFAULT 'pending',
                created_at TEXT NOT NULL,
                created_by TEXT NOT NULL DEFAULT 'dashboard',
                executed_at TEXT,
                result TEXT,
                target TEXT NOT NULL DEFAULT 'equity'
            )
            """
        )
        # Idempotent migration for older DBs that pre-date the ``target`` column.
        # MUST run before the target index is created, or pre-existing tables fail.
        cur = self.conn.execute("PRAGMA table_info(control_commands)")
        cols = {row[1] for row in cur.fetchall()}
        if "target" not in cols:
            self.conn.execute(
                "ALTER TABLE control_commands ADD COLUMN target TEXT "
                "NOT NULL DEFAULT 'equity'"
            )
        self.conn.executescript(
            """
            CREATE INDEX IF NOT EXISTS idx_control_commands_status
                ON control_commands(status, id);
            CREATE INDEX IF NOT EXISTS idx_control_commands_target
                ON control_commands(target, status);
            """
        )
        self.conn.commit()

    def submit(
        self,
        command: str,
        args: dict[str, Any] | None = None,
        created_by: str = "dashboard",
        target: str = "equity",
    ) -> int:
        """Insert a command for one bot to consume.

        ``target`` selects which bot polls / claims this command.  Multi-bot
        operations (Kill Switch, Shutdown) submit one row per bot rather than
        broadcasting one row, because ``claim_pending`` atomically transitions
        rows pending -> executing — only one bot would ever see a broadcast row.
        """
        cur = self.conn.execute(
            "INSERT INTO control_commands (command, args, created_at, created_by, target) "
            "VALUES (?, ?, ?, ?, ?)",
            (command, json.dumps(args or {}), _utcnow_iso(), created_by, target),
        )
        self.conn.commit()
        return int(cur.lastrowid)

    def claim_pending(self, target: str = "equity") -> list[Command]:
        """Claim every pending command targeted at ``target``.

        Atomic ``BEGIN IMMEDIATE`` + ``UPDATE status='executing'`` ensures two
        polling threads of the SAME bot don't double-claim — and per-bot target
        filtering keeps three different bots from stealing each other's commands.
        """
        # Sibling threads (heartbeat, state writers) share this connection
        # and may have an implicit transaction open from a recent DML — Python
        # sqlite3's default isolation_level="" auto-opens a tx on any UPDATE/
        # INSERT/DELETE. Issuing ``BEGIN IMMEDIATE`` while one is active
        # raises "cannot start a transaction within a transaction". Commit
        # first to clear any leftover implicit tx; this is safe because the
        # other thread's later commit() is a no-op when no tx is open, and
        # any intended writes already executed are persisted by our commit.
        if self.conn.in_transaction:
            self.conn.commit()
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            cur = self.conn.execute(
                "SELECT id, command, args, status, created_at, created_by, "
                "executed_at, result, target "
                "FROM control_commands WHERE status = 'pending' AND target = ? "
                "ORDER BY id ASC",
                (target,),
            )
            rows = cur.fetchall()
            if not rows:
                self.conn.execute("COMMIT")
                return []
            ids = [r[0] for r in rows]
            placeholders = ",".join("?" for _ in ids)
            self.conn.execute(
                f"UPDATE control_commands SET status = 'executing' WHERE id IN ({placeholders})",
                ids,
            )
            self.conn.execute("COMMIT")
        except Exception:
            self.conn.execute("ROLLBACK")
            raise
        return [self._row_to_command(r, status_override="executing") for r in rows]

    def mark_completed(self, command_id: int, result: str) -> None:
        self.conn.execute(
            "UPDATE control_commands SET status = 'completed', result = ?, executed_at = ? "
            "WHERE id = ?",
            (result, _utcnow_iso(), command_id),
        )
        self.conn.commit()

    def mark_failed(self, command_id: int, error: str) -> None:
        self.conn.execute(
            "UPDATE control_commands SET status = 'failed', result = ?, executed_at = ? "
            "WHERE id = ?",
            (error, _utcnow_iso(), command_id),
        )
        self.conn.commit()

    def reap_stuck(self, target: str = "equity") -> int:
        """Mark abandoned 'executing' commands as failed.

        When a bot process crashes between ``claim_pending`` (status →
        executing) and the terminal ``mark_completed`` / ``mark_failed`` call,
        the row is left in 'executing' permanently. Subsequent restarts only
        poll for ``status = 'pending'`` rows, so the abandoned command is
        invisible — and the dashboard audit log shows it stuck "executing"
        forever.

        Each bot should call ``reap_stuck(target=...)`` once during startup,
        before scheduling its control-poll job. Reaping is scoped per-target
        so bot A doesn't clobber bot B's in-flight commands.

        Returns the number of rows reaped (for logging).
        """
        cur = self.conn.execute(
            "UPDATE control_commands "
            "SET status = 'failed', result = 'reaped_on_restart', executed_at = ? "
            "WHERE status = 'executing' AND target = ?",
            (_utcnow_iso(), target),
        )
        self.conn.commit()
        return cur.rowcount

    def recent(self, limit: int = 20) -> list[Command]:
        cur = self.conn.execute(
            "SELECT id, command, args, status, created_at, created_by, "
            "executed_at, result, target "
            "FROM control_commands ORDER BY id DESC LIMIT ?",
            (limit,),
        )
        return [self._row_to_command(r) for r in cur.fetchall()]

    def get(self, command_id: int) -> Command | None:
        row = self.conn.execute(
            "SELECT id, command, args, status, created_at, created_by, "
            "executed_at, result, target "
            "FROM control_commands WHERE id = ?",
            (command_id,),
        ).fetchone()
        if row is None:
            return None
        return self._row_to_command(row)

    @staticmethod
    def _row_to_command(row: tuple, status_override: str | None = None) -> Command:
        target = row[8] if len(row) > 8 and row[8] else "equity"
        return Command(
            id=row[0],
            command=row[1],
            args=json.loads(row[2]) if row[2] else {},
            status=status_override or row[3],
            created_at=_parse_dt(row[4]),
            created_by=row[5],
            executed_at=_parse_dt(row[6]),
            result=row[7],
            target=target,
        )
