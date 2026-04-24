from __future__ import annotations

"""Control bus — dashboard ↔ live loop command queue backed by SQLite."""

import json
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


def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _parse_dt(s: str | None) -> datetime | None:
    if s is None:
        return None
    return datetime.fromisoformat(s)


@dataclass
class ControlBus:
    db: Database

    def __post_init__(self) -> None:
        self.db.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS control_commands (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                command TEXT NOT NULL,
                args TEXT NOT NULL DEFAULT '{}',
                status TEXT NOT NULL DEFAULT 'pending',
                created_at TEXT NOT NULL,
                created_by TEXT NOT NULL DEFAULT 'dashboard',
                executed_at TEXT,
                result TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_control_commands_status
                ON control_commands(status, id);
            """
        )
        self.db.conn.commit()

    def submit(
        self,
        command: str,
        args: dict[str, Any] | None = None,
        created_by: str = "dashboard",
    ) -> int:
        cur = self.db.conn.execute(
            "INSERT INTO control_commands (command, args, created_at, created_by) "
            "VALUES (?, ?, ?, ?)",
            (command, json.dumps(args or {}), _utcnow_iso(), created_by),
        )
        self.db.conn.commit()
        return int(cur.lastrowid)

    def claim_pending(self) -> list[Command]:
        self.db.conn.execute("BEGIN IMMEDIATE")
        try:
            cur = self.db.conn.execute(
                "SELECT id, command, args, status, created_at, created_by, executed_at, result "
                "FROM control_commands WHERE status = 'pending' ORDER BY id ASC"
            )
            rows = cur.fetchall()
            if not rows:
                self.db.conn.execute("COMMIT")
                return []
            ids = [r[0] for r in rows]
            placeholders = ",".join("?" for _ in ids)
            self.db.conn.execute(
                f"UPDATE control_commands SET status = 'executing' WHERE id IN ({placeholders})",
                ids,
            )
            self.db.conn.execute("COMMIT")
        except Exception:
            self.db.conn.execute("ROLLBACK")
            raise
        return [self._row_to_command(r, status_override="executing") for r in rows]

    def mark_completed(self, command_id: int, result: str) -> None:
        self.db.conn.execute(
            "UPDATE control_commands SET status = 'completed', result = ?, executed_at = ? "
            "WHERE id = ?",
            (result, _utcnow_iso(), command_id),
        )
        self.db.conn.commit()

    def mark_failed(self, command_id: int, error: str) -> None:
        self.db.conn.execute(
            "UPDATE control_commands SET status = 'failed', result = ?, executed_at = ? "
            "WHERE id = ?",
            (error, _utcnow_iso(), command_id),
        )
        self.db.conn.commit()

    def recent(self, limit: int = 20) -> list[Command]:
        cur = self.db.conn.execute(
            "SELECT id, command, args, status, created_at, created_by, executed_at, result "
            "FROM control_commands ORDER BY id DESC LIMIT ?",
            (limit,),
        )
        return [self._row_to_command(r) for r in cur.fetchall()]

    def get(self, command_id: int) -> Command | None:
        row = self.db.conn.execute(
            "SELECT id, command, args, status, created_at, created_by, executed_at, result "
            "FROM control_commands WHERE id = ?",
            (command_id,),
        ).fetchone()
        if row is None:
            return None
        return self._row_to_command(row)

    @staticmethod
    def _row_to_command(row: tuple, status_override: str | None = None) -> Command:
        return Command(
            id=row[0],
            command=row[1],
            args=json.loads(row[2]) if row[2] else {},
            status=status_override or row[3],
            created_at=_parse_dt(row[4]),
            created_by=row[5],
            executed_at=_parse_dt(row[6]),
            result=row[7],
        )
