"""Tests for scripts/backup_state_db.py — daily SQLite backup + retention prune."""
from __future__ import annotations

import sqlite3
from datetime import date, timedelta
from pathlib import Path

import pytest

from scripts.backup_state_db import (
    DEFAULT_RETENTION_DAYS,
    backup_database,
    prune_old_backups,
    run,
)


def _make_source_db(path: Path) -> None:
    """Create a small source DB with a row so we can verify the backup copied data."""
    conn = sqlite3.connect(str(path))
    try:
        conn.execute("CREATE TABLE state (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        conn.execute("INSERT INTO state VALUES ('test_key', 'test_value')")
        conn.commit()
    finally:
        conn.close()


def test_backup_creates_dated_file(tmp_path):
    src = tmp_path / "trading.db"
    _make_source_db(src)
    backup_dir = tmp_path / "backups"

    today = date(2026, 4, 28)
    dest = backup_database(src, backup_dir, snap_date=today)

    assert dest.exists()
    assert dest.name == "trading_2026-04-28.db"


def test_backup_copies_data(tmp_path):
    src = tmp_path / "trading.db"
    _make_source_db(src)
    backup_dir = tmp_path / "backups"

    dest = backup_database(src, backup_dir, snap_date=date(2026, 4, 28))

    conn = sqlite3.connect(str(dest))
    try:
        row = conn.execute("SELECT value FROM state WHERE key = 'test_key'").fetchone()
        assert row == ("test_value",)
    finally:
        conn.close()


def test_backup_creates_directory_if_missing(tmp_path):
    src = tmp_path / "trading.db"
    _make_source_db(src)
    backup_dir = tmp_path / "missing_dir" / "backups"
    assert not backup_dir.exists()

    backup_database(src, backup_dir, snap_date=date(2026, 4, 28))

    assert backup_dir.exists()


def test_backup_idempotent_same_day(tmp_path):
    """Re-running the same day overwrites — does not duplicate."""
    src = tmp_path / "trading.db"
    _make_source_db(src)
    backup_dir = tmp_path / "backups"

    today = date(2026, 4, 28)
    backup_database(src, backup_dir, snap_date=today)
    backup_database(src, backup_dir, snap_date=today)

    files = list(backup_dir.glob("trading_*.db"))
    assert len(files) == 1


def test_backup_works_with_concurrent_writer(tmp_path):
    """sqlite3.backup() must not raise when source has an active writer connection."""
    src = tmp_path / "trading.db"
    _make_source_db(src)
    # Open a second connection and start a transaction
    other = sqlite3.connect(str(src))
    try:
        other.execute("BEGIN")
        other.execute("INSERT INTO state VALUES ('busy', '1')")
        # Backup should still succeed via online-backup API
        backup_dir = tmp_path / "backups"
        dest = backup_database(src, backup_dir, snap_date=date(2026, 4, 28))
        assert dest.exists()
        other.commit()
    finally:
        other.close()


def test_prune_removes_old_backups(tmp_path):
    backup_dir = tmp_path / "backups"
    backup_dir.mkdir()

    today = date.today()
    keep_date = today - timedelta(days=10)
    drop_date = today - timedelta(days=20)

    keep_file = backup_dir / f"trading_{keep_date.isoformat()}.db"
    drop_file = backup_dir / f"trading_{drop_date.isoformat()}.db"
    keep_file.touch()
    drop_file.touch()

    removed = prune_old_backups(backup_dir, retention_days=14)

    assert keep_file.exists()
    assert not drop_file.exists()
    assert removed == [drop_file]


def test_prune_ignores_unrecognized_filenames(tmp_path):
    """An operator-placed file like trading_manual.db must NOT be deleted."""
    backup_dir = tmp_path / "backups"
    backup_dir.mkdir()
    (backup_dir / "trading_manual.db").touch()
    (backup_dir / "trading_notadate.db").touch()
    (backup_dir / "random.txt").touch()

    removed = prune_old_backups(backup_dir, retention_days=14)

    assert removed == []
    assert (backup_dir / "trading_manual.db").exists()
    assert (backup_dir / "trading_notadate.db").exists()


def test_prune_no_backup_dir_is_noop(tmp_path):
    """Pruning a non-existent directory must not raise."""
    backup_dir = tmp_path / "does_not_exist"
    removed = prune_old_backups(backup_dir, retention_days=14)
    assert removed == []


def test_run_returns_summary_and_backs_up(tmp_path):
    src = tmp_path / "trading.db"
    _make_source_db(src)
    backup_dir = tmp_path / "backups"

    result = run(src, backup_dir, retention_days=14)

    assert result["backed_up"] is True
    assert result["size_bytes"] > 0
    assert Path(result["dest"]).exists()


def test_run_returns_error_when_db_missing(tmp_path):
    """Missing source DB must not crash; should return error summary."""
    src = tmp_path / "no_such.db"
    backup_dir = tmp_path / "backups"

    result = run(src, backup_dir)

    assert result["backed_up"] is False
    assert result["error"] == "db_not_found"


def test_run_combines_backup_and_prune(tmp_path):
    src = tmp_path / "trading.db"
    _make_source_db(src)
    backup_dir = tmp_path / "backups"
    backup_dir.mkdir()
    # Stale file that should be pruned this run
    old = date.today() - timedelta(days=30)
    stale = backup_dir / f"trading_{old.isoformat()}.db"
    stale.touch()

    result = run(src, backup_dir, retention_days=14)

    assert result["backed_up"] is True
    assert str(stale) in result["pruned"]
    assert not stale.exists()
