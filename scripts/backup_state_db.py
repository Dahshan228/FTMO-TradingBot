"""Daily backup of the SQLite state database.

trading.db holds every piece of operational state we care about: open
positions, FTMO baseline, control commands, daily snapshots, closed-trade
ledger, halt flags. A single corruption (sudden power-off mid-write, disk
fault, accidental ``DELETE FROM ...``) wipes the ledger.

This script copies ``data/trading.db`` to ``data/backups/trading_YYYY-MM-DD.db``
using sqlite3's online-backup API (handles concurrent writers correctly,
no need to stop the bots) and prunes backups older than ``retention_days``.

Run manually:    ``python -m scripts.backup_state_db``
Run scheduled:   wired into each bot's APScheduler at 17:30 ET daily.

Idempotent: re-running the same day overwrites that day's backup file.
"""
from __future__ import annotations

import argparse
import logging
import sqlite3
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

from src.config import load_config

logger = logging.getLogger(__name__)

DEFAULT_RETENTION_DAYS = 14


def backup_database(db_path: Path, backup_dir: Path,
                    snap_date: date | None = None) -> Path:
    """Copy ``db_path`` to ``backup_dir/trading_YYYY-MM-DD.db``.

    Uses sqlite3 backup API which is safe with concurrent writers — no need
    to stop the bots to take this. Overwrites the destination if it exists
    (idempotent same-day re-run).
    """
    snap_date = snap_date or date.today()
    backup_dir.mkdir(parents=True, exist_ok=True)
    dest = backup_dir / f"trading_{snap_date.isoformat()}.db"

    src_conn = sqlite3.connect(str(db_path))
    try:
        dest_conn = sqlite3.connect(str(dest))
        try:
            src_conn.backup(dest_conn)
        finally:
            dest_conn.close()
    finally:
        src_conn.close()

    return dest


def prune_old_backups(backup_dir: Path, retention_days: int) -> list[Path]:
    """Delete backup files older than ``retention_days``. Returns the list
    of paths that were removed.
    """
    cutoff = date.today() - timedelta(days=retention_days)
    removed: list[Path] = []
    if not backup_dir.exists():
        return removed
    for path in backup_dir.glob("trading_*.db"):
        # Filename format: trading_YYYY-MM-DD.db
        stem = path.stem  # trading_YYYY-MM-DD
        try:
            backup_date = date.fromisoformat(stem.split("_", 1)[1])
        except (IndexError, ValueError):
            # Unrecognized filename — leave it alone, the operator put it there.
            continue
        if backup_date < cutoff:
            try:
                path.unlink()
                removed.append(path)
            except OSError as exc:
                logger.warning("Failed to delete old backup %s: %s", path, exc)
    return removed


def run(db_path: Path, backup_dir: Path,
        retention_days: int = DEFAULT_RETENTION_DAYS) -> dict:
    """Backup + prune. Returns summary dict for the caller to log."""
    if not db_path.exists():
        logger.error("State DB not found at %s — nothing to back up", db_path)
        return {"backed_up": False, "error": "db_not_found"}
    dest = backup_database(db_path, backup_dir)
    pruned = prune_old_backups(backup_dir, retention_days)
    logger.info(
        "State DB backup written to %s (%.1f KB); pruned %d old backup(s)",
        dest, dest.stat().st_size / 1024.0, len(pruned),
    )
    return {
        "backed_up": True,
        "dest": str(dest),
        "size_bytes": dest.stat().st_size,
        "pruned": [str(p) for p in pruned],
    }


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(description="Daily state DB backup")
    parser.add_argument("--retention-days", type=int, default=DEFAULT_RETENTION_DAYS,
                        help="Delete backups older than this (default: 14)")
    args = parser.parse_args()

    config = load_config()
    db_path = Path(config["data"]["db_path"])
    backup_dir = db_path.parent / "backups"

    result = run(db_path, backup_dir, retention_days=args.retention_days)
    return 0 if result.get("backed_up") else 1


if __name__ == "__main__":
    sys.exit(main())
