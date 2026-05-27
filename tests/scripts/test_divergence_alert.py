from __future__ import annotations
import json
import sqlite3
from pathlib import Path

import pytest


def _seed_db(path: Path) -> None:
    conn = sqlite3.connect(str(path))
    conn.executescript("""
        CREATE TABLE closed_trades (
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
        CREATE TABLE daily_snapshots (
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
        CREATE TABLE state (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE execution_events (
            timestamp TEXT NOT NULL, symbol TEXT NOT NULL, side TEXT,
            event_type TEXT, expected_price REAL, fill_price REAL,
            slippage_bps REAL
        );
    """)
    conn.execute(
        "INSERT INTO daily_snapshots VALUES "
        "('2026-05-14', 'mt5', 200000, 200000, 0, 0, NULL, 0, 0, '2026-05-14')"
    )
    conn.commit()
    conn.close()


def test_run_writes_snapshot_and_returns_findings(tmp_path):
    from scripts import divergence_alert
    db_path = tmp_path / "t.db"
    _seed_db(db_path)
    snap_dir = tmp_path / "snaps"
    findings = divergence_alert.run(
        db_path=str(db_path),
        snapshot_dir=str(snap_dir),
        as_of="2026-05-15",
        expected_yearly={"equity": 6249.0, "btc": 6510.0, "forex": 326.0},
        thresholds={
            "pnl_pace_min_pct": 50.0, "slippage_max_multiplier": 2.0,
            "swap_max_divergence_pct": 25.0,
            "trade_freq_min_pct": 50.0, "trade_freq_max_pct": 200.0,
            "floor_proximity_pp": 1.0,
        },
        initial_equity=200_000.0,
        webhook_url=None,
    )
    snap_file = snap_dir / "2026-05-15.json"
    assert snap_file.exists()
    payload = json.loads(snap_file.read_text())
    assert payload["date"] == "2026-05-15"
    assert "findings" in payload
    assert "summary" in payload


def test_run_no_discord_when_url_missing(tmp_path):
    from scripts import divergence_alert
    db_path = tmp_path / "t.db"
    _seed_db(db_path)
    findings = divergence_alert.run(
        db_path=str(db_path),
        snapshot_dir=str(tmp_path / "snaps"),
        as_of="2026-05-15",
        expected_yearly={},
        thresholds={
            "pnl_pace_min_pct": 50.0, "slippage_max_multiplier": 2.0,
            "swap_max_divergence_pct": 25.0,
            "trade_freq_min_pct": 50.0, "trade_freq_max_pct": 200.0,
            "floor_proximity_pp": 1.0,
        },
        initial_equity=200_000.0,
        webhook_url=None,
    )
    # With empty expected_yearly, no R1/R4 findings
    assert all(f.rule != "R1" for f in findings)


def test_run_from_config_disabled_returns_none(tmp_path, monkeypatch):
    """enabled: false in settings must short-circuit — no snapshot, no findings.

    The scheduled bot job calls run_from_config(); the disable switch has to
    work on that path too, not just the operator CLI.
    """
    from scripts import divergence_alert
    snap_dir = tmp_path / "snaps"
    monkeypatch.setattr(divergence_alert, "load_config", lambda: {
        "data": {"db_path": str(tmp_path / "t.db")},
        "divergence_alert": {"enabled": False, "snapshot_dir": str(snap_dir)},
    })
    result = divergence_alert.run_from_config(as_of="2026-05-27")
    assert result is None
    assert not snap_dir.exists()


def test_run_from_config_enabled_writes_snapshot(tmp_path, monkeypatch):
    """enabled: true must evaluate, write the dated snapshot, and return a
    severity summary — the exact behaviour the scheduled bot job relies on."""
    from scripts import divergence_alert
    db_path = tmp_path / "t.db"
    _seed_db(db_path)
    snap_dir = tmp_path / "snaps"
    monkeypatch.delenv("DISCORD_WEBHOOK_URL", raising=False)
    monkeypatch.setattr(divergence_alert, "load_config", lambda: {
        "data": {"db_path": str(db_path)},
        "divergence_alert": {
            "enabled": True,
            "snapshot_dir": str(snap_dir),
            "initial_equity": 200_000.0,
            "expected_yearly": {"equity": 6249.0, "btc": 6510.0, "forex": 326.0},
            "thresholds": {
                "pnl_pace_min_pct": 50.0, "slippage_max_multiplier": 2.0,
                "swap_max_divergence_pct": 25.0,
                "trade_freq_min_pct": 50.0, "trade_freq_max_pct": 200.0,
                "floor_proximity_pp": 1.0,
            },
        },
    })
    summary = divergence_alert.run_from_config(as_of="2026-05-27")
    assert (snap_dir / "2026-05-27.json").exists()
    assert set(summary.keys()) == {"alert", "warn", "ok"}
