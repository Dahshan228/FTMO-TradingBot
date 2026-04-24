from __future__ import annotations

"""Smoke test — run the dashboard headlessly against a populated test DB and confirm
no exceptions are raised and the expected sections render."""

import tempfile
from datetime import datetime
from pathlib import Path

import yaml
from streamlit.testing.v1 import AppTest

from src.broker.metrics import TradeMetrics
from src.broker.state import StateManager
from src.data.database import Database
from src.execution.engine import Position
from src.execution.stops import StopState


def _seed_db(db: Database) -> None:
    # One closed trade, one open position, some signals, some execution events
    db.insert_trade({
        "entry_time": datetime(2026, 4, 15, 10).isoformat(),
        "exit_time": datetime(2026, 4, 15, 15).isoformat(),
        "side": "long",
        "entry_price": 500.0,
        "exit_price": 510.0,
        "size": 10,
        "pnl": 0.02,
    })
    metrics = TradeMetrics(db)
    metrics.record_entry(datetime.now(), "SPY", "buy", 500.0, 500.1, 10, 0.35, "signal")
    metrics.record_exit(datetime.now(), "SPY", "sell", 510.0, 509.9, 10, "take_profit", 0.02)
    metrics.record_signal(datetime.now(), 0.35)
    metrics.record_signal(datetime.now(), -0.10)

    sm = StateManager(db)
    sm.save_position(Position(
        side="long",
        entry_price=500.0,
        entry_bar=1,
        entry_time=datetime.now(),
        size=0.05,
        stop_state=StopState(
            side="long",
            entry_price=500.0,
            entry_bar=1,
            stop_loss_price=495.0,
            take_profit_price=515.0,
            trailing_stop_pct=0.015,
            trailing_active=False,
            trailing_stop_price=None,
            highest_price=500.0,
            lowest_price=500.0,
            partial_profit_pct=0.5,
            partial_profit_threshold=0.04,
            partial_taken=False,
            time_stop_bars=999999,
        ),
    ))


def _make_app(tmp_path, monkeypatch, *, seed: bool):
    """Helper — bootstrap a temp DB + config and return an AppTest harness.

    ``seed=True`` populates the DB with one closed trade, an open position,
    and a few signal/exec events so charts and tables have something to
    render. ``seed=False`` leaves the DB blank so we can verify the
    'first-launch' bootstrap path."""
    db_path = tmp_path / "smoke.db"
    if seed:
        db = Database(str(db_path))
        db.create_tables()
        _seed_db(db)
        db.close()
    config = {
        "broker": {"base_url": "https://paper-api.alpaca.markets",
                   "symbol": "SPY", "timeframe": "15Min"},
        "data": {"db_path": str(db_path)},
    }
    config_path = tmp_path / "settings.yaml"
    config_path.write_text(yaml.safe_dump(config))
    monkeypatch.setattr("sys.argv", ["dashboard.py", "--", "--config", str(config_path)])
    return AppTest.from_file(str(Path("src/broker/dashboard.py").resolve()),
                             default_timeout=30)


def test_basic_view_renders_without_exceptions(tmp_path, monkeypatch):
    """Default view is Basic — must render the operator-essential sections
    (status badges, equity curve, position card, bot/trading/danger cards)
    and must NOT render advanced-only sections like Maintenance Jobs."""
    at = _make_app(tmp_path, monkeypatch, seed=True)
    at.run()

    assert not at.exception, f"Basic view raised: {at.exception}"
    subheaders = [sh.value for sh in at.subheader]
    # Basic-view essentials.
    assert "Open Position" in subheaders
    assert "Equity Curve" in subheaders
    assert "Bot Process" in subheaders
    assert "Trading" in subheaders
    assert "Danger Zone" in subheaders
    # Advanced-only sections must NOT be visible in Basic.
    assert "Maintenance Jobs" not in subheaders
    assert "Recent Trades" not in subheaders
    assert "Ops" not in subheaders


def test_advanced_view_renders_full_dashboard(tmp_path, monkeypatch):
    """Switching to Advanced surfaces all panels — charts, drift, ops,
    maintenance, and the reference tables (one of them: Recent Trades)."""
    at = _make_app(tmp_path, monkeypatch, seed=True)
    at.run()
    # Flip the view selector and re-run.
    at.radio(key="dashboard_view").set_value("Advanced").run()

    assert not at.exception, f"Advanced view raised: {at.exception}"
    subheaders = [sh.value for sh in at.subheader]
    assert "Open Position" in subheaders
    assert "Equity Curve" in subheaders
    assert "Recent Trades" in subheaders
    assert "Maintenance Jobs" in subheaders
    assert "Ops" in subheaders


def test_dashboard_creates_db_when_missing(tmp_path, monkeypatch):
    """Dashboard is the primary entry point now — it must bootstrap a fresh
    DB on first launch so the user can click 'Start Bot' without any prior
    CLI invocation. Bootstrap path must work in the default (Basic) view."""
    at = _make_app(tmp_path, monkeypatch, seed=False)
    at.run()

    assert not at.exception, f"Dashboard raised: {at.exception}"
    errors = [err.value for err in at.error]
    assert not any("Database not found" in e for e in errors), (
        f"Unexpected DB-missing error surfaced: {errors}"
    )
    assert (tmp_path / "smoke.db").exists(), "Dashboard did not create the DB"
    # Basic view shows Bot Process — operator can click Start without
    # running any CLI command.
    subheaders = [sh.value for sh in at.subheader]
    assert "Bot Process" in subheaders
