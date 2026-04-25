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
    # Disable the live auto-refresh loop under AppTest — the production
    # dashboard sleeps and reruns every REFRESH_SECONDS, which would block
    # the test for 30s and then raise RerunException.
    monkeypatch.setenv("SPY_BOT_DASHBOARD_NO_REFRESH", "1")
    return AppTest.from_file(str(Path("src/broker/dashboard.py").resolve()),
                             default_timeout=30)


def _all_text(at) -> str:
    """Concatenate visible text across all dashboard render primitives.

    Aggregates markdown, subheader, and button text so semantic assertions
    ("the SPY chart section is visible") work regardless of which render
    primitive the dashboard chose to use for it. Includes button labels
    because the streamlined Basic view renders most controls as buttons
    rather than subheadered cards.
    """
    parts: list[str] = []
    for m in at.markdown:
        v = getattr(m, "value", None)
        if v:
            parts.append(str(v))
    for sh in at.subheader:
        v = getattr(sh, "value", None)
        if v:
            parts.append(str(v))
    for h in getattr(at, "header", []):
        v = getattr(h, "value", None)
        if v:
            parts.append(str(v))
    for b in getattr(at, "button", []):
        v = getattr(b, "label", None)
        if v:
            parts.append(str(v))
    return " | ".join(parts)


def test_basic_view_renders_without_exceptions(tmp_path, monkeypatch):
    """Streamlined Basic view: 4-tile hero · SPY chart · 3 primary actions.

    Replaces the previous dense layout. Only essentials are visible; the
    operator can see status, see the price, and act on the position
    without scrolling through diagnostic panels.
    """
    at = _make_app(tmp_path, monkeypatch, seed=True)
    at.run()

    assert not at.exception, f"Basic view raised: {at.exception}"
    text = _all_text(at)
    # Hero tiles + chart.
    assert "Bot" in text
    assert "Equity" in text
    assert "Position" in text
    assert "SPY" in text and "5 days" in text  # SPY chart subheader
    # Primary action buttons.
    assert "Close Position" in text
    assert "KILL SWITCH" in text
    # Start OR Stop must be present (depends on supervisor state — fresh DB
    # has no supervisor PID so default is Start).
    assert "Start Bot" in text or "Stop Bot" in text
    # Advanced-only sections must NOT be visible in Basic.
    assert "Maintenance Jobs" not in text
    assert "Recent Trades" not in text
    assert "Equity Curve" not in text  # Curve moved to Advanced
    assert "Reload Model" not in text  # Ops panel hidden in Basic


def test_advanced_view_renders_full_dashboard(tmp_path, monkeypatch):
    """Switching to Advanced surfaces all panels — charts, drift, ops,
    maintenance, and the reference tables (one of them: Recent Trades)."""
    at = _make_app(tmp_path, monkeypatch, seed=True)
    at.run()
    # Flip the view selector and re-run.
    at.radio(key="dashboard_view").set_value("Advanced").run()

    assert not at.exception, f"Advanced view raised: {at.exception}"
    text = _all_text(at)
    assert "Open Position" in text
    assert "Equity Curve" in text
    assert "Recent Trades" in text
    assert "Maintenance Jobs" in text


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
    # Fresh DB → no supervisor PID → Basic view shows the Start Bot button
    # so the operator can launch without any CLI command.
    text = _all_text(at)
    assert "Start Bot" in text
