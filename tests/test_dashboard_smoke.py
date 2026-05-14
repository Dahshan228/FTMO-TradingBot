from __future__ import annotations

"""Smoke test — run the dashboard headlessly against a populated test DB and confirm
no exceptions are raised and the expected sections render."""

import os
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
    # Isolate from host process table. The dashboard's main() calls
    # ``jm.adopt_running_supervisors()`` which scans the OS for
    # ``python -m scripts.run_forever``-like cmdlines and writes their PIDs
    # to the test's fresh DB — flipping ``sup_running`` to True and rendering
    # the wrong primary action button. With this patch the dashboard always
    # sees a clean process table inside tests.
    import src.broker.job_manager as _jm_module
    monkeypatch.setattr(_jm_module, "_find_bot_processes", lambda module: [])
    return AppTest.from_file(str(Path("src/broker/dashboard.py").resolve()),
                             default_timeout=30)


def _all_text(at) -> str:
    """Concatenate visible text across all dashboard render primitives.

    Aggregates markdown, subheader, and button text so semantic assertions
    ("the SPY chart section is visible") work regardless of which render
    primitive the dashboard chose to use for it. Includes button labels
    because the streamlined Basic view renders most controls as buttons
    rather than subheadered cards. Also includes expander labels so tests
    can assert collapsible section headers (Equity Bot, BTC Bot, etc.).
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
    for ex in getattr(at, "expander", []):
        v = getattr(ex, "label", None)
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


def test_dashboard_isolated_from_external_supervisor_processes(
    tmp_path, monkeypatch
):
    """Test isolation guard.

    The dashboard's ``adopt_running_supervisors()`` scans the OS for
    processes matching ``python -m scripts.run_forever`` and writes their
    PIDs into the state DB. If the developer or CI host has a real bot
    supervisor running while pytest executes, the dashboard test for a
    fresh DB used to flake — the bot was adopted from outside and the
    Basic view rendered "Stop Bot" instead of "Start Bot".

    ``_make_app`` MUST default-mock ``_find_bot_processes`` to return
    ``[]`` so test runs are deterministic regardless of the host's process
    table.
    """
    import src.broker.job_manager as jm_module

    # Simulate the host running a real supervisor (its own pytest PID is
    # guaranteed alive). Without isolation in _make_app, this would be
    # adopted into the fresh test DB and render "Stop Bot".
    def fake_find(module: str) -> list[int]:
        if module == "scripts.run_forever":
            return [os.getpid()]
        return []
    monkeypatch.setattr(jm_module, "_find_bot_processes", fake_find)

    # _make_app should override our fake to return [] for ALL kinds, so
    # the dashboard sees no external supervisors regardless.
    at = _make_app(tmp_path, monkeypatch, seed=False)
    at.run()

    assert not at.exception, f"Dashboard raised: {at.exception}"
    text = _all_text(at)
    assert "Start Bot" in text, (
        "_make_app did not isolate the test from external supervisor "
        "processes — adopt_running_supervisors picked up a host PID and "
        "the Basic view rendered the wrong primary action button."
    )


def test_equity_bot_section_renders(tmp_path, monkeypatch):
    """Advanced view shows the equity bot intent pill in the new bot section."""
    import json as _json
    # _make_app creates the DB at tmp_path / "smoke.db" via the seed=True
    # path. Build the harness first, then write the intent into that same
    # DB before running the app so the dashboard's read picks it up.
    at = _make_app(tmp_path, monkeypatch, seed=True)
    db_path = tmp_path / "smoke.db"
    db = Database(str(db_path))
    db.set_state("last_intent", _json.dumps({
        "direction": "flat",
        "reason": "Signal +0.10 below threshold +0.30",
        "key_metric": {"name": "signal_score", "value": 0.10, "fmt": "score"},
        "threshold": {"name": "signal_threshold", "value": 0.30, "fmt": "score"},
        "next_check_utc": "on-bar",
        "ts": "2026-04-26T14:00:00+00:00",
    }))
    db.close()

    at.run()
    at.radio(key="dashboard_view").set_value("Advanced").run()

    assert not at.exception, f"Advanced view raised: {at.exception}"
    text = _all_text(at)
    # Equity Bot section header should appear
    assert "Equity Bot" in text
    # Intent reason (from the stored JSON) should render verbatim
    assert "below threshold" in text


def test_btc_bot_section_renders(tmp_path, monkeypatch):
    """BTC bot section shows intent + chart in advanced view (mt5 provider)."""
    import json as _json
    # _make_app writes an alpaca config to tmp_path/settings.yaml. SPY_BOT_*
    # is not a config-override env var (load_config just reads YAML), so we
    # overwrite the config file in place with broker.provider: mt5 before
    # the AppTest runs the dashboard script.
    at = _make_app(tmp_path, monkeypatch, seed=True)
    db_path = tmp_path / "smoke.db"
    config_path = tmp_path / "settings.yaml"
    config_path.write_text(yaml.safe_dump({
        "broker": {
            "provider": "mt5",
            "base_url": "https://paper-api.alpaca.markets",
            "symbol": "SPY",
            "timeframe": "15Min",
            "mt5": {
                "challenge_initial_balance": 100_000.0,
                "profit_target_pct": 0.10,
            },
        },
        "data": {"db_path": str(db_path)},
    }))

    # Pre-seed BTC intent into the DB the dashboard already created.
    db = Database(str(db_path))
    db.set_state("mt5_btc:last_intent", _json.dumps({
        "direction": "flat",
        "reason": "Fast MA $98,420 below slow MA $99,180 -- waiting for golden cross",
        "key_metric": {"name": "fast_ma", "value": 98420.0, "fmt": "price"},
        "threshold": {"name": "slow_ma", "value": 99180.0, "fmt": "price"},
        "next_check_utc": "00:15", "ts": "2026-04-26T14:00:00+00:00",
    }))
    db.close()

    at.run()
    at.radio(key="dashboard_view").set_value("Advanced").run()
    assert not at.exception, f"Advanced view raised: {at.exception}"
    text = _all_text(at)
    assert "BTC Bot" in text
    assert "waiting for golden cross" in text


def test_forex_bot_section_renders(tmp_path, monkeypatch):
    """Forex bot section shows three intent pills (one per pair) in advanced view."""
    import json as _json

    # Reuse the same provider-override pattern as test_btc_bot_section_renders:
    # overwrite the settings.yaml that _make_app wrote, swapping in mt5 provider
    # plus a forex.pairs list.
    at = _make_app(tmp_path, monkeypatch, seed=True)

    import yaml as _yaml
    settings_path = tmp_path / "settings.yaml"
    cfg = _yaml.safe_load(settings_path.read_text())
    cfg["broker"]["provider"] = "mt5"
    cfg["broker"]["mt5"] = {"challenge_initial_balance": 100000.0, "profit_target_pct": 0.10}
    cfg["broker"]["forex"] = {
        "pairs": [
            {"symbol": "GBPJPY", "fast_ma_window": 5, "slow_ma_window": 20},
            {"symbol": "USDJPY", "fast_ma_window": 5, "slow_ma_window": 20},
            {"symbol": "GBPUSD", "fast_ma_window": 20, "slow_ma_window": 75},
        ],
    }
    settings_path.write_text(_yaml.safe_dump(cfg))

    db = Database(str(tmp_path / "smoke.db"))
    for sym, reason in [
        ("GBPJPY", "Trend down -- fast MA 188.4 below slow MA 190.1"),
        ("USDJPY", "Trend up -- fast MA 154.2 above slow MA 153.0"),
        ("GBPUSD", "No crossover -- fast MA 1.2645, slow MA 1.2640"),
    ]:
        db.set_state(f"mt5_forex:last_intent:{sym}", _json.dumps({
            "direction": "flat", "reason": reason,
            "key_metric": None, "threshold": None,
            "next_check_utc": "00:20", "ts": "2026-04-26T14:00:00+00:00",
        }))
    db.close()

    at.run()
    at.radio(key="dashboard_view").set_value("Advanced").run()
    assert not at.exception, f"Advanced view raised: {at.exception}"
    text = _all_text(at)
    assert "Forex Bot" in text
    assert "GBPJPY" in text and "USDJPY" in text and "GBPUSD" in text
    assert "Trend down" in text


def test_basic_view_shows_intent_strip(tmp_path, monkeypatch):
    """Basic view shows the three intent pills above the SPY chart."""
    import json as _json
    import yaml as _yaml

    at = _make_app(tmp_path, monkeypatch, seed=True)

    # Override config to mt5 + add a forex pair so all three pills appear.
    settings_path = tmp_path / "settings.yaml"
    cfg = _yaml.safe_load(settings_path.read_text())
    cfg["broker"]["provider"] = "mt5"
    cfg["broker"]["mt5"] = {"challenge_initial_balance": 100000.0, "profit_target_pct": 0.10}
    cfg["broker"]["forex"] = {
        "pairs": [{"symbol": "GBPJPY", "fast_ma_window": 5, "slow_ma_window": 20}],
    }
    settings_path.write_text(_yaml.safe_dump(cfg))

    # Pre-seed three intents.
    db = Database(str(tmp_path / "smoke.db"))
    db.set_state("last_intent", _json.dumps({
        "direction": "flat", "reason": "Signal below threshold",
        "key_metric": None, "threshold": None,
        "next_check_utc": "on-bar", "ts": "2026-04-26T14:00:00+00:00",
    }))
    db.set_state("mt5_btc:last_intent", _json.dumps({
        "direction": "flat", "reason": "Waiting for golden cross",
        "key_metric": None, "threshold": None,
        "next_check_utc": "00:15", "ts": "2026-04-26T14:00:00+00:00",
    }))
    db.set_state("mt5_forex:last_intent:GBPJPY", _json.dumps({
        "direction": "flat", "reason": "No crossover",
        "key_metric": None, "threshold": None,
        "next_check_utc": "00:20", "ts": "2026-04-26T14:00:00+00:00",
    }))
    db.close()

    at.run()
    # Basic view is the default; don't switch radios.
    assert not at.exception, f"Basic view raised: {at.exception}"
    text = _all_text(at)
    assert "Equity:" in text
    assert "BTC:" in text
    assert "GBPJPY:" in text
    assert "Signal below threshold" in text
