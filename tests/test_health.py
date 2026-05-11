"""Unit tests for src/broker/health.py — operational health checks."""
from __future__ import annotations

import json
import sqlite3
import tempfile
from datetime import datetime, timezone, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src.broker.health import (
    CheckResult, HealthChecker, summarize, overall_status,
    PASS, WARN, FAIL,
)


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------

def _make_db_with_state(tmp_path, initial_state: dict[str, str] | None = None,
                       positions_rows: list[tuple] | None = None,
                       control_rows: list[tuple] | None = None,
                       order_event_rows: list[tuple] | None = None):
    """Build a fresh sqlite DB with the project's expected tables."""
    db_path = tmp_path / "test.db"
    conn = sqlite3.connect(str(db_path))
    conn.execute("CREATE TABLE state (key TEXT PRIMARY KEY, value TEXT)")
    conn.execute(
        "CREATE TABLE positions (id INTEGER PRIMARY KEY AUTOINCREMENT, "
        "provider TEXT, side TEXT, qty REAL, entry_price REAL, sl_price REAL)"
    )
    conn.execute(
        "CREATE TABLE control_commands (id INTEGER PRIMARY KEY, target TEXT, status TEXT)"
    )
    conn.execute(
        "CREATE TABLE order_events (id INTEGER PRIMARY KEY, timestamp TEXT)"
    )
    for k, v in (initial_state or {}).items():
        conn.execute("INSERT INTO state (key, value) VALUES (?, ?)", (k, v))
    for row in (positions_rows or []):
        conn.execute(
            "INSERT INTO positions (provider, side, qty, entry_price, sl_price) "
            "VALUES (?, ?, ?, ?, ?)",
            row,
        )
    for tgt, st in (control_rows or []):
        conn.execute("INSERT INTO control_commands (target, status) VALUES (?, ?)", (tgt, st))
    for ts, in (order_event_rows or []):
        conn.execute("INSERT INTO order_events (timestamp) VALUES (?)", (ts,))
    conn.commit()
    return SimpleNamespace(conn=conn)


def _config(forex_pairs=("GBPJPY.sim", "USDJPY.sim", "GBPUSD.sim")):
    return {
        "broker": {
            "mt5": {"symbol": "US500.sim"},
            "btc": {"symbol": "BTCUSD.sim"},
            "forex": {"pairs": [{"symbol": p} for p in forex_pairs]},
        },
        "live": {"bar_interval_minutes": 15},
        "data": {"db_path": "test.db"},
    }


# ----------------------------------------------------------------------
# Heartbeat freshness
# ----------------------------------------------------------------------

def test_heartbeat_pass_when_fresh(tmp_path):
    iso = datetime.now(timezone.utc).isoformat()
    db = _make_db_with_state(tmp_path, {"heartbeat_iso": iso})
    hc = HealthChecker(db=db, config=_config())
    out = hc.check_heartbeats()
    assert out[0].status == PASS


def test_heartbeat_warn_when_30s_old(tmp_path):
    iso = (datetime.now(timezone.utc) - timedelta(seconds=45)).isoformat()
    db = _make_db_with_state(tmp_path, {"heartbeat_iso": iso})
    hc = HealthChecker(db=db, config=_config())
    out = hc.check_heartbeats()
    assert out[0].status == WARN


def test_heartbeat_fail_when_minutes_old(tmp_path):
    iso = (datetime.now(timezone.utc) - timedelta(minutes=5)).isoformat()
    db = _make_db_with_state(tmp_path, {"heartbeat_iso": iso})
    hc = HealthChecker(db=db, config=_config())
    out = hc.check_heartbeats()
    assert out[0].status == FAIL


def test_heartbeat_fail_when_missing(tmp_path):
    db = _make_db_with_state(tmp_path, {})
    hc = HealthChecker(db=db, config=_config())
    out = hc.check_heartbeats()
    assert out[0].status == FAIL


# ----------------------------------------------------------------------
# Halt flags
# ----------------------------------------------------------------------

def test_halts_pass_when_all_clear(tmp_path):
    db = _make_db_with_state(tmp_path, {})
    hc = HealthChecker(db=db, config=_config())
    out = hc.check_halt_flags()
    assert all(r.status == PASS for r in out)


def test_kill_switch_is_FAIL_severity(tmp_path):
    db = _make_db_with_state(tmp_path, {"mt5:halt_killed": "1"})
    hc = HealthChecker(db=db, config=_config())
    out = hc.check_halt_flags()
    killed = [r for r in out if "kill_switch" in r.name]
    assert killed and killed[0].status == FAIL


def test_paused_is_WARN_not_FAIL(tmp_path):
    """Operator-toggleable flags shouldn't FAIL the check."""
    db = _make_db_with_state(tmp_path, {"mt5:halt_paused": "1"})
    hc = HealthChecker(db=db, config=_config())
    out = hc.check_halt_flags()
    paused = [r for r in out if "paused" in r.name and "manual" not in r.name]
    assert paused and paused[0].status == WARN


# ----------------------------------------------------------------------
# Position reconciliation
# ----------------------------------------------------------------------

def _seed_btc_position(db, entry=77001.0, lots=0.15, sl=72684.43):
    blob = json.dumps({
        "entry_price": entry, "lots": lots, "sl_price": sl,
        "broker_ref": "1", "entry_time": datetime.now(timezone.utc).isoformat(),
        "entry_atr_price": 2631.29,
    })
    db.conn.execute(
        "INSERT OR REPLACE INTO state (key, value) VALUES (?, ?)",
        ("mt5_btc:btc_position", blob),
    )
    db.conn.commit()


def _make_mt5_with_position(symbol, lots, entry, sl=0.0):
    pos = SimpleNamespace(
        ticket=1, symbol=symbol, volume=lots, type=0,  # 0 = BUY
        price_open=entry, price_current=entry, profit=0.0,
        sl=sl, tp=0.0, magic=0, comment="",
    )
    m = MagicMock()
    m.positions_get.side_effect = lambda symbol=None: (pos,) if symbol == pos.symbol else ()
    return m


def test_position_reconcile_pass_when_matches(tmp_path):
    db = _make_db_with_state(tmp_path)
    _seed_btc_position(db, entry=77001.0, lots=0.15)
    mt5 = _make_mt5_with_position("BTCUSD.sim", 0.15, 77001.0, sl=72684.43)
    hc = HealthChecker(db=db, config=_config(), mt5_module=mt5)
    out = hc.check_positions()
    btc = [r for r in out if r.name.startswith("BTC reconcile")][0]
    assert btc.status == PASS


def test_position_reconcile_fail_on_orphan(tmp_path):
    """Broker holds a position that the DB doesn't know about."""
    db = _make_db_with_state(tmp_path)
    mt5 = _make_mt5_with_position("BTCUSD.sim", 0.15, 77001.0, sl=72684.43)
    hc = HealthChecker(db=db, config=_config(), mt5_module=mt5)
    out = hc.check_positions()
    btc = [r for r in out if r.name.startswith("BTC reconcile")][0]
    assert btc.status == FAIL
    assert "orphan" in btc.detail


def test_position_reconcile_fail_on_ghost(tmp_path):
    """DB has a position that the broker doesn't."""
    db = _make_db_with_state(tmp_path)
    _seed_btc_position(db, entry=77001.0, lots=0.15)
    mt5 = MagicMock()
    mt5.positions_get.return_value = ()  # broker is flat
    hc = HealthChecker(db=db, config=_config(), mt5_module=mt5)
    out = hc.check_positions()
    btc = [r for r in out if r.name.startswith("BTC reconcile")][0]
    assert btc.status == FAIL
    assert "ghost" in btc.detail


def test_position_reconcile_fail_on_price_drift(tmp_path):
    """DB and broker both have positions but entries differ > 25 bps."""
    db = _make_db_with_state(tmp_path)
    _seed_btc_position(db, entry=77947.0, lots=0.15)  # DB has pre-fix entry
    mt5 = _make_mt5_with_position("BTCUSD.sim", 0.15, 77001.0)  # broker = real fill
    hc = HealthChecker(db=db, config=_config(), mt5_module=mt5)
    out = hc.check_positions()
    btc = [r for r in out if r.name.startswith("BTC reconcile")][0]
    assert btc.status == FAIL
    assert "price drift" in btc.detail


# ----------------------------------------------------------------------
# Server-side stops
# ----------------------------------------------------------------------

def test_server_stops_fail_when_naked(tmp_path):
    db = _make_db_with_state(tmp_path)
    mt5 = _make_mt5_with_position("BTCUSD.sim", 0.15, 77001.0, sl=0.0)  # naked
    hc = HealthChecker(db=db, config=_config(), mt5_module=mt5)
    out = hc.check_server_stops()
    naked = [r for r in out if "SL" in r.name and r.status == FAIL]
    assert naked


def test_server_stops_pass_when_set(tmp_path):
    db = _make_db_with_state(tmp_path)
    mt5 = _make_mt5_with_position("BTCUSD.sim", 0.15, 77001.0, sl=72684.0)
    hc = HealthChecker(db=db, config=_config(), mt5_module=mt5)
    out = hc.check_server_stops()
    btc_sl = [r for r in out if "BTCUSD.sim" in r.name and r.status == PASS]
    assert btc_sl


# ----------------------------------------------------------------------
# FTMO floors
# ----------------------------------------------------------------------

def test_ftmo_floors_pass_with_margin(tmp_path):
    db = _make_db_with_state(
        tmp_path,
        {"mt5:ftmo_prev_day_close": "100000"},
    )
    mt5 = MagicMock()
    mt5.account_info.return_value = SimpleNamespace(equity=99500.0, login=1, server="x")
    hc = HealthChecker(db=db, config=_config(), mt5_module=mt5,
                       initial_balance=100000.0)
    out = hc.check_ftmo_floors()
    assert all(r.status == PASS for r in out), [r.detail for r in out]


def test_ftmo_floors_fail_when_too_close(tmp_path):
    """Equity 0.5% above daily floor -> FAIL."""
    db = _make_db_with_state(
        tmp_path,
        {"mt5:ftmo_prev_day_close": "100000"},
    )
    # Daily floor = 95000. Equity 95400 = 0.42% above. Margin < 1% triggers FAIL.
    mt5 = MagicMock()
    mt5.account_info.return_value = SimpleNamespace(equity=95400.0, login=1, server="x")
    hc = HealthChecker(db=db, config=_config(), mt5_module=mt5,
                       initial_balance=100000.0)
    out = hc.check_ftmo_floors()
    daily = [r for r in out if "Daily" in r.name][0]
    assert daily.status == FAIL


# ----------------------------------------------------------------------
# Bot activity (last_intent freshness)
# ----------------------------------------------------------------------

def test_bot_activity_pass_when_recent(tmp_path):
    fresh = (datetime.now(timezone.utc) - timedelta(minutes=10)).isoformat()
    intent = json.dumps({"ts": fresh, "direction": "long"})
    db = _make_db_with_state(tmp_path, {
        "mt5_btc:last_intent": intent,
        "mt5_forex:last_intent:GBPJPY.sim": intent,
        "mt5_forex:last_intent:USDJPY.sim": intent,
        "mt5_forex:last_intent:GBPUSD.sim": intent,
    })
    hc = HealthChecker(db=db, config=_config())
    out = hc.check_bot_activity()
    btc_or_fx = [r for r in out if "BTC" in r.name or "Forex" in r.name]
    assert all(r.status == PASS for r in btc_or_fx), [r.detail for r in btc_or_fx]


def test_bot_activity_fail_when_stale(tmp_path):
    """3 hours stale -> FAIL (>120 min threshold)."""
    stale = (datetime.now(timezone.utc) - timedelta(hours=3)).isoformat()
    intent = json.dumps({"ts": stale, "direction": "long"})
    db = _make_db_with_state(tmp_path, {
        "mt5_btc:last_intent": intent,
        "mt5_forex:last_intent:GBPJPY.sim": intent,
        "mt5_forex:last_intent:USDJPY.sim": intent,
        "mt5_forex:last_intent:GBPUSD.sim": intent,
    })
    hc = HealthChecker(db=db, config=_config())
    out = hc.check_bot_activity()
    btc = [r for r in out if "BTC" in r.name][0]
    assert btc.status == FAIL


# ----------------------------------------------------------------------
# Control bus stuck commands
# ----------------------------------------------------------------------

def test_control_bus_warn_on_stuck_executing(tmp_path):
    db = _make_db_with_state(tmp_path, control_rows=[("equity", "executing")])
    hc = HealthChecker(db=db, config=_config())
    out = hc.check_control_bus()
    assert out[0].status == WARN


def test_control_bus_pass_when_clean(tmp_path):
    db = _make_db_with_state(tmp_path, control_rows=[("equity", "completed")])
    hc = HealthChecker(db=db, config=_config())
    out = hc.check_control_bus()
    assert out[0].status == PASS


# ----------------------------------------------------------------------
# News calendar
# ----------------------------------------------------------------------

def test_news_calendar_fail_when_missing(tmp_path):
    db = _make_db_with_state(tmp_path)
    hc = HealthChecker(db=db, config=_config(), project_root=tmp_path)
    out = hc.check_news_calendar()
    assert out[0].status == FAIL


def _write_calendar_with_future_event(tmp_path, days_ahead: int) -> None:
    """Write a single high-impact event ``days_ahead`` days from today."""
    cal = tmp_path / "config" / "economic_calendar.json"
    cal.parent.mkdir(exist_ok=True)
    target = datetime.now() + timedelta(days=days_ahead)
    cal.write_text(json.dumps([
        {
            "date": target.strftime("%Y-%m-%d"),
            "time": "08:30",
            "impact": "high",
            "event": "FUTURE_EVENT",
        }
    ]))


def test_news_calendar_pass_when_content_runway_healthy(tmp_path):
    """Latest scheduled event >30 days ahead → calendar has healthy runway."""
    _write_calendar_with_future_event(tmp_path, days_ahead=45)
    db = _make_db_with_state(tmp_path)
    hc = HealthChecker(db=db, config=_config(), project_root=tmp_path)
    out = hc.check_news_calendar()
    assert out[0].status == PASS


def test_news_calendar_warn_when_runway_thin(tmp_path):
    """Latest event 7-30 days ahead → WARN (refresh soon)."""
    _write_calendar_with_future_event(tmp_path, days_ahead=20)
    db = _make_db_with_state(tmp_path)
    hc = HealthChecker(db=db, config=_config(), project_root=tmp_path)
    out = hc.check_news_calendar()
    assert out[0].status == WARN


def test_news_calendar_fail_when_runway_critically_short(tmp_path):
    """Latest event within 14 days → FAIL (refresh now)."""
    _write_calendar_with_future_event(tmp_path, days_ahead=7)
    db = _make_db_with_state(tmp_path)
    hc = HealthChecker(db=db, config=_config(), project_root=tmp_path)
    out = hc.check_news_calendar()
    assert out[0].status == FAIL


def test_news_calendar_fail_when_all_events_past(tmp_path):
    """All scheduled events are in the past — calendar has zero runway."""
    cal = tmp_path / "config" / "economic_calendar.json"
    cal.parent.mkdir()
    # Use today's date minus a year so all entries are unambiguously past
    past = (datetime.now() - timedelta(days=365)).strftime("%Y-%m-%d")
    cal.write_text(json.dumps([
        {"date": past, "time": "08:30", "impact": "high", "event": "OLD_NFP"},
    ]))
    db = _make_db_with_state(tmp_path)
    hc = HealthChecker(db=db, config=_config(), project_root=tmp_path)
    out = hc.check_news_calendar()
    assert out[0].status == FAIL


def test_news_calendar_fail_when_recently_edited_but_no_future_events(tmp_path):
    """A calendar edited today but containing zero future events MUST fail.

    This is the silent-pass mode the mtime-based check missed: operator
    touches the file (re-saved JSON without adding new entries), mtime is
    fresh, but no upcoming events exist."""
    cal = tmp_path / "config" / "economic_calendar.json"
    cal.parent.mkdir()
    past = (datetime.now() - timedelta(days=2)).strftime("%Y-%m-%d")
    cal.write_text(json.dumps([
        {"date": past, "time": "08:30", "impact": "high", "event": "PAST_CPI"},
    ]))
    db = _make_db_with_state(tmp_path)
    hc = HealthChecker(db=db, config=_config(), project_root=tmp_path)
    out = hc.check_news_calendar()
    assert out[0].status == FAIL


def test_news_calendar_fail_when_no_high_impact_events(tmp_path):
    """File loads but contains only medium/low-impact entries: still FAIL —
    we only block on high-impact, so 'no high-impact runway' = unsafe."""
    cal = tmp_path / "config" / "economic_calendar.json"
    cal.parent.mkdir()
    future = (datetime.now() + timedelta(days=45)).strftime("%Y-%m-%d")
    cal.write_text(json.dumps([
        {"date": future, "time": "10:00", "impact": "medium", "event": "Retail"},
    ]))
    db = _make_db_with_state(tmp_path)
    hc = HealthChecker(db=db, config=_config(), project_root=tmp_path)
    out = hc.check_news_calendar()
    assert out[0].status == FAIL


# ----------------------------------------------------------------------
# Recent-error log scan
# ----------------------------------------------------------------------

def test_log_scan_classifies_critical(tmp_path):
    log = tmp_path / "trading.log"
    now = datetime.now()
    log.write_text(
        f"{now.strftime('%Y-%m-%d %H:%M:%S')},123 ERROR Position 42 is naked — SL/TP attach failed\n"
    )
    db = _make_db_with_state(tmp_path)
    hc = HealthChecker(db=db, config=_config(), project_root=tmp_path)
    out = hc.check_recent_errors()
    eq = [r for r in out if "Equity" in r.name][0]
    assert eq.status == FAIL
    assert "critical=1" in eq.detail


def test_log_scan_ignores_known_noise(tmp_path):
    log = tmp_path / "trading.log"
    now = datetime.now()
    log.write_text(
        f"{now.strftime('%Y-%m-%d %H:%M:%S')},123 ERROR control_bus.claim_pending failed\n"
    )
    db = _make_db_with_state(tmp_path)
    hc = HealthChecker(db=db, config=_config(), project_root=tmp_path)
    out = hc.check_recent_errors()
    eq = [r for r in out if "Equity" in r.name][0]
    assert eq.status == PASS
    assert "ignored=1" in eq.detail


def test_log_scan_warns_on_unknown(tmp_path):
    log = tmp_path / "trading.log"
    now = datetime.now()
    log.write_text(
        f"{now.strftime('%Y-%m-%d %H:%M:%S')},123 ERROR Some unfamiliar error message\n"
    )
    db = _make_db_with_state(tmp_path)
    hc = HealthChecker(db=db, config=_config(), project_root=tmp_path)
    out = hc.check_recent_errors()
    eq = [r for r in out if "Equity" in r.name][0]
    assert eq.status == WARN


# ----------------------------------------------------------------------
# Summarisation + overall
# ----------------------------------------------------------------------

def test_summarize_counts():
    results = [
        CheckResult("a", PASS), CheckResult("b", WARN), CheckResult("c", FAIL),
        CheckResult("d", PASS),
    ]
    counts = summarize(results)
    assert counts == {PASS: 2, WARN: 1, FAIL: 1}


def test_overall_status_fail_dominant():
    results = [CheckResult("a", PASS), CheckResult("b", WARN), CheckResult("c", FAIL)]
    assert overall_status(results) == FAIL


def test_overall_status_warn_when_no_fail():
    results = [CheckResult("a", PASS), CheckResult("b", WARN)]
    assert overall_status(results) == WARN


def test_overall_status_pass_when_all_pass():
    results = [CheckResult("a", PASS), CheckResult("b", PASS)]
    assert overall_status(results) == PASS


# ----------------------------------------------------------------------
# Run-all integration: exception in one check doesn't abort
# ----------------------------------------------------------------------

def test_run_all_isolates_check_exceptions(tmp_path):
    db = _make_db_with_state(tmp_path)
    hc = HealthChecker(db=db, config=_config())
    # Force one check to raise; others should still return.
    hc.check_news_calendar = MagicMock(side_effect=RuntimeError("boom"))
    results = hc.run_all()
    assert len(results) > 0
    failed = [r for r in results if r.status == FAIL and "boom" in (r.detail or "")]
    assert failed, "expected an isolated FAIL for the raising check"
