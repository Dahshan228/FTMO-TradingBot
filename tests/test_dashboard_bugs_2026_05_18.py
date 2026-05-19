from __future__ import annotations

"""Regression tests for dashboard bugs found 2026-05-18.

Three classes of bug found during the migration-readiness audit:

  1. Divergence panel: dashboard called `evaluate(db.path, ...)` but
     Database has no `path` attribute — it's `db_path`. The try/except
     swallowed the AttributeError so the panel silently degraded to a
     "Divergence evaluation failed: 'Database' object has no attribute
     'path'" warning. Operator never saw the 5-rule table.

  2. Open Positions table: dashboard read keys that don't match what
     the bots persist:
       Equity:  `stop_loss_price` / `take_profit_price`  (actual: `stop_loss` / `take_profit`)
       BTC:     `size` / `stop_price`                    (actual: `lots`  / `sl_price`)
       Forex:   `size` / `stop_price`                    (actual: `lots`  / `sl_price`)
     Result: Size shows 0 and Stop column shows blank in the diagnostic
     panel.

  3. Recent Commands table: recent_commands() omitted the `target`
     column from its SELECT. A broadcast to 3 bots produced 3 rows
     indistinguishable from each other — operator couldn't tell which
     bot's command failed.
"""

import json
from datetime import datetime, timezone

import pytest

from src.broker.dashboard_data import (
    build_open_positions_rows,
    recent_commands,
)
from src.data.database import Database


@pytest.fixture
def db(tmp_path):
    d = Database(str(tmp_path / "test.db"))
    d.create_tables()
    return d


# ---------------------------------------------------------------------------
# Bug 1: divergence panel uses wrong attribute name on Database
# ---------------------------------------------------------------------------


def test_divergence_panel_uses_db_db_path(tmp_path, monkeypatch):
    """`_render_divergence` must read `db.db_path`, not `db.path`.

    Regression for AttributeError that silently surfaced as a yellow
    "Divergence evaluation failed" warning, hiding the entire 5-rule
    divergence table from the operator.
    """
    import yaml
    from pathlib import Path
    from streamlit.testing.v1 import AppTest

    db_path = tmp_path / "smoke.db"
    db = Database(str(db_path))
    db.create_tables()
    db.close()

    config = {
        "broker": {"provider": "mt5", "mt5": {"mode": "demo", "challenge_initial_balance": 200_000}},
        "data": {"db_path": str(db_path)},
        "divergence_alert": {
            "enabled": True,
            "initial_equity": 200_000,
            "expected_yearly": {"equity": 6249.0, "btc": 6510.0, "forex": 326.0},
            "thresholds": {
                "pnl_pace_min_pct": 50.0, "slippage_max_multiplier": 2.0,
                "swap_max_divergence_pct": 25.0,
                "trade_freq_min_pct": 50.0, "trade_freq_max_pct": 200.0,
                "floor_proximity_pp": 1.0,
            },
        },
    }
    config_path = tmp_path / "settings.yaml"
    config_path.write_text(yaml.safe_dump(config))

    monkeypatch.setattr("sys.argv", ["dashboard.py", "--config", str(config_path)])
    monkeypatch.setenv("SPY_BOT_DASHBOARD_NO_REFRESH", "1")
    import src.broker.job_manager as _jm_module
    monkeypatch.setattr(_jm_module, "_find_bot_processes", lambda module: [])

    at = AppTest.from_file(str(Path("src/broker/dashboard.py").resolve()),
                           default_timeout=30)
    at.run()
    assert not at.exception, f"Dashboard raised: {at.exception}"

    # The bug surfaces as a warning element with text "Divergence evaluation
    # failed: 'Database' object has no attribute 'path'". If the bug is
    # fixed, no such warning is emitted (panel either renders findings or
    # the empty-state caption).
    warnings_text = " | ".join(getattr(w, "value", "") or ""
                               for w in getattr(at, "warning", []))
    assert "Divergence evaluation failed" not in warnings_text, (
        f"Divergence panel hit the silent-fail path: {warnings_text!r}"
    )


# ---------------------------------------------------------------------------
# Bug 2: Open Positions table — key name mismatches
# ---------------------------------------------------------------------------


def test_open_positions_btc_row_uses_lots_and_sl_price(db):
    """BTC row must surface `lots` (broker quantity) and `sl_price`,
    matching what BTCTrendRunner._persist_position actually writes."""
    db.set_state("mt5_btc:btc_position", json.dumps({
        "entry_price": 95_000.0,
        "entry_atr_price": 1500.0,
        "lots": 0.20,
        "broker_ref": 12345,
        "entry_time": "2026-05-12T12:00:00+00:00",
        "sl_price": 92_750.0,
    }))

    rows = build_open_positions_rows(db)
    btc_row = next((r for r in rows if r["Bot"] == "BTC"), None)
    assert btc_row is not None, f"BTC row missing from {rows}"
    assert btc_row["Size"] == pytest.approx(0.20), (
        f"BTC Size should reflect persisted lots=0.20, got {btc_row['Size']!r}"
    )
    assert btc_row["Stop"] == pytest.approx(92_750.0), (
        f"BTC Stop should reflect persisted sl_price=92750, got {btc_row['Stop']!r}"
    )
    assert btc_row["Entry"] == pytest.approx(95_000.0)


def test_open_positions_forex_row_uses_lots_and_sl_price(db):
    """Forex row must surface `lots` and `sl_price`, matching what
    ForexTrendRunner._persist_position writes per pair."""
    db.set_state("mt5_forex:position:GBPJPY.sim", json.dumps({
        "entry_price": 213.45,
        "entry_atr_price": 1.20,
        "atr_stop_mult": 2.0,
        "lots": 0.50,
        "size_pct": 0.10,
        "broker_ref": 67890,
        "entry_time": "2026-05-12T12:30:00+00:00",
        "sl_price": 211.05,
    }))

    rows = build_open_positions_rows(db)
    fx_row = next((r for r in rows if r["Symbol"] == "GBPJPY"), None)
    assert fx_row is not None, f"Forex row for GBPJPY missing from {rows}"
    assert fx_row["Size"] == pytest.approx(0.50), (
        f"Forex Size should reflect persisted lots=0.50, got {fx_row['Size']!r}"
    )
    assert fx_row["Stop"] == pytest.approx(211.05), (
        f"Forex Stop should reflect persisted sl_price=211.05, got {fx_row['Stop']!r}"
    )
    assert fx_row["Entry"] == pytest.approx(213.45)


def test_open_positions_equity_row_uses_stop_loss_take_profit(db):
    """Equity row must surface stop_loss / take_profit values, not the
    earlier-broken stop_loss_price / take_profit_price key reads which
    always returned None.

    The equity bot writes to the SQL ``positions`` table via StateManager.
    open_position_summary maps sl_price -> 'stop_loss' and tp_price ->
    'take_profit'; dashboard.py was reading the wrong key names.
    """
    with db.get_connection() as conn:
        conn.execute(
            "INSERT INTO positions "
            "(provider, side, entry_price, entry_time, entry_bar, size, "
            "sl_price, tp_price, atr) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            ("mt5", "long", 5800.0, datetime.now(timezone.utc).isoformat(),
             0, 0.15, 5790.0, 5830.0, 10.0),
        )
        conn.commit()

    rows = build_open_positions_rows(db)
    eq_row = next((r for r in rows if r["Bot"] == "Equity"), None)
    assert eq_row is not None, f"Equity row missing from {rows}"
    assert eq_row["Entry"] == pytest.approx(5800.0)
    assert eq_row["Stop"] == pytest.approx(5790.0), (
        f"Equity Stop should be 5790.0, got {eq_row['Stop']!r} — "
        "regressed key name from 'stop_loss' to something else"
    )
    assert eq_row["Take Profit"] == pytest.approx(5830.0), (
        f"Equity Take Profit should be 5830.0, got {eq_row['Take Profit']!r}"
    )


def test_open_positions_empty_when_no_positions(db):
    """Fresh DB: helper returns an empty list (not None)."""
    rows = build_open_positions_rows(db)
    assert rows == []


# ---------------------------------------------------------------------------
# Bug 3: command history missing target column
# ---------------------------------------------------------------------------


def test_recent_commands_includes_target_column(db):
    """`recent_commands` must select the `target` column so the operator
    can tell which bot a broadcast command landed on. Without this, a
    Kill Switch broadcast looks like 3 identical rows.
    """
    from src.broker.control_bus import ControlBus

    bus = ControlBus(db)
    bus.submit("pause", target="equity")
    bus.submit("pause", target="btc")
    bus.submit("pause", target="forex")

    df = recent_commands(db, limit=10)
    assert "target" in df.columns, (
        f"recent_commands DataFrame missing 'target' column. Got: {list(df.columns)}"
    )
    # Each target should appear once in our 3 submissions.
    targets = set(df["target"].tolist())
    assert {"equity", "btc", "forex"}.issubset(targets), (
        f"Expected equity/btc/forex targets, got {targets}"
    )
