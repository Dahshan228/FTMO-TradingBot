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


# ---------------------------------------------------------------------------
# Bug 4: Account Equity delta color is wrong when account is down
# ---------------------------------------------------------------------------


def _smoke_app(tmp_path, monkeypatch, *, account_equity: float | None = None):
    """Build an AppTest for the dashboard with an optional seeded equity."""
    import yaml
    from pathlib import Path
    from streamlit.testing.v1 import AppTest

    db_path = tmp_path / "smoke.db"
    db = Database(str(db_path))
    db.create_tables()
    if account_equity is not None:
        from datetime import datetime, timezone
        db.set_state("account_equity", str(float(account_equity)))
        db.set_state("account_equity_iso",
                     datetime.now(timezone.utc).isoformat())
    db.close()

    config = {
        "broker": {
            "provider": "mt5",
            "mt5": {
                "mode": "demo",
                "challenge_initial_balance": 200_000,
                "profit_target_pct": 0.10,
            },
        },
        "data": {"db_path": str(db_path)},
        "risk": {"combined_exposure_cap_pct": 0.75},
        "divergence_alert": {"enabled": False},
    }
    config_path = tmp_path / "settings.yaml"
    config_path.write_text(yaml.safe_dump(config))

    monkeypatch.setattr("sys.argv", ["dashboard.py", "--config", str(config_path),
                                     "--starting-equity", "200000"])
    monkeypatch.setenv("SPY_BOT_DASHBOARD_NO_REFRESH", "1")
    import src.broker.job_manager as _jm_module
    monkeypatch.setattr(_jm_module, "_find_bot_processes", lambda module: [])

    return AppTest.from_file(str(Path("src/broker/dashboard.py").resolve()),
                             default_timeout=30)


def test_account_equity_delta_is_red_when_account_is_down(tmp_path, monkeypatch):
    """When equity < initial, the Account Equity metric's delta must render
    in RED. Earlier code did ``delta_color='inverse'`` on a negative pct,
    which flipped negative-→-green and made a losing day look like a win.
    """
    at = _smoke_app(tmp_path, monkeypatch, account_equity=198_178.83)
    at.run()
    assert not at.exception, f"Dashboard raised: {at.exception}"

    eq_metric = next(m for m in at.metric if m.label == "Account Equity")
    # Streamlit MetricColor enum: 0=RED, 1=GREEN, 2=GRAY.
    assert eq_metric.color == 0, (
        f"Account Equity delta should be RED (color=0) when account is down; "
        f"got color={eq_metric.color} (1=GREEN, 2=GRAY)"
    )
    # Sanity: the displayed delta must be negative so the test isn't checking
    # color on a different number than the user sees.
    assert "-" in eq_metric.delta, (
        f"Expected negative delta on losing equity; got {eq_metric.delta!r}"
    )


def test_account_equity_delta_is_green_when_account_is_up(tmp_path, monkeypatch):
    """Positive equity change must show GREEN (no regression on the up side)."""
    at = _smoke_app(tmp_path, monkeypatch, account_equity=205_000.0)
    at.run()
    assert not at.exception, f"Dashboard raised: {at.exception}"

    eq_metric = next(m for m in at.metric if m.label == "Account Equity")
    assert eq_metric.color == 1, (
        f"Account Equity delta should be GREEN (color=1) when account is up; "
        f"got color={eq_metric.color}"
    )


# ---------------------------------------------------------------------------
# Bug 5: Daily/Overall floor labels are confusing ("X used" / "Y headroom"
# show the SAME info twice — they add to the FTMO limit)
# ---------------------------------------------------------------------------


def test_daily_floor_value_shows_headroom_not_used(tmp_path, monkeypatch):
    """Daily Floor metric must headline the HEADROOM (actionable distance to
    floor), not the "used" capacity. The earlier "0.87% used" + "4.13%
    headroom" double-display was redundant — both numbers add to the FTMO
    5% limit and the user couldn't tell which is the priority.
    """
    at = _smoke_app(tmp_path, monkeypatch, account_equity=198_178.83)
    at.run()
    assert not at.exception, f"Dashboard raised: {at.exception}"

    daily = next(m for m in at.metric if m.label == "Daily Floor")
    # Value should now describe headroom, not used capacity.
    assert "headroom" in daily.value.lower(), (
        f"Daily Floor value should describe headroom to floor, got {daily.value!r}"
    )
    assert "used" not in daily.value.lower(), (
        f"'used' framing dropped; got {daily.value!r}"
    )


def test_overall_floor_value_shows_headroom_not_used(tmp_path, monkeypatch):
    """Overall Floor mirrors Daily Floor — show headroom, drop 'used'."""
    at = _smoke_app(tmp_path, monkeypatch, account_equity=198_178.83)
    at.run()
    assert not at.exception, f"Dashboard raised: {at.exception}"

    overall = next(m for m in at.metric if m.label == "Overall Floor")
    assert "headroom" in overall.value.lower(), (
        f"Overall Floor value should describe headroom, got {overall.value!r}"
    )
    assert "used" not in overall.value.lower(), (
        f"'used' framing dropped; got {overall.value!r}"
    )


# ---------------------------------------------------------------------------
# Bug 6: FTMO headroom math uses equity-denominator (Method A) but the
# FTMO 5%/10% limits are defined RELATIVE TO BASELINE / INITIAL. The two
# don't agree when equity drifts from baseline — drawdown + headroom
# fails to sum to the FTMO limit.
# ---------------------------------------------------------------------------


def test_ftmo_daily_loss_headroom_uses_baseline_denominator():
    """`distance_to_daily_loss_pct` must use `daily_loss_baseline` as the
    denominator so that:
        drawdown_from_baseline + headroom = 5%   (FTMO limit, exactly)

    Before the fix, both numbers used `equity` as denominator and summed to
    slightly more than 5% — operator saw "4.13% headroom" but had actually
    drawn down 0.91%, not the 0.87% the dashboard implied.
    """
    from src.risk.ftmo_compliance import FTMOCompliance

    fc = FTMOCompliance(initial_balance=200_000.0, profit_target_pct=0.10)
    # Fresh phase: baseline == initial. Account down 0.911% from baseline.
    progress = fc.progress(equity=198_178.83)
    headroom_pct = progress["distance_to_daily_loss_pct"] * 100.0
    # Headroom from $190k floor relative to $200k baseline:
    # ($198,178.83 - $190,000) / $200,000 = 4.089%
    assert headroom_pct == pytest.approx(4.089, abs=0.01), (
        f"Expected ~4.089% headroom (FTMO-baseline denominator), got "
        f"{headroom_pct:.3f}%"
    )
    # And drawdown + headroom must add to 5.0% (the FTMO daily limit).
    drawdown_pct = (200_000.0 - 198_178.83) / 200_000.0 * 100.0
    assert drawdown_pct + headroom_pct == pytest.approx(5.0, abs=0.001), (
        f"drawdown ({drawdown_pct:.4f}) + headroom ({headroom_pct:.4f}) "
        f"should sum to FTMO 5% limit"
    )


def test_ftmo_overall_loss_headroom_uses_initial_denominator():
    """`distance_to_overall_loss_pct` uses `initial_balance` as denominator
    so drawdown + headroom = 10% (the FTMO overall limit)."""
    from src.risk.ftmo_compliance import FTMOCompliance

    fc = FTMOCompliance(initial_balance=200_000.0, profit_target_pct=0.10)
    progress = fc.progress(equity=198_178.83)
    headroom_pct = progress["distance_to_overall_loss_pct"] * 100.0
    # ($198,178.83 - $180,000) / $200,000 = 9.089%
    assert headroom_pct == pytest.approx(9.089, abs=0.01), (
        f"Expected ~9.089% overall headroom, got {headroom_pct:.3f}%"
    )
    drawdown_pct = (200_000.0 - 198_178.83) / 200_000.0 * 100.0
    assert drawdown_pct + headroom_pct == pytest.approx(10.0, abs=0.001)


# ---------------------------------------------------------------------------
# Bug 7: Maintenance Jobs panel always shows empty caption
# system_status() never returns a "jobs" key, so _render_maintenance_jobs's
# `sys.get("jobs") or {}` is always {}. The panel must read from
# JobManager.list_recent() instead.
# ---------------------------------------------------------------------------


def test_maintenance_jobs_panel_uses_job_manager(tmp_path, monkeypatch):
    """`_render_maintenance_jobs` must surface rows from JobManager.list_recent,
    not the non-existent ``system_status(db).get('jobs')`` key.
    """
    import yaml
    from pathlib import Path
    from streamlit.testing.v1 import AppTest

    db_path = tmp_path / "smoke.db"
    db = Database(str(db_path))
    db.create_tables()
    # JobManager creates the `jobs` table lazily on __post_init__.
    from src.broker.job_manager import JobManager
    JobManager(db=db)
    # Seed a completed job row directly so JobManager.list_recent has data
    # without spawning an actual subprocess.
    db.conn.execute(
        "INSERT INTO jobs (name, pid, status, started_at, ended_at, exit_code, "
        "log_path, sentinel_path, args_json) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        ("retrain_model", 1234, "completed",
         "2026-05-18T12:00:00+00:00", "2026-05-18T12:05:00+00:00",
         0, "logs/jobs/retrain_1.log", "logs/sentinels/retrain_1.exit", "{}"),
    )
    db.conn.commit()
    db.close()

    config = {
        "broker": {"provider": "mt5", "mt5": {"mode": "demo",
                   "challenge_initial_balance": 200_000}},
        "data": {"db_path": str(db_path)},
        "risk": {"combined_exposure_cap_pct": 0.75},
        "divergence_alert": {"enabled": False},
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

    # AppTest's dataframe inspection: at.dataframe[*].value is a DataFrame
    rendered_tables = [df.value for df in getattr(at, "dataframe", [])
                       if hasattr(df, "value")]
    # Find a table that has the retrain_model job in it
    found = any(
        "retrain_model" in str(t.to_string()) if hasattr(t, "to_string") else False
        for t in rendered_tables
    )
    assert found, (
        "Maintenance Jobs panel did not surface the seeded retrain_model row; "
        "panel is probably still wired to the non-existent system_status['jobs'] key."
    )


# ---------------------------------------------------------------------------
# Bug 8: BTC and Forex bots reject pause/resume commands as "unknown command"
# ---------------------------------------------------------------------------


def test_btc_runner_handles_pause_command(tmp_path):
    """BTC bot must accept pause/resume commands so the dashboard's broadcast
    doesn't fail on 2 of 3 bots."""
    from src.strategies.btc_runner import BTCTrendRunner

    handlers = BTCTrendRunner._handle_control_command.__doc__  # smoke
    # Inspect the handler dict by introspecting source — simplest cross-check.
    import inspect
    src = inspect.getsource(BTCTrendRunner._handle_control_command)
    assert '"pause"' in src, "BTC runner missing 'pause' command handler"
    assert '"resume"' in src, "BTC runner missing 'resume' command handler"


def test_forex_runner_handles_pause_command():
    """Forex bot must accept pause/resume commands."""
    from src.strategies.forex_runner import ForexTrendRunner

    import inspect
    src = inspect.getsource(ForexTrendRunner._handle_control_command)
    assert '"pause"' in src, "Forex runner missing 'pause' command handler"
    assert '"resume"' in src, "Forex runner missing 'resume' command handler"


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
