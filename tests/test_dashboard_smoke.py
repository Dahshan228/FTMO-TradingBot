from __future__ import annotations

"""Smoke tests for the Mission Control dashboard.

Single-page layout (no Basic/Advanced split). Asserts that the operator-
facing labels render against a populated test DB without exceptions.
"""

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
    """Bootstrap a temp DB + config and return an AppTest harness.

    ``seed=True`` populates the DB with one closed trade, an open position,
    and signal/exec events. ``seed=False`` leaves it blank to verify the
    first-launch bootstrap path.
    """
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
    # Streamlit normally passes ``--`` to separate its own args from the
    # script's, but argparse treats ``--`` as the positional separator (it
    # silently stops processing options after seeing it). Drop the separator
    # in tests so ``--config`` actually reaches the dashboard's parser.
    monkeypatch.setattr("sys.argv", ["dashboard.py", "--config", str(config_path)])
    monkeypatch.setenv("SPY_BOT_DASHBOARD_NO_REFRESH", "1")
    # Isolate from host process table — adopt_running_supervisors() scans the
    # OS for python -m scripts.run_forever cmdlines and would adopt any live
    # PID into the test's fresh DB, flipping sup_running=True non-deterministically.
    import src.broker.job_manager as _jm_module
    monkeypatch.setattr(_jm_module, "_find_bot_processes", lambda module: [])
    return AppTest.from_file(str(Path("src/broker/dashboard.py").resolve()),
                             default_timeout=30)


def _all_text(at) -> str:
    """Concatenate visible text across render primitives."""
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
    for cap in getattr(at, "caption", []):
        v = getattr(cap, "value", None)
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
    for t in getattr(at, "title", []):
        v = getattr(t, "value", None)
        if v:
            parts.append(str(v))
    for met in getattr(at, "metric", []):
        v = getattr(met, "label", None)
        if v:
            parts.append(str(v))
    return " | ".join(parts)


def test_dashboard_renders_without_exceptions(tmp_path, monkeypatch):
    """Mission Control single-page view: header, KPI hero, 3 bot cards,
    action row, diagnostics expander. All rendered in one pass."""
    at = _make_app(tmp_path, monkeypatch, seed=True)
    at.run()

    assert not at.exception, f"Dashboard raised: {at.exception}"
    text = _all_text(at)
    # Header + page title
    assert "Mission Control" in text
    # KPI hero metrics
    assert "Account Equity" in text
    assert "Open Exposure" in text
    assert "Daily Floor" in text
    assert "Overall Floor" in text
    # 3 bot cards always rendered
    assert "Equity Bot" in text
    assert "BTC Bot" in text
    assert "Forex Bot" in text
    # Action row
    assert "Close Position" in text
    assert "KILL SWITCH" in text
    # Start OR Stop Bot must be present (depends on supervisor state — fresh DB
    # has no PID so Start is shown; running supervisors would show Stop).
    assert "Start Bot" in text or "Stop Bot" in text


def test_dashboard_diagnostics_expander_includes_all_sections(tmp_path, monkeypatch):
    """The collapsible Diagnostics expander labels include every drill-down
    section so the operator can find everything without searching."""
    at = _make_app(tmp_path, monkeypatch, seed=True)
    at.run()

    assert not at.exception
    text = _all_text(at)
    # Diagnostics expander label
    assert "Diagnostics" in text
    # Sections inside the diagnostics expander (markdown subheaders also
    # render even when expander is collapsed under AppTest).
    assert "Live-vs-Backtest Divergence" in text
    assert "Open Position" in text
    assert "Recent Trades" in text
    assert "Maintenance Jobs" in text
    assert "Per-Bot Controls" in text
    assert "Log Tail" in text


def test_dashboard_maintenance_panel_renders(tmp_path, monkeypatch):
    """The Maintenance Status panel must surface inactivity / model-age /
    runway cards so the operator sees the same state the Discord alerts
    are reacting to."""
    at = _make_app(tmp_path, monkeypatch, seed=True)
    at.run()

    assert not at.exception, f"Dashboard raised: {at.exception}"
    text = _all_text(at)
    assert "Maintenance Status" in text
    assert "FTMO Inactivity" in text
    assert "Production model age" in text
    assert "Calendar runway" in text


def test_dashboard_inactivity_card_shows_urgent_at_29_days(tmp_path, monkeypatch):
    """A 29-day-old last trade with no open positions surfaces URGENT badge."""
    from datetime import datetime as _dt, timedelta as _td, timezone as _tz
    at = _make_app(tmp_path, monkeypatch, seed=True)
    # Seed an old close_time directly into closed_trades
    db = Database(str(tmp_path / "smoke.db"))
    old = (_dt.now(_tz.utc) - _td(days=29)).isoformat()
    db.conn.execute(
        "INSERT INTO closed_trades (position_id, symbol, side, open_time, "
        "close_time, open_price, close_price, volume, profit, commission, "
        "swap, net_pnl, captured_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (5555, "BTCUSD.sim", "long", old, old, 70000, 70100, 0.1, 10.0, -1.0, 0.0, 9.0, old),
    )
    # Also remove the seeded fresh trade so the MAX query finds the old one
    db.conn.execute("DELETE FROM closed_trades WHERE position_id != 5555")
    db.close()

    at.run()
    assert not at.exception
    text = _all_text(at)
    assert "URGENT" in text
    assert "29 days idle" in text or "29 day" in text


def test_dashboard_divergence_panel_renders_without_exception(tmp_path, monkeypatch):
    """The new divergence panel calls into divergence_monitor.evaluate which
    queries the DB. Must render without exception on a freshly-seeded DB
    even when there's not enough data to produce real findings.
    """
    at = _make_app(tmp_path, monkeypatch, seed=True)
    at.run()

    assert not at.exception, f"Dashboard raised: {at.exception}"
    text = _all_text(at)
    # The panel renders its header; payload may be the empty-state caption.
    assert "Live-vs-Backtest Divergence" in text


def test_dashboard_creates_db_when_missing(tmp_path, monkeypatch):
    """Dashboard is the primary entry point now — must bootstrap a fresh DB
    on first launch. With no supervisor PID, the Start Bot button is shown."""
    at = _make_app(tmp_path, monkeypatch, seed=False)
    at.run()

    assert not at.exception, f"Dashboard raised: {at.exception}"
    errors = [err.value for err in at.error]
    assert not any("Database not found" in e for e in errors), (
        f"Unexpected DB-missing error surfaced: {errors}"
    )
    assert (tmp_path / "smoke.db").exists(), "Dashboard did not create the DB"
    text = _all_text(at)
    assert "Start Bot" in text


def test_dashboard_isolated_from_external_supervisor_processes(
    tmp_path, monkeypatch
):
    """Test isolation guard. ``adopt_running_supervisors()`` would otherwise
    pick up real bot supervisors running on the developer's host and flip
    sup_running=True in the test's fresh DB, rendering Stop instead of Start.
    ``_make_app`` MUST default-mock ``_find_bot_processes`` to return [].
    """
    import src.broker.job_manager as jm_module

    def fake_find(module: str) -> list[int]:
        if module == "scripts.run_forever":
            return [os.getpid()]
        return []
    monkeypatch.setattr(jm_module, "_find_bot_processes", fake_find)

    at = _make_app(tmp_path, monkeypatch, seed=False)
    at.run()

    assert not at.exception, f"Dashboard raised: {at.exception}"
    text = _all_text(at)
    assert "Start Bot" in text, (
        "_make_app did not isolate the test from external supervisor "
        "processes — adopt_running_supervisors picked up a host PID and "
        "the action row rendered the wrong primary button."
    )


def test_equity_bot_card_renders_intent(tmp_path, monkeypatch):
    """Equity Bot card surfaces the bot's last intent reason."""
    import json as _json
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
    assert not at.exception, f"Dashboard raised: {at.exception}"
    text = _all_text(at)
    assert "Equity Bot" in text
    assert "below threshold" in text
    assert "Equity:" in text  # bot card label prefix


def test_btc_bot_card_renders_intent(tmp_path, monkeypatch):
    """BTC Bot card surfaces intent reason. Provider doesn't matter — the
    BTC card is always rendered, falls back to 'no intent' when empty."""
    import json as _json
    at = _make_app(tmp_path, monkeypatch, seed=True)
    db_path = tmp_path / "smoke.db"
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
    assert not at.exception, f"Dashboard raised: {at.exception}"
    text = _all_text(at)
    assert "BTC Bot" in text
    assert "waiting for golden cross" in text
    assert "BTC:" in text  # bot card label prefix


def test_forex_bot_card_renders_per_pair_lines(tmp_path, monkeypatch):
    """Forex Bot card lists each configured pair with its intent state."""
    import json as _json
    import yaml as _yaml
    at = _make_app(tmp_path, monkeypatch, seed=True)

    # Configure forex pairs in the settings.yaml the dashboard reads.
    settings_path = tmp_path / "settings.yaml"
    cfg = _yaml.safe_load(settings_path.read_text())
    cfg["broker"]["forex"] = {
        "pairs": [
            {"symbol": "GBPJPY", "fast_ma_window": 5, "slow_ma_window": 20},
            {"symbol": "USDJPY", "fast_ma_window": 5, "slow_ma_window": 20},
            {"symbol": "CHFJPY", "fast_ma_window": 10, "slow_ma_window": 30},
        ],
    }
    settings_path.write_text(_yaml.safe_dump(cfg))

    db = Database(str(tmp_path / "smoke.db"))
    for sym, reason in [
        ("GBPJPY", "Trend down -- fast MA 188.4 below slow MA 190.1"),
        ("USDJPY", "Trend up -- fast MA 154.2 above slow MA 153.0"),
        ("CHFJPY", "No crossover -- fast MA 1.2645, slow MA 1.2640"),
    ]:
        db.set_state(f"mt5_forex:last_intent:{sym}", _json.dumps({
            "direction": "flat", "reason": reason,
            "key_metric": None, "threshold": None,
            "next_check_utc": "00:20", "ts": "2026-04-26T14:00:00+00:00",
        }))
    db.close()

    at.run()
    assert not at.exception, f"Dashboard raised: {at.exception}"
    text = _all_text(at)
    assert "Forex Bot" in text
    assert "GBPJPY" in text
    assert "USDJPY" in text
    assert "CHFJPY" in text


def test_open_exposure_metric_renders_value_not_dash(tmp_path, monkeypatch):
    """Open Exposure replaces 'Today's P&L'. On a fresh DB with no open
    positions, exposure is 0.0% and the metric must render that value
    (not the '—' corrupted-state fallback)."""
    at = _make_app(tmp_path, monkeypatch, seed=False)
    at.run()
    assert not at.exception, f"Dashboard raised: {at.exception}"

    metrics = {m.label: m.value for m in at.metric}
    assert "Open Exposure" in metrics, "Open Exposure metric not rendered"
    # Fresh DB has no positions across any provider -> exposure = 0.0%.
    assert metrics["Open Exposure"] == "0.0%", (
        f"Expected 0.0% on a fresh DB, got {metrics['Open Exposure']!r}"
    )


def test_ftmo_floor_metrics_render_real_values(tmp_path, monkeypatch):
    """Daily Floor and Overall Floor metrics must surface the headroom
    percentage from FTMOCompliance.progress(), not the '—' fallback.

    Regression for a prior key-name mismatch: the dashboard was reading
    ``daily_loss_distance_pct`` / ``overall_loss_distance_pct`` but the
    source-of-truth keys in ``FTMOCompliance.progress()`` are
    ``distance_to_daily_loss_pct`` / ``distance_to_overall_loss_pct``.
    Both ``.get()`` calls always returned None, so the floors were
    permanently stuck on '—' regardless of equity state.
    """
    at = _make_app(tmp_path, monkeypatch, seed=False)
    at.run()
    assert not at.exception, f"Dashboard raised: {at.exception}"

    floors = {m.label: m.value for m in at.metric
              if m.label in ("Daily Floor", "Overall Floor")}
    assert "Daily Floor" in floors, "Daily Floor metric not rendered"
    assert "Overall Floor" in floors, "Overall Floor metric not rendered"
    assert floors["Daily Floor"] != "—", (
        f"Daily Floor stuck on em-dash fallback — key-name bug regressed. "
        f"Got value={floors['Daily Floor']!r}"
    )
    assert floors["Overall Floor"] != "—", (
        f"Overall Floor stuck on em-dash fallback — key-name bug regressed. "
        f"Got value={floors['Overall Floor']!r}"
    )
    assert "%" in floors["Daily Floor"]
    assert "%" in floors["Overall Floor"]


def test_profit_target_metric_renders_real_value(tmp_path, monkeypatch):
    """Progress to Target tile must render a real percentage from
    FTMOCompliance.progress()['profit_to_target_pct'], not the em-dash
    fallback. Mirrors the FTMO floor tile contract.
    """
    at = _make_app(tmp_path, monkeypatch, seed=False)
    at.run()
    assert not at.exception, f"Dashboard raised: {at.exception}"

    tile = {m.label: m.value for m in at.metric
            if m.label == "Profit Target"}
    assert "Profit Target" in tile, "Profit Target metric not rendered"
    assert tile["Profit Target"] != "—", (
        f"Profit Target stuck on em-dash fallback. Got {tile['Profit Target']!r}"
    )
    assert "%" in tile["Profit Target"]


def test_forex_pair_lines_show_ma_values_and_gap(tmp_path, monkeypatch):
    """FLAT pairs render fast/slow MA values and percent gap to crossover.

    Real intents persisted by `_persist_last_intent` always carry
    `key_metric.value` (fast MA) and `threshold.value` (slow MA). The card
    surfaces those numbers and the percent gap so the operator can see at a
    glance how close each pair is to crossing.
    """
    import json as _json
    import yaml as _yaml
    at = _make_app(tmp_path, monkeypatch, seed=True)

    settings_path = tmp_path / "settings.yaml"
    cfg = _yaml.safe_load(settings_path.read_text())
    cfg["broker"]["forex"] = {
        "pairs": [
            {"symbol": "GBPJPY", "fast_ma_window": 5, "slow_ma_window": 20},
            {"symbol": "USDJPY", "fast_ma_window": 5, "slow_ma_window": 20},
        ],
    }
    settings_path.write_text(_yaml.safe_dump(cfg))

    db = Database(str(tmp_path / "smoke.db"))
    # GBPJPY: clearly below crossover.  USDJPY: above crossover (long-eligible
    # but no position open) — exercises the FLAT+positive-gap branch.
    db.set_state("mt5_forex:last_intent:GBPJPY", _json.dumps({
        "direction": "flat",
        "reason": "GBPJPY: fast MA 213.071 vs slow MA 214.032 -- no crossover",
        "key_metric": {"name": "fast_ma", "value": 213.071, "fmt": "price"},
        "threshold": {"name": "slow_ma", "value": 214.032, "fmt": "price"},
        "next_check_utc": "00:20", "ts": "2026-05-14T00:20:00+00:00",
    }))
    db.set_state("mt5_forex:last_intent:USDJPY", _json.dumps({
        "direction": "long",
        "reason": "Golden cross USDJPY -- fast above slow",
        "key_metric": {"name": "fast_ma", "value": 158.40, "fmt": "price"},
        "threshold": {"name": "slow_ma", "value": 157.95, "fmt": "price"},
        "next_check_utc": "00:20", "ts": "2026-05-14T00:20:00+00:00",
    }))
    db.close()

    at.run()
    assert not at.exception, f"Dashboard raised: {at.exception}"
    text = _all_text(at)
    # GBPJPY: fast 213.071, slow 214.032, gap = -0.449%
    assert "213.071" in text
    assert "214.032" in text
    assert "-0.45%" in text
    # USDJPY: fast 158.400, slow 157.950, gap = +0.285%
    assert "158.400" in text
    assert "157.950" in text
    assert "+0.28%" in text
