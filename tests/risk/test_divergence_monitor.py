from __future__ import annotations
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
    # Seed: 2 closed BTC trades, total $100. Expected 30d pace at $6510/yr
    # is $535. R1 should fire WARN.
    for i, day in enumerate(["2026-04-20", "2026-05-01"]):
        conn.execute(
            "INSERT INTO closed_trades VALUES (?, 'BTCUSD.sim', 'long', "
            "?, ?, 60000, 60500, 0.15, 50.0, 0.0, 0.0, 50.0, ?)",
            (1000 + i, day, day, day),
        )
    conn.execute(
        "INSERT INTO daily_snapshots VALUES "
        "('2026-05-14', 'mt5', 199000, 199100, 0, 0, NULL, 100, 1, '2026-05-14')"
    )
    conn.commit()
    conn.close()


def _cfg():
    from src.risk.divergence_monitor import DivergenceConfig
    return DivergenceConfig(
        as_of="2026-05-15",
        expected_yearly={"equity": 6249.0, "btc": 6510.0, "forex": 326.0},
        thresholds={
            "pnl_pace_min_pct": 50.0, "slippage_max_multiplier": 2.0,
            "swap_max_divergence_pct": 25.0,
            "trade_freq_min_pct": 50.0, "trade_freq_max_pct": 200.0,
            "floor_proximity_pp": 1.0,
        },
        initial_equity=200_000.0,
    )


def test_evaluate_returns_findings_per_rule(tmp_path):
    from src.risk.divergence_monitor import DivergenceFinding, evaluate
    db_path = tmp_path / "t.db"
    _seed_db(db_path)
    findings = evaluate(str(db_path), _cfg(), mt5_mod=None)
    assert isinstance(findings, list)
    assert all(isinstance(f, DivergenceFinding) for f in findings)
    rules = {f.rule for f in findings}
    assert {"R1", "R4", "R5"}.issubset(rules)


def test_evaluate_flags_pnl_underperformance(tmp_path):
    from src.risk.divergence_monitor import evaluate
    db_path = tmp_path / "t.db"
    _seed_db(db_path)
    findings = evaluate(str(db_path), _cfg(), mt5_mod=None)
    btc_r1 = [f for f in findings if f.rule == "R1" and f.bot == "btc"]
    assert btc_r1, "expected an R1 finding for btc"
    assert btc_r1[0].severity in ("warn", "alert")
    assert btc_r1[0].observed < btc_r1[0].expected


def test_evaluate_floor_proximity_fires_when_close(tmp_path):
    from src.risk.divergence_monitor import evaluate
    db_path = tmp_path / "t.db"
    _seed_db(db_path)
    # Add a low-equity snapshot inside the 30-day window
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        "INSERT INTO daily_snapshots VALUES "
        "('2026-05-10', 'mt5', 191000, 191000, 0, 0, NULL, 0, 0, '2026-05-10')"
    )
    conn.commit()
    conn.close()
    findings = evaluate(str(db_path), _cfg(), mt5_mod=None)
    r5 = [f for f in findings if f.rule == "R5"]
    assert r5
    # 4.5% DD ($191K from $200K base) = 0.5pp from 5% floor
    assert r5[0].severity in ("warn", "alert")


def test_evaluate_includes_same_day_close_with_iso_timestamp(tmp_path):
    """close_time is full ISO ('2026-05-15T16:30:08+00:00'); as_of is the
    bare date '2026-05-15'. R1 and R4 must still count that trade."""
    from src.risk.divergence_monitor import evaluate
    db_path = tmp_path / "t.db"
    _seed_db(db_path)
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        "INSERT INTO closed_trades VALUES (?, 'US500.sim', 'long', "
        "'2026-05-12T09:30:00+00:00', '2026-05-15T16:30:08+00:00', "
        "7400, 7410, 6.3, 63.0, 0.0, 0.0, 63.0, '2026-05-15')",
        (7777,),
    )
    conn.commit()
    conn.close()
    findings = evaluate(str(db_path), _cfg(), mt5_mod=None)
    eq_r1 = [f for f in findings if f.rule == "R1" and f.bot == "equity"]
    eq_r4 = [f for f in findings if f.rule == "R4" and f.bot == "equity"]
    assert eq_r1, "expected R1 for equity"
    assert eq_r1[0].observed == pytest.approx(63.0), (
        f"same-day equity close should be counted; got {eq_r1[0].observed}"
    )
    assert eq_r4, "expected R4 for equity"
    assert eq_r4[0].observed == pytest.approx(1.0)


def test_evaluate_swap_drift_when_btc_trade_seeded(tmp_path):
    from src.risk.divergence_monitor import evaluate
    db_path = tmp_path / "t.db"
    _seed_db(db_path)
    # Insert a BTC trade with anomalously high swap
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        "INSERT INTO closed_trades VALUES (?, 'BTCUSD.sim', 'long', "
        "'2026-04-25T00:00:00Z', '2026-04-30T00:00:00Z', "
        "60000, 60100, 0.15, 15.0, 0.0, -100.0, -85.0, '2026-04-30')",
        (9999,),
    )
    conn.commit()
    conn.close()
    findings = evaluate(str(db_path), _cfg(), mt5_mod=None)
    r3 = [f for f in findings if f.rule == "R3"]
    assert r3
    assert r3[0].bot == "btc"


def _cfg_with_warmup(warmup_days: int):
    from src.risk.divergence_monitor import DivergenceConfig
    return DivergenceConfig(
        as_of="2026-05-15",
        expected_yearly={"equity": 6249.0, "btc": 6510.0, "forex": 326.0},
        thresholds={
            "pnl_pace_min_pct": 50.0, "slippage_max_multiplier": 2.0,
            "swap_max_divergence_pct": 25.0,
            "trade_freq_min_pct": 50.0, "trade_freq_max_pct": 200.0,
            "floor_proximity_pp": 1.0,
        },
        initial_equity=200_000.0,
        warmup_days=warmup_days,
    )


def test_warmup_suppresses_pace_alerts_with_thin_history(tmp_path):
    """During the first warmup_days of live history the 30d-trailing pace rules
    (R1 P&L, R4 trade-freq) can't be met and would page daily on a brand-new
    account. They must downgrade to 'ok' with a warmup note until enough
    history accrues; floor / slippage / swap rules stay live."""
    from src.risk.divergence_monitor import evaluate
    db_path = tmp_path / "t.db"
    _seed_db(db_path)  # one snapshot at 2026-05-14, as_of 2026-05-15 -> ~1d live
    findings = evaluate(str(db_path), _cfg_with_warmup(30), mt5_mod=None)
    pace = [f for f in findings if f.rule in ("R1", "R4")]
    assert pace, "expected R1/R4 pace findings"
    assert all(f.severity == "ok" for f in pace), (
        f"pace rules must be suppressed during warmup, got: "
        f"{[(f.rule, f.bot, f.severity) for f in pace]}"
    )
    assert all("warmup" in f.message.lower() for f in pace)


def test_warmup_disabled_by_default_preserves_alerts(tmp_path):
    """warmup_days defaults to 0 -> existing alerting behavior is unchanged."""
    from src.risk.divergence_monitor import evaluate
    db_path = tmp_path / "t.db"
    _seed_db(db_path)
    findings = evaluate(str(db_path), _cfg(), mt5_mod=None)
    btc_r1 = [f for f in findings if f.rule == "R1" and f.bot == "btc"]
    assert btc_r1 and btc_r1[0].severity in ("warn", "alert")


def test_warmup_expires_once_enough_history(tmp_path):
    """Once live history >= warmup_days, the pace rules fire normally again."""
    from src.risk.divergence_monitor import evaluate
    db_path = tmp_path / "t.db"
    _seed_db(db_path)
    conn = sqlite3.connect(str(db_path))
    conn.execute(  # backfill a snapshot 40d before as_of -> span exceeds warmup
        "INSERT INTO daily_snapshots VALUES "
        "('2026-04-05', 'mt5', 199000, 199100, 0, 0, NULL, 0, 0, '2026-04-05')"
    )
    conn.commit()
    conn.close()
    findings = evaluate(str(db_path), _cfg_with_warmup(30), mt5_mod=None)
    btc_r1 = [f for f in findings if f.rule == "R1" and f.bot == "btc"]
    assert btc_r1 and btc_r1[0].severity in ("warn", "alert")
    assert "warmup" not in btc_r1[0].message.lower()


def test_floor_proximity_uses_configured_daily_limit():
    import sqlite3
    from src.risk.divergence_monitor import DivergenceConfig, _r5_floor_proximity

    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute("CREATE TABLE daily_snapshots (snapshot_date TEXT, equity REAL)")
    conn.execute("INSERT INTO daily_snapshots VALUES ('2026-12-20', 97200)")  # 2.8% down

    def severity(limit):
        cfg = DivergenceConfig(as_of="2026-12-23", expected_yearly={},
                               thresholds={"floor_proximity_pp": 1.0},
                               initial_equity=100_000.0, daily_loss_pct=limit)
        return _r5_floor_proximity(conn, cfg)[0].severity

    assert severity(0.05) == "ok"
    assert severity(0.03) == "alert"
