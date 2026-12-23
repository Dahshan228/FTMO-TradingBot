"""Live-vs-backtest divergence monitor — pure computation layer.

Reads `data/trading.db` (closed_trades, daily_snapshots, execution_events,
state) and evaluates 5 rules per bot, returning structured findings. No I/O
side effects beyond DB reads — `scripts/divergence_alert.py` owns the
JSON snapshot + Discord webhook.
"""
from __future__ import annotations

import sqlite3
from collections import defaultdict
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from typing import Any

from src.risk.swap_rates import BTC_SWAP_PCT_PER_DAY

EQUITY_SYMBOLS = frozenset({"US500.sim", "US500"})
BTC_SYMBOLS = frozenset({"BTCUSD.sim", "BTCUSD"})
FOREX_SYMBOLS = frozenset({
    "GBPJPY.sim", "GBPJPY", "USDJPY.sim", "USDJPY",
    "CHFJPY.sim", "CHFJPY", "GBPUSD.sim", "GBPUSD",
})

BOTS = ("equity", "btc", "forex")


def _bot_for(symbol: str) -> str:
    if symbol in EQUITY_SYMBOLS:
        return "equity"
    if symbol in BTC_SYMBOLS:
        return "btc"
    if symbol in FOREX_SYMBOLS:
        return "forex"
    return "other"


@dataclass(frozen=True)
class DivergenceFinding:
    rule: str
    bot: str
    severity: str  # "ok" | "warn" | "alert"
    observed: float
    expected: float
    delta_pct: float
    message: str


@dataclass(frozen=True)
class DivergenceConfig:
    as_of: str  # YYYY-MM-DD
    expected_yearly: dict[str, float]
    thresholds: dict[str, float]
    initial_equity: float
    backtest_swap_per_day: dict[str, float] = field(
        default_factory=lambda: {"btc": BTC_SWAP_PCT_PER_DAY}
    )
    backtest_trades_per_year: dict[str, float] = field(
        default_factory=lambda: {"equity": 28.0, "btc": 12.0, "forex": 30.0}
    )
    # Suppress the 30d-trailing pace rules (R1, R4) until this many days of live
    # history exist. 0 disables warmup (default — preserves prior behavior).
    warmup_days: int = 0
    daily_loss_pct: float = 0.05  # broker.mt5.daily_loss_pct (R5 floor)


def _connect(db_path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn


def _safe_fetchall(conn: sqlite3.Connection, sql: str, params: tuple) -> list:
    """Execute a SELECT, returning [] if the underlying table is missing.

    The divergence_monitor's tables (closed_trades, execution_events,
    daily_snapshots) are populated lazily — closed_trades and
    daily_snapshots by the daily snapshot job, execution_events by the
    live bots' TradeMetrics. A fresh DB that hasn't seen those callers
    yet will raise OperationalError on the first query. The dashboard's
    divergence panel should render the empty-state caption in that case,
    not surface "Divergence evaluation failed".
    """
    try:
        return conn.execute(sql, params).fetchall()
    except sqlite3.OperationalError:
        return []


def _days_live(conn: sqlite3.Connection, cfg: DivergenceConfig) -> int:
    """Span in days from the earliest daily snapshot to as_of — a proxy for how
    long this DB has been recording live data. The state DB is archived and
    reset when switching FTMO accounts, so the earliest snapshot tracks the
    current account's go-live. Returns 0 when no snapshots exist yet."""
    rows = _safe_fetchall(
        conn,
        "SELECT MIN(snapshot_date) AS lo FROM daily_snapshots "
        "WHERE snapshot_date <= ?",
        (cfg.as_of,),
    )
    if not rows or rows[0]["lo"] is None:
        return 0
    try:
        lo = datetime.fromisoformat(rows[0]["lo"])
        end = datetime.fromisoformat(cfg.as_of)
    except ValueError:
        return 0
    return max((end - lo).days, 0)


def _r1_pnl_pace(conn: sqlite3.Connection, cfg: DivergenceConfig
                 ) -> list[DivergenceFinding]:
    end_dt = datetime.fromisoformat(cfg.as_of)
    start_dt = end_dt - timedelta(days=30)
    # close_time is ISO ('2026-05-21T16:30:08+00:00'); as_of is bare date.
    # Compare against next-day boundary to capture all of as_of's closes.
    end_cutoff = (end_dt + timedelta(days=1)).strftime("%Y-%m-%d")
    rows = _safe_fetchall(
        conn,
        "SELECT symbol, net_pnl FROM closed_trades "
        "WHERE close_time >= ? AND close_time < ?",
        (start_dt.strftime("%Y-%m-%d"), end_cutoff),
    )
    by_bot: dict[str, float] = defaultdict(float)
    for r in rows:
        by_bot[_bot_for(r["symbol"])] += r["net_pnl"]

    out: list[DivergenceFinding] = []
    min_pct = cfg.thresholds["pnl_pace_min_pct"]
    for bot in BOTS:
        expected = cfg.expected_yearly.get(bot, 0.0) * 30.0 / 365.0
        observed = by_bot.get(bot, 0.0)
        if expected <= 0:
            continue
        pct = observed / expected * 100.0 if expected != 0 else 0.0
        sev = "alert" if pct < min_pct * 0.5 else (
            "warn" if pct < min_pct else "ok")
        out.append(DivergenceFinding(
            rule="R1", bot=bot, severity=sev,
            observed=observed, expected=expected, delta_pct=pct - 100.0,
            message=f"30d net P&L ${observed:,.0f} vs expected ${expected:,.0f} "
                    f"({pct:.0f}% of pace)",
        ))
    return out


def _r2_slippage(conn: sqlite3.Connection, cfg: DivergenceConfig
                 ) -> list[DivergenceFinding]:
    rows = _safe_fetchall(
        conn,
        "SELECT symbol, slippage_bps FROM execution_events "
        "WHERE slippage_bps IS NOT NULL "
        "ORDER BY timestamp DESC LIMIT 200",
        (),
    )
    by_bot: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        by_bot[_bot_for(r["symbol"])].append(float(r["slippage_bps"]))

    out: list[DivergenceFinding] = []
    cap = 5.0 * cfg.thresholds["slippage_max_multiplier"]
    # Rows arrive newest-first (DESC by timestamp); take the FIRST 20 to
    # average the freshest observations. Earlier code used [-20:] which
    # silently averaged the OLDEST 20 of the 200 newest — live slippage
    # spikes would stay hidden behind stale data from weeks ago.
    for bot in BOTS:
        vals = by_bot.get(bot, [])[:20]
        if not vals:
            continue
        avg = sum(vals) / len(vals)
        sev = "alert" if avg > cap * 1.5 else (
            "warn" if avg > cap else "ok")
        out.append(DivergenceFinding(
            rule="R2", bot=bot, severity=sev,
            observed=avg, expected=5.0,
            delta_pct=(avg / 5.0 - 1.0) * 100.0,
            message=f"slippage {avg:.1f} bps vs backtest 5.0 bps "
                    f"(cap {cap:.1f})",
        ))
    return out


def _r3_swap_drift(conn: sqlite3.Connection, cfg: DivergenceConfig,
                   mt5_mod: Any | None) -> list[DivergenceFinding]:
    out: list[DivergenceFinding] = []
    expected_pct = cfg.backtest_swap_per_day.get("btc", BTC_SWAP_PCT_PER_DAY)
    if expected_pct <= 0:
        return out
    rows = _safe_fetchall(
        conn,
        "SELECT symbol, open_time, close_time, open_price, volume, swap "
        "FROM closed_trades WHERE symbol IN ('BTCUSD', 'BTCUSD.sim') "
        "ORDER BY close_time DESC LIMIT 10",
        (),
    )
    if not rows:
        return out
    pcts = []
    for r in rows:
        try:
            o = datetime.fromisoformat(r["open_time"].replace("Z", "+00:00"))
            c = datetime.fromisoformat(r["close_time"].replace("Z", "+00:00"))
            days = max((c - o).total_seconds() / 86400.0, 0.5)
        except Exception:
            continue
        notional = float(r["open_price"]) * float(r["volume"])
        if notional <= 0:
            continue
        pct_per_day = abs(float(r["swap"])) / notional / days
        pcts.append(pct_per_day)
    if not pcts:
        return out
    observed = sum(pcts) / len(pcts)
    delta_pct = (observed / expected_pct - 1.0) * 100.0
    threshold = cfg.thresholds["swap_max_divergence_pct"]
    sev = "alert" if abs(delta_pct) > threshold * 2 else (
        "warn" if abs(delta_pct) > threshold else "ok")
    out.append(DivergenceFinding(
        rule="R3", bot="btc", severity=sev,
        observed=observed, expected=expected_pct, delta_pct=delta_pct,
        message=f"BTC swap rate {observed*100:.4f}%/day vs backtest "
                f"{expected_pct*100:.4f}%/day ({delta_pct:+.0f}%)",
    ))
    return out


def _r4_trade_freq(conn: sqlite3.Connection, cfg: DivergenceConfig
                   ) -> list[DivergenceFinding]:
    end_dt = datetime.fromisoformat(cfg.as_of)
    start_dt = end_dt - timedelta(days=30)
    end_cutoff = (end_dt + timedelta(days=1)).strftime("%Y-%m-%d")
    rows = _safe_fetchall(
        conn,
        "SELECT symbol, COUNT(*) AS n FROM closed_trades "
        "WHERE close_time >= ? AND close_time < ? GROUP BY symbol",
        (start_dt.strftime("%Y-%m-%d"), end_cutoff),
    )
    by_bot: dict[str, int] = defaultdict(int)
    for r in rows:
        by_bot[_bot_for(r["symbol"])] += int(r["n"])

    out: list[DivergenceFinding] = []
    lo = cfg.thresholds["trade_freq_min_pct"]
    hi = cfg.thresholds["trade_freq_max_pct"]
    for bot in BOTS:
        expected = cfg.backtest_trades_per_year.get(bot, 0.0) * 30.0 / 365.0
        observed = float(by_bot.get(bot, 0))
        if expected <= 0:
            continue
        pct = observed / expected * 100.0 if expected != 0 else 0.0
        sev = "alert" if (pct < lo * 0.5 or pct > hi * 1.5) else (
            "warn" if (pct < lo or pct > hi) else "ok")
        out.append(DivergenceFinding(
            rule="R4", bot=bot, severity=sev,
            observed=observed, expected=expected, delta_pct=pct - 100.0,
            message=f"trades/30d {int(observed)} vs expected "
                    f"{expected:.1f} ({pct:.0f}% of pace)",
        ))
    return out


def _r5_floor_proximity(conn: sqlite3.Connection, cfg: DivergenceConfig
                        ) -> list[DivergenceFinding]:
    end_dt = datetime.fromisoformat(cfg.as_of)
    start_dt = end_dt - timedelta(days=30)
    try:
        rows = conn.execute(
            "SELECT MIN(equity) AS min_eq FROM daily_snapshots "
            "WHERE snapshot_date >= ? AND snapshot_date <= ?",
            (start_dt.strftime("%Y-%m-%d"), cfg.as_of),
        ).fetchone()
    except sqlite3.OperationalError:
        return []
    if not rows or rows["min_eq"] is None:
        return []
    initial = cfg.initial_equity
    worst_dd_pct = (initial - float(rows["min_eq"])) / initial * 100.0
    daily_limit = cfg.daily_loss_pct * 100.0
    distance_daily = daily_limit - worst_dd_pct
    distance_10 = 10.0 - worst_dd_pct
    pp = cfg.thresholds["floor_proximity_pp"]
    sev = "alert" if distance_daily < pp * 0.5 else (
        "warn" if distance_daily < pp else "ok")
    return [DivergenceFinding(
        rule="R5", bot="combined", severity=sev,
        observed=worst_dd_pct, expected=daily_limit,
        delta_pct=worst_dd_pct - daily_limit,
        message=f"30d worst DD {worst_dd_pct:.2f}% — "
                f"distance to {daily_limit:g}% floor {distance_daily:+.2f}pp, "
                f"to 10% floor {distance_10:+.2f}pp",
    )]


def evaluate(db_path: str, cfg: DivergenceConfig, mt5_mod: Any | None = None
             ) -> list[DivergenceFinding]:
    """Run all 5 rules, return findings sorted by severity then rule."""
    conn = _connect(db_path)
    try:
        out: list[DivergenceFinding] = []
        out.extend(_r1_pnl_pace(conn, cfg))
        out.extend(_r2_slippage(conn, cfg))
        out.extend(_r3_swap_drift(conn, cfg, mt5_mod))
        out.extend(_r4_trade_freq(conn, cfg))
        out.extend(_r5_floor_proximity(conn, cfg))
        days_live = _days_live(conn, cfg) if cfg.warmup_days > 0 else None
    finally:
        conn.close()

    # Warmup grace period: the 30d-trailing pace rules (R1 P&L, R4 trade-freq)
    # are structurally unmeetable until ~30d of live history exist, so on a
    # fresh account they page daily and train the operator to ignore Discord.
    # Downgrade them to 'ok' (the alerter only posts alert/warn) with a note
    # until enough history accrues. Floor / slippage / swap rules stay live —
    # they are meaningful from the first trade.
    if cfg.warmup_days > 0 and days_live is not None and days_live < cfg.warmup_days:
        note = f" [warmup {days_live}/{cfg.warmup_days}d live]"
        out = [
            replace(f, severity="ok", message=f.message + note)
            if (f.rule in ("R1", "R4") and f.severity in ("alert", "warn"))
            else f
            for f in out
        ]

    severity_order = {"alert": 0, "warn": 1, "ok": 2}
    out.sort(key=lambda f: (severity_order[f.severity], f.rule, f.bot))
    return out
