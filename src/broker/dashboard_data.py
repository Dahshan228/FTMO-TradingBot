from __future__ import annotations

"""Pure data-loading layer for the Streamlit dashboard.

Separated from dashboard.py so the data queries are testable without
importing Streamlit. The dashboard module composes these into a UI.
"""

import json
from datetime import date, datetime, timedelta, timezone
from typing import Optional

import pandas as pd

from src.data.database import Database


def _seconds_since(stored: datetime) -> float:
    """Return seconds elapsed since ``stored``, matching its tz-awareness.

    Background: live_loop, order_stream, and run_forever now write their
    timestamps tz-aware (audit-phase fix to make state durable across DST
    and machine-timezone changes). Old DBs may still hold naive timestamps.
    Subtracting a naive ``datetime.now()`` from an aware stored value
    raises ``TypeError: can't subtract offset-naive and offset-aware
    datetimes``. Matching the awareness avoids the crash without forcing
    a one-time DB migration.
    """
    now = datetime.now(stored.tzinfo) if stored.tzinfo is not None else datetime.now()
    return (now - stored).total_seconds()


def recent_trades(db: Database, limit: int = 20) -> pd.DataFrame:
    """Most recent closed trades first. Returns columns from the trades table."""
    return pd.read_sql_query(
        "SELECT entry_time, exit_time, side, entry_price, exit_price, size, pnl "
        "FROM trades WHERE exit_time IS NOT NULL "
        "ORDER BY entry_time DESC LIMIT ?",
        db.conn,
        params=(limit,),
    )


def equity_curve(db: Database, starting_equity: float) -> pd.DataFrame:
    """Cumulative equity curve from closed trades, compounding pct P&L."""
    df = pd.read_sql_query(
        "SELECT exit_time, pnl FROM trades "
        "WHERE exit_time IS NOT NULL AND pnl IS NOT NULL "
        "ORDER BY exit_time ASC",
        db.conn,
    )
    if df.empty:
        return df

    df["exit_time"] = pd.to_datetime(df["exit_time"])
    df["equity"] = starting_equity * (1.0 + df["pnl"]).cumprod()
    return df[["exit_time", "pnl", "equity"]]


def ftmo_drawdown_state(db: Database, initial_balance: float) -> dict:
    """Track equity drawdown vs FTMO bands and 30-day stagnation timer.

    Clause 12.2.3(b) of FTMO US T&C terminates the account if equity stays
    between -8% and -10% (inclusive) for >30 calendar days. This function
    looks at the ``daily_snapshots`` table, computes:
      - current DD vs initial_balance
      - consecutive days the equity has been at or below -8%

    Returns ``{drawdown_pct, days_in_danger, status, latest_equity}`` where
    status is:
      - 'green'    DD < 5%
      - 'yellow'   5% <= DD < 8%
      - 'orange'   DD >= 8% and timer < 20 days (still recoverable)
      - 'red'      DD >= 8% and timer >= 20 days (FTMO termination near)
      - 'unknown'  no snapshot data yet

    Auto-flattening at -8% would LOCK realized losses and halt trading,
    which accelerates the stagnation timer rather than preventing it.
    The right play is to alert the operator and let the bots keep grinding
    toward recovery — that's why this is a tracker, not a circuit breaker.
    """
    try:
        rows = db.conn.execute(
            "SELECT snapshot_date, equity FROM daily_snapshots "
            "ORDER BY snapshot_date DESC"
        ).fetchall()
    except Exception:
        rows = []
    if not rows:
        return {"drawdown_pct": None, "days_in_danger": 0,
                "status": "unknown", "latest_equity": None}

    latest_equity = float(rows[0][1])
    drawdown_pct = max(0.0, (initial_balance - latest_equity) / initial_balance)

    # Count consecutive days from most-recent backward where equity has been
    # in the danger band (DD >= 8%).  Stops counting at the first day equity
    # recovered above the -8% threshold.
    danger_threshold = initial_balance * 0.92
    days_in_danger = 0
    for _date, equity in rows:
        if float(equity) <= danger_threshold:
            days_in_danger += 1
        else:
            break

    if drawdown_pct < 0.05:
        status = "green"
    elif drawdown_pct < 0.08:
        status = "yellow"
    elif days_in_danger < 20:
        status = "orange"
    else:
        status = "red"

    return {"drawdown_pct": drawdown_pct, "days_in_danger": days_in_danger,
            "status": status, "latest_equity": latest_equity}


def last_trade_activity(db: Database) -> dict:
    """Days since the most recent position-open across all bots.

    FTMO clause 12.2.3(a) terminates an account if no simulated trade is opened
    for 30 consecutive calendar days. This function finds the latest entry
    timestamp from two sources and returns the gap so the dashboard can warn
    before the rule trips:

    1. ``closed_trades.open_time`` — already-closed trades pulled by the daily
       snapshot job from MT5 history
    2. ``state`` table position blobs (``mt5_btc:btc_position``,
       ``mt5_forex:position:*``) — currently held positions that haven't
       closed yet

    Returns ``{last_open: datetime|None, days_ago: int|None,
               source: str, status: 'green'|'yellow'|'red'|'unknown'}``.
    Status bands: green <15d, yellow 15-25d, red 25+d (countdown to FTMO 30d).
    """
    candidates: list[tuple[datetime, str]] = []

    # Source 1: closed-trade history
    try:
        row = db.conn.execute(
            "SELECT MAX(open_time) FROM closed_trades"
        ).fetchone()
        if row and row[0]:
            ts = pd.Timestamp(row[0]).to_pydatetime()
            if ts.tzinfo is None:
                ts = ts.replace(tzinfo=timezone.utc)
            candidates.append((ts, "closed_trades"))
    except Exception:
        pass

    # Source 2: currently-open positions (live, may pre-date last closed trade)
    try:
        rows = db.conn.execute(
            "SELECT key, value FROM state WHERE "
            "key LIKE 'mt5_btc:%position%' OR key LIKE 'mt5_forex:position:%'"
        ).fetchall()
        for _key, blob in rows:
            try:
                data = json.loads(blob)
            except (TypeError, json.JSONDecodeError):
                continue
            if not isinstance(data, dict):
                continue
            entry_iso = data.get("entry_time")
            if not entry_iso:
                continue
            try:
                ts = pd.Timestamp(entry_iso).to_pydatetime()
            except Exception:
                continue
            if ts.tzinfo is None:
                ts = ts.replace(tzinfo=timezone.utc)
            candidates.append((ts, "open_position"))
    except Exception:
        pass

    if not candidates:
        return {"last_open": None, "days_ago": None,
                "source": "none", "status": "unknown"}

    candidates.sort(key=lambda c: c[0], reverse=True)
    last_open, source = candidates[0]
    days_ago = max(0, (datetime.now(timezone.utc) - last_open).days)

    if days_ago < 15:
        status = "green"
    elif days_ago < 25:
        status = "yellow"
    else:
        status = "red"

    return {"last_open": last_open, "days_ago": days_ago,
            "source": source, "status": status}


def daily_equity_curve(db: Database, n_days: int = 90) -> pd.DataFrame:
    """Equity curve from ``daily_snapshots`` — one point per day per provider.

    This is the only ledger of account-level performance: the legacy ``trades``
    table is unused in production (BTC/forex bots write directly to MT5, not
    to our ``trades`` table). Daily snapshot is the source of truth for any
    drawdown / equity-curve / win-rate analysis.
    """
    cutoff = (date.today() - timedelta(days=n_days)).isoformat()
    try:
        df = pd.read_sql_query(
            "SELECT snapshot_date, provider, balance, equity, open_pnl, "
            "open_positions, margin_level "
            "FROM daily_snapshots WHERE snapshot_date >= ? "
            "ORDER BY snapshot_date ASC",
            db.conn,
            params=(cutoff,),
        )
    except Exception:
        return pd.DataFrame(columns=[
            "snapshot_date", "provider", "balance", "equity",
            "open_pnl", "open_positions", "margin_level",
        ])
    if not df.empty:
        df["snapshot_date"] = pd.to_datetime(df["snapshot_date"])
    return df


def closed_trades_recent(db: Database, limit: int = 50) -> pd.DataFrame:
    """Most recent closed trades from MT5 history (via daily_snapshot job)."""
    try:
        df = pd.read_sql_query(
            "SELECT position_id, symbol, side, open_time, close_time, "
            "open_price, close_price, volume, profit, commission, swap, net_pnl "
            "FROM closed_trades ORDER BY close_time DESC LIMIT ?",
            db.conn,
            params=(limit,),
        )
    except Exception:
        return pd.DataFrame()
    if not df.empty:
        df["open_time"] = pd.to_datetime(df["open_time"])
        df["close_time"] = pd.to_datetime(df["close_time"])
    return df


def performance_summary(db: Database) -> dict:
    """Aggregated stats across all closed trades. Empty-safe."""
    try:
        df = pd.read_sql_query(
            "SELECT symbol, side, net_pnl, open_time, close_time "
            "FROM closed_trades", db.conn,
        )
    except Exception:
        df = pd.DataFrame()
    if df.empty:
        return {
            "n_trades": 0, "wins": 0, "losses": 0, "win_rate": 0.0,
            "total_pnl": 0.0, "avg_win": 0.0, "avg_loss": 0.0,
            "best": 0.0, "worst": 0.0, "expectancy": 0.0,
        }
    wins = df.loc[df["net_pnl"] > 0, "net_pnl"]
    losses = df.loc[df["net_pnl"] <= 0, "net_pnl"]
    n = len(df)
    return {
        "n_trades": n,
        "wins": len(wins),
        "losses": len(losses),
        "win_rate": float(len(wins)) / n if n else 0.0,
        "total_pnl": float(df["net_pnl"].sum()),
        "avg_win": float(wins.mean()) if len(wins) else 0.0,
        "avg_loss": float(losses.mean()) if len(losses) else 0.0,
        "best": float(df["net_pnl"].max()),
        "worst": float(df["net_pnl"].min()),
        "expectancy": float(df["net_pnl"].mean()),
    }


def performance_by_symbol(db: Database) -> pd.DataFrame:
    """Per-symbol breakdown: trades, win rate, total PnL, expectancy."""
    try:
        df = pd.read_sql_query(
            "SELECT symbol, net_pnl FROM closed_trades", db.conn,
        )
    except Exception:
        return pd.DataFrame(columns=["symbol", "n_trades", "win_rate", "total_pnl", "expectancy"])
    if df.empty:
        return pd.DataFrame(columns=["symbol", "n_trades", "win_rate", "total_pnl", "expectancy"])
    rows = []
    for sym, g in df.groupby("symbol"):
        wins = (g["net_pnl"] > 0).sum()
        rows.append({
            "symbol": sym,
            "n_trades": len(g),
            "win_rate": float(wins) / len(g),
            "total_pnl": float(g["net_pnl"].sum()),
            "expectancy": float(g["net_pnl"].mean()),
        })
    return pd.DataFrame(rows).sort_values("total_pnl", ascending=False).reset_index(drop=True)


def slippage_trend(db: Database, n_days: int = 30) -> pd.DataFrame:
    """Per-event slippage over the recent window."""
    cutoff = (datetime.now(timezone.utc) - timedelta(days=n_days)).isoformat()
    try:
        df = pd.read_sql_query(
            "SELECT timestamp, event_type, side, slippage_bps, expected_price, fill_price "
            "FROM execution_events WHERE timestamp >= ? "
            "ORDER BY timestamp ASC",
            db.conn,
            params=(cutoff,),
        )
    except Exception:
        return pd.DataFrame(columns=["timestamp", "event_type", "side",
                                     "slippage_bps", "expected_price", "fill_price"])
    if not df.empty:
        df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


def signal_distribution_df(db: Database, n_days: int = 30) -> pd.DataFrame:
    """Raw signal scores over the recent window."""
    cutoff = (datetime.now(timezone.utc) - timedelta(days=n_days)).isoformat()
    try:
        df = pd.read_sql_query(
            "SELECT timestamp, score FROM signal_log WHERE timestamp >= ? "
            "ORDER BY timestamp ASC",
            db.conn,
            params=(cutoff,),
        )
    except Exception:
        return pd.DataFrame(columns=["timestamp", "score"])
    if not df.empty:
        df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


def open_position_summary(db: Database, provider: str = "alpaca") -> Optional[dict]:
    """Flatten the saved position state for display.

    Reads from the ``positions`` table (introduced in the MT5/FTMO integration)
    which supports provider scoping. Falls back to the legacy JSON KV entry
    ``open_position`` for databases that have not been migrated yet.
    """
    try:
        row = db.conn.execute(
            """
            SELECT side, entry_price, entry_time, size, sl_price, tp_price,
                   broker_ref
            FROM positions
            WHERE provider = ?
            ORDER BY id DESC LIMIT 1
            """,
            (provider,),
        ).fetchone()
        if row is not None:
            side, entry_price, entry_time, size, sl_price, tp_price, broker_ref = row
            return {
                "side": side,
                "entry_price": entry_price,
                "entry_time": entry_time,
                "size": size,
                "stop_loss": sl_price,
                "take_profit": tp_price,
                "trailing_active": False,
                "trailing_stop": None,
                "partial_taken": False,
                "broker_ref": broker_ref,
            }
        # Table exists but no position row for this provider — do NOT fall through
        # to the legacy KV path, which could surface a stale pre-migration entry.
        return None
    except Exception:
        pass

    # Legacy path: JSON blob in the KV state table.
    raw = db.get_state("open_position")
    if not raw:
        return None
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return None
    ss = data.get("stop_state", {})
    return {
        "side": data.get("side"),
        "entry_price": data.get("entry_price"),
        "entry_time": data.get("entry_time"),
        "size": data.get("size"),
        "stop_loss": ss.get("stop_loss_price"),
        "take_profit": ss.get("take_profit_price"),
        "trailing_active": ss.get("trailing_active"),
        "trailing_stop": ss.get("trailing_stop_price"),
        "partial_taken": ss.get("partial_taken"),
        "broker_ref": None,
    }


def risk_state(db: Database, provider: str = "alpaca") -> dict:
    """Load risk state for the given provider.

    Keys are stored with a provider prefix (e.g. ``"alpaca:risk_cumulative_pnl"``)
    since the MT5/FTMO integration added provider scoping. Falls back to
    unprefixed keys for legacy databases that pre-date the migration.
    """
    cum_raw = db.get_state(f"{provider}:risk_cumulative_pnl") or db.get_state("risk_cumulative_pnl")
    daily_raw = db.get_state(f"{provider}:risk_daily_pnl") or db.get_state("risk_daily_pnl")
    return {
        "cumulative_pnl": float(cum_raw) if cum_raw else 0.0,
        "daily_pnl": float(daily_raw) if daily_raw else 0.0,
    }


def system_status(db: Database) -> dict:
    """Today's snapshot — trade count, realized P&L, latest signal."""
    today = date.today()
    start = datetime.combine(today, datetime.min.time()).isoformat()
    end = datetime.combine(today + timedelta(days=1), datetime.min.time()).isoformat()

    try:
        events = pd.read_sql_query(
            "SELECT event_type, pnl_pct FROM execution_events "
            "WHERE timestamp >= ? AND timestamp < ?",
            db.conn,
            params=(start, end),
        )
        entries_today = int((events["event_type"] == "entry").sum()) if not events.empty else 0
        exits_today = int((events["event_type"] == "exit").sum()) if not events.empty else 0
        realized_today = float(events.loc[events["event_type"] == "exit", "pnl_pct"].fillna(0).sum()) \
            if not events.empty else 0.0
    except Exception:
        entries_today = exits_today = 0
        realized_today = 0.0

    try:
        row = db.conn.execute(
            "SELECT score, timestamp FROM signal_log ORDER BY timestamp DESC LIMIT 1"
        ).fetchone()
        last_score = float(row[0]) if row else 0.0
        last_score_ts = row[1] if row else None
    except Exception:
        last_score = 0.0
        last_score_ts = None

    return {
        "trades_today": entries_today,
        "exits_today": exits_today,
        "realized_today_pct": realized_today,
        "last_signal_score": last_score,
        "last_signal_ts": last_score_ts,
    }


def loop_status(db: Database) -> dict:
    """Liveness signal from the loop's heartbeat job (writes every 10s).

    Includes degraded-mode flags (fetch circuit, signal/ATR fallback) so the
    dashboard can show an amber badge when the bot is running but not trading
    on clean data.
    """
    hb_raw = db.get_state("heartbeat_iso")
    # Prefer the provider-scoped halt flag (durable, written by
    # _save_halt_flags). Fall back to the legacy unscoped "paused" key
    # for older DBs that pre-date the scope split. Try both common
    # provider scopes — equity bot uses "mt5" in production today, but
    # some test fixtures still use "alpaca".
    paused_raw = (
        db.get_state("mt5:halt_paused")
        or db.get_state("alpaca:halt_paused")
        or db.get_state("paused")
    )
    model_path = db.get_state("model_path") or ""
    stream_mode = db.get_state("stream_mode") == "1"
    fetch_circuit_tripped = db.get_state("fetch_circuit_tripped") == "1"
    signal_fallback_active = db.get_state("signal_fallback_active") == "1"
    atr_fallback_active = db.get_state("atr_fallback_active") == "1"
    atr_age_raw = db.get_state("atr_staleness_age_days")
    try:
        atr_staleness_age_days = int(atr_age_raw) if atr_age_raw else None
    except ValueError:
        atr_staleness_age_days = None

    last_hb = None
    seconds_since = None
    is_alive = False
    if hb_raw:
        try:
            last_hb = datetime.fromisoformat(hb_raw)
            seconds_since = _seconds_since(last_hb)
            is_alive = seconds_since < 60.0
        except ValueError:
            pass

    return {
        "is_alive": is_alive,
        "last_heartbeat": last_hb,
        "seconds_since_heartbeat": seconds_since,
        "paused": paused_raw == "1",
        "model_path": model_path,
        "stream_mode": stream_mode,
        "fetch_circuit_tripped": fetch_circuit_tripped,
        "signal_fallback_active": signal_fallback_active,
        "atr_fallback_active": atr_fallback_active,
        "atr_staleness_age_days": atr_staleness_age_days,
        "degraded": fetch_circuit_tripped or signal_fallback_active or atr_fallback_active,
    }


def recent_orders(db: Database, limit: int = 25) -> pd.DataFrame:
    """Recent broker order events (fills, partials, rejections, cancels)."""
    try:
        df = pd.read_sql_query(
            "SELECT timestamp, order_id, event_type, symbol, side, qty, "
            "filled_qty, filled_avg_price, status FROM order_events "
            "ORDER BY id DESC LIMIT ?",
            db.conn,
            params=(limit,),
        )
    except Exception:
        return pd.DataFrame(columns=["timestamp", "order_id", "event_type", "symbol",
                                     "side", "qty", "filled_qty", "filled_avg_price", "status"])
    if not df.empty:
        df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


def recent_commands(db: Database, limit: int = 25) -> pd.DataFrame:
    """Recent control commands (status, result, who submitted, target bot).

    The ``target`` column is included so a broadcast that fans out to all 3
    bots (Kill Switch, Pause, Close Position) produces visibly distinct
    rows — without it the operator sees 3 indistinguishable entries and
    can't tell which bot's command failed.
    """
    try:
        df = pd.read_sql_query(
            "SELECT id, command, target, status, created_at, executed_at, "
            "created_by, result "
            "FROM control_commands ORDER BY id DESC LIMIT ?",
            db.conn,
            params=(limit,),
        )
    except Exception:
        return pd.DataFrame(columns=["id", "command", "target", "status",
                                     "created_at", "executed_at",
                                     "created_by", "result"])
    if not df.empty:
        df["created_at"] = pd.to_datetime(df["created_at"])
        df["executed_at"] = pd.to_datetime(df["executed_at"])
    return df


def env_check() -> dict:
    """Check which optional env vars are set (booleans, never the values)."""
    import os
    return {
        "ALPACA_API_KEY": bool(os.environ.get("ALPACA_API_KEY")),
        "ALPACA_SECRET_KEY": bool(os.environ.get("ALPACA_SECRET_KEY")),
        "DISCORD_WEBHOOK_URL": bool(os.environ.get("DISCORD_WEBHOOK_URL")),
    }


_BASELINE_EQUITY_KEY = "dashboard_baseline_equity"


def market_state(now: datetime | None = None) -> dict:
    """Compute current US equity-market state for the dashboard badge.

    Uses ``src.broker.market_calendar`` for the holiday / half-day table so
    the dashboard agrees with the live loop's session boundaries (no risk of
    showing "MARKET OPEN" while the loop won't trade because it knows it's
    a half-day past the early close).

    Returns a dict with:
      ``status``         "OPEN" | "PRE_MARKET" | "AFTER_HOURS" | "WEEKEND" |
                         "HOLIDAY" | "EARLY_CLOSE"
      ``open``           True iff status == "OPEN"
      ``next_open``      Eastern-time datetime of the next regular session
                         open, or None if status == "OPEN"
      ``next_close``     Eastern-time datetime of the current session close
                         when open, or the upcoming session's close otherwise
      ``seconds_to_open`` int seconds until next_open, or 0 when open
      ``label``          short human label suitable for a header badge
    """
    from zoneinfo import ZoneInfo
    from src.broker.market_calendar import (
        EARLY_CLOSE_TIME,
        NYSE_EARLY_CLOSE_DAYS,
        is_trading_day,
    )

    et = ZoneInfo("US/Eastern")
    now_et = (now.astimezone(et) if now is not None and now.tzinfo
              else datetime.now(et))
    today = now_et.date()
    open_t = now_et.replace(hour=9, minute=30, second=0, microsecond=0)
    close_h, close_m = (int(EARLY_CLOSE_TIME.split(":")[0]),
                        int(EARLY_CLOSE_TIME.split(":")[1])) \
        if today in NYSE_EARLY_CLOSE_DAYS else (16, 0)
    close_t = now_et.replace(hour=close_h, minute=close_m,
                             second=0, microsecond=0)

    # Walk forward to the next trading day's 9:30 ET. Capped at +14 days so
    # we don't loop forever past calendar coverage; any longer gap means the
    # static table is exhausted and the operator should extend it.
    def _next_open(start_date: date) -> datetime:
        d = start_date
        for _ in range(14):
            try:
                if is_trading_day(d):
                    return now_et.replace(year=d.year, month=d.month, day=d.day,
                                          hour=9, minute=30, second=0, microsecond=0)
            except Exception:
                # Past-coverage fallback: weekday is good enough for badging.
                if d.weekday() < 5:
                    return now_et.replace(year=d.year, month=d.month, day=d.day,
                                          hour=9, minute=30, second=0, microsecond=0)
            d = d + timedelta(days=1)
        # Hard fallback: today + 1
        d = today + timedelta(days=1)
        return now_et.replace(year=d.year, month=d.month, day=d.day,
                              hour=9, minute=30, second=0, microsecond=0)

    try:
        today_is_trading = is_trading_day(today)
    except Exception:
        today_is_trading = today.weekday() < 5

    # Branch on session-window position
    if not today_is_trading:
        status = "WEEKEND" if today.weekday() >= 5 else "HOLIDAY"
        next_open = _next_open(today + timedelta(days=1))
    elif now_et < open_t:
        status = "PRE_MARKET"
        next_open = open_t
    elif open_t <= now_et < close_t:
        status = "EARLY_CLOSE" if today in NYSE_EARLY_CLOSE_DAYS else "OPEN"
        next_open = None
    else:
        status = "AFTER_HOURS"
        next_open = _next_open(today + timedelta(days=1))

    is_open = status in ("OPEN", "EARLY_CLOSE")
    secs_to_open = 0 if is_open or next_open is None \
        else max(0, int((next_open - now_et).total_seconds()))

    if is_open:
        label = "MARKET OPEN" if status == "OPEN" else "MARKET OPEN · HALF DAY"
    else:
        label = {
            "PRE_MARKET":  "PRE-MARKET",
            "AFTER_HOURS": "AFTER HOURS",
            "WEEKEND":     "WEEKEND",
            "HOLIDAY":     "MARKET HOLIDAY",
        }.get(status, "MARKET CLOSED")

    return {
        "status": status,
        "open": is_open,
        "next_open": next_open,
        "next_close": close_t if is_open else None,
        "seconds_to_open": secs_to_open,
        "label": label,
    }


def format_countdown(seconds: int) -> str:
    """Compact countdown string — '14h 23m' / '5m 12s' / '38s'.

    Drops trailing zero units so '2h 0m' becomes '2h'. Caller handles the
    "now" case (seconds<=0); we always return a non-empty string for the
    surface to render.
    """
    seconds = max(0, int(seconds))
    if seconds >= 3600:
        h, rem = divmod(seconds, 3600)
        m = rem // 60
        return f"{h}h {m}m" if m else f"{h}h"
    if seconds >= 60:
        m, s = divmod(seconds, 60)
        return f"{m}m {s}s" if s else f"{m}m"
    return f"{seconds}s"


def baseline_equity(db: Database, current_equity: float | None = None) -> float | None:
    """Return the persisted baseline equity, auto-initializing on first call.

    The dashboard's "% since start" tile is meaningless when comparing the
    user's actual broker balance ($30k paper) to a hardcoded $100k CLI
    default — it shows "-70%" before any trade has happened, which is
    confusing and wrong. Persisting a baseline keyed on the broker's first
    real reading makes the delta mean what users expect: change since the
    bot started observing the account.

    Behavior:
    - If a baseline is already stored → return it.
    - If no baseline AND ``current_equity`` is provided → write it as the
      baseline and return it.
    - If no baseline AND no current_equity → return None (no real data yet).

    Operators can manually reset via ``set_baseline_equity`` (Advanced view
    button) when they want to re-zero the curve, e.g., after a withdrawal
    or after switching from paper to live.
    """
    raw = db.get_state(_BASELINE_EQUITY_KEY)
    if raw:
        try:
            return float(raw)
        except ValueError:
            pass
    if current_equity is not None and current_equity > 0:
        db.set_state(_BASELINE_EQUITY_KEY, str(float(current_equity)))
        return float(current_equity)
    return None


def set_baseline_equity(db: Database, value: float) -> None:
    """Manually pin the equity baseline. Empty/zero clears it (re-init on next read)."""
    if value and value > 0:
        db.set_state(_BASELINE_EQUITY_KEY, str(float(value)))
    else:
        db.set_state(_BASELINE_EQUITY_KEY, "")


def account_info(db: Database, fallback_equity: float) -> dict:
    """Real broker equity/cash, written by the live loop's heartbeat.

    Returns ``source="broker"`` when state has data, ``"synthetic"`` when
    falling back to ``fallback_equity`` (no live loop has run yet, or the
    broker call has been failing). The dashboard uses ``source`` to label
    the value so the operator can tell apart "$100k start placeholder"
    from real account equity.
    """
    eq_raw = db.get_state("account_equity")
    cash_raw = db.get_state("account_cash")
    bp_raw = db.get_state("account_buying_power")
    iso_raw = db.get_state("account_equity_iso")

    if eq_raw is None:
        return {
            "equity": float(fallback_equity),
            "cash": None,
            "buying_power": None,
            "last_updated": None,
            "age_seconds": None,
            "source": "synthetic",
        }

    try:
        equity = float(eq_raw)
    except ValueError:
        equity = float(fallback_equity)

    try:
        cash = float(cash_raw) if cash_raw else None
    except ValueError:
        cash = None

    try:
        buying_power = float(bp_raw) if bp_raw else None
    except ValueError:
        buying_power = None

    last_updated = None
    age_seconds = None
    if iso_raw:
        try:
            last_updated = datetime.fromisoformat(iso_raw)
            age_seconds = _seconds_since(last_updated)
        except ValueError:
            pass

    return {
        "equity": equity,
        "cash": cash,
        "buying_power": buying_power,
        "last_updated": last_updated,
        "age_seconds": age_seconds,
        "source": "broker",
    }


def autonomy_state(db: Database) -> dict:
    """Read the heartbeat-written autonomy state for dashboard display.

    Missing keys return None so the panel can render partial state without
    raising — e.g. a loop running before the first drift/regime tick will
    have only a subset of keys populated."""
    def _get(key: str) -> str | None:
        v = db.get_state(key)
        return v if v else None

    def _f(key: str) -> float | None:
        raw = _get(key)
        if raw is None:
            return None
        try:
            return float(raw)
        except ValueError:
            return None

    def _i(key: str) -> int | None:
        raw = _get(key)
        if raw is None:
            return None
        try:
            return int(raw)
        except ValueError:
            return None

    return {
        "drift_strikes": _i("drift_strikes"),
        "drift_last_z": _f("drift_last_z"),
        "drift_last_live_n": _i("drift_last_live_n"),
        "regime": _get("regime"),
        "vix_close": _f("vix_close"),
        "adaptive_mult": _f("adaptive_threshold_mult"),
        "adaptive_value": _f("adaptive_threshold_value"),
        "adaptive_sharpe": _f("adaptive_threshold_sharpe"),
    }


def load_ftmo_progress(
    db,
    provider: str,
    current_equity: float,
    initial_balance: float,
    profit_target_pct: float,
    daily_loss_pct: float = 0.05,
) -> dict:
    """Compute FTMO progress + risk-distance metrics for the dashboard panel.

    Pure data function — testable without Streamlit.

    In addition to the standard ``fc.progress()`` fields, this function
    enriches the result with consistency-rule tracking data so the dashboard
    can warn when any single day's profit approaches 50% of total challenge
    profit (FTMO consistency rule):

    Extra keys returned:
      - ``today_realized_pnl``: dollar PnL booked today (UTC).
      - ``total_profit``: sum of all positive daily PnL buckets in history.
      - ``largest_day_pct_of_total``: largest single-day PnL as a fraction
        of total_profit (0.0 when total_profit <= 0).
      - ``consistency_violation``: True when today's realized PnL exceeds
        50% of total_profit and total_profit > 0 (warn-only).
    """
    from src.risk.ftmo_compliance import FTMOCompliance, FTMOStateStore
    store = FTMOStateStore(db, provider=provider)
    fc = FTMOCompliance.from_store(
        initial_balance=initial_balance,
        profit_target_pct=profit_target_pct,
        store=store,
        daily_loss_pct=daily_loss_pct,
    )
    result = fc.progress(current_equity)

    # Consistency-rule enrichment.
    try:
        history = store.load_daily_pnl_history()
        today_utc = date.today().isoformat()
        history_dict: dict[str, float] = dict(history)
        today_realized_pnl = history_dict.get(today_utc, 0.0)
        positive_days = [v for v in history_dict.values() if v > 0]
        total_profit = sum(positive_days)
        if total_profit > 0 and history_dict:
            largest_day = max(history_dict.values())
            largest_day_pct_of_total = largest_day / total_profit
        else:
            largest_day_pct_of_total = 0.0
        consistency_violation = fc.check_consistency(today_realized_pnl, total_profit) is False
        result["today_realized_pnl"] = today_realized_pnl
        result["total_profit"] = total_profit
        result["largest_day_pct_of_total"] = largest_day_pct_of_total
        result["consistency_violation"] = consistency_violation
    except Exception:
        result["today_realized_pnl"] = 0.0
        result["total_profit"] = 0.0
        result["largest_day_pct_of_total"] = 0.0
        result["consistency_violation"] = False

    return result


def load_open_exposure_pct(db: Database, equity: float) -> float | None:
    """Sum of open-position notionals across all bots, as fraction of equity.

    Aggregates the equity bot's SQL ``positions`` row, the BTC KV blob (incl.
    scale-on-profit addon), and every forex per-pair KV blob (incl. addons)
    plus in-flight pending-entry intents. The underlying
    ``compute_combined_exposure_pct`` is the same function the entry path
    uses for its cap check, so the dashboard reading and the live cap check
    can never drift.

    Returns ``None`` when:
      - the combined-exposure helper fails closed with ``+inf`` (corrupted
        legacy state, e.g. a forex row missing ``size_pct``), or
      - the call raises (defensive — should not happen on a fresh DB but
        keeps the hero panel from crashing the page).
    The dashboard renders a '—' in either case rather than blocking.
    """
    import math
    from src.risk.combined_exposure import compute_combined_exposure_pct

    if equity <= 0:
        return None
    try:
        exposure = compute_combined_exposure_pct(
            db, equity=equity, this_provider="dashboard", this_size_pct=0.0,
        )
    except Exception:
        return None
    if not isinstance(exposure, (int, float)) or math.isinf(exposure):
        return None
    return float(exposure)


def load_btc_state(db: Database) -> dict:
    """Load BTC bot state for the dashboard panel.

    Reads the persisted position blob and halt flag from the KV store that
    BTCTrendRunner writes under provider="mt5_btc".  Returns a dict with:
      ``halted``       bool  — True when the FTMO or kill-switch halt is active.
      ``position``     dict | None — position snapshot (lots, entry_price, etc.)
                       or None when flat.
      ``last_check``   str | None  — ISO timestamp of the last signal check
                       (written by BTCTrendRunner to "mt5_btc:last_signal_check").

    All fields default to safe values so the dashboard renders even when the
    BTC bot has never run.
    """
    import json as _json

    halted_raw = db.get_state("mt5_btc:halted")
    halted = halted_raw == "1"

    position: dict | None = None
    raw = db.get_state("mt5_btc:btc_position")
    if raw:
        try:
            position = _json.loads(raw)
        except Exception:
            position = None

    last_check = db.get_state("mt5_btc:last_signal_check")

    return {
        "halted": halted,
        "position": position,
        "last_check": last_check,
    }


def load_forex_state(db: Database) -> dict:
    """Load Forex bot state for the dashboard panel.

    Forex stores one position blob per symbol under the
    ``mt5_forex:position:{symbol}`` keys (multi-pair runner).  Returns a dict:
      ``halted``      bool — True when the FTMO or kill-switch halt is active.
      ``positions``   dict[symbol -> position_dict] for every open pair.
      ``last_check``  str | None — ISO timestamp of the last signal check.

    All fields default to safe values so the dashboard renders even when the
    forex bot has never run or no positions are open.
    """
    import json as _json

    halted_raw = db.get_state("mt5_forex:halted")
    halted = halted_raw == "1"

    positions: dict[str, dict] = {}
    if hasattr(db, "list_state_keys"):
        try:
            keys = db.list_state_keys("mt5_forex:position:")
        except Exception:
            keys = []
        for key in keys:
            raw = db.get_state(key)
            if not raw:
                continue
            try:
                data = _json.loads(raw)
                symbol = key.split("mt5_forex:position:", 1)[1]
                positions[symbol] = data
            except Exception:
                continue

    last_check = db.get_state("mt5_forex:last_signal_check")

    return {
        "halted": halted,
        "positions": positions,
        "last_check": last_check,
    }


def load_bot_intent(db: Database, key: str) -> dict | None:
    """Load and parse the last intent JSON for a bot.

    Returns ``None`` if the key is absent or the stored value isn't valid JSON.
    Never raises — the dashboard call site uses the ``None`` return as the
    "no intent yet" signal.
    """
    import json as _json
    raw = db.get_state(key)
    if not raw:
        return None
    try:
        parsed = _json.loads(raw)
    except Exception:
        return None
    if not isinstance(parsed, dict):
        return None
    return parsed


def load_equity_trade_markers(db: Database) -> pd.DataFrame:
    """Pull entry/exit markers from the equity ``trades`` table.

    The table has no symbol column because the equity bot is SPY-only.
    Returns a tidy frame with columns ``[timestamp, price, side]`` where
    ``side`` is ``'entry'`` or ``'exit'``. Open trades emit only the entry
    row (exit_price/exit_time are NULL).
    """
    cur = db.conn.execute(
        "SELECT entry_time, exit_time, entry_price, exit_price FROM trades "
        "ORDER BY id ASC"
    )
    rows: list[dict] = []
    for et, xt, ep, xp in cur.fetchall():
        if et is not None and ep is not None:
            rows.append({"timestamp": et, "price": float(ep), "side": "entry"})
        if xt is not None and xp is not None:
            rows.append({"timestamp": xt, "price": float(xp), "side": "exit"})
    if not rows:
        return pd.DataFrame(columns=["timestamp", "price", "side"])
    df = pd.DataFrame(rows)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


def spy_intraday_bars(
    period: str = "5d", interval: str = "15m", yf_symbol: str = "SPY",
) -> pd.DataFrame:
    """Fetch recent intraday bars for the dashboard chart.

    yfinance is the data source — the project DB only stores daily bars
    (training pipeline doesn't need intraday for the current model). Returns
    columns ``[timestamp, open, high, low, close, volume]``. Caller is
    responsible for caching (the dashboard wraps this in @st.cache_data
    with a 60s TTL so we don't hammer yfinance every 30s render cycle).

    ``yf_symbol`` defaults to SPY but should be overridden for non-Alpaca
    setups so the chart matches the actual traded instrument. In MT5/FTMO
    mode the bot trades US500.sim (a CFD on the S&P 500 cash index); the
    natural yfinance proxy is ``^GSPC`` (the cash index itself), not SPY.

    Returns an empty DataFrame on any fetch failure — chart code handles
    the empty case gracefully so a transient yfinance outage doesn't take
    out the whole dashboard.
    """
    try:
        import yfinance as yf
        df = yf.Ticker(yf_symbol).history(period=period, interval=interval)
    except Exception:
        return pd.DataFrame()
    if df is None or df.empty:
        return pd.DataFrame()
    out = df.reset_index()
    # yfinance column casing varies by version (Datetime vs Date).
    rename_map = {}
    for c in out.columns:
        cl = c.lower()
        if cl in ("datetime", "date"):
            rename_map[c] = "timestamp"
        elif cl in ("open", "high", "low", "close", "volume"):
            rename_map[c] = cl
    out = out.rename(columns=rename_map)
    needed = ["timestamp", "open", "high", "low", "close"]
    if not all(c in out.columns for c in needed):
        return pd.DataFrame()
    return out[needed + (["volume"] if "volume" in out.columns else [])].copy()


def _fetch_yf_history(ticker: str, period: str) -> pd.DataFrame:
    """Thin wrapper around yfinance — separate so tests can monkeypatch it."""
    import yfinance as yf
    return yf.Ticker(ticker).history(period=period, interval="1d")


def _read_btc_windows(fast_default: int = 50, slow_default: int = 200) -> tuple[int, int]:
    """Pull fast/slow MA windows for the BTC bot from settings.yaml.

    Layout: ``broker.btc.fast_ma_window`` / ``broker.btc.slow_ma_window``.
    Defaults match ``src/strategies/btc_runner.py`` (50/200) so the chart
    overlay is sensible when the keys are absent. Falls back to defaults on
    any failure so the dashboard never breaks on a fresh install.
    """
    try:
        from src.config import load_config
        cfg = load_config()
        btc = cfg.get("broker", {}).get("btc", {})
        return (
            int(btc.get("fast_ma_window", fast_default)),
            int(btc.get("slow_ma_window", slow_default)),
        )
    except Exception:
        return fast_default, slow_default


def load_btc_chart(n_days: int = 120, fast: int | None = None, slow: int | None = None) -> pd.DataFrame:
    """BTC daily bars + fast/slow simple moving averages.

    Columns: ``[timestamp, close, fast_ma, slow_ma]``. Returns an empty frame
    on any fetch failure — caller handles the empty case. Default MA windows
    come from ``settings.yaml`` (``broker.btc.fast_ma_window`` /
    ``slow_ma_window``) so this overlay always matches the live strategy;
    fallback is ``(50, 200)`` to match ``src/strategies/btc_runner.py``.
    """
    if fast is None or slow is None:
        cfg_fast, cfg_slow = _read_btc_windows()
        fast = fast or cfg_fast
        slow = slow or cfg_slow
    period = f"{max(n_days, slow) + 5}d"
    try:
        df = _fetch_yf_history("BTC-USD", period)
    except Exception:
        return pd.DataFrame(columns=["timestamp", "close", "fast_ma", "slow_ma"])
    if df is None or df.empty:
        return pd.DataFrame(columns=["timestamp", "close", "fast_ma", "slow_ma"])
    out = df.reset_index().rename(
        columns={"Close": "close", "Date": "timestamp", "Datetime": "timestamp"}
    )
    if "timestamp" not in out.columns:
        return pd.DataFrame(columns=["timestamp", "close", "fast_ma", "slow_ma"])
    out["fast_ma"] = out["close"].rolling(fast).mean()
    out["slow_ma"] = out["close"].rolling(slow).mean()
    return out[["timestamp", "close", "fast_ma", "slow_ma"]].tail(n_days).reset_index(drop=True)


def _read_forex_windows(symbol: str, fast_default: int = 50, slow_default: int = 200) -> tuple[int, int]:
    """Pull fast/slow MA windows for a forex symbol from settings.yaml.

    Layout: ``broker.forex.pairs`` is a list of dicts each with a ``symbol``
    key and ``fast_ma_window`` / ``slow_ma_window``. Strips the ``.sim``
    suffix when matching so demo and funded keys both resolve. Defaults
    match ``src/strategies/forex_runner.py`` (50/200) so the chart is sensible
    when the symbol isn't in the config.
    """
    bare = symbol.replace(".sim", "")
    try:
        from src.config import load_config
        cfg = load_config()
        pairs = cfg.get("broker", {}).get("forex", {}).get("pairs", [])
        for p in pairs:
            psym = str(p.get("symbol", "")).replace(".sim", "")
            if psym == bare:
                return (
                    int(p.get("fast_ma_window", fast_default)),
                    int(p.get("slow_ma_window", slow_default)),
                )
    except Exception:
        pass
    return fast_default, slow_default


def load_forex_chart(symbol: str, n_days: int = 120, fast: int | None = None, slow: int | None = None) -> pd.DataFrame:
    """Per-pair daily bars + fast/slow MAs.

    ``symbol`` is the bare pair like ``'GBPJPY'`` or the demo-suffixed
    ``'GBPJPY.sim'`` — both map to yfinance ticker ``'GBPJPY=X'``. Default
    MA windows come from ``settings.yaml -> broker.forex.pairs[]`` matched
    by symbol; falls back to (50, 200) if not found.
    """
    if fast is None or slow is None:
        cfg_fast, cfg_slow = _read_forex_windows(symbol)
        if fast is None:
            fast = cfg_fast
        if slow is None:
            slow = cfg_slow
    bare = symbol.replace(".sim", "")
    yf_ticker = f"{bare}=X"
    period = f"{max(n_days, slow) + 5}d"
    try:
        df = _fetch_yf_history(yf_ticker, period)
    except Exception:
        return pd.DataFrame(columns=["timestamp", "close", "fast_ma", "slow_ma"])
    if df is None or df.empty:
        return pd.DataFrame(columns=["timestamp", "close", "fast_ma", "slow_ma"])
    out = df.reset_index().rename(columns={"Close": "close", "Date": "timestamp", "Datetime": "timestamp"})
    if "timestamp" not in out.columns:
        return pd.DataFrame(columns=["timestamp", "close", "fast_ma", "slow_ma"])
    out["fast_ma"] = out["close"].rolling(fast).mean()
    out["slow_ma"] = out["close"].rolling(slow).mean()
    return out[["timestamp", "close", "fast_ma", "slow_ma"]].tail(n_days).reset_index(drop=True)


def load_equity_chart(
    db: Database, n_days: int = 60, yf_symbol: str = "SPY",
) -> pd.DataFrame:
    """Daily bars for the equity-bot chart, merged with recorded signal scores.

    Columns: ``[timestamp, close, signal_score]``. The ``signal_score`` column
    is NaN on days with no recorded score (which is most of them — the bot
    only logs scores when it actually evaluates). Returns an empty frame on
    yfinance failure.

    ``yf_symbol`` defaults to SPY for backward compat. Caller should override
    to ``^GSPC`` when the bot is trading US500.sim (FTMO MT5) so the chart
    matches the actual primary series the model sees.
    """
    period = f"{n_days + 5}d"
    try:
        df = _fetch_yf_history(yf_symbol, period)
    except Exception:
        return pd.DataFrame(columns=["timestamp", "close", "signal_score"])
    if df is None or df.empty:
        return pd.DataFrame(columns=["timestamp", "close", "signal_score"])
    bars = df.reset_index().rename(columns={"Close": "close", "Date": "timestamp", "Datetime": "timestamp"})
    if "timestamp" not in bars.columns:
        return pd.DataFrame(columns=["timestamp", "close", "signal_score"])
    bars = bars[["timestamp", "close"]].tail(n_days).reset_index(drop=True)
    bars["timestamp"] = pd.to_datetime(bars["timestamp"]).dt.tz_localize(None).dt.normalize()
    # Pull recorded signal scores and align to the day.
    cur = db.conn.execute("SELECT timestamp, score FROM signal_log ORDER BY timestamp ASC")
    sig_rows = cur.fetchall()
    if not sig_rows:
        bars["signal_score"] = float("nan")
        return bars
    sig = pd.DataFrame(sig_rows, columns=["timestamp", "signal_score"])
    sig["timestamp"] = pd.to_datetime(sig["timestamp"]).dt.tz_localize(None).dt.normalize()
    # Average multiple scores on the same day so the merge stays 1:1.
    sig = sig.groupby("timestamp", as_index=False)["signal_score"].mean()
    return bars.merge(sig, on="timestamp", how="left")


def load_open_position_marker(db: Database, state_key: str) -> dict | None:
    """Read a persisted MT5 position blob and project it into a chart marker.

    Returns ``{'timestamp': pd.Timestamp, 'price': float, 'side': 'entry'}``
    when the blob is present and well-formed; ``None`` otherwise. BTC and
    forex bots don't persist closed trades to a table, so the dashboard can
    only mark the currently-open position.
    """
    import json as _json
    raw = db.get_state(state_key)
    if not raw:
        return None
    try:
        blob = _json.loads(raw)
    except Exception:
        return None
    if not isinstance(blob, dict):
        return None
    entry_price = blob.get("entry_price")
    entry_time = blob.get("entry_time")
    if entry_price is None or entry_time is None:
        return None
    try:
        return {
            "timestamp": pd.to_datetime(entry_time),
            "price": float(entry_price),
            "side": "entry",
        }
    except Exception:
        return None


def build_open_positions_rows(db: Database) -> list[dict]:
    """Construct the row dicts the dashboard renders in the Open Positions
    diagnostic table.

    Pure data function — testable without Streamlit. The dashboard's
    ``_render_open_positions`` just wraps these rows in ``pd.DataFrame``
    and hands them to ``st.dataframe``.

    Field-name contract (mirrors what each bot actually persists):

    * Equity bot: reads ``open_position_summary`` whose dict carries the
      keys ``stop_loss`` and ``take_profit`` (mapped from SQL columns
      ``sl_price`` / ``tp_price``). The renderer used to read
      ``stop_loss_price`` / ``take_profit_price`` and silently displayed
      blanks — that's the regression this helper closes.
    * BTC bot: ``BTCTrendRunner._persist_position`` writes
      ``{entry_price, lots, sl_price, ...}``. The renderer used to read
      ``size`` / ``stop_price`` and displayed 0 / blank.
    * Forex bot: ``ForexTrendRunner._persist_position`` writes the same
      shape per pair. Same key-name bug applied.

    Empty list on no open positions; caller renders the "No open
    positions." caption.
    """
    rows: list[dict] = []
    # Equity — try alpaca first then mt5 to support both providers. The
    # one with an actual row wins; both providers returning None means
    # equity bot is flat. Equity bot is single-symbol per provider so we
    # surface the symbol from config in the caller layer if needed.
    eq = open_position_summary(db, provider="alpaca") or open_position_summary(db, provider="mt5")
    if eq:
        rows.append({
            "Bot": "Equity",
            "Symbol": eq.get("symbol", ""),
            "Side": eq.get("side", ""),
            "Size": eq.get("size", 0),
            "Entry": eq.get("entry_price"),
            "Stop": eq.get("stop_loss"),
            "Take Profit": eq.get("take_profit"),
        })

    btc_pos = load_btc_state(db).get("position")
    if btc_pos:
        rows.append({
            "Bot": "BTC",
            "Symbol": "BTCUSD",
            "Side": "long",
            "Size": btc_pos.get("lots", 0),
            "Entry": btc_pos.get("entry_price"),
            "Stop": btc_pos.get("sl_price"),
            "Take Profit": None,
        })

    fx_state = load_forex_state(db)
    for sym, p in (fx_state.get("positions") or {}).items():
        rows.append({
            "Bot": "Forex",
            "Symbol": sym.replace(".sim", ""),
            "Side": "long",
            "Size": p.get("lots", 0),
            "Entry": p.get("entry_price"),
            "Stop": p.get("sl_price"),
            "Take Profit": None,
        })
    return rows


def load_shadow_summary(db: Database) -> list[dict]:
    """Per-strategy shadow trade aggregates for dashboard panel."""
    rows = db.conn.execute(
        "SELECT strategy_name, COUNT(*) AS n_trades, "
        "SUM(simulated_pnl) AS total_pnl, "
        "MAX(close_time) AS last_close, "
        "AVG(simulated_pnl) AS avg_pnl, "
        "SUM(CASE WHEN simulated_pnl > 0 THEN 1 ELSE 0 END) AS wins "
        "FROM shadow_trades GROUP BY strategy_name "
        "ORDER BY total_pnl DESC"
    ).fetchall()
    out = []
    for r in rows:
        out.append({
            "strategy_name": r[0],
            "n_trades": int(r[1]),
            "total_pnl": float(r[2] or 0.0),
            "last_close": r[3] or "",
            "avg_pnl": float(r[4] or 0.0),
            "win_rate": (int(r[5]) / int(r[1])) if r[1] else 0.0,
        })
    return out
