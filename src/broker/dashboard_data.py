from __future__ import annotations

"""Pure data-loading layer for the Streamlit dashboard.

Separated from dashboard.py so the data queries are testable without
importing Streamlit. The dashboard module composes these into a UI.
"""

import json
from datetime import date, datetime, timedelta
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


def slippage_trend(db: Database, n_days: int = 30) -> pd.DataFrame:
    """Per-event slippage over the recent window."""
    cutoff = (datetime.now() - timedelta(days=n_days)).isoformat()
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
    cutoff = (datetime.now() - timedelta(days=n_days)).isoformat()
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


def open_position_summary(db: Database) -> Optional[dict]:
    """Flatten the saved position state for display."""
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
    }


def risk_state(db: Database) -> dict:
    cum_raw = db.get_state("risk_cumulative_pnl")
    daily_raw = db.get_state("risk_daily_pnl")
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
    paused_raw = db.get_state("paused")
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
    """Recent control commands (status, result, who submitted)."""
    try:
        df = pd.read_sql_query(
            "SELECT id, command, status, created_at, executed_at, created_by, result "
            "FROM control_commands ORDER BY id DESC LIMIT ?",
            db.conn,
            params=(limit,),
        )
    except Exception:
        return pd.DataFrame(columns=["id", "command", "status", "created_at",
                                     "executed_at", "created_by", "result"])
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
        "FMP_API_KEY": bool(os.environ.get("FMP_API_KEY")),
    }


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


def spy_intraday_bars(period: str = "5d", interval: str = "15m") -> pd.DataFrame:
    """Fetch recent SPY intraday bars for the dashboard chart.

    yfinance is the data source — the project DB only stores daily bars
    (training pipeline doesn't need intraday for the current model). Returns
    columns ``[timestamp, open, high, low, close, volume]``. Caller is
    responsible for caching (the dashboard wraps this in @st.cache_data
    with a 60s TTL so we don't hammer yfinance every 30s render cycle).

    Returns an empty DataFrame on any fetch failure — chart code handles
    the empty case gracefully so a transient yfinance outage doesn't take
    out the whole dashboard.
    """
    try:
        import yfinance as yf
        df = yf.Ticker("SPY").history(period=period, interval=interval)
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
