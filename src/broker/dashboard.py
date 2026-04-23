from __future__ import annotations

"""Streamlit dashboard — live monitoring + control plane for the SPY trading bot.

Run with:
    streamlit run src/broker/dashboard.py -- --config config/settings.yaml

The dashboard reads from the SQLite database the live trading loop writes to and
submits commands via the control bus (control_commands table) which the loop
polls every 5 seconds. It does NOT directly submit broker orders.
"""

import argparse
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from src.broker.control_bus import ControlBus
from src.broker.dashboard_data import (
    env_check,
    equity_curve,
    loop_status,
    open_position_summary,
    recent_commands,
    recent_orders,
    recent_trades,
    risk_state,
    signal_distribution_df,
    slippage_trend,
    system_status,
)
from src.config import load_config
from src.data.database import Database


REFRESH_SECONDS = 30
STARTING_EQUITY = 100_000.0
LOG_TAIL_LINES = 80


def _parse_args() -> argparse.Namespace:
    # Streamlit passes its own args before --; ours come after.
    argv = sys.argv[1:]
    if "--" in argv:
        argv = argv[argv.index("--") + 1:]
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/settings.yaml")
    parser.add_argument("--starting-equity", type=float, default=STARTING_EQUITY)
    parser.add_argument("--log-path", default="trading.log")
    return parser.parse_args(argv)


def _render_header(config: dict, status: dict) -> None:
    mode = "LIVE" if "paper" not in config["broker"].get("base_url", "") else "PAPER"
    color = "#FF4B4B" if mode == "LIVE" else "#3498DB"
    badges = [f"<span style='color:{color};font-weight:bold'>[{mode}]</span>"]
    if status["is_alive"]:
        badges.append("<span style='color:#2ECC71'>● LIVE</span>")
    else:
        badges.append("<span style='color:#7F8C8D'>● OFFLINE</span>")
    if status["paused"]:
        badges.append("<span style='color:#F39C12;font-weight:bold'>⏸ PAUSED</span>")
    if status.get("fetch_circuit_tripped"):
        badges.append("<span style='color:#E74C3C;font-weight:bold'>⚠ DATA CIRCUIT</span>")
    if status.get("signal_fallback_active"):
        badges.append("<span style='color:#F39C12;font-weight:bold'>⚠ SIGNAL FALLBACK</span>")
    if status.get("atr_fallback_active"):
        age = status.get("atr_staleness_age_days")
        age_str = f" ({age}d)" if age is not None else ""
        badges.append(
            f"<span style='color:#F39C12;font-weight:bold'>⚠ ATR FALLBACK{age_str}</span>"
        )
    st.markdown(
        f"<h1>SPY Trading Bot {' '.join(badges)}</h1>",
        unsafe_allow_html=True,
    )
    st.caption(
        f"Last refresh: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} — "
        f"auto-refresh every {REFRESH_SECONDS}s"
    )


def _render_kpis(db: Database, starting_equity: float) -> None:
    status = system_status(db)
    risk = risk_state(db)
    eq_df = equity_curve(db, starting_equity=starting_equity)
    current_equity = float(eq_df["equity"].iloc[-1]) if not eq_df.empty else starting_equity

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Equity", f"${current_equity:,.2f}",
              delta=f"{(current_equity / starting_equity - 1):+.2%}")
    c2.metric("Today's P&L", f"{status['realized_today_pct']:+.2%}")
    c3.metric("Trades Today", f"{status['trades_today']}")
    c4.metric("Cumulative P&L", f"{risk['cumulative_pnl']:+.2%}")
    c5.metric("Last Signal", f"{status['last_signal_score']:+.3f}")


def _render_position(db: Database) -> None:
    st.subheader("Open Position")
    pos = open_position_summary(db)
    if pos is None:
        st.info("No open position")
        return
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Side", pos["side"].upper())
    c2.metric("Entry", f"${pos['entry_price']:.2f}")
    c3.metric("Stop Loss", f"${pos['stop_loss']:.2f}" if pos.get("stop_loss") else "—")
    c4.metric("Take Profit", f"${pos['take_profit']:.2f}" if pos.get("take_profit") else "—")
    meta = []
    if pos.get("trailing_active"):
        meta.append(f"Trailing @ ${pos['trailing_stop']:.2f}")
    if pos.get("partial_taken"):
        meta.append("Partial profit taken")
    if meta:
        st.caption(" · ".join(meta))


def _render_system_panel(status: dict, env: dict) -> None:
    st.subheader("System Status")
    c1, c2, c3, c4 = st.columns(4)
    if status["is_alive"]:
        secs = status["seconds_since_heartbeat"] or 0
        c1.metric("Heartbeat", f"{secs:.0f}s ago")
    else:
        c1.metric("Heartbeat", "OFFLINE")
    c2.metric("Trading", "PAUSED" if status["paused"] else "ACTIVE")
    c3.metric("Bar Source", "websocket" if status["stream_mode"] else "polling")
    model_label = Path(status["model_path"]).name if status["model_path"] else "—"
    c4.metric("Model", model_label)

    env_caption = " · ".join(
        f"{name}: {'✓' if present else '✗'}"
        for name, present in env.items()
    )
    st.caption(f"Env: {env_caption}")


def _render_controls(db: Database, bus: ControlBus, has_position: bool) -> None:
    st.subheader("Controls")

    if "confirm_action" not in st.session_state:
        st.session_state.confirm_action = None

    confirming = st.session_state.confirm_action

    if confirming in ("kill_switch", "shutdown"):
        st.warning(f"Type **YES** to confirm `{confirming}` (or click Cancel).")
        c1, c2 = st.columns([3, 1])
        with c1:
            typed = st.text_input("Confirm", key=f"confirm_input_{confirming}", label_visibility="collapsed")
        with c2:
            cancelled = st.button("Cancel", key="confirm_cancel")
        if typed == "YES":
            cid = bus.submit(confirming, created_by="dashboard")
            st.success(f"Submitted {confirming} (#{cid})")
            st.session_state.confirm_action = None
        elif cancelled:
            st.session_state.confirm_action = None
        st.divider()

    c1, c2, c3 = st.columns(3)
    with c1:
        if st.button("Pause", use_container_width=True, disabled=False):
            cid = bus.submit("pause")
            st.success(f"Pause submitted (#{cid})")
        if st.button("Resume", use_container_width=True):
            cid = bus.submit("resume")
            st.success(f"Resume submitted (#{cid})")
        if st.button("Close Position", use_container_width=True, disabled=not has_position):
            cid = bus.submit("close_position")
            st.success(f"Close submitted (#{cid})")
    with c2:
        if st.button("Refresh Calendar", use_container_width=True):
            cid = bus.submit("refresh_calendar")
            st.success(f"Calendar refresh submitted (#{cid})")
        if st.button("Reload Model", use_container_width=True):
            cid = bus.submit("reload_model")
            st.success(f"Reload submitted (#{cid})")
        if st.button("Reconcile Broker ↔ DB", use_container_width=True):
            cid = bus.submit("reconcile")
            st.success(f"Reconcile submitted (#{cid})")
    with c3:
        if st.button("⚠ KILL SWITCH", type="primary", use_container_width=True):
            st.session_state.confirm_action = "kill_switch"
            st.rerun()
        if st.button("Shutdown Loop", use_container_width=True):
            st.session_state.confirm_action = "shutdown"
            st.rerun()


def _render_command_log(db: Database) -> None:
    st.subheader("Recent Commands")
    df = recent_commands(db, limit=15)
    if df.empty:
        st.caption("No control commands yet.")
        return
    st.dataframe(df, use_container_width=True, hide_index=True)


def _render_order_events(db: Database) -> None:
    st.subheader("Order/Fill Events")
    df = recent_orders(db, limit=25)
    if df.empty:
        st.caption("No order events yet.")
        return
    st.dataframe(df, use_container_width=True, hide_index=True)


def _render_log_tail(log_path: str, n: int = LOG_TAIL_LINES) -> None:
    st.subheader("Live Log Tail")
    p = Path(log_path)
    if not p.exists():
        st.caption(f"{log_path} not found yet.")
        return
    try:
        with p.open("r", encoding="utf-8", errors="replace") as f:
            lines = f.readlines()[-n:]
    except Exception as e:
        st.error(f"Failed to read log: {e}")
        return
    st.code("".join(lines), language="log")


def _render_equity_curve(db: Database, starting_equity: float) -> None:
    st.subheader("Equity Curve")
    df = equity_curve(db, starting_equity=starting_equity)
    if df.empty:
        st.info("No closed trades yet")
        return
    chart_df = df[["exit_time", "equity"]].set_index("exit_time")
    st.line_chart(chart_df)


def _render_signals(db: Database) -> None:
    st.subheader("Signal Distribution (last 30 days)")
    df = signal_distribution_df(db, n_days=30)
    if df.empty:
        st.info("No signal history yet")
        return
    c1, c2 = st.columns([1, 2])
    with c1:
        st.metric("Count", len(df))
        st.metric("Mean", f"{df['score'].mean():+.3f}")
        st.metric("Std", f"{df['score'].std():.3f}")
    with c2:
        hist = df["score"].value_counts(bins=20, sort=False).sort_index()
        hist.index = [f"{iv.mid:+.2f}" for iv in hist.index]
        st.bar_chart(hist)


def _render_divergence(db: Database) -> None:
    """Z-score live signal mean/std against the persisted backtest baseline."""
    from src.broker.metrics import TradeMetrics
    from src.model.baseline import load_baseline

    st.subheader("Live ↔ Backtest Drift")
    baseline = load_baseline("config/signal_baseline.json")
    if baseline is None:
        st.caption("No baseline. Run `python -m src.model.compute_baseline` to enable drift detection.")
        return
    metrics = TradeMetrics(db)
    div = metrics.backtest_divergence(n_days=30)
    if div["live_n"] == 0:
        st.caption(f"Baseline ready (n={baseline['n']}, mean={baseline['mean']:+.3f}). "
                   f"Live signal log empty — need data for drift comparison.")
        return
    c1, c2, c3 = st.columns(3)
    c1.metric("Live mean", f"{div['live_mean']:+.3f}",
              delta=f"vs {div['backtest_mean']:+.3f}")
    c2.metric("Mean Z-score", f"{div['mean_z']:+.2f}σ",
              delta="OK" if abs(div["mean_z"]) < 2 else "DRIFT", delta_color="inverse")
    c3.metric("Std ratio", f"{div['std_ratio']:.2f}×")
    st.caption(f"Baseline: n={baseline['n']}, computed {baseline.get('computed_at', '?')[:10]}, "
               f"model {Path(baseline.get('model_path', '?')).name}")


def _render_slippage(db: Database) -> None:
    st.subheader("Slippage (last 30 days)")
    df = slippage_trend(db, n_days=30)
    if df.empty:
        st.info("No execution events yet")
        return
    c1, c2 = st.columns(2)
    with c1:
        entries = df[df["event_type"] == "entry"]
        if not entries.empty:
            st.metric("Mean entry slip (bps)", f"{entries['slippage_bps'].mean():+.1f}")
            st.metric("Max entry slip (bps)", f"{entries['slippage_bps'].max():+.1f}")
    with c2:
        exits = df[df["event_type"] == "exit"]
        if not exits.empty:
            st.metric("Mean exit slip (bps)", f"{exits['slippage_bps'].mean():+.1f}")
            st.metric("Max exit slip (bps)", f"{exits['slippage_bps'].max():+.1f}")
    trend_df = df[["timestamp", "slippage_bps"]].set_index("timestamp")
    st.line_chart(trend_df)


def _render_trades(db: Database) -> None:
    st.subheader("Recent Trades")
    df = recent_trades(db, limit=20)
    if df.empty:
        st.info("No closed trades yet")
        return
    disp = df.copy()
    disp["pnl"] = disp["pnl"].map(lambda x: f"{x:+.2%}" if pd.notnull(x) else "")
    st.dataframe(disp, use_container_width=True, hide_index=True)


def main() -> None:
    args = _parse_args()

    st.set_page_config(page_title="SPY Bot Dashboard", layout="wide")

    try:
        config = load_config(args.config)
    except Exception as e:
        st.error(f"Failed to load config {args.config}: {e}")
        return

    db_path = config["data"]["db_path"]
    if not Path(db_path).exists():
        st.error(f"Database not found at {db_path}. Start the trading loop first.")
        return

    db = Database(db_path)
    bus = ControlBus(db)
    status = loop_status(db)
    env = env_check()
    pos = open_position_summary(db)

    _render_header(config, status)
    _render_system_panel(status, env)

    st.divider()
    _render_kpis(db, starting_equity=args.starting_equity)

    st.divider()
    _render_position(db)

    st.divider()
    _render_controls(db, bus, has_position=pos is not None)

    st.divider()
    _render_equity_curve(db, starting_equity=args.starting_equity)

    st.divider()
    _render_divergence(db)

    st.divider()
    col1, col2 = st.columns(2)
    with col1:
        _render_signals(db)
    with col2:
        _render_slippage(db)

    st.divider()
    _render_trades(db)

    st.divider()
    col_a, col_b = st.columns(2)
    with col_a:
        _render_command_log(db)
    with col_b:
        _render_order_events(db)

    st.divider()
    _render_log_tail(args.log_path)

    # Auto-refresh via rerun timer
    st.markdown(
        f"<script>setTimeout(() => window.location.reload(), {REFRESH_SECONDS * 1000});</script>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
