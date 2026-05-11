from __future__ import annotations

"""Streamlit dashboard — live monitoring + control plane for the SPY trading bot.

Run with:
    streamlit run src/broker/dashboard.py -- --config config/settings.yaml

The dashboard reads from the SQLite database the live trading loop writes to and
submits commands via the control bus (control_commands table) which the loop
polls every 5 seconds. It does NOT directly submit broker orders.

Layout is dense single-page: header → hero KPIs → health strip → equity curve
→ position/drift → grouped action panel → charts → collapsible reference tables.
"""

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

# Streamlit invokes this file directly, so the project root isn't on sys.path.
# Add it before importing anything from `src.*`.
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import pandas as pd
import streamlit as st

from src.broker.control_bus import ControlBus
from src.broker.dashboard_data import (
    account_info,
    autonomy_state,
    baseline_equity,
    closed_trades_recent,
    daily_equity_curve,
    env_check,
    equity_curve,
    format_countdown,
    ftmo_drawdown_state,
    last_trade_activity,
    load_btc_state,
    load_ftmo_progress,
    loop_status,
    market_state,
    open_position_summary,
    performance_by_symbol,
    performance_summary,
    recent_commands,
    recent_orders,
    recent_trades,
    risk_state,
    set_baseline_equity,
    signal_distribution_df,
    slippage_trend,
    spy_intraday_bars,
    system_status,
)
from src.broker.job_manager import JobManager, SUPERVISOR_KINDS
from src.config import load_config
from src.data.database import Database


REFRESH_SECONDS = 30
STARTING_EQUITY = 100_000.0
LOG_TAIL_LINES = 80

# Trading-app palette — HSL-tuned for rich contrast on deep-dark backgrounds.
COLOR_PROFIT = "#34D399"   # emerald-400
COLOR_LOSS   = "#F87171"   # red-400
COLOR_WARN   = "#FBBF24"   # amber-400
COLOR_INFO   = "#60A5FA"   # blue-400
COLOR_MUTED  = "#6B7280"   # gray-500
COLOR_DANGER = "#EF4444"   # red-500


_CSS = """
<style>
  /* ── Google Font ── */
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

  /* ── Global ── */
  html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
  }
  .block-container {
    padding-top: 1.5rem; padding-bottom: 2rem; max-width: 1520px;
  }

  /* ── Glassmorphism card base ── */
  div[data-testid="stVerticalBlockBorderWrapper"] {
    background: rgba(255,255,255,0.025) !important;
    backdrop-filter: blur(12px) saturate(140%);
    -webkit-backdrop-filter: blur(12px) saturate(140%);
    border: 1px solid rgba(255,255,255,0.06) !important;
    border-radius: 14px !important;
    box-shadow: 0 4px 24px rgba(0,0,0,0.25),
                inset 0 1px 0 rgba(255,255,255,0.04);
    transition: box-shadow 0.3s ease, transform 0.3s ease;
  }
  div[data-testid="stVerticalBlockBorderWrapper"]:hover {
    box-shadow: 0 8px 32px rgba(0,0,0,0.35),
                inset 0 1px 0 rgba(255,255,255,0.06);
    transform: translateY(-1px);
  }

  /* ── Metric cards ── */
  div[data-testid="stMetric"] {
    background: linear-gradient(135deg, rgba(255,255,255,0.035) 0%, rgba(255,255,255,0.015) 100%);
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 12px;
    padding: 14px 18px;
    transition: all 0.3s ease;
    box-shadow: 0 2px 12px rgba(0,0,0,0.2);
  }
  div[data-testid="stMetric"]:hover {
    border-color: rgba(52,211,153,0.25);
    box-shadow: 0 4px 20px rgba(52,211,153,0.08), 0 2px 12px rgba(0,0,0,0.25);
  }
  div[data-testid="stMetricValue"] {
    font-size: 1.55rem; font-weight: 700; letter-spacing: -0.01em;
  }
  div[data-testid="stMetricLabel"] {
    opacity: 0.6; font-size: 0.72rem; font-weight: 600;
    text-transform: uppercase; letter-spacing: 0.06em;
  }
  div[data-testid="stMetricDelta"] {
    font-weight: 600;
  }

  /* ── Health strip — frosted glass panel ── */
  .health-strip {
    background: linear-gradient(135deg, rgba(255,255,255,0.03) 0%, rgba(255,255,255,0.01) 100%);
    backdrop-filter: blur(10px);
    -webkit-backdrop-filter: blur(10px);
    border-radius: 12px;
    padding: 14px 20px;
    margin: 8px 0 14px 0;
    border: 1px solid rgba(255,255,255,0.06);
    box-shadow: 0 2px 16px rgba(0,0,0,0.15);
    display: flex; flex-wrap: wrap; align-items: center; gap: 6px 0;
  }
  .health-strip .pill {
    display: inline-flex; align-items: center;
    margin-right: 20px; font-size: 0.82rem;
    padding: 4px 0;
  }
  .health-strip .pill .label {
    color: #6B7280; text-transform: uppercase;
    font-size: 0.65rem; font-weight: 600;
    letter-spacing: 0.07em; margin-right: 7px;
  }
  .health-strip .pill .value { font-weight: 600; }

  /* ── Header ── */
  .hdr {
    display: flex; align-items: center; gap: 14px;
    flex-wrap: wrap; padding-bottom: 2px;
  }
  .hdr h1 {
    margin: 0; font-size: 1.75rem; font-weight: 800;
    letter-spacing: -0.02em;
    background: linear-gradient(135deg, #E2E8F0 0%, #94A3B8 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    background-clip: text;
  }
  .hdr .badge {
    font-size: 0.7rem; font-weight: 700;
    padding: 3px 10px; border-radius: 6px;
    letter-spacing: 0.06em;
    backdrop-filter: blur(6px);
    -webkit-backdrop-filter: blur(6px);
    transition: all 0.2s ease;
  }
  .hdr .badge:hover { filter: brightness(1.15); }

  /* ── Live pulse dot ── */
  @keyframes pulse-glow {
    0%, 100% { box-shadow: 0 0 0 0 rgba(52,211,153,0.5); }
    50%      { box-shadow: 0 0 0 6px rgba(52,211,153,0); }
  }
  .live-dot {
    display: inline-block; width: 8px; height: 8px;
    border-radius: 50%; background: #34D399;
    margin-right: 5px; vertical-align: middle;
    animation: pulse-glow 2s ease-in-out infinite;
  }

  /* ── Section headers inside cards ── */
  div[data-testid="stVerticalBlockBorderWrapper"] h3 {
    font-size: 0.95rem; font-weight: 700;
    margin-top: 0; margin-bottom: 0.5rem;
    letter-spacing: -0.01em;
    color: #E2E8F0;
  }

  /* ── Subheader styling ── */
  .styled-subheader {
    font-size: 0.8rem; font-weight: 700;
    text-transform: uppercase; letter-spacing: 0.08em;
    color: #6B7280;
    border-bottom: 1px solid rgba(255,255,255,0.06);
    padding-bottom: 6px; margin-bottom: 12px;
  }

  /* ── Buttons — premium feel ── */
  button[kind="secondary"], button[kind="primary"] {
    border-radius: 10px !important;
    font-weight: 600 !important;
    letter-spacing: 0.02em !important;
    transition: all 0.25s ease !important;
  }
  button[kind="secondary"]:hover {
    border-color: rgba(52,211,153,0.4) !important;
    box-shadow: 0 2px 12px rgba(52,211,153,0.1) !important;
  }
  button[kind="primary"] {
    background: linear-gradient(135deg, #EF4444 0%, #DC2626 100%) !important;
    border: none !important;
    box-shadow: 0 2px 12px rgba(239,68,68,0.25) !important;
  }
  button[kind="primary"]:hover {
    box-shadow: 0 4px 20px rgba(239,68,68,0.4) !important;
    transform: translateY(-1px);
  }

  /* ── Expanders — cleaner look ── */
  details {
    border: 1px solid rgba(255,255,255,0.06) !important;
    border-radius: 12px !important;
    background: rgba(255,255,255,0.015) !important;
  }
  details summary {
    font-weight: 600; font-size: 0.88rem;
    letter-spacing: 0.01em;
  }

  /* ── Dataframes ── */
  [data-testid="stDataFrame"] {
    border-radius: 10px; overflow: hidden;
  }

  /* ── Divider ── */
  .section-divider {
    border: none; border-top: 1px solid rgba(255,255,255,0.05);
    margin: 20px 0;
  }

  /* ── Caption refinement ── */
  .stCaption, [data-testid="stCaptionContainer"] {
    opacity: 0.55; font-size: 0.75rem;
  }

  /* ── Scrollbar ── */
  ::-webkit-scrollbar { width: 6px; }
  ::-webkit-scrollbar-track { background: transparent; }
  ::-webkit-scrollbar-thumb { background: rgba(255,255,255,0.1); border-radius: 3px; }
  ::-webkit-scrollbar-thumb:hover { background: rgba(255,255,255,0.2); }
</style>
"""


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


def _badge(text: str, color: str, *, bold: bool = True) -> str:
    weight = "700" if bold else "500"
    return (f"<span class='badge' style='background:{color}18;color:{color};"
            f"border:1px solid {color}40;font-weight:{weight};"
            f"box-shadow:0 0 8px {color}10'>{text}</span>")


def _pill(label: str, value: str, *, value_color: str | None = None) -> str:
    color_attr = f"color:{value_color}" if value_color else ""
    return (f"<span class='pill'><span class='label'>{label}</span>"
            f"<span class='value' style='{color_attr}'>{value}</span></span>")


def _render_bot_intent_pill(
    intent: dict | None,
    bot_label: str,
    *,
    stale_after_hours: float = 2.0,
) -> None:
    """Render a one-line intent sentence with a color-coded direction badge.

    Color: green for long/held_long, red for short/held_short/halted, grey
    for flat or missing intent. A yellow stale tag is appended when the
    intent is older than ``stale_after_hours``.

    The stale threshold defaults to 2h (right for the equity bot's 15-min
    bar cadence). For BTC/forex which check signals at 1h intervals (or
    daily), pass a wider threshold — otherwise the pill marks healthy
    daily-cadence bots stale ~22 hrs/day, training the operator to ignore
    real stale alerts on the equity bot.
    """
    from datetime import datetime, timezone, timedelta

    if intent is None:
        st.markdown(
            f"<div style='padding:6px 0'><b>{bot_label}:</b> "
            f"<span style='color:{COLOR_MUTED}'>no intent recorded yet</span></div>",
            unsafe_allow_html=True,
        )
        return

    direction = intent.get("direction", "flat")
    reason = intent.get("reason", "")
    next_check = intent.get("next_check_utc")
    color_map = {
        "long": COLOR_PROFIT, "held_long": COLOR_PROFIT,
        "short": COLOR_DANGER, "held_short": COLOR_DANGER,
        "halted": COLOR_DANGER, "flat": COLOR_MUTED,
    }
    color = color_map.get(direction, COLOR_MUTED)

    stale_tag = ""
    ts_str = intent.get("ts")
    if ts_str:
        try:
            ts = datetime.fromisoformat(str(ts_str).replace("Z", "+00:00"))
            age = datetime.now(timezone.utc) - ts
            if age > timedelta(hours=stale_after_hours):
                stale_tag = (
                    f" <span style='color:{COLOR_WARN};font-size:11px'>"
                    f"(stale -- {int(age.total_seconds() / 3600)}h old)</span>"
                )
        except Exception:
            pass

    next_str = f" -- next check: {next_check}" if next_check else ""
    st.markdown(
        f"<div style='padding:6px 0'><b>{bot_label}:</b> "
        f"<span style='color:{color};font-weight:600;text-transform:uppercase'>"
        f"{direction.replace('_', ' ')}</span> -- {reason}"
        f"<span style='color:{COLOR_MUTED};font-size:11px'>{next_str}</span>"
        f"{stale_tag}</div>",
        unsafe_allow_html=True,
    )


def _render_header(config: dict, status: dict) -> None:
    from src.broker.mode import get_trading_mode
    display_mode, is_real_money = get_trading_mode(config)
    mode_color = COLOR_DANGER if is_real_money else COLOR_INFO
    badges = [_badge(display_mode, mode_color)]
    if status["is_alive"]:
        badges.append(f"<span class='badge' style='background:{COLOR_PROFIT}18;"
                      f"color:{COLOR_PROFIT};border:1px solid {COLOR_PROFIT}40;"
                      f"font-weight:700;box-shadow:0 0 8px {COLOR_PROFIT}10'>"
                      f"<span class='live-dot'></span>LIVE</span>")
    else:
        badges.append(_badge("OFFLINE", COLOR_MUTED))
    if status["paused"]:
        badges.append(_badge("PAUSED", COLOR_WARN))

    # Market session badge — right next to LIVE/PAPER so the operator can see
    # at a glance whether the bot CAN trade right now (it can't outside
    # regular hours regardless of supervisor state). When closed, embed a
    # countdown to the next open so the operator doesn't have to do mental
    # timezone math at 11pm trying to figure out when the next session is.
    mkt = market_state()
    if mkt["open"]:
        mkt_color = COLOR_PROFIT
    elif mkt["status"] == "PRE_MARKET":
        mkt_color = COLOR_WARN
    else:
        mkt_color = COLOR_MUTED
    mkt_label = mkt["label"]
    if not mkt["open"] and mkt["seconds_to_open"] > 0:
        mkt_label = f"{mkt_label} · OPENS IN {format_countdown(mkt['seconds_to_open'])}"
    badges.append(_badge(mkt_label, mkt_color))

    if status.get("fetch_circuit_tripped"):
        badges.append(_badge("DATA CIRCUIT", COLOR_DANGER))
    if status.get("signal_fallback_active"):
        badges.append(_badge("SIGNAL FALLBACK", COLOR_WARN))
    if status.get("atr_fallback_active"):
        age = status.get("atr_staleness_age_days")
        age_str = f" ({age}d)" if age is not None else ""
        badges.append(_badge(f"ATR FALLBACK{age_str}", COLOR_WARN))

    st.markdown(
        f"<div class='hdr'><h1>FTMO Trading Bot</h1>{''.join(badges)}</div>",
        unsafe_allow_html=True,
    )
    st.caption(
        f"Last refresh: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  ·  "
        f"auto-refresh every {REFRESH_SECONDS}s"
    )


def _render_hero_kpis(db: Database, starting_equity: float) -> None:
    """Five big metrics at the top — the at-a-glance row."""
    status = system_status(db)
    risk = risk_state(db)
    acct = account_info(db, fallback_equity=starting_equity)
    pos = open_position_summary(db)

    equity = acct["equity"]
    delta_pct = (equity / starting_equity - 1) if starting_equity else 0.0
    eq_label = "Equity (broker)" if acct["source"] == "broker" else "Equity (synthetic)"

    # Position summary — terse: "FLAT" or "LONG @ $478.20"
    if pos is None:
        pos_value = "FLAT"
        pos_delta = None
    else:
        side = pos["side"].upper() if pos.get("side") else "?"
        entry = pos.get("entry_price")
        pos_value = f"{side} @ ${entry:,.2f}" if entry else side
        pos_delta = None

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric(eq_label, f"${equity:,.2f}", delta=f"{delta_pct:+.2%}",
              delta_color="normal")
    c2.metric("Today's P&L", f"{status['realized_today_pct']:+.2%}",
              delta=f"{status['trades_today']} trades", delta_color="off")
    c3.metric("Cumulative P&L", f"{risk['cumulative_pnl']:+.2%}")
    c4.metric("Open Position", pos_value, delta=pos_delta)
    c5.metric("Last Signal", f"{status['last_signal_score']:+.3f}")

    if acct["source"] == "synthetic":
        st.caption(
            "Equity is synthetic — derived from `STARTING_EQUITY × (1 + closed_pnl).cumprod()`. "
            "Start the bot to begin recording real broker equity."
        )
    elif acct.get("age_seconds") is not None and acct["age_seconds"] > 120:
        st.caption(
            f"Broker equity is {acct['age_seconds']:.0f}s stale — heartbeat may be lagging."
        )


def _render_health_strip(status: dict, autonomy: dict, env: dict) -> None:
    """One condensed row of operational signals — heartbeat, model, regime, etc."""
    if status["is_alive"]:
        secs = status["seconds_since_heartbeat"] or 0
        hb = (f"{secs:.0f}s ago", COLOR_PROFIT if secs < 30 else COLOR_WARN)
    else:
        hb = ("OFFLINE", COLOR_MUTED)

    trading = ("PAUSED", COLOR_WARN) if status["paused"] else ("ACTIVE", COLOR_PROFIT)
    src = ("websocket", COLOR_INFO) if status["stream_mode"] else ("polling", COLOR_MUTED)
    model = (Path(status["model_path"]).name if status["model_path"] else "—",
             COLOR_INFO if status["model_path"] else COLOR_MUTED)

    regime = autonomy.get("regime") or "—"
    regime_color = {
        "trend_up": COLOR_PROFIT, "trend_down": COLOR_LOSS,
        "chop": COLOR_WARN, "crisis": COLOR_DANGER,
    }.get(regime, COLOR_MUTED)
    regime_str = (regime.upper().replace("_", " "), regime_color)

    strikes = autonomy.get("drift_strikes")
    z = autonomy.get("drift_last_z")
    if strikes is not None and z is not None:
        drift_color = COLOR_LOSS if abs(z) >= 3.0 else COLOR_PROFIT
        drift = (f"{strikes} strikes · |z|={abs(z):.2f}", drift_color)
    else:
        drift = ("—", COLOR_MUTED)

    mult = autonomy.get("adaptive_mult")
    if mult is not None:
        adapt_color = COLOR_WARN if mult > 1.0 else COLOR_PROFIT
        val = autonomy.get("adaptive_value")
        adapt = (f"×{mult:.2f}" + (f" → {val:.3f}" if val is not None else ""),
                 adapt_color)
    else:
        adapt = ("disabled", COLOR_MUTED)

    sharpe = autonomy.get("adaptive_sharpe")
    if sharpe is not None:
        sharpe_color = COLOR_PROFIT if sharpe > 0 else COLOR_LOSS
        sharpe_str = (f"{sharpe:+.2f}", sharpe_color)
    else:
        sharpe_str = ("—", COLOR_MUTED)

    pills = [
        _pill("Heartbeat", hb[0], value_color=hb[1]),
        _pill("Trading", trading[0], value_color=trading[1]),
        _pill("Bar Source", src[0], value_color=src[1]),
        _pill("Model", model[0], value_color=model[1]),
        _pill("Regime", regime_str[0], value_color=regime_str[1]),
        _pill("Drift", drift[0], value_color=drift[1]),
        _pill("Adaptive", adapt[0], value_color=adapt[1]),
        _pill("Live Sharpe", sharpe_str[0], value_color=sharpe_str[1]),
    ]
    env_pill = _pill(
        "Env",
        " ".join(f"{k.split('_')[0]}={'ok' if v else 'no'}" for k, v in env.items()),
    )
    pills.append(env_pill)

    st.markdown(
        f"<div class='health-strip'>{''.join(pills)}</div>",
        unsafe_allow_html=True,
    )


def _render_ftmo_panel(db: Database, config: dict) -> None:
    """FTMO Compliance panel — only rendered when provider == 'mt5'.

    Wrapped in try/except so a broker fetch failure does not crash the
    rest of the dashboard.
    """
    _broker_cfg = config["broker"]
    provider = _broker_cfg.get("provider", "alpaca")
    if provider != "mt5":
        return

    st.subheader("FTMO Compliance")
    try:
        _mt5_cfg = _broker_cfg.get("mt5", {})
        initial_balance = float(_mt5_cfg.get("challenge_initial_balance", 100_000.0))
        profit_target_pct = float(_mt5_cfg.get("profit_target_pct", 0.10))

        # Prefer live broker equity from the heartbeat-written state key;
        # fall back to initial_balance as a neutral placeholder when the
        # loop has not run yet.
        eq_raw = db.get_state("account_equity")
        equity = float(eq_raw) if eq_raw else initial_balance

        progress = load_ftmo_progress(
            db=db,
            provider="mt5",
            current_equity=equity,
            initial_balance=initial_balance,
            profit_target_pct=profit_target_pct,
        )
        col1, col2, col3 = st.columns(3)
        col1.metric(
            "Distance to daily loss",
            f"{progress['distance_to_daily_loss_pct']:.2%}",
        )
        col2.metric(
            "Distance to overall loss",
            f"{progress['distance_to_overall_loss_pct']:.2%}",
        )
        col3.metric(
            "Profit to target",
            f"{progress['profit_to_target_pct']:.0%}",
        )
        st.write(f"Daily loss baseline: ${progress['daily_loss_baseline']:,.2f}")
        st.write(f"Daily loss floor: ${progress['daily_loss_floor']:,.2f}")
        st.write(f"Overall loss floor: ${progress['overall_loss_floor']:,.2f}")

        # Consistency rule display.
        largest_pct = progress.get("largest_day_pct_of_total", 0.0)
        total_profit = progress.get("total_profit", 0.0)
        today_pnl = progress.get("today_realized_pnl", 0.0)
        consistency_violation = progress.get("consistency_violation", False)
        if consistency_violation:
            st.error(
                f"Consistency rule WARNING: today's realized PnL "
                f"${today_pnl:+,.2f} exceeds 50% of total challenge profit "
                f"${total_profit:,.2f} ({largest_pct:.0%}). "
                "FTMO may flag payout — consider reducing size."
            )
        else:
            st.write(
                f"Consistency: largest day {largest_pct:.0%} of total profit "
                f"${total_profit:,.2f} (limit: 50%)"
            )
    except Exception as e:
        st.error(f"FTMO Compliance panel error: {e}")


def _render_equity_curve(db: Database, starting_equity: float) -> None:
    st.markdown("<p class='styled-subheader'>Equity Curve</p>",
                unsafe_allow_html=True)
    acct = account_info(db, fallback_equity=starting_equity)
    df = equity_curve(db, starting_equity=starting_equity)

    # Prefer real equity from heartbeat: rebase the synthetic curve on the
    # broker's reported equity so the chart's last point matches the KPI.
    if df.empty:
        if acct["source"] == "broker":
            now = pd.Timestamp.now()
            df = pd.DataFrame({"exit_time": [now - pd.Timedelta(days=1), now],
                               "equity": [acct["equity"], acct["equity"]]})
        else:
            st.info("No closed trades yet — equity curve will appear once the bot trades.")
            return
    chart_df = df[["exit_time", "equity"]].set_index("exit_time")
    st.line_chart(chart_df, height=260)


def _render_position_card(db: Database) -> None:
    st.markdown("<p class='styled-subheader'>Open Position</p>",
                unsafe_allow_html=True)
    pos = open_position_summary(db)
    if pos is None:
        st.info("No open position")
        return
    side = pos["side"].upper()
    side_color = COLOR_PROFIT if pos["side"] == "long" else COLOR_LOSS
    st.markdown(
        f"<h3 style='margin:0;color:{side_color}'>{side} · ${pos['entry_price']:,.2f}</h3>",
        unsafe_allow_html=True,
    )
    c1, c2 = st.columns(2)
    c1.metric("Stop Loss", f"${pos['stop_loss']:.2f}" if pos.get("stop_loss") else "—")
    c2.metric("Take Profit", f"${pos['take_profit']:.2f}" if pos.get("take_profit") else "—")
    meta = []
    if pos.get("trailing_active"):
        meta.append(f"Trailing @ ${pos['trailing_stop']:.2f}")
    if pos.get("partial_taken"):
        meta.append("Partial profit taken")
    if pos.get("size"):
        meta.append(f"Size: {pos['size']:.4f}")
    if meta:
        st.caption(" · ".join(meta))


def _render_drift_card(db: Database) -> None:
    """Z-score live signal mean/std against the persisted backtest baseline."""
    from src.broker.metrics import TradeMetrics
    from src.model.baseline import load_baseline

    st.markdown("<p class='styled-subheader'>Live ↔ Backtest Drift</p>",
                unsafe_allow_html=True)
    baseline = load_baseline("config/signal_baseline.json")
    if baseline is None:
        st.info("No baseline. Run **Compute Baseline** to enable drift detection.")
        return
    metrics = TradeMetrics(db)
    # Use the SAME n_days as the live drift-check job so the operator sees
    # the same z-score the auto-pause uses. Mismatched windows (was 30 here
    # vs 7 in live_loop) made the dashboard show |z|=1.5 OK while live was
    # computing |z|=3.5 and approaching auto-pause.
    config_drift_n_days = 7
    drift_pause_z = 3.0
    try:
        from src.config import load_config
        live_cfg = load_config().get("live", {})
        config_drift_n_days = int(live_cfg.get("drift_check_n_days", 7))
        drift_pause_z = float(live_cfg.get("drift_auto_pause_z", 3.0))
    except Exception:
        pass
    div = metrics.backtest_divergence(n_days=config_drift_n_days)
    if div["live_n"] == 0:
        st.caption(f"Baseline ready (n={baseline['n']}, mean={baseline['mean']:+.3f}). "
                   "Live signal log empty — need data for drift comparison.")
        return
    c1, c2, c3 = st.columns(3)
    c1.metric("Live mean", f"{div['live_mean']:+.3f}",
              delta=f"vs {div['backtest_mean']:+.3f}")
    z_label = "OK" if abs(div["mean_z"]) < drift_pause_z else "DRIFT"
    c2.metric(f"Z-score (n_days={config_drift_n_days})",
              f"{div['mean_z']:+.2f}σ", delta=z_label,
              delta_color="inverse")
    c3.metric("Std ratio", f"{div['std_ratio']:.2f}×")
    st.caption(f"n={baseline['n']} · {baseline.get('computed_at', '?')[:10]} · "
               f"{Path(baseline.get('model_path', '?')).name}")


def _render_confirmation_flow(bus: ControlBus) -> None:
    """Shared confirmation prompt for destructive commands (kill/shutdown).

    Reads ``st.session_state.confirm_action`` set by either Basic or Advanced
    view and renders an inline 'Type YES' input. Used by both views so the
    safety prompt is identical regardless of where the operator clicked
    KILL SWITCH from.
    """
    if "confirm_action" not in st.session_state:
        st.session_state.confirm_action = None

    confirming = st.session_state.confirm_action
    if confirming not in ("kill_switch", "shutdown", "request_evaluation"):
        return

    with st.container(border=True):
        st.warning(f"Type **YES** to confirm `{confirming}` (or click Cancel).")
        cc1, cc2 = st.columns([3, 1])
        with cc1:
            typed = st.text_input("Confirm", key=f"confirm_input_{confirming}",
                                  label_visibility="collapsed")
        with cc2:
            cancelled = st.button("Cancel", key="confirm_cancel",
                                  use_container_width=True)
        if typed == "YES":
            # Kill switch and shutdown are broadcast actions — submit one
            # command per bot so all three claim and act on it (each bot's
            # poll filters by ``target``).  A single un-targeted command would
            # be claimed by whichever bot polled first, leaving the others
            # trading.
            targets = ("equity", "btc", "forex")
            if confirming == "request_evaluation":
                # FTMO phase evaluation requires every position closed and
                # all pending orders cleared (Clause 5.8.6). We achieve that
                # by broadcasting close_position followed by pause, which
                # uses existing per-bot handlers — no new command type to
                # implement on three runners.
                close_ids = [
                    bus.submit("close_position", created_by="dashboard",
                               target=t) for t in targets
                ]
                pause_ids = [
                    bus.submit("pause", created_by="dashboard", target=t)
                    for t in targets
                ]
                st.success(
                    f"Evaluation requested: {len(close_ids)} close + "
                    f"{len(pause_ids)} pause commands submitted. "
                    "Once all positions are flat, request the FTMO phase "
                    "evaluation in your client area."
                )
            else:
                ids = [
                    bus.submit(confirming, created_by="dashboard", target=t)
                    for t in targets
                ]
                st.success(
                    f"Submitted {confirming} to {len(targets)} bots "
                    f"(#{', #'.join(str(i) for i in ids)})"
                )
            # Clear BOTH the action flag AND the text-input session-state so
            # the next click can't re-fire instantly off the cached "YES"
            # value. Without this, Streamlit's widget cache replays "YES" on
            # the next render of confirm_input_*, bypassing the operator's
            # typed confirmation entirely.
            st.session_state.confirm_action = None
            for _k in ("confirm_input_kill_switch", "confirm_input_shutdown",
                       "confirm_input_request_evaluation"):
                st.session_state.pop(_k, None)
        elif cancelled:
            st.session_state.confirm_action = None
            for _k in ("confirm_input_kill_switch", "confirm_input_shutdown",
                       "confirm_input_request_evaluation"):
                st.session_state.pop(_k, None)


def _render_all_bots_card(jm: JobManager, *, is_live_mode: bool) -> None:
    """Multi-bot supervisor controls.

    Top: Start All / Stop All master buttons that spawn or terminate every
    configured supervisor (equity + BTC + forex) in one click. Below: a
    per-bot row with status, PID, restart count, and per-bot Start/Stop.
    """
    statuses = jm.all_supervisor_status()
    any_running = any(s["running"] for s in statuses.values())
    all_running = all(s["running"] for s in statuses.values())

    st.markdown("<p class='styled-subheader'>Bots</p>", unsafe_allow_html=True)
    running_count = sum(1 for s in statuses.values() if s["running"])
    st.caption(f"{running_count} of {len(statuses)} bots running.")

    master_a, master_b = st.columns(2)
    with master_a:
        if st.button(
            "▶  Start All", use_container_width=True,
            disabled=all_running, key="bots_start_all", type="primary",
        ):
            try:
                # Stream per-bot progress via st.status. Without this, the
                # dashboard appears frozen for ~5-15s while supervisors spawn —
                # operators clicked Start All twice thinking it didn't fire.
                results: dict[str, dict] = {}
                with st.status("Starting all bots...", expanded=True) as status:
                    for kind, cfg in SUPERVISOR_KINDS.items():
                        status.write(f"Starting {cfg['label']}...")
                        results[kind] = jm.start_supervisor(
                            live=is_live_mode, kind=kind,
                        )
                        ok = results[kind]["running"]
                        status.write(
                            f"  {cfg['label']}: {'running' if ok else 'FAILED'}"
                        )
                    started = [r["label"] for r in results.values() if r["running"]]
                    failed = [r["label"] for r in results.values() if not r["running"]]
                    if failed:
                        status.update(
                            label=f"Started {len(started)}/{len(results)} "
                            f"(failed: {', '.join(failed)})",
                            state="error", expanded=True,
                        )
                    else:
                        status.update(
                            label=f"All {len(started)} bots started",
                            state="complete", expanded=False,
                        )
                st.rerun()
            except Exception as exc:
                st.error(f"Start All failed: {exc}")
    with master_b:
        if st.button(
            "■  Stop All", use_container_width=True,
            disabled=not any_running, key="bots_stop_all",
        ):
            try:
                # Stop is the slow one — up to 15 s grace per bot before SIGKILL,
                # so all-three takes 30-45 s in the worst case. Without per-bot
                # progress the dashboard looks frozen and operators have clicked
                # Stop All multiple times during that window. st.status streams
                # each bot's transition so the UI stays honest.
                with st.status("Stopping all bots...", expanded=True) as status:
                    for kind, cfg in SUPERVISOR_KINDS.items():
                        sup = jm.supervisor_status(kind=kind)
                        if not sup["running"]:
                            status.write(f"  {cfg['label']}: already stopped")
                            continue
                        status.write(
                            f"Stopping {cfg['label']} (pid {sup['pid']}, "
                            f"up to 15s grace)..."
                        )
                        jm.stop_supervisor(kind=kind)
                        post = jm.supervisor_status(kind=kind)
                        if post["running"]:
                            status.write(
                                f"  {cfg['label']}: STILL RUNNING — kill failed"
                            )
                        else:
                            status.write(f"  {cfg['label']}: stopped")
                    final = jm.all_supervisor_status()
                    still_alive = [
                        SUPERVISOR_KINDS[k]["label"]
                        for k, s in final.items() if s["running"]
                    ]
                    if still_alive:
                        status.update(
                            label=f"Stop All partial — still running: "
                            f"{', '.join(still_alive)}",
                            state="error", expanded=True,
                        )
                    else:
                        status.update(
                            label="All bots stopped",
                            state="complete", expanded=False,
                        )
                st.rerun()
            except Exception as exc:
                st.error(f"Stop All failed: {exc}")

    # Per-bot rows.
    for kind, sup in statuses.items():
        st.markdown("---")
        badge = "RUNNING" if sup["running"] else "STOPPED"
        st.caption(
            f"**{sup['label']}** · {badge} · PID {sup['pid'] or '—'} · "
            f"restarts {sup['restart_count']}"
        )
        a, b = st.columns(2)
        with a:
            if st.button(
                "Start", use_container_width=True,
                disabled=sup["running"], key=f"bot_start_{kind}",
            ):
                try:
                    jm.start_supervisor(live=is_live_mode, kind=kind)
                    st.success(f"{sup['label']} started")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Start failed: {exc}")
        with b:
            if st.button(
                "Stop", use_container_width=True,
                disabled=not sup["running"], key=f"bot_stop_{kind}",
            ):
                try:
                    # Per-bot stop also takes up to 15s; same UX problem as
                    # Stop All. st.status keeps the operator in the loop.
                    with st.status(
                        f"Stopping {sup['label']} (up to 15s grace)...",
                        expanded=True,
                    ) as status:
                        jm.stop_supervisor(kind=kind)
                        post = jm.supervisor_status(kind=kind)
                        if post["running"]:
                            status.update(
                                label=f"{sup['label']}: STILL RUNNING — "
                                "kill failed",
                                state="error",
                            )
                        else:
                            status.update(
                                label=f"{sup['label']} stopped",
                                state="complete", expanded=False,
                            )
                    st.rerun()
                except Exception as exc:
                    st.error(f"Stop failed: {exc}")


# Backwards-compatible alias so any external caller still works. New code
# should call _render_all_bots_card directly.
def _render_bot_process_card(jm: JobManager, *, is_live_mode: bool) -> None:
    _render_all_bots_card(jm, is_live_mode=is_live_mode)


_BROADCAST_TARGETS = ("equity", "btc", "forex")


def _broadcast(bus: ControlBus, command: str) -> list[int]:
    """Submit ``command`` once per bot. Returns the list of command ids."""
    return [bus.submit(command, target=t) for t in _BROADCAST_TARGETS]


def _render_trading_card(bus: ControlBus, *, has_position: bool) -> None:
    """Trading-side controls — Pause / Resume / Close Position.

    Broadcasts to all three bots (equity/btc/forex) — earlier behaviour
    only targeted equity, leaving the operator with no way to pause BTC
    or forex from this panel even though both have control-bus handlers.
    """
    st.markdown("<p class='styled-subheader'>Trading</p>",
                unsafe_allow_html=True)
    st.caption("Pause/resume entry decisions, or flatten now (all bots).")
    if st.button("Pause", use_container_width=True, key="trade_pause"):
        ids = _broadcast(bus, "pause")
        st.success(f"Pause submitted to {len(ids)} bots (#{', #'.join(str(i) for i in ids)})")
    if st.button("Resume", use_container_width=True, key="trade_resume"):
        ids = _broadcast(bus, "resume")
        st.success(f"Resume submitted to {len(ids)} bots (#{', #'.join(str(i) for i in ids)})")
    if st.button("Close Position", use_container_width=True,
                 disabled=not has_position, key="trade_close"):
        ids = _broadcast(bus, "close_position")
        st.success(f"Close submitted to {len(ids)} bots (#{', #'.join(str(i) for i in ids)})")


def _render_danger_card() -> None:
    """Kill switch + shutdown + request-evaluation — all gated by YES confirm.

    Request Evaluation is grouped here because it's a broadcast action that
    flattens every position and pauses entries. It belongs alongside Kill
    Switch in the safety-prompt flow even though it's used at the *end* of
    a successful challenge phase, not during a problem.
    """
    st.markdown("<p class='styled-subheader'>Danger Zone</p>",
                unsafe_allow_html=True)
    st.caption("All require typing **YES** to confirm.")
    if st.button("KILL SWITCH", type="primary",
                 use_container_width=True, key="danger_kill"):
        st.session_state.confirm_action = "kill_switch"; st.rerun()
    if st.button("Shutdown Loop", use_container_width=True,
                 key="danger_shutdown"):
        st.session_state.confirm_action = "shutdown"; st.rerun()
    if st.button("Request FTMO Evaluation",
                 use_container_width=True, key="danger_request_eval"):
        st.session_state.confirm_action = "request_evaluation"; st.rerun()


def _render_basic_actions(
    db: Database,
    bus: ControlBus,
    jm: JobManager,
    *,
    has_position: bool,
    is_live_mode: bool,
) -> None:
    """Three-card row for Basic view: Bot · Trading · Danger.

    Excludes Ops (Reload Model / Refresh Calendar / Reconcile) and
    Maintenance Jobs (Retrain / Baseline) — those are only surfaced in
    Advanced view since they're rarely needed during normal operation.
    """
    _render_confirmation_flow(bus)
    g1, g2, g3 = st.columns(3)
    with g1:
        with st.container(border=True):
            _render_bot_process_card(jm, is_live_mode=is_live_mode)
    with g2:
        with st.container(border=True):
            _render_trading_card(bus, has_position=has_position)
    with g3:
        with st.container(border=True):
            _render_danger_card()


def _render_action_panel(
    db: Database,
    bus: ControlBus,
    jm: JobManager,
    *,
    has_position: bool,
    is_live_mode: bool,
) -> None:
    """All control buttons grouped by purpose in bordered containers.

    Five groups: Bot (process), Trading (positions), Ops (operational
    refreshes), Danger (kill/shutdown), Maintenance Jobs (long-running).
    Confirmation flow for kill/shutdown is preserved.
    """
    _render_confirmation_flow(bus)

    # Row 1 — four action groups side by side. Cards reused from Basic view
    # so button keys + behavior stay identical.
    g1, g2, g3, g4 = st.columns(4)
    with g1:
        with st.container(border=True):
            _render_bot_process_card(jm, is_live_mode=is_live_mode)
    with g2:
        with st.container(border=True):
            _render_trading_card(bus, has_position=has_position)
    with g3:
        with st.container(border=True):
            st.markdown("<p class='styled-subheader'>Ops</p>",
                        unsafe_allow_html=True)
            st.caption("Reload model from disk, reconcile state ↔ broker. "
                       "Calendar refresh is manual (gov-direct workflow).")
            if st.button("Reload Model", use_container_width=True, key="ops_reload"):
                # Model reload is equity-bot-only (LightGBM model not shared
                # with BTC/forex), so unicast is correct here.
                cid = bus.submit("reload_model"); st.success(f"Reload submitted (#{cid})")
            if st.button("Reconcile", use_container_width=True, key="ops_reconcile"):
                # Broadcast to all three bots — each has its own reconcile
                # handler that verifies state vs. broker.
                ids = _broadcast(bus, "reconcile")
                st.success(f"Reconcile submitted to all bots (#{', #'.join(str(i) for i in ids)})")
    with g4:
        with st.container(border=True):
            _render_danger_card()

    # Row 2 — maintenance jobs (separate; long-running, full width).
    with st.container(border=True):
        st.markdown("<p class='styled-subheader'>Maintenance Jobs</p>",
                    unsafe_allow_html=True)
        st.caption(
            "Retrain runs the full walk-forward pipeline (~30 minutes). "
            "Baseline is quick. Both are independent subprocesses — work "
            "even when the bot is stopped. Calendar refresh is manual: "
            "edit config/economic_calendar.json from gov sources."
        )
        m1, m2 = st.columns(2)
        with m1:
            running_retrain = jm.is_running("retrain")
            label = "Retrain Running..." if running_retrain else "Retrain Now"
            if st.button(label, use_container_width=True,
                         disabled=running_retrain, key="job_retrain"):
                row = jm.submit_job("retrain",
                                    [sys.executable, "-m", "scripts.retrain_scheduler"])
                st.success(f"Retrain submitted (#{row.id})"); st.rerun()
        with m2:
            running_base = jm.is_running("compute_baseline")
            label = "Baseline Running..." if running_base else "Compute Baseline"
            if st.button(label, use_container_width=True,
                         disabled=running_base, key="job_baseline"):
                row = jm.submit_job("compute_baseline",
                                    [sys.executable, "-m", "src.model.compute_baseline"])
                st.success(f"Baseline submitted (#{row.id})"); st.rerun()
        # Calendar refresh is manual (gov-direct workflow): operator edits
        # config/economic_calendar.json from Fed/BLS/BEA/ECB/BoJ/BoE sources.
        # No dashboard button — see StaticFileProvider docstring for URLs.


def _render_signal_chart(db: Database) -> None:
    st.markdown("<p class='styled-subheader'>Signal Distribution (30d)</p>",
                unsafe_allow_html=True)
    df = signal_distribution_df(db, n_days=30)
    if df.empty:
        st.info("No signal history yet")
        return
    s1, s2, s3 = st.columns(3)
    s1.metric("Count", len(df))
    s2.metric("Mean", f"{df['score'].mean():+.3f}")
    s3.metric("Std", f"{df['score'].std():.3f}")
    hist = df["score"].value_counts(bins=20, sort=False).sort_index()
    hist.index = [f"{iv.mid:+.2f}" for iv in hist.index]
    st.bar_chart(hist, height=200)


def _render_slippage_chart(db: Database) -> None:
    st.markdown("<p class='styled-subheader'>Slippage (30d)</p>",
                unsafe_allow_html=True)
    df = slippage_trend(db, n_days=30)
    if df.empty:
        st.info("No execution events yet")
        return
    entries = df[df["event_type"] == "entry"]
    exits = df[df["event_type"] == "exit"]
    s1, s2 = st.columns(2)
    if not entries.empty:
        s1.metric("Mean entry slip (bps)", f"{entries['slippage_bps'].mean():+.1f}")
    if not exits.empty:
        s2.metric("Mean exit slip (bps)", f"{exits['slippage_bps'].mean():+.1f}")
    trend_df = df[["timestamp", "slippage_bps"]].set_index("timestamp")
    st.line_chart(trend_df, height=200)


def _make_price_chart(
    bars: pd.DataFrame,
    *,
    title: str,
    overlays: list[tuple[str, str]] | None = None,
    markers: pd.DataFrame | None = None,
    height: int = 280,
) -> None:
    """Render a price chart with optional overlay lines and entry/exit markers.

    ``bars`` columns: ``timestamp``, ``close``.
    ``overlays``: list of ``(column_name, legend_label)`` to plot as additional lines.
    ``markers``: frame with ``timestamp``, ``price``, ``side`` ('entry'/'exit').
    Empty ``bars`` -> renders an info box; never raises.
    """
    import plotly.graph_objects as go

    if bars is None or bars.empty:
        st.info(f"{title}: no chart data available")
        return

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=bars["timestamp"], y=bars["close"], name="close",
        mode="lines", line={"color": "#1f77b4", "width": 1.5},
    ))
    if overlays:
        for col, label in overlays:
            if col in bars.columns:
                fig.add_trace(go.Scatter(
                    x=bars["timestamp"], y=bars[col], name=label,
                    mode="lines", line={"width": 1, "dash": "dot"},
                ))
    if markers is not None and not markers.empty:
        entries = markers[markers["side"] == "entry"]
        exits = markers[markers["side"] == "exit"]
        if not entries.empty:
            fig.add_trace(go.Scatter(
                x=entries["timestamp"], y=entries["price"], name="entry",
                mode="markers", marker={"symbol": "triangle-up", "size": 10, "color": "#2ca02c"},
            ))
        if not exits.empty:
            fig.add_trace(go.Scatter(
                x=exits["timestamp"], y=exits["price"], name="exit",
                mode="markers", marker={"symbol": "triangle-down", "size": 10, "color": "#d62728"},
            ))
    fig.update_layout(
        title=title, height=height, margin={"l": 20, "r": 20, "t": 30, "b": 20},
        showlegend=True, legend={"orientation": "h"},
    )
    st.plotly_chart(fig, use_container_width=True)


def _render_recent_trades_table(db: Database) -> None:
    st.markdown("<p class='styled-subheader'>Recent Trades</p>",
                unsafe_allow_html=True)
    df = recent_trades(db, limit=20)
    if df.empty:
        st.caption("No closed trades yet.")
        return
    disp = df.copy()
    disp["pnl"] = disp["pnl"].map(lambda x: f"{x:+.2%}" if pd.notnull(x) else "")
    st.dataframe(disp, use_container_width=True, hide_index=True)


def _render_performance_section(db: Database, initial_balance: float) -> None:
    """Headline KPIs + equity curve + per-symbol breakdown.

    Reads from ``daily_snapshots`` and ``closed_trades`` (populated by the
    daily_snapshot job, which pulls MT5 history). The legacy ``trades`` table
    isn't written by production paths, so this is the real perf view.
    """
    _render_inactivity_pill(db)
    _render_ftmo_drawdown_pill(db, initial_balance)

    summary = performance_summary(db)
    if summary["n_trades"] == 0:
        st.caption(
            "No closed trades yet. The daily snapshot job runs at 17:00 ET "
            "and pulls MT5 deal history."
        )

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Closed trades", summary["n_trades"])
    k2.metric("Win rate", f"{summary['win_rate']*100:.1f}%")
    k3.metric("Total P/L", f"${summary['total_pnl']:+,.2f}")
    k4.metric("Expectancy", f"${summary['expectancy']:+,.2f}")
    k5.metric(
        "Best / Worst",
        f"${summary['best']:+,.0f} / ${summary['worst']:+,.0f}",
    )


def _render_ftmo_drawdown_pill(db: Database, initial_balance: float) -> None:
    """FTMO 8-10% stagnation tracker.

    Clause 12.2.3(b) of FTMO US T&C terminates the account if equity stays
    in the -8% to -10% band for 30 days. We display:
      - current DD vs initial $100K
      - days in the danger band so far
      - colored band so the operator sees the runway

    No auto-flatten on entry to the band: locking realized losses + pausing
    new entries is exactly how stagnation termination is triggered.
    """
    state = ftmo_drawdown_state(db, initial_balance=initial_balance)
    status = state["status"]
    if status == "unknown" or state["drawdown_pct"] is None:
        st.caption(
            "FTMO drawdown tracker: no snapshot data yet. Activates after "
            "the daily_snapshot job has at least one row."
        )
        return

    dd = state["drawdown_pct"] * 100
    days = state["days_in_danger"]
    days_left = max(0, 30 - days)
    color_map = {
        "green": "#34D399",
        "yellow": "#FBBF24",
        "orange": "#FB923C",
        "red": "#F87171",
    }
    color = color_map.get(status, "#9CA3AF")

    if status in ("green", "yellow"):
        body = f"{dd:.2f}% drawdown · within safe band"
    elif status == "orange":
        body = (f"{dd:.2f}% drawdown · day {days} of 30-day danger window · "
                f"{days_left}d before stagnation termination")
    else:  # red
        body = (f"{dd:.2f}% drawdown · day {days} of 30-day window · "
                f"FTMO TERMINATION IMMINENT — manual review required")

    st.markdown(
        f"<div style='border-left: 4px solid {color}; padding: 8px 12px; "
        f"margin-bottom: 12px; background: rgba(255,255,255,0.03); "
        f"border-radius: 4px;'>"
        f"<b>FTMO drawdown band:</b> {body}"
        f"</div>",
        unsafe_allow_html=True,
    )


def _render_inactivity_pill(db: Database) -> None:
    """FTMO 30-day inactivity countdown.

    Clause 12.2.3(a) of FTMO US T&C: account is terminated if no simulated
    trade is opened for 30 consecutive days. Slow trend strategies routinely
    sit on a single position for >30 days, so we surface a countdown — green
    until 15d, yellow 15-25d, red 25+ — as a manual escalation prompt.
    """
    info = last_trade_activity(db)
    days = info["days_ago"]
    status = info["status"]

    if status == "unknown" or days is None:
        st.caption(
            "Inactivity tracker: no entry data yet. "
            "Will activate after the first MT5 entry or first daily snapshot run."
        )
        return

    days_left = max(0, 30 - days)
    color_map = {"green": "#34D399", "yellow": "#FBBF24", "red": "#F87171"}
    color = color_map.get(status, "#9CA3AF")
    label = "FTMO inactivity"
    body = f"{days}d since last entry · {days_left}d until 30-day rule"
    if status == "red":
        body += " · OPEN A TRADE OR ACCOUNT WILL TERMINATE"
    st.markdown(
        f"<div style='border-left: 4px solid {color}; padding: 8px 12px; "
        f"margin-bottom: 12px; background: rgba(255,255,255,0.03); "
        f"border-radius: 4px;'>"
        f"<b>{label}:</b> {body}"
        f"</div>",
        unsafe_allow_html=True,
    )

    eq = daily_equity_curve(db, n_days=90)
    if not eq.empty:
        chart_df = eq.set_index("snapshot_date")[["equity", "balance"]]
        st.markdown("**Equity curve (90 days)**")
        st.line_chart(chart_df, height=240)
    else:
        st.caption("Equity curve will appear after the first daily snapshot.")

    by_sym = performance_by_symbol(db)
    with st.expander("Per-symbol breakdown", expanded=False):
        if by_sym.empty:
            st.caption("No closed trades yet.")
        else:
            disp = by_sym.copy()
            disp["win_rate"] = disp["win_rate"].map(lambda x: f"{x*100:.1f}%")
            disp["total_pnl"] = disp["total_pnl"].map(lambda x: f"${x:+,.2f}")
            disp["expectancy"] = disp["expectancy"].map(lambda x: f"${x:+,.2f}")
            st.dataframe(disp, use_container_width=True, hide_index=True)

    with st.expander("Recent closed trades (MT5 history)", expanded=False):
        ct = closed_trades_recent(db, limit=50)
        if ct.empty:
            st.caption("No closed trades yet.")
        else:
            disp = ct.copy()
            for col in ("open_price", "close_price"):
                disp[col] = disp[col].map(lambda x: f"{x:,.5f}")
            for col in ("profit", "commission", "swap", "net_pnl"):
                disp[col] = disp[col].map(lambda x: f"${x:+,.2f}")
            st.dataframe(disp, use_container_width=True, hide_index=True)


def _render_orders_table(db: Database) -> None:
    df = recent_orders(db, limit=25)
    if df.empty:
        st.caption("No order events yet.")
        return
    st.dataframe(df, use_container_width=True, hide_index=True)


def _render_commands_table(db: Database) -> None:
    df = recent_commands(db, limit=15)
    if df.empty:
        st.caption("No control commands yet.")
        return
    st.dataframe(df, use_container_width=True, hide_index=True)


def _render_jobs_table(jm: JobManager) -> None:
    rows = jm.list_recent(limit=10)
    if not rows:
        st.caption("No jobs submitted yet.")
        return
    data = []
    for r in rows:
        duration = ""
        if r.started_at and r.ended_at:
            try:
                s = datetime.fromisoformat(r.started_at)
                e = datetime.fromisoformat(r.ended_at)
                duration = f"{(e - s).total_seconds():.0f}s"
            except ValueError:
                pass
        data.append({
            "id": r.id, "name": r.name, "status": r.status,
            "pid": r.pid or "", "started": (r.started_at or "")[:19],
            "duration": duration,
            "exit": r.exit_code if r.exit_code is not None else "",
        })
    st.dataframe(pd.DataFrame(data), use_container_width=True, hide_index=True)
    options = {f"#{r.id} {r.name} ({r.status})": r.id for r in rows}
    pick = st.selectbox("Inspect log", list(options.keys()), key="job_inspect_pick")
    if pick:
        log = jm.tail_log(options[pick], n_lines=80)
        st.code(log or "No output yet.", language="log")


def _render_log_tail(log_path: str, n: int = LOG_TAIL_LINES) -> None:
    p = Path(log_path)
    if not p.exists():
        st.caption(f"{log_path} not found yet.")
        return
    try:
        # Reverse-read the last ~64KB of the file rather than loading the whole
        # file (trading.log can grow to hundreds of MB across weeks; the prior
        # readlines() pulled all of it into memory each refresh). Buffer is
        # generous enough that 100 lines almost always fits.
        size = p.stat().st_size
        block = min(size, max(64 * 1024, n * 512))
        with p.open("rb") as f:
            f.seek(size - block)
            data = f.read(block)
        lines = data.decode("utf-8", errors="replace").splitlines()[-n:]
    except Exception as e:
        st.error(f"Failed to read log: {e}")
        return
    st.code("\n".join(lines), language="log")


@st.cache_data(ttl=60, show_spinner=False)
def _cached_spy_intraday(period: str = "5d", interval: str = "15m") -> pd.DataFrame:
    """yfinance pull cached for 60s so the 30s page refresh doesn't hammer it.

    Cache is keyed by (period, interval) — the basic view always uses
    ('5d', '15m'). 60s TTL is short enough that the chart stays responsive
    to live moves without exceeding yfinance's rate limit on a 30s refresh.
    """
    return spy_intraday_bars(period=period, interval=interval)


@st.cache_data(ttl=60, show_spinner=False)
def _cached_equity_chart(n_days: int, db_path: str, yf_symbol: str) -> pd.DataFrame:
    """60s cache to match _cached_spy_intraday's pattern. ``db_path`` is
    included in the cache key so different DB paths cache independently
    (test isolation). ``yf_symbol`` keys the cache so MT5 (^GSPC) and
    Alpaca (SPY) modes don't share cache rows."""
    from src.broker.dashboard_data import load_equity_chart
    db = Database(db_path)
    try:
        return load_equity_chart(db, n_days=n_days, yf_symbol=yf_symbol)
    finally:
        db.close()


def _equity_chart_yf_symbol(config: dict) -> str:
    """Pick the right yfinance ticker for the equity-bot chart.

    Alpaca mode → SPY ETF (matches what the bot trades).
    MT5 mode (US500.sim CFD) → ^GSPC cash index (the primary series the
    model uses; SPY ETF and US500 CFD diverge intraday around dividends
    and ETF-arb windows).
    """
    provider = config.get("broker", {}).get("provider", "alpaca")
    return "^GSPC" if provider == "mt5" else "SPY"


@st.cache_data(ttl=60, show_spinner=False)
def _cached_btc_chart(n_days: int) -> pd.DataFrame:
    from src.broker.dashboard_data import load_btc_chart
    return load_btc_chart(n_days=n_days)


@st.cache_data(ttl=60, show_spinner=False)
def _cached_forex_chart(symbol: str, n_days: int) -> pd.DataFrame:
    from src.broker.dashboard_data import load_forex_chart
    return load_forex_chart(symbol, n_days=n_days)


def _render_forex_bot_section(db: Database, config: dict) -> None:
    """Forex bot section -- only when provider == 'mt5'.

    Three small-multiple charts (one per pair from broker.forex.pairs), each
    with its own intent pill above. Replaces the forex half of the legacy
    `_render_btc_panel`.
    """
    if config.get("broker", {}).get("provider", "alpaca") != "mt5":
        return
    fx_cfg = config.get("broker", {}).get("forex", {})
    pairs = fx_cfg.get("pairs", [])
    # Two views of each symbol: the raw broker symbol (e.g. "GBPJPY.sim")
    # which is what runners use as state-key suffixes, and the stripped
    # version used to build yfinance chart tickers. Mixing them broke
    # forex intent + position-marker lookups on the demo .sim suffix —
    # the dashboard would query ``mt5_forex:last_intent:GBPJPY`` while
    # the runner persisted ``mt5_forex:last_intent:GBPJPY.sim``.
    raw_symbols: list[str] = [
        str(p["symbol"]) for p in pairs if p.get("symbol")
    ]
    if not raw_symbols:
        # No pairs configured -- nothing to render.
        return

    with st.expander("Forex Bot", expanded=False):
        try:
            from src.broker.dashboard_data import (
                load_bot_intent, load_forex_state, load_open_position_marker,
            )
            cols = st.columns(len(raw_symbols))
            for col, raw_sym in zip(cols, raw_symbols):
                chart_sym = raw_sym.replace(".sim", "")  # for yfinance only
                with col:
                    intent = load_bot_intent(db, f"mt5_forex:last_intent:{raw_sym}")
                    # Forex runner checks daily; intent only refreshes
                    # after the daily cron. 26h threshold gives a normal
                    # 24h cadence + grace.
                    _render_bot_intent_pill(intent, chart_sym, stale_after_hours=26)
                    chart_df = _cached_forex_chart(chart_sym, 120)
                    marker_dict = load_open_position_marker(db, f"mt5_forex:position:{raw_sym}")
                    markers = pd.DataFrame([marker_dict]) if marker_dict else None
                    _make_price_chart(
                        chart_df,
                        title=f"{chart_sym} -- daily",
                        overlays=[("fast_ma", "fast"), ("slow_ma", "slow")],
                        markers=markers,
                        height=220,
                    )

            # Positions table preserved from old _render_btc_panel.
            fx = load_forex_state(db)
            positions = fx.get("positions", {})
            if positions:
                rows = []
                for sym, pos in positions.items():
                    rows.append({
                        "Symbol": sym,
                        "Lots": f"{pos.get('lots', 0.0):.4f}",
                        "Entry": f"{pos.get('entry_price', 0.0):.5f}",
                        "Stop": f"{pos.get('sl_price', 0.0):.5f}" if pos.get("sl_price") else "--",
                        "Entry time": str(pos.get("entry_time", "?"))[:19],
                    })
                st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
            else:
                st.caption("No open forex positions.")
            last_check = fx.get("last_check")
            if last_check:
                st.caption(f"Last signal check: {str(last_check)[:19]} UTC")
        except Exception as exc:
            st.error(f"Forex bot section error: {exc}")


def _render_btc_bot_section(db: Database, config: dict) -> None:
    """BTC bot section -- only when provider == 'mt5'.

    Intent pill + BTC daily chart with fast/slow MA overlay + currently-open
    position marker + position fields. Replaces the BTC half of the legacy
    `_render_btc_panel`.
    """
    if config.get("broker", {}).get("provider", "alpaca") != "mt5":
        return
    with st.expander("BTC Bot", expanded=False):
        try:
            from src.broker.dashboard_data import (
                load_bot_intent, load_btc_state, load_open_position_marker,
            )
            intent = load_bot_intent(db, "mt5_btc:last_intent")
            # BTC runner checks signals at the daily cron; 26h threshold
            # accommodates that cadence + a small grace.
            _render_bot_intent_pill(intent, "BTC", stale_after_hours=26)

            chart_df = _cached_btc_chart(120)
            marker_dict = load_open_position_marker(db, "mt5_btc:btc_position")
            markers = pd.DataFrame([marker_dict]) if marker_dict else None
            _make_price_chart(
                chart_df,
                title="BTCUSD -- daily",
                overlays=[("fast_ma", "fast MA"), ("slow_ma", "slow MA")],
                markers=markers,
            )

            # Existing position fields (preserved from old _render_btc_panel).
            btc = load_btc_state(db)
            pos = btc.get("position")
            if pos:
                col1, col2, col3 = st.columns(3)
                col1.metric("Side", "LONG")
                col2.metric("Lots", f"{pos.get('lots', 0.0):.4f}")
                col3.metric("Entry", f"${pos.get('entry_price', 0.0):,.2f}")
                if pos.get("sl_price"):
                    st.caption(
                        f"Stop-loss: ${pos['sl_price']:,.2f}   "
                        f"Entry time: {str(pos.get('entry_time', '?'))[:19]}"
                    )
            else:
                st.caption("No open BTC position.")

            last_check = btc.get("last_check")
            if last_check:
                st.caption(f"Last signal check: {str(last_check)[:19]} UTC")
        except Exception as exc:
            st.error(f"BTC bot section error: {exc}")


def _render_equity_bot_section(db: Database, config: dict) -> None:
    """Equity bot section -- intent pill + SPY chart with signal-score band
    and entry/exit markers from the trades table. Wrapped in try/except so
    a render failure cannot take down the rest of the dashboard."""
    from src.broker.dashboard_data import (
        load_bot_intent, load_equity_trade_markers,
    )
    yf_symbol = _equity_chart_yf_symbol(config)
    section_label = "S&P 500 (^GSPC)" if yf_symbol == "^GSPC" else "SPY"
    with st.expander(f"Equity Bot ({section_label})", expanded=False):
        try:
            intent = load_bot_intent(db, "last_intent")
            _render_bot_intent_pill(intent, "Equity")
            db_path = config.get("data", {}).get("db_path", "data/trading.db")
            chart_df = _cached_equity_chart(60, db_path, yf_symbol)
            markers = load_equity_trade_markers(db)
            overlays = [("signal_score", "signal score")] if "signal_score" in chart_df.columns else None
            _make_price_chart(
                chart_df,
                title=f"{section_label} -- daily",
                overlays=overlays,
                markers=markers,
            )
        except Exception as exc:
            st.error(f"Equity bot section error: {exc}")


def _render_basic_intent_strip(db: Database, config: dict) -> None:
    """Compact strip of intent pills for the basic view -- equity always; BTC
    and per-pair forex only when provider == 'mt5'. No charts in basic view.
    """
    from src.broker.dashboard_data import load_bot_intent
    is_mt5 = config.get("broker", {}).get("provider", "alpaca") == "mt5"

    _render_bot_intent_pill(load_bot_intent(db, "last_intent"), "Equity")
    if is_mt5:
        _render_bot_intent_pill(
            load_bot_intent(db, "mt5_btc:last_intent"),
            "BTC", stale_after_hours=26,
        )
        pairs = config.get("broker", {}).get("forex", {}).get("pairs", [])
        for p in pairs:
            raw_sym = str(p.get("symbol", ""))
            chart_sym = raw_sym.replace(".sim", "")
            if raw_sym:
                _render_bot_intent_pill(
                    load_bot_intent(db, f"mt5_forex:last_intent:{raw_sym}"),
                    chart_sym, stale_after_hours=26,
                )


def _render_spy_chart(db: Database) -> None:
    """SPY candlestick + volume chart with active position's risk levels overlaid.

    Operator's primary lens during paper/live: see where price is going,
    where stops/targets sit, what the bot was thinking. Candlesticks beat a
    line chart here because at 15-min granularity the wicks tell you where
    intraday volatility is touching your stops — a line chart hides that.

    Volume subplot underneath gives the "is this move happening on real
    flow" context. Weekend + after-hours gaps are hidden via rangebreaks
    so the chart shows ~5 trading days of dense bars rather than 5
    calendar days with 70% of the width as flat gaps.

    Empty SPY data (yfinance outage) renders an info notice instead of an
    error so a transient fetch failure doesn't blank the whole basic view.
    """
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    df = _cached_spy_intraday("5d", "15m")
    if df.empty:
        st.info("SPY intraday data unavailable (yfinance fetch failed). Refreshing...")
        return

    pos = open_position_summary(db)
    last_price = float(df["close"].iloc[-1])

    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        row_heights=[0.78, 0.22],
    )

    # ── Candlesticks ─────────────────────────────────────────────────────
    fig.add_trace(
        go.Candlestick(
            x=df["timestamp"],
            open=df["open"], high=df["high"],
            low=df["low"], close=df["close"],
            name="SPY",
            increasing=dict(line=dict(color=COLOR_PROFIT, width=1),
                            fillcolor=COLOR_PROFIT),
            decreasing=dict(line=dict(color=COLOR_LOSS, width=1),
                            fillcolor=COLOR_LOSS),
            hovertext=[f"O ${o:.2f}<br>H ${h:.2f}<br>L ${l:.2f}<br>C ${c:.2f}"
                       for o, h, l, c in zip(df["open"], df["high"],
                                              df["low"], df["close"])],
            hoverinfo="text+x",
        ),
        row=1, col=1,
    )

    # ── Volume bars ──────────────────────────────────────────────────────
    if "volume" in df.columns:
        vol_colors = [COLOR_PROFIT if c >= o else COLOR_LOSS
                      for o, c in zip(df["open"], df["close"])]
        fig.add_trace(
            go.Bar(
                x=df["timestamp"], y=df["volume"],
                marker_color=vol_colors,
                marker_line_width=0,
                opacity=0.55,
                name="Volume",
                hovertemplate="Vol %{y:,.0f}<extra></extra>",
            ),
            row=2, col=1,
        )

    # ── Position overlays (entry / SL / TP / trailing) ───────────────────
    if pos is not None:
        side_color = COLOR_PROFIT if pos.get("side") == "long" else COLOR_LOSS
        # Each overlay carries (price, label, color, dash). We draw lines
        # AND a right-edge annotation with a colored background so the
        # label is unambiguous against the candle wicks.
        levels: list[tuple[float, str, str, str]] = []
        if pos.get("entry_price"):
            levels.append((pos["entry_price"], "ENTRY", side_color, "solid"))
        if pos.get("stop_loss"):
            levels.append((pos["stop_loss"], "STOP LOSS", COLOR_DANGER, "dash"))
        if pos.get("take_profit"):
            levels.append((pos["take_profit"], "TAKE PROFIT", COLOR_PROFIT, "dash"))
        if pos.get("trailing_active") and pos.get("trailing_stop"):
            levels.append((pos["trailing_stop"], "TRAILING", COLOR_WARN, "dot"))

        for price, label, color, style in levels:
            fig.add_hline(
                y=price,
                line=dict(color=color, width=2, dash=style),
                row=1, col=1,
                annotation_text=f"<b>{label}</b> ${price:.2f}",
                annotation_position="top right",
                annotation_font=dict(color="#0F172A", size=11),
                annotation_bgcolor=color,
                annotation_bordercolor=color,
                annotation_borderwidth=1,
                annotation_borderpad=4,
            )

    # ── Last-price marker on the right edge ──────────────────────────────
    fig.add_hline(
        y=last_price,
        line=dict(color=COLOR_INFO, width=1, dash="dot"),
        row=1, col=1,
        annotation_text=f"<b>${last_price:.2f}</b>",
        annotation_position="bottom right",
        annotation_font=dict(color="#0F172A", size=12),
        annotation_bgcolor=COLOR_INFO,
        annotation_bordercolor=COLOR_INFO,
        annotation_borderwidth=1,
        annotation_borderpad=4,
    )

    # ── Hide weekend + after-hours gaps so candles are dense ─────────────
    # Without rangebreaks, a 5-calendar-day chart shows 2 days of weekend
    # + 17.5 hours/day of after-hours = ~70% empty white space. With them,
    # the chart is dense bars from market open to close, day after day.
    rangebreaks = [
        dict(bounds=["sat", "mon"]),                     # weekends
        dict(bounds=[16, 9.5], pattern="hour"),          # after-hours (4pm-9:30am ET)
    ]
    fig.update_xaxes(rangebreaks=rangebreaks, row=1, col=1)
    fig.update_xaxes(rangebreaks=rangebreaks, row=2, col=1)

    # ── Layout ───────────────────────────────────────────────────────────
    fig.update_layout(
        height=560,
        margin=dict(l=10, r=110, t=10, b=10),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#E5E7EB", family="Inter, sans-serif"),
        showlegend=False,
        hovermode="x unified",
        xaxis_rangeslider_visible=False,  # candlestick adds one by default
        bargap=0.15,
    )
    fig.update_xaxes(
        gridcolor="rgba(255,255,255,0.05)",
        showspikes=True, spikemode="across", spikesnap="cursor",
        spikecolor="rgba(255,255,255,0.2)", spikethickness=1,
    )
    fig.update_yaxes(
        gridcolor="rgba(255,255,255,0.05)",
        tickformat="$,.2f", row=1, col=1,
    )
    fig.update_yaxes(
        gridcolor="rgba(255,255,255,0.05)",
        showticklabels=False, row=2, col=1,  # volume axis labels are noise
    )

    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    # ── Price-vs-stops summary line ──────────────────────────────────────
    # Operator gets the "how close are we to a stop" answer without
    # having to read the chart axes precisely.
    if pos is not None and pos.get("entry_price"):
        entry = pos["entry_price"]
        side_sign = 1 if pos.get("side") == "long" else -1
        unrealized = (last_price - entry) / entry * side_sign
        bits = [f"Last **${last_price:,.2f}** · Unrealized **{unrealized:+.2%}**"]
        if pos.get("stop_loss"):
            sl_dist = (last_price - pos["stop_loss"]) / last_price * side_sign
            bits.append(f"to SL: **{sl_dist:+.2%}**")
        if pos.get("take_profit"):
            tp_dist = (pos["take_profit"] - last_price) / last_price * side_sign
            bits.append(f"to TP: **{tp_dist:+.2%}**")
        st.caption(" · ".join(bits))
    else:
        # No position → still show a one-liner with last price + last signal
        # so the operator sees the bot is observing the market.
        sys_status = system_status(db)
        st.caption(
            f"Last **${last_price:,.2f}** · Last signal "
            f"**{sys_status['last_signal_score']:+.3f}** · No open position"
        )


def _render_basic_hero(
    db: Database,
    jm: JobManager,
    *,
    status: dict,
    pos: dict | None,
    starting_equity: float,
) -> None:
    """Four-tile status bar — the at-a-glance answers an operator needs.

    Bot status comes first (left) because that determines whether the
    other tiles are real-time or stale. Equity / Position / Today's P&L
    follow because that's the order an operator scans for "is the bot
    healthy and making money?".

    Replaces the 5-metric hero in the old basic view (which mixed status
    with money) — separating the "is it alive" question from the dollar
    figures keeps each tile single-purpose.
    """
    sup = jm.supervisor_status()
    sup_running = sup["running"]

    if sup_running and status["is_alive"]:
        bot_label, bot_color = "RUNNING", COLOR_PROFIT
    elif sup_running and not status["is_alive"]:
        bot_label, bot_color = "STARTING", COLOR_WARN
    elif not sup_running and status["is_alive"]:
        # Heartbeat fresh but no supervisor PID is recorded/alive.  This
        # happens when the bot was launched manually (terminal) instead of
        # via the dashboard, or when the bot's supervisor died but the bot
        # itself is still trading.  The bot is operationally fine — it's
        # processing bars and writing heartbeats.  The only loss is the
        # supervisor's auto-restart-on-crash safety net.  Yellow not red:
        # it's a degraded mode, not a failure.
        bot_label, bot_color = "RUNNING (no supervisor)", COLOR_WARN
    else:
        bot_label, bot_color = "STOPPED", COLOR_MUTED

    if status.get("paused"):
        bot_label, bot_color = "PAUSED", COLOR_WARN

    sys_status = system_status(db)
    risk = risk_state(db)
    acct = account_info(db, fallback_equity=starting_equity)
    equity = acct["equity"]
    # Baseline: auto-initialize from the broker's first real equity reading
    # so the % delta means "change since the bot started watching the account",
    # not "change vs an arbitrary CLI default". Synthetic equity (no broker
    # data yet) doesn't seed the baseline — it'd lock it to the placeholder.
    seed = equity if acct["source"] == "broker" else None
    baseline = baseline_equity(db, current_equity=seed)
    if baseline and baseline > 0:
        delta_pct = (equity / baseline) - 1
        delta_label = "since baseline"
    else:
        delta_pct = 0.0
        delta_label = "awaiting first equity"

    if pos is None:
        pos_label, pos_color = "FLAT", COLOR_MUTED
    else:
        side = (pos.get("side") or "?").upper()
        entry = pos.get("entry_price")
        pos_label = f"{side} @ ${entry:,.2f}" if entry else side
        pos_color = COLOR_PROFIT if pos.get("side") == "long" else COLOR_LOSS

    today_pct = sys_status["realized_today_pct"]
    today_color = COLOR_PROFIT if today_pct > 0 else (COLOR_LOSS if today_pct < 0 else COLOR_MUTED)

    def _tile(label: str, value: str, value_color: str, sub: str = "") -> str:
        sub_html = f"<div style='font-size:11px;color:{COLOR_MUTED};margin-top:4px'>{sub}</div>" if sub else ""
        return (
            "<div style='padding:18px 20px;background:rgba(255,255,255,0.02);"
            "border:1px solid rgba(255,255,255,0.06);border-radius:12px'>"
            f"<div style='font-size:11px;color:{COLOR_MUTED};text-transform:uppercase;"
            f"letter-spacing:0.6px;font-weight:600'>{label}</div>"
            f"<div style='font-size:24px;color:{value_color};font-weight:700;"
            f"margin-top:6px;line-height:1.1'>{value}</div>"
            f"{sub_html}</div>"
        )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        sub = (f"hb {status['seconds_since_heartbeat']:.0f}s ago"
               if status.get("seconds_since_heartbeat") is not None else "no heartbeat")
        st.markdown(_tile("Bot", bot_label, bot_color, sub), unsafe_allow_html=True)
    with c2:
        # Color the delta sub-text by sign so a glance tells you "up or down".
        # When no baseline yet (delta=0, no broker reading), show neutral text.
        if baseline:
            delta_color = (COLOR_PROFIT if delta_pct > 0
                           else COLOR_LOSS if delta_pct < 0 else COLOR_MUTED)
            sub = (f"<span style='color:{delta_color}'>{delta_pct:+.2%}</span> "
                   f"<span style='color:{COLOR_MUTED}'>{delta_label}</span>")
        else:
            sub = f"<span style='color:{COLOR_MUTED}'>{delta_label}</span>"
        st.markdown(_tile("Equity", f"${equity:,.0f}", COLOR_INFO, sub),
                    unsafe_allow_html=True)
    with c3:
        st.markdown(_tile("Position", pos_label, pos_color,
                          f"cum P&L {risk['cumulative_pnl']:+.2%}"),
                    unsafe_allow_html=True)
    with c4:
        st.markdown(_tile("Today", f"{today_pct:+.2%}", today_color,
                          f"{sys_status['trades_today']} trades · "
                          f"signal {sys_status['last_signal_score']:+.2f}"),
                    unsafe_allow_html=True)


def _render_basic_action_row(
    bus: ControlBus,
    jm: JobManager,
    *,
    has_position: bool,
    is_live_mode: bool,
    sup_running: bool,
    paused: bool,
) -> None:
    """Three primary action buttons + a pause/resume toggle.

    Replaces the old three-card panel (Bot Process / Trading / Danger Zone
    with 8 buttons total). Most operator actions on a normal day are:
    start the bot, close out a position, or hit the kill switch. Anything
    else (Restart, Reload Model, Reconcile) lives in Advanced view.
    """
    _render_confirmation_flow(bus)

    a1, a2, a3 = st.columns(3)
    with a1:
        if sup_running:
            if st.button("⏹  Stop Bot", use_container_width=True,
                         key="basic_stop", type="secondary"):
                try:
                    jm.stop_supervisor()
                    st.success("Stop sent — bot will exit within 15s"); st.rerun()
                except Exception as exc:
                    st.error(f"Stop failed: {exc}")
        else:
            if st.button("▶  Start Bot", use_container_width=True,
                         key="basic_start", type="primary"):
                try:
                    jm.start_supervisor(live=is_live_mode)
                    st.success("Bot starting"); st.rerun()
                except Exception as exc:
                    st.error(f"Start failed: {exc}")
    with a2:
        if st.button("✕  Close Position", use_container_width=True,
                     disabled=not has_position, key="basic_close"):
            # Broadcast to all three bots. Previously this defaulted to
            # target="equity" (control_bus.submit default), silently leaving
            # BTC and forex untouched — an operator-trust violation in the
            # worst possible moment (stress flatten).
            ids = _broadcast(bus, "close_position")
            st.success(f"Close submitted to all bots (#{', #'.join(str(i) for i in ids)})")
    with a3:
        if st.button("☠  KILL SWITCH", use_container_width=True,
                     type="primary", key="basic_kill"):
            st.session_state.confirm_action = "kill_switch"; st.rerun()

    # Pause/resume — small, separate row. Pausing only blocks new entries,
    # exits still fire. Most operators rarely use this, so it stays
    # subordinate to the three primary actions above.
    pause_label = "▶ Resume Trading" if paused else "⏸ Pause Trading"
    pause_cmd = "resume" if paused else "pause"
    if st.button(pause_label, use_container_width=False, key="basic_pause"):
        # Same as close_position above: broadcast to all bots, not equity-only.
        ids = _broadcast(bus, pause_cmd)
        st.success(f"{pause_cmd.title()} submitted to all bots (#{', #'.join(str(i) for i in ids)})")
        st.rerun()


def _render_basic_view(
    db: Database,
    bus: ControlBus,
    jm: JobManager,
    config: dict,
    *,
    status: dict,
    pos: dict | None,
    is_live_mode: bool,
    starting_equity: float,
) -> None:
    """Streamlined day-to-day operator view.

    Shows only what the operator looks at every day: bot status, equity,
    position, today's P&L (top row), the SPY price with TP/SL overlaid
    (the chart that answers "where is price relative to my stops"), and
    three primary action buttons. Anything diagnostic (drift, slippage,
    job history, log tail, ops controls) lives in Advanced view.
    """
    sup = jm.supervisor_status()

    _render_header(config, status)
    _render_basic_hero(db, jm, status=status, pos=pos,
                       starting_equity=starting_equity)

    _render_ftmo_panel(db, config)

    _render_basic_intent_strip(db, config)

    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown("<p class='styled-subheader'>SPY · last 5 days (15m bars)</p>",
                    unsafe_allow_html=True)
        _render_spy_chart(db)

    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
    _render_basic_action_row(
        bus, jm,
        has_position=pos is not None,
        is_live_mode=is_live_mode,
        sup_running=sup["running"],
        paused=status.get("paused", False),
    )

    # Settings expander — rare actions that shouldn't crowd the main view.
    # Reset Baseline lives here because operators only run it after a
    # withdrawal / paper-account swap / re-zeroing for a new test period.
    with st.expander("⚙ Settings", expanded=False):
        acct = account_info(db, fallback_equity=starting_equity)
        current_baseline = baseline_equity(db)
        bcol1, bcol2 = st.columns([2, 1])
        with bcol1:
            if current_baseline:
                st.caption(
                    f"Equity baseline: **${current_baseline:,.2f}**  ·  "
                    f"current: **${acct['equity']:,.2f}**  ·  "
                    f"delta would reset to **0.00%**"
                )
            else:
                st.caption(
                    "No baseline yet — will auto-set on first broker equity reading."
                )
        with bcol2:
            if st.button("Reset Baseline", use_container_width=True,
                         key="basic_reset_baseline",
                         disabled=acct["source"] != "broker"):
                # Empty string clears the persisted key; baseline_equity() then
                # re-initializes from the current broker equity on next render.
                set_baseline_equity(db, 0.0)
                st.success(
                    f"Baseline cleared — re-initializing from current "
                    f"equity (${acct['equity']:,.2f}) on next refresh."
                )
                st.rerun()


def _render_advanced_view(
    db: Database,
    bus: ControlBus,
    jm: JobManager,
    config: dict,
    *,
    status: dict,
    autonomy: dict,
    env: dict,
    pos: dict | None,
    is_live_mode: bool,
    starting_equity: float,
    log_path: str,
) -> None:
    """Full diagnostic view: everything from Basic plus health strip,
    drift card, ops + maintenance buttons, signal/slippage charts, all
    reference tables, and the live log tail."""
    _render_header(config, status)
    _render_hero_kpis(db, starting_equity=starting_equity)
    _render_health_strip(status, autonomy, env)
    _render_equity_curve(db, starting_equity=starting_equity)

    pcol, dcol = st.columns(2)
    with pcol:
        with st.container(border=True):
            _render_position_card(db)
    with dcol:
        with st.container(border=True):
            _render_drift_card(db)

    _render_ftmo_panel(db, config)
    _render_equity_bot_section(db, config)
    _render_btc_bot_section(db, config)
    _render_forex_bot_section(db, config)

    st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)
    _render_action_panel(db, bus, jm, has_position=pos is not None,
                         is_live_mode=is_live_mode)

    st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)
    sigcol, slipcol = st.columns(2)
    with sigcol:
        with st.container(border=True):
            _render_signal_chart(db)
    with slipcol:
        with st.container(border=True):
            _render_slippage_chart(db)

    st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)
    st.markdown("<p class='styled-subheader'>Performance</p>",
                unsafe_allow_html=True)
    _mt5_cfg_perf = config.get("broker", {}).get("mt5", {})
    _initial_balance_perf = float(_mt5_cfg_perf.get("challenge_initial_balance", starting_equity))
    _render_performance_section(db, initial_balance=_initial_balance_perf)

    st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)
    st.markdown("<p class='styled-subheader'>Reference</p>",
                unsafe_allow_html=True)
    with st.expander("Recent Trades", expanded=False):
        _render_recent_trades_table(db)
    with st.expander("Order/Fill Events", expanded=False):
        _render_orders_table(db)
    with st.expander("Command Audit Log", expanded=False):
        _render_commands_table(db)
    with st.expander("Job History", expanded=False):
        _render_jobs_table(jm)
    with st.expander(f"Live Log Tail ({LOG_TAIL_LINES} lines)", expanded=False):
        _render_log_tail(log_path)


def main() -> None:
    args = _parse_args()

    st.set_page_config(page_title="FTMO Bot Dashboard", layout="wide")
    st.markdown(_CSS, unsafe_allow_html=True)

    try:
        config = load_config(args.config)
    except Exception as e:
        st.error(f"Failed to load config {args.config}: {e}")
        return

    db_path = config["data"]["db_path"]
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    db = Database(db_path)
    db.create_tables()

    bus = ControlBus(db)
    jm = JobManager(db)
    jm.reconcile()
    # Re-bind to supervisors the dashboard didn't spawn (e.g. user launched
    # `python -m scripts.run_forever` in a terminal). Without this, manual
    # launches show as ORPHAN despite fresh heartbeats.
    jm.adopt_running_supervisors()

    status = loop_status(db)
    env = env_check()
    autonomy = autonomy_state(db)
    pos = open_position_summary(db)
    _b = config["broker"]
    _p = _b.get("provider", "alpaca")
    _ps = _b.get(_p, _b)
    is_live_mode = "paper" not in _ps.get("base_url", _b.get("base_url", "paper"))

    # View selector — defaults to Basic. Persists across auto-refreshes
    # via the radio's session_state key so the operator's choice sticks.
    view = st.radio(
        "View", ["Basic", "Advanced"],
        horizontal=True,
        key="dashboard_view",
        label_visibility="collapsed",
    )

    if view == "Basic":
        _render_basic_view(
            db, bus, jm, config,
            status=status, pos=pos, is_live_mode=is_live_mode,
            starting_equity=args.starting_equity,
        )
    else:
        _render_advanced_view(
            db, bus, jm, config,
            status=status, autonomy=autonomy, env=env, pos=pos,
            is_live_mode=is_live_mode,
            starting_equity=args.starting_equity,
            log_path=args.log_path,
        )

    # Auto-refresh via Streamlit's native rerun — preserves session_state and
    # avoids the form-double-submission risk of window.location.reload().
    # Sleep + rerun on the server side rather than full page reload on the
    # client; click events on Pause/Kill/etc. land cleanly because the form
    # POST completes before rerun fires.
    #
    # Skip when SPY_BOT_DASHBOARD_NO_REFRESH=1 is set so the AppTest smoke
    # tests (which run the script synchronously) don't burn 30s + RerunException
    # per render. Real Streamlit runs leave the env var unset.
    import os as _os
    if _os.environ.get("SPY_BOT_DASHBOARD_NO_REFRESH") != "1":
        time.sleep(REFRESH_SECONDS)
        st.rerun()


if __name__ == "__main__":
    main()
