from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path

# Streamlit invokes this file directly, so the project root isn't on sys.path.
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import pandas as pd
import streamlit as st

from src.broker.control_bus import ControlBus
from src.broker.dashboard_data import (
    account_info,
    build_open_positions_rows,
    closed_trades_recent,
    load_bot_intent,
    load_btc_state,
    load_forex_state,
    load_ftmo_progress,
    load_open_exposure_pct,
    load_shadow_summary,
    loop_status,
    open_position_summary,
    recent_commands,
    system_status,
)
from src.broker.job_manager import JobManager, SUPERVISOR_KINDS
from src.config import load_config
from src.data.database import Database


REFRESH_SECONDS = 30
DEFAULT_STARTING_EQUITY = 200_000.0
LOG_TAIL_LINES = 80


# ---------------------------------------------------------------------------
# Args
# ---------------------------------------------------------------------------


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/settings.yaml")
    parser.add_argument("--starting-equity", type=float, default=DEFAULT_STARTING_EQUITY)
    parser.add_argument("--log-path", default="trading.log")
    args, _ = parser.parse_known_args()
    return args


def _now_utc() -> datetime:
    return datetime.now(timezone.utc)


def _fmt_money(value: float | None, *, sign: bool = False) -> str:
    if value is None:
        return "—"
    if sign and value > 0:
        return f"+${value:,.2f}"
    if value < 0:
        return f"-${abs(value):,.2f}"
    return f"${value:,.2f}"


def _fmt_pct(value: float | None, *, decimals: int = 2, sign: bool = True) -> str:
    if value is None:
        return "—"
    fmt = f"{{:+.{decimals}f}}%" if sign else f"{{:.{decimals}f}}%"
    return fmt.format(value)


def _format_age(seconds: float | None) -> str:
    if seconds is None:
        return "never"
    if seconds < 60:
        return f"{int(seconds)}s ago"
    if seconds < 3600:
        return f"{int(seconds / 60)}m ago"
    if seconds < 86400:
        return f"{int(seconds / 3600)}h ago"
    return f"{int(seconds / 86400)}d ago"


# ---------------------------------------------------------------------------
# Header — title, account, mode, refresh time
# ---------------------------------------------------------------------------


def _render_header(config: dict, status: dict) -> None:
    broker = config.get("broker", {})
    provider = broker.get("provider", "alpaca")
    mode_raw = broker.get(provider, {}).get("mode", "demo")
    mode = mode_raw.upper()
    server = broker.get(provider, {}).get("server", "")
    initial_balance = broker.get("mt5", {}).get("challenge_initial_balance")

    # Title row
    cols = st.columns([4, 1])
    with cols[0]:
        st.title("FTMO Bot Mission Control")
        sub = f"Provider: **{provider}** · Mode: **{mode}**"
        if server:
            sub += f" · Server: **{server}**"
        if initial_balance:
            sub += f" · Initial: **${int(initial_balance):,}**"
        st.caption(sub)
    with cols[1]:
        hb_age = status.get("seconds_since_heartbeat")
        is_alive = status.get("is_alive", False)
        if is_alive:
            st.success(f"Loop alive · hb {_format_age(hb_age)}")
        elif hb_age is not None:
            st.error(f"Loop stale · hb {_format_age(hb_age)}")
        else:
            st.warning("No heartbeat yet")


# ---------------------------------------------------------------------------
# Status hero — 5 KPIs in a row
# ---------------------------------------------------------------------------


def _render_status_hero(
    db: Database, config: dict, *, starting_equity: float
) -> None:
    broker = config.get("broker", {})
    initial_balance = float(
        broker.get("mt5", {}).get("challenge_initial_balance") or starting_equity
    )
    profit_target_pct_cfg = float(
        broker.get("mt5", {}).get("profit_target_pct", 0.10)
    )
    daily_loss_pct_cfg = float(broker.get("mt5", {}).get("daily_loss_pct", 0.05))
    info = account_info(db, fallback_equity=initial_balance)
    equity = info["equity"]
    pct_from_start = (equity - initial_balance) / initial_balance * 100

    # FTMO floor distances (broker-side baseline, scoped to mt5 provider).
    try:
        progress = load_ftmo_progress(
            db,
            provider="mt5",
            current_equity=equity,
            initial_balance=initial_balance,
            profit_target_pct=profit_target_pct_cfg,
            daily_loss_pct=daily_loss_pct_cfg,
        )
        daily_loss_dist_pct = progress.get("distance_to_daily_loss_pct")
        overall_loss_dist_pct = progress.get("distance_to_overall_loss_pct")
        profit_to_target_pct = progress.get("profit_to_target_pct")
    except Exception:
        daily_loss_dist_pct = None
        overall_loss_dist_pct = None
        profit_to_target_pct = None

    # Open exposure across all bots (replaces Today's P&L — for a trend-
    # following stack, today's realized P&L is $0 the vast majority of days
    # because positions hold for weeks/months; current exposure is the
    # actionable "what is happening right now" KPI).
    exposure_pct = load_open_exposure_pct(db, equity)
    combined_cap_pct = float(
        config.get("risk", {}).get("combined_exposure_cap_pct", 0.75)
    )

    # 5 KPI metrics
    c1, c2, c3, c4, c5 = st.columns(5)

    with c1:
        # No delta_color override: Streamlit's "normal" default colors
        # positive deltas green and negative deltas red — the right semantics
        # for an account-equity change. The earlier ``"inverse" when negative``
        # flipped a losing day to GREEN.
        st.metric(
            label="Account Equity",
            value=_fmt_money(equity),
            delta=_fmt_pct(pct_from_start),
            help=f"vs initial ${initial_balance:,.0f} (source: {info.get('source')})",
        )

    with c2:
        if exposure_pct is not None:
            headroom_pp = max(0.0, combined_cap_pct - exposure_pct) * 100.0
            st.metric(
                label="Open Exposure",
                value=f"{exposure_pct * 100:.1f}%",
                delta=f"{headroom_pp:.1f}pp to cap",
                # Closer than 10 percentage points to the combined cap flips
                # the delta to red — operator should expect bots to start
                # backing off new entries.
                delta_color="normal" if headroom_pp > 10 else "inverse",
                help=(
                    f"Sum of open-position notionals across all bots, as % of "
                    f"equity. Combined cap = {combined_cap_pct*100:.0f}%."
                ),
            )
        else:
            st.metric(
                label="Open Exposure",
                value="—",
                help=(
                    "Combined exposure unavailable — corrupted legacy position "
                    "row (e.g. forex row missing size_pct). Check ERROR logs."
                ),
            )

    with c3:
        # Single-number headline: headroom to the FTMO daily floor. The
        # earlier display showed both "X% used" and "Y% headroom" — the two
        # added to the limit, so it was the same information twice.
        # Now: value = headroom (actionable), delta = signed drawdown from
        # baseline (negative→red automatically under default coloring).
        if daily_loss_dist_pct is not None:
            headroom_pct = daily_loss_dist_pct * 100
            drawdown_pct = max(0.0, daily_loss_pct_cfg * 100 - headroom_pct)
            delta_str = (
                f"-{drawdown_pct:.2f}% drawdown" if drawdown_pct > 0.005
                else None
            )
            st.metric(
                label="Daily Floor",
                value=f"{headroom_pct:.2f}% headroom",
                delta=delta_str,
                help=(
                    f"Distance to FTMO {daily_loss_pct_cfg:.0%} daily loss limit. "
                    "Delta shows drawdown from today's baseline."
                ),
            )
        else:
            st.metric(label="Daily Floor", value="—", help=f"FTMO {daily_loss_pct_cfg:.0%} daily loss limit")

    with c4:
        if overall_loss_dist_pct is not None:
            headroom_pct = overall_loss_dist_pct * 100
            drawdown_pct = max(0.0, 10.0 - headroom_pct)
            delta_str = (
                f"-{drawdown_pct:.2f}% drawdown" if drawdown_pct > 0.005
                else None
            )
            st.metric(
                label="Overall Floor",
                value=f"{headroom_pct:.2f}% headroom",
                delta=delta_str,
                help=(
                    "Distance to FTMO 10% overall loss limit. "
                    "Delta shows drawdown from initial balance."
                ),
            )
        else:
            st.metric(label="Overall Floor", value="—", help="FTMO 10% overall loss limit")

    with c5:
        # Progress toward FTMO profit target. value = "% of target" so 100%
        # means challenge passed; negative when equity is below initial balance.
        # delta = dollar gap so the operator sees the absolute number they
        # still need (or "Target reached" when at/above).
        if profit_to_target_pct is not None:
            target_dollars = initial_balance * profit_target_pct_cfg
            target_equity = initial_balance + target_dollars
            gap = target_equity - equity
            pct_of_target = profit_to_target_pct * 100
            delta_str = (
                f"${gap:,.0f} to ${target_equity:,.0f}" if gap > 0
                else "Target reached"
            )
            st.metric(
                label="Profit Target",
                value=f"{pct_of_target:.1f}% of target",
                delta=delta_str,
                # Below-start is the default state for most of a challenge;
                # keep coloring neutral so a small drawdown doesn't paint
                # the whole hero row red. Streamlit's default colors the
                # delta green on positive gap and red on "Target reached"
                # otherwise — inverse keeps green=good (target reached).
                delta_color="inverse" if gap > 0 else "normal",
                help=(
                    f"Progress to FTMO {profit_target_pct_cfg*100:.0f}% profit "
                    f"target. Target equity = ${target_equity:,.0f}. "
                    "100% = phase passed."
                ),
            )
        else:
            st.metric(label="Profit Target", value="—",
                      help="FTMO profit target progress")


# ---------------------------------------------------------------------------
# Bot cards — one column per bot
# ---------------------------------------------------------------------------


def _intent_badge(direction: str) -> str:
    """Inline status badge for a bot's current direction."""
    color_map = {
        "long": "green", "held_long": "green",
        "short": "red", "held_short": "red",
        "halted": "red", "flat": "gray",
    }
    color = color_map.get(direction, "gray")
    label = direction.replace("_", " ").upper()
    return f":{color}[● {label}]"


def _intent_age_str(intent: dict | None, stale_after_hours: float = 2.0) -> str:
    """Return a stale-warning suffix when intent is older than threshold."""
    if intent is None:
        return ""
    ts_str = intent.get("ts")
    if not ts_str:
        return ""
    try:
        ts = datetime.fromisoformat(str(ts_str).replace("Z", "+00:00"))
        age = _now_utc() - ts
        if age > timedelta(hours=stale_after_hours):
            hours = int(age.total_seconds() / 3600)
            return f" :orange[(stale {hours}h)]"
    except Exception:
        pass
    return ""


def _render_bot_card_equity(db: Database) -> None:
    st.markdown("##### Equity Bot")
    # Equity bot's authoritative halt flag (durable, written by _save_halt_flags).
    # Try mt5 then alpaca scope to support both providers.
    bot_halted = (
        db.get_state("mt5:halt_killed") == "1"
        or db.get_state("alpaca:halt_killed") == "1"
    )
    intent = load_bot_intent(db, "last_intent")
    pos = (
        open_position_summary(db, provider="alpaca")
        or open_position_summary(db, provider="mt5")
    )
    if bot_halted:
        st.markdown("**Equity:** :red[● HALTED]")
        st.caption("Equity bot kill-switch tripped. Operator action required.")
        return
    if intent is None:
        st.markdown("**Equity:** :gray[● NO SIGNAL YET]")
        st.caption("Bot has not published a decision yet.")
        return
    if _intent_is_stale_halt(intent, bot_halted=False):
        st.markdown("**Equity:** :gray[● AWAITING FRESH SIGNAL]")
        st.caption("Last published intent is from a prior halt. Next 15-min bar tick will refresh.")
        return
    direction = intent.get("direction", "flat")
    reason = intent.get("reason", "")
    next_check = intent.get("next_check_utc") or "on-bar"
    badge = _intent_badge(direction)
    stale = _intent_age_str(intent, stale_after_hours=2.0)
    st.markdown(f"**Equity:** {badge}{stale}")
    st.caption(reason)
    if pos:
        side = pos.get("side", "")
        entry = pos.get("entry_price")
        size = pos.get("size")
        if entry and size:
            st.caption(f"Position: **{side.upper()}** {size:.2f} @ ${entry:,.2f}")
    st.caption(f"Next check: {next_check}")


def _render_bot_card_btc(db: Database) -> None:
    st.markdown("##### BTC Bot")
    state = load_btc_state(db)
    intent = load_bot_intent(db, "mt5_btc:last_intent")
    halted = state.get("halted")
    pos = state.get("position")
    if halted:
        # Surface the persisted halt diagnostic when present.
        halt_reason = db.get_state("mt5_btc:halt_reason") or ""
        halt_time = db.get_state("mt5_btc:halt_time") or ""
        st.markdown("**BTC:** :red[● HALTED]")
        if halt_reason:
            st.caption(halt_reason)
        if halt_time:
            st.caption(f"At {halt_time}")
        return
    if intent is None and pos is None:
        st.markdown("**BTC:** :gray[● NO SIGNAL YET]")
        st.caption("Bot has not published a decision yet.")
        return
    if _intent_is_stale_halt(intent, bot_halted=False):
        st.markdown("**BTC:** :gray[● AWAITING FRESH SIGNAL]")
        st.caption("Last published intent is from a prior halt. Next hourly signal scan will refresh (within ~60 min).")
        return
    direction = (intent or {}).get("direction", "flat")
    reason = (intent or {}).get("reason", "waiting for golden cross")
    next_check = (intent or {}).get("next_check_utc", "00:15")
    badge = _intent_badge(direction)
    stale = _intent_age_str(intent, stale_after_hours=26.0)
    st.markdown(f"**BTC:** {badge}{stale}")
    st.caption(reason)
    if pos:
        entry = pos.get("entry_price")
        if entry:
            st.caption(f"Holding from ${entry:,.2f}")
    st.caption(f"Next check: {next_check} UTC")


def _render_bot_card_forex(db: Database, config: dict) -> None:
    st.markdown("##### Forex Bot")
    state = load_forex_state(db)
    halted = state.get("halted")
    if halted:
        halt_reason = db.get_state("mt5_forex:halt_reason") or ""
        halt_time = db.get_state("mt5_forex:halt_time") or ""
        st.markdown("**Forex:** :red[● HALTED]")
        if halt_reason:
            st.caption(halt_reason)
        if halt_time:
            st.caption(f"At {halt_time}")
        return
    pairs_cfg = config.get("broker", {}).get("forex", {}).get("pairs", []) or []
    if not pairs_cfg:
        st.markdown("**Forex:** :gray[● NO PAIRS CONFIGURED]")
        return
    st.markdown("**Forex:** :green[● RUNNING]")
    for p in pairs_cfg:
        raw_sym = str(p.get("symbol", ""))
        bare_sym = raw_sym.replace(".sim", "")
        intent = load_bot_intent(db, f"mt5_forex:last_intent:{raw_sym}")
        pos = state.get("positions", {}).get(raw_sym)
        st.caption(_format_pair_line(bare_sym, intent, pos))


def _intent_is_stale_halt(intent: dict | None, bot_halted: bool) -> bool:
    """A stored intent with direction=='halted' is leftover state from
    when the bot WAS halted. Once the operator clears the halt flag the
    bot keeps the old intent until its next signal-publish cycle. BTC and
    forex run hourly signal scans (plus a daily refresh at 00:15 / 00:20
    UTC), so the stale window is at most ~60 min. Treat as stale rather
    than rendering 'HALTED' on a card whose bot-level state says RUNNING.
    """
    if intent is None or bot_halted:
        return False
    return (intent.get("direction") or "").lower() == "halted"


def _ma_suffix(intent: dict | None) -> str:
    """Render '— fast X / slow Y (±Z%)' from intent's key_metric/threshold.

    The forex runner stores fast and slow MA values on every signal check
    (`_persist_last_intent`). Surfacing them on the card turns 'FLAT' into
    'FLAT, 0.45% below the crossover' at a glance. Returns empty string when
    metrics are absent (halted state, legacy data).
    """
    if intent is None:
        return ""
    fast = (intent.get("key_metric") or {}).get("value")
    slow = (intent.get("threshold") or {}).get("value")
    if not isinstance(fast, (int, float)) or not isinstance(slow, (int, float)):
        return ""
    if not slow:
        return ""
    gap_pct = (fast - slow) / slow * 100.0
    sign = "+" if gap_pct >= 0 else ""
    return f" — fast {fast:.3f} / slow {slow:.3f} ({sign}{gap_pct:.2f}%)"


def _format_pair_line(bare_sym: str, intent: dict | None, pos: dict | None) -> str:
    """One-line summary for a single forex pair on the bot card."""
    suffix = _ma_suffix(intent)
    if pos is not None:
        entry = pos.get("entry_price", 0.0)
        return f"**{bare_sym}**: :green[LONG] @ {entry:.5f}{suffix}"
    if intent is None:
        return f"**{bare_sym}**: :gray[no signal yet]"
    # Filter out stale halted-direction intents — bot-level halt is False here.
    if _intent_is_stale_halt(intent, bot_halted=False):
        return f"**{bare_sym}**: :gray[awaiting fresh signal]"
    direction = (intent.get("direction") or "flat").lower()
    color = {"long": "green", "held_long": "green",
             "short": "red", "held_short": "red",
             "halted": "red", "flat": "gray"}.get(direction, "gray")
    label = direction.replace("_", " ").upper()
    return f"**{bare_sym}**: :{color}[{label}]{suffix}"


def _render_bot_cards(db: Database, config: dict) -> None:
    c1, c2, c3 = st.columns(3)
    with c1:
        _render_bot_card_equity(db)
    with c2:
        _render_bot_card_btc(db)
    with c3:
        _render_bot_card_forex(db, config)


# ---------------------------------------------------------------------------
# SPY price chart
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Action row — primary controls
# ---------------------------------------------------------------------------


def _broadcast(bus: ControlBus, command: str) -> list[int]:
    """Submit command to all 3 bot targets."""
    ids: list[int] = []
    for target in ("equity", "btc", "forex"):
        try:
            ids.append(bus.submit(command, target=target))
        except Exception:
            pass
    return ids


def _broadcast_with_status(
    bus: ControlBus,
    command: str,
    *,
    label: str,
    success_label: str,
    error_label_prefix: str,
    timeout_s: float = 30.0,
    poll_interval_s: float = 0.5,
) -> None:
    """Broadcast a control command and wait for all 3 bots to acknowledge.

    Bots poll the control bus on a 5s cadence (equity loop, BTC monitor,
    forex monitor). After ``submit`` the command sits in ``pending`` state
    until each bot's poll picks it up and transitions it to ``completed``
    (or ``failed``). This helper waits for all submitted commands to leave
    pending/executing state, with a generous ``timeout_s`` ceiling so a
    crashed bot doesn't lock the dashboard forever.
    """
    started = time.monotonic()
    with st.status(label, expanded=True) as status:
        try:
            ids = _broadcast(bus, command)
        except Exception as exc:
            elapsed = time.monotonic() - started
            status.update(
                label=f"{error_label_prefix} on submit: {exc} (after {elapsed:.1f}s)",
                state="error",
                expanded=True,
            )
            return
        if not ids:
            elapsed = time.monotonic() - started
            status.update(
                label=f"{error_label_prefix}: no commands submitted (after {elapsed:.1f}s)",
                state="error",
                expanded=True,
            )
            return
        target_count = len(ids)
        status.write(f"Submitted {target_count} command(s): #{', #'.join(str(i) for i in ids)}")
        # Poll for completion. Per-command terminal states: completed, failed.
        deadline = started + timeout_s
        completed = 0
        failed: list[int] = []
        while time.monotonic() < deadline and completed + len(failed) < target_count:
            done_now = 0
            failed_now: list[int] = []
            for cmd_id in ids:
                cmd = bus.get(cmd_id)
                if cmd is None:
                    continue
                if cmd.status == "completed":
                    done_now += 1
                elif cmd.status == "failed":
                    failed_now.append(cmd_id)
            completed = done_now
            failed = failed_now
            elapsed = time.monotonic() - started
            status.update(
                label=f"{label} — {completed + len(failed)}/{target_count} acked ({elapsed:.1f}s)",
                state="running",
            )
            if completed + len(failed) >= target_count:
                break
            time.sleep(poll_interval_s)
        elapsed = time.monotonic() - started
        if failed:
            status.update(
                label=(
                    f"{error_label_prefix}: {len(failed)} of {target_count} bots "
                    f"failed (cmd #{', #'.join(str(i) for i in failed)}) "
                    f"after {elapsed:.1f}s"
                ),
                state="error",
                expanded=True,
            )
        elif completed < target_count:
            pending = target_count - completed
            status.update(
                label=(
                    f"{error_label_prefix}: {pending} bot(s) did not ack within "
                    f"{timeout_s:.0f}s timeout (probably halted or unreachable)"
                ),
                state="error",
                expanded=True,
            )
        else:
            status.update(
                label=f"{success_label} — {target_count}/{target_count} acked ({elapsed:.1f}s)",
                state="complete",
                expanded=False,
            )
    st.rerun()


def _do_with_status(
    *,
    label: str,
    work,
    success_label: str,
    error_label_prefix: str,
) -> None:
    """Run a blocking action inside a Streamlit status box that shows
    progress, elapsed time, and the final outcome.

    Spawning or killing supervisors can take up to 15 s (Windows process
    grace period). Without a status indicator the operator stares at a
    frozen page wondering whether the click registered.
    """
    started = time.monotonic()
    with st.status(label, expanded=True) as status:
        try:
            work()
        except Exception as exc:
            elapsed = time.monotonic() - started
            status.update(
                label=f"{error_label_prefix}: {exc} (after {elapsed:.1f}s)",
                state="error",
                expanded=True,
            )
            return
        elapsed = time.monotonic() - started
        status.update(
            label=f"{success_label} (took {elapsed:.1f}s)",
            state="complete",
            expanded=False,
        )
    # Streamlit reruns automatically after a status block exits cleanly,
    # but explicit rerun forces an immediate refresh of supervisor PIDs.
    st.rerun()


def _render_action_row(
    bus: ControlBus, jm: JobManager, *, status: dict, has_position: bool
) -> None:
    paused = status.get("paused", False)
    statuses = jm.all_supervisor_status()
    all_running = all(s["running"] for s in statuses.values())

    # Confirmation flow lives in session_state. Set on click, render confirm
    # row immediately below if pending.
    if "confirm_action" not in st.session_state:
        st.session_state.confirm_action = None

    cols = st.columns(5)

    n_kinds = len(SUPERVISOR_KINDS)
    with cols[0]:
        if not all_running:
            if st.button("▶ Start Bot", use_container_width=True, type="primary",
                         help=f"Spawn all {n_kinds} bot supervisors"):
                _do_with_status(
                    label=f"Starting all {n_kinds} bot supervisors...",
                    work=jm.start_all_supervisors,
                    success_label="Started all bots",
                    error_label_prefix="Start failed",
                )
        else:
            if st.button("■ Stop Bot", use_container_width=True,
                         help=f"Stop all {n_kinds} bot supervisors "
                              "(up to ~15s grace per bot)"):
                _do_with_status(
                    label=f"Stopping all {n_kinds} bot supervisors "
                          "(up to ~15s grace per bot)...",
                    work=jm.stop_all_supervisors,
                    success_label="Stopped all bots",
                    error_label_prefix="Stop failed",
                )

    with cols[1]:
        if st.button("✕ Close Position", use_container_width=True,
                     disabled=not has_position,
                     help="Send close to all bots; waits for ack from each"):
            _broadcast_with_status(
                bus, "close_position",
                label="Closing position(s) on all bots...",
                success_label="Close acknowledged",
                error_label_prefix="Close failed",
            )

    with cols[2]:
        pause_label = "▶ Resume" if paused else "⏸ Pause"
        pause_cmd = "resume" if paused else "pause"
        if st.button(pause_label, use_container_width=True,
                     help="Pause blocks new entries; existing stops still fire. Waits for ack."):
            _broadcast_with_status(
                bus, pause_cmd,
                label=f"{pause_cmd.title()} on all bots...",
                success_label=f"{pause_cmd.title()} acknowledged",
                error_label_prefix=f"{pause_cmd.title()} failed",
            )

    with cols[3]:
        if st.button("☠ KILL SWITCH", use_container_width=True, type="primary",
                     help="Flatten all positions immediately and halt"):
            st.session_state.confirm_action = "kill_switch"
            st.rerun()

    with cols[4]:
        if st.button("⟳ Reload Page", use_container_width=True,
                     help="Refresh dashboard now"):
            st.rerun()

    if st.session_state.confirm_action == "kill_switch":
        st.warning("Confirm KILL SWITCH — flattens positions and halts all bots.")
        cc1, cc2 = st.columns(2)
        with cc1:
            if st.button("Yes, KILL", type="primary", use_container_width=True):
                st.session_state.confirm_action = None
                _broadcast_with_status(
                    bus, "kill_switch",
                    label="KILL SWITCH — flattening and halting all bots...",
                    success_label="Kill acknowledged",
                    error_label_prefix="Kill failed",
                )
        with cc2:
            if st.button("Cancel", use_container_width=True):
                st.session_state.confirm_action = None
                st.rerun()


# ---------------------------------------------------------------------------
# Diagnostics — single big collapsible
# ---------------------------------------------------------------------------


def _render_diagnostics(
    db: Database,
    bus: ControlBus,
    jm: JobManager,
    config: dict,
    *,
    status: dict,
    starting_equity: float,
    log_path: str,
    is_live_mode: bool,
) -> None:
    with st.expander("Diagnostics — open positions, trades, controls, logs",
                     expanded=False):
        _render_maintenance_status(db, config)
        st.divider()
        _render_divergence(db, config, starting_equity)
        st.divider()
        _render_open_positions(db, config)
        st.divider()
        _render_recent_trades_table(db)
        st.divider()
        _render_per_bot_controls(jm, is_live_mode=is_live_mode)
        st.divider()
        _render_maintenance_jobs(jm)
        st.divider()
        _render_command_history(db)
        st.divider()
        _render_shadow_strategies(db)
        st.divider()
        _render_log_tail(log_path)


def _render_open_positions(db: Database, config: dict) -> None:
    st.markdown("##### Open Position(s)")
    rows = build_open_positions_rows(db)
    if not rows:
        st.caption("No open positions.")
        return
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def _render_recent_trades_table(db: Database) -> None:
    st.markdown("##### Recent Trades")
    df = closed_trades_recent(db, limit=25)
    if df is None or df.empty:
        st.caption("No closed trades yet.")
        return
    st.dataframe(df, use_container_width=True, hide_index=True)


def _render_per_bot_controls(jm: JobManager, *, is_live_mode: bool) -> None:
    st.markdown("##### Per-Bot Controls")
    statuses = jm.all_supervisor_status()
    for kind, sup in statuses.items():
        running = sup["running"]
        badge = ":green[● RUNNING]" if running else ":red[● STOPPED]"
        pid = sup.get("pid") or "—"
        st.markdown(f"**{sup['label']}** · {badge} · PID `{pid}` · "
                    f"restarts {sup.get('restart_count', 0)}")
        c1, c2, c3 = st.columns(3)
        with c1:
            if st.button("Start", key=f"diag_start_{kind}",
                         disabled=running, use_container_width=True):
                _do_with_status(
                    label=f"Starting {sup['label']}...",
                    work=lambda kind=kind: jm.start_supervisor(
                        live=is_live_mode, kind=kind
                    ),
                    success_label=f"{sup['label']} started",
                    error_label_prefix=f"{sup['label']} start failed",
                )
        with c2:
            if st.button("Stop", key=f"diag_stop_{kind}",
                         disabled=not running, use_container_width=True):
                _do_with_status(
                    label=f"Stopping {sup['label']} (up to ~15s grace)...",
                    work=lambda kind=kind: jm.stop_supervisor(kind=kind),
                    success_label=f"{sup['label']} stopped",
                    error_label_prefix=f"{sup['label']} stop failed",
                )
        with c3:
            st.caption(f"started {sup.get('started_at') or '—'}")


def _render_maintenance_jobs(jm: JobManager) -> None:
    """Render recent one-shot maintenance jobs (retrain, baseline, calendar, etc.).

    Previously read ``system_status(db).get('jobs')`` which never existed —
    that dict only carries trade counters. The authoritative source is
    ``JobManager.list_recent()`` which returns ``JobRow`` records persisted
    in the ``jobs`` SQL table.
    """
    st.markdown("##### Maintenance Jobs")
    job_rows = jm.list_recent(limit=20)
    if not job_rows:
        st.caption("No maintenance jobs recorded yet.")
        return
    rows = []
    for row in job_rows:
        rows.append({
            "Job": row.name,
            "Status": row.status,
            "Started": row.started_at or "—",
            "Ended": row.ended_at or "—",
            "Exit Code": row.exit_code if row.exit_code is not None else "—",
            "PID": row.pid or "—",
        })
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def _render_command_history(db: Database) -> None:
    st.markdown("##### Recent Commands")
    df = recent_commands(db, limit=15)
    if df is None or df.empty:
        st.caption("No commands sent yet.")
        return
    st.dataframe(df, use_container_width=True, hide_index=True)


def _render_maintenance_status(db: Database, config: dict) -> None:
    """Operator-facing maintenance reminders mirroring the Discord alerts.

    Three cards in one row:
      * FTMO inactivity countdown (30-day rule)
      * Production model age vs configured threshold
      * Economic calendar runway in days
    Severities mirror the alert thresholds in `src/risk/inactivity.py`,
    `src/model/age_check.py`, and `_refresh_calendar`'s runway alert.
    """
    from datetime import date as _date, datetime as _dt, timezone as _tz
    from pathlib import Path as _Path
    from src.broker.calendar_updater import calendar_runway_days
    from src.model.age_check import model_age_warning
    from src.risk.inactivity import check_inactivity

    st.markdown("##### Maintenance Status")

    color_map = {
        "ok": "#1f8b4c",
        "warn": "#d9a700",
        "critical": "#d97700",
        "urgent": "#c62828",
        "unknown": "#777777",
    }

    def _badge(label: str, severity: str) -> str:
        color = color_map.get(severity, "#777777")
        return (
            f"<span style='display:inline-block;padding:2px 8px;"
            f"border-radius:4px;background:{color};color:#fff;"
            f"font-size:0.8em;font-weight:600'>{label}</span>"
        )

    now = _dt.now(_tz.utc)

    # --- Card 1: FTMO inactivity ---
    last_iso = None
    try:
        row = db.conn.execute(
            "SELECT MAX(t) FROM ("
            "  SELECT MAX(open_time) AS t FROM closed_trades "
            "  UNION ALL "
            "  SELECT MAX(close_time) AS t FROM closed_trades"
            ")"
        ).fetchone()
        if row and row[0]:
            last_iso = row[0]
    except Exception:
        last_iso = None
    last_dt = None
    if last_iso:
        try:
            last_dt = _dt.fromisoformat(last_iso.replace("Z", "+00:00"))
        except Exception:
            last_dt = None
    # Open positions across all bots
    has_open_pos = False
    try:
        rows = db.conn.execute(
            "SELECT value FROM state WHERE "
            "key LIKE 'mt5_btc:%position%' OR key LIKE 'mt5_forex:position:%'"
        ).fetchall()
        for (val,) in rows:
            if val and val.strip() and val.strip() != "{}":
                has_open_pos = True
                break
    except Exception:
        pass

    inactivity = check_inactivity(
        last_activity=last_dt, has_open_positions=has_open_pos, now=now
    )

    # --- Card 2: Model age ---
    model_path = (config or {}).get("model", {}).get("path", "")
    age_threshold = int((config or {}).get("model", {}).get("age_warning_days", 90))
    model_msg = model_age_warning(model_path, now=now, threshold_days=age_threshold) \
        if model_path else None
    model_age_days = None
    if model_path and _Path(model_path).exists():
        mtime = _dt.fromtimestamp(_Path(model_path).stat().st_mtime, tz=_tz.utc)
        model_age_days = (now - mtime).days

    # --- Card 3: Calendar runway ---
    cal_path = (config or {}).get("news", {}).get("calendar_path", "")
    runway = calendar_runway_days(cal_path, _date.today()) if cal_path else -1
    runway_threshold = int(
        (config or {}).get("news", {}).get("runway_alert_threshold_days", 30)
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**FTMO Inactivity (30d rule)**")
        if inactivity is None:
            badge = _badge("ACTIVE", "ok")
            if has_open_pos:
                detail = "Open position counts as activity."
            elif last_dt:
                days = (now - last_dt).days
                detail = f"Last trade {days} day(s) ago."
            else:
                detail = "No trades on record yet."
            st.markdown(f"{badge}<br/>{detail}", unsafe_allow_html=True)
        else:
            sev_label = {"warn": "WARN", "critical": "CRITICAL",
                         "urgent": "URGENT"}[inactivity.severity]
            badge = _badge(sev_label, inactivity.severity)
            d = inactivity.days_idle
            if d is None:
                detail = "No trades recorded — verify bot activity."
            else:
                days_left = max(30 - d, 0)
                detail = f"{d} days idle. {days_left} day(s) until FTMO terminates account."
            st.markdown(f"{badge}<br/>{detail}", unsafe_allow_html=True)

    with c2:
        st.markdown("**Production model age**")
        if not model_path:
            st.markdown(f"{_badge('UNKNOWN', 'unknown')}<br/>model.path not set",
                        unsafe_allow_html=True)
        elif model_age_days is None:
            st.markdown(f"{_badge('MISSING', 'urgent')}<br/>{model_path} not found",
                        unsafe_allow_html=True)
        else:
            sev = "urgent" if model_msg else "ok"
            label = "STALE" if model_msg else "FRESH"
            detail = (
                f"{model_age_days}d old (threshold {age_threshold}d)."
            )
            if model_msg:
                detail += " Run scripts.retrain_scheduler."
            st.markdown(f"{_badge(label, sev)}<br/>{detail}",
                        unsafe_allow_html=True)

    with c3:
        st.markdown("**Calendar runway**")
        if runway < 0:
            st.markdown(
                f"{_badge('MISSING', 'urgent')}<br/>"
                f"Calendar file missing or empty.",
                unsafe_allow_html=True,
            )
        elif runway < runway_threshold:
            st.markdown(
                f"{_badge('LOW', 'warn')}<br/>"
                f"{runway} day(s) of forward coverage "
                f"(refresh below {runway_threshold}d).",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"{_badge('OK', 'ok')}<br/>"
                f"{runway} day(s) of forward coverage.",
                unsafe_allow_html=True,
            )


def _render_divergence(db: Database, config: dict, starting_equity: float) -> None:
    """Render the 5 live-vs-backtest divergence rules as a color-coded table.

    Mirrors what `scripts/divergence_alert.py` posts to Discord on breach, but
    visible at-a-glance in the dashboard. Operator can see all 5 rules' current
    state without waiting for the daily snapshot cron + Discord ping cycle.
    """
    st.markdown("##### Live-vs-Backtest Divergence")
    from datetime import date
    from src.risk.divergence_monitor import DivergenceConfig, evaluate

    cfg_block = (config or {}).get("divergence_alert") or {}
    if not cfg_block.get("enabled", True):
        st.caption("Divergence monitoring disabled in settings.yaml.")
        return

    expected_yearly = cfg_block.get("expected_yearly") or {}
    thresholds = cfg_block.get("thresholds") or {}
    initial_equity = cfg_block.get("initial_equity") or starting_equity
    as_of = date.today().isoformat()

    cfg = DivergenceConfig(
        as_of=as_of,
        expected_yearly={k: float(v) for k, v in expected_yearly.items()},
        thresholds={k: float(v) for k, v in thresholds.items()},
        initial_equity=float(initial_equity),
        daily_loss_pct=float(
            config.get("broker", {}).get("mt5", {}).get("daily_loss_pct", 0.05)
        ),
    )

    try:
        findings = evaluate(db.db_path, cfg, mt5_mod=None)
    except Exception as exc:
        st.warning(f"Divergence evaluation failed: {exc}")
        return

    if not findings:
        st.caption("No findings yet — daily snapshot has not produced enough data.")
        return

    rows = []
    for f in findings:
        rows.append({
            "Severity": f.severity.upper(),
            "Rule": f.rule,
            "Bot": f.bot,
            "Observed": f"{f.observed:,.4f}",
            "Expected": f"{f.expected:,.4f}",
            "Delta %": f"{f.delta_pct:+.1f}%",
            "Message": f.message,
        })
    df = pd.DataFrame(rows)

    def _color_severity(v: str) -> str:
        if v == "ALERT":
            return "background-color: #FF6B6B; color: white;"
        if v == "WARN":
            return "background-color: #FFD93D; color: black;"
        return "background-color: #6BCB77; color: white;"

    styled = df.style.map(_color_severity, subset=["Severity"])
    st.dataframe(styled, use_container_width=True, hide_index=True)

    counts = {"alert": 0, "warn": 0, "ok": 0}
    for f in findings:
        counts[f.severity] += 1
    summary = (
        f"**{counts['alert']}** alert · **{counts['warn']}** warn · "
        f"**{counts['ok']}** ok · last evaluated {as_of}"
    )
    st.caption(summary)


def _render_shadow_strategies(db: Database) -> None:
    st.markdown("##### Shadow Strategies")
    rows = load_shadow_summary(db)
    if not rows:
        st.caption("No shadow trades yet — runner has not produced any closes.")
        return
    df = pd.DataFrame(rows)
    df["total_pnl_pct"] = df["total_pnl"] * 100.0
    df["avg_pnl_pct"] = df["avg_pnl"] * 100.0
    df["win_rate_pct"] = df["win_rate"] * 100.0
    st.dataframe(
        df[["strategy_name", "n_trades", "total_pnl_pct", "avg_pnl_pct",
            "win_rate_pct", "last_close"]]
        .rename(columns={
            "strategy_name": "Strategy",
            "n_trades": "Trades",
            "total_pnl_pct": "Total P&L (%)",
            "avg_pnl_pct": "Avg P&L (%)",
            "win_rate_pct": "Win rate (%)",
            "last_close": "Last close",
        }),
        use_container_width=True, hide_index=True,
    )


def _render_log_tail(log_path: str) -> None:
    st.markdown(f"##### Log Tail (last {LOG_TAIL_LINES} lines · `{log_path}`)")
    p = Path(log_path)
    if not p.exists():
        st.caption(f"Log file not found: {log_path}")
        return
    try:
        with p.open("r", encoding="utf-8", errors="replace") as fh:
            lines = fh.readlines()[-LOG_TAIL_LINES:]
        st.code("".join(lines), language="text")
    except Exception as exc:
        st.warning(f"Cannot read log: {exc}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    args = _parse_args()
    st.set_page_config(page_title="FTMO Bot Mission Control", layout="wide")

    try:
        config = load_config(args.config)
    except Exception as exc:
        st.error(f"Failed to load config {args.config}: {exc}")
        return

    db_path = config["data"]["db_path"]
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    db = Database(db_path)
    db.create_tables()

    bus = ControlBus(db)
    jm = JobManager(db)
    jm.reconcile()
    jm.adopt_running_supervisors()

    status = loop_status(db)
    pos = open_position_summary(db, provider="alpaca") or open_position_summary(db, provider="mt5")
    btc = load_btc_state(db)
    fx = load_forex_state(db)
    has_position = (
        pos is not None
        or (btc.get("position") is not None)
        or bool(fx.get("positions"))
    )

    broker = config.get("broker", {})
    provider = broker.get("provider", "alpaca")
    provider_cfg = broker.get(provider, broker)
    is_live_mode = "paper" not in str(provider_cfg.get("base_url", "paper")).lower()

    # === Layout ===
    _render_header(config, status)
    st.divider()
    _render_status_hero(db, config, starting_equity=args.starting_equity)
    st.divider()
    _render_bot_cards(db, config)
    st.divider()
    _render_action_row(bus, jm, status=status, has_position=has_position)
    st.divider()
    _render_diagnostics(
        db, bus, jm, config,
        status=status,
        starting_equity=args.starting_equity,
        log_path=args.log_path,
        is_live_mode=is_live_mode,
    )

    # Auto-refresh — server-side rerun, preserves session_state. Skipped under
    # AppTest harness via env var so smoke tests don't burn 30s + RerunException.
    import os as _os
    if _os.environ.get("SPY_BOT_DASHBOARD_NO_REFRESH") != "1":
        time.sleep(REFRESH_SECONDS)
        st.rerun()


if __name__ == "__main__":
    main()
