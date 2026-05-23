"""Cap-vs-addon binding simulation.

Quantifies how often the combined-exposure cap blocks B6 addon entries
across the production multi-bot stack, and the resulting income impact.

Background:
- Each bot independently calls ``compute_combined_exposure_pct`` before
  any new entry. The check fires on base entries AND B6 addons.
- Theoretical peak exposure (everything stacked) is 30% (equity) +
  22.5% (BTC base 15% + B6 addon 7.5%) + 52.5% (3 forex base 30% +
  3 B6 addons 22.5%) = 105%.  The 75% live cap binds well before that.
- ``scripts/combined_backtest.py`` reports a max-concurrent stack but
  does NOT model B6 addons or per-bar cap-checking. This script fills
  that gap.

Method:
1. Reuse combined_backtest helpers to fetch BTC + 3 forex yfinance bars
   and the equity bot's per-year fold returns.
2. Walk each daily bar maintaining per-bot state: in_position, entry_price,
   entry_atr, mfe_atr_units, addon_active, addon_entry_price.
3. When a base position opens we tag it.  Per bar while open, check if
   price has cleared +1 ATR vs entry (long-only). On the first crossing,
   record an addon-attempt event with the combined exposure at that
   instant, then test whether each candidate cap (0.75 / 0.825 / 0.90 / 1.00)
   would have allowed the addon.
4. For events where the cap permits, the addon contributes PnL until the
   main position closes.  Addon PnL is booked separately so we can sum
   "missed PnL" at each cap value.
5. Roll up: events/bot, blocked-fraction/cap, captured-vs-missed PnL/cap,
   annualized $ at $200K.

Honest scoring (set by parent agent):
- <$300/yr lift at $200K from raising 0.75 -> 0.90: recommend NO change.
- $300-1000/yr with acceptable DD: ship-worthy.
- >$1000/yr: significant, deserves deeper investigation.

Run:
    python -m scripts.audit_cap_addon_sim
"""
from __future__ import annotations

import json
import logging
import math
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.combined_backtest import (
    BTC_CONFIG,
    COMBINED_EXPOSURE_CAP_PCT,
    FOREX_PAIRS,
    INITIAL_EQUITY,
    LIVE_DEGRADATION_MULTIPLIER,
    TRADER_PROFIT_SPLIT,
    _yf_symbol_for,
    equity_bot_annual_returns,
    fetch_yfinance,
)
from src.config import load_config
from src.risk.swap_rates import (
    BTC_SWAP_PCT_PER_DAY,
    FOREX_JPY_CARRY_PCT_PER_DAY_ESTIMATE,
)
from src.strategies.btc_trend import _atr_pct, golden_cross_signals

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

_CFG = load_config()


# ---------------------------------------------------------------------------
# Production B6 / equity parameters resolved from settings.yaml
# ---------------------------------------------------------------------------

def _get(cfg: dict, path: str, default=None):
    node = cfg
    for part in path.split("."):
        if not isinstance(node, dict) or part not in node:
            return default
        node = node[part]
    return node


BTC_SOP_FRACTION: float = float(_get(_CFG, "broker.btc.scale_on_profit.addon_fraction", 0.5))
BTC_SOP_THRESHOLD_ATR: float = float(_get(_CFG, "broker.btc.scale_on_profit.threshold_atr", 1.0))
BTC_SOP_ENABLED: bool = bool(_get(_CFG, "broker.btc.scale_on_profit.enabled", False))

FOREX_SOP_FRACTION: float = float(_get(_CFG, "broker.forex.scale_on_profit.addon_fraction", 0.5))
FOREX_SOP_THRESHOLD_ATR: float = float(_get(_CFG, "broker.forex.scale_on_profit.threshold_atr", 1.0))
FOREX_SOP_ENABLED: bool = bool(_get(_CFG, "broker.forex.scale_on_profit.enabled", False))

EQUITY_MAX_POS_PCT: float = float(_get(_CFG, "execution.max_position_pct", 0.30))

CAP_VARIANTS: tuple[float, ...] = (0.75, 0.825, 0.90, 1.00)

# Per-side execution friction on the addon (matches BTC backtest assumptions).
BTC_COST_BPS_RT: float = 10.0
BTC_SLIP_BPS_SIDE: float = 5.0
FOREX_COST_BPS_RT: float = 2.0
FOREX_SLIP_BPS_SIDE: float = 0.5


# ---------------------------------------------------------------------------
# Equity bot exposure model
# ---------------------------------------------------------------------------
# We assume the equity bot is in-position on every trading day at its
# max_position_pct.  This is a conservative upper bound — the bot is
# typically flat ~40% of days — but for cap-binding analysis it represents
# the worst case (most pressure on the cap from the equity slice).  An
# alternative finer-grained model would proxy in-position days from the
# fold-level trade counts, but that adds noise without changing the
# bind-frequency ordering across cap values.

# ---------------------------------------------------------------------------
# Per-bot bar state
# ---------------------------------------------------------------------------


@dataclass
class BotPosition:
    bot: str
    base_size_pct: float
    addon_fraction: float
    threshold_atr: float
    cost_one_way: float
    swap_pct_per_day: float
    in_position: bool = False
    entry_price: float = 0.0
    entry_atr_pct: float = 0.0
    entry_idx: int = -1
    atr_at_entry_price: float = 0.0  # absolute ATR (price units), constant for the trade
    addon_active: bool = False
    addon_entry_price: float = 0.0
    addon_entry_idx: int = -1
    addon_attempt_made: bool = False
    addon_atr_stop_mult: float = 1.5  # used for stop on the main; addon stop is BE
    main_atr_stop_mult: float = 1.5

    def attempt_addon_trigger(self, cur_price: float) -> bool:
        """Return True the first time price clears entry + threshold * ATR."""
        if not self.in_position or self.addon_attempt_made:
            return False
        if self.atr_at_entry_price <= 0:
            return False
        threshold_price = self.entry_price + self.threshold_atr * self.atr_at_entry_price
        return cur_price >= threshold_price


# ---------------------------------------------------------------------------
# Main simulation
# ---------------------------------------------------------------------------


def _equity_in_position_series(calendar: pd.DatetimeIndex) -> pd.Series:
    """Equity bot's per-day exposure (conservative — max_position_pct on every day).

    We assume continuous exposure for the cap-binding analysis: this puts
    maximum pressure on the cap and produces an UPPER bound on the blocking
    frequency.  Live, the equity bot is flat ~30-40% of days, so true
    blocking will be lower than this number.
    """
    return pd.Series(EQUITY_MAX_POS_PCT, index=calendar, name="equity_exposure")


def _per_bot_loop(
    bars: pd.DataFrame,
    fast: int,
    slow: int,
    base_size_pct: float,
    atr_stop_mult: float,
    addon_fraction: float,
    threshold_atr: float,
    cost_rt_bps: float,
    slip_bps_side: float,
    swap_pct_per_day: float,
    bot_name: str,
) -> dict:
    """Run a single-bot daily walk returning per-bar exposure, addon events,
    and addon PnL series indexed by date.

    Output dict keys:
      ``exposure_base``  — pd.Series in {0.0, base_size_pct} per bar (main only)
      ``exposure_addon`` — pd.Series in {0.0, addon_size_pct} per bar (addon only)
      ``addon_events``   — list of dicts with date / trigger info per addon attempt
      ``addon_pnl_pct``  — pd.Series of daily addon-only PnL (decimal, on account equity)
      ``trades``         — list of base trade dicts {entry_date, exit_date, pnl_pct}
    """
    bars = bars.reset_index(drop=True)
    close = bars["close"].values
    low = bars["low"].values
    high = bars["high"].values
    timestamps = pd.DatetimeIndex(bars["timestamp"])
    atr_series = _atr_pct(bars["close"], bars["high"], bars["low"]).values
    sigs = golden_cross_signals(bars, fast, slow).values

    n = len(bars)
    exposure_base = np.zeros(n)
    exposure_addon = np.zeros(n)
    addon_pnl_pct = np.zeros(n)

    addon_size_pct = base_size_pct * addon_fraction
    cost_one_way = (cost_rt_bps / 2.0 + slip_bps_side) / 1e4

    in_position = False
    entry_price = 0.0
    entry_idx = -1
    atr_at_entry_price = 0.0
    addon_active = False
    addon_entry_price = 0.0
    addon_attempt_made = False

    trades: list[dict] = []
    addon_events: list[dict] = []

    for i in range(slow, n):
        new_sig = sigs[i] if not np.isnan(sigs[i]) else 0
        prev_close = close[i - 1]
        cur_close = close[i]
        cur_high = high[i]
        cur_low = low[i]
        cur_date = timestamps[i]

        if not in_position:
            if new_sig == 1:
                in_position = True
                entry_price = cur_close
                entry_idx = i
                atr_pct_at_entry = atr_series[i]
                if np.isnan(atr_pct_at_entry) or atr_pct_at_entry <= 0:
                    # No usable ATR yet — close the position back out next bar.
                    atr_at_entry_price = 0.0
                else:
                    atr_at_entry_price = atr_pct_at_entry * entry_price
                addon_active = False
                addon_attempt_made = False
                exposure_base[i] = base_size_pct
            continue

        # In-position: book base exposure for this bar.
        exposure_base[i] = base_size_pct

        # ----- Addon trigger check (uses intra-bar HIGH for long-only entries) -----
        # The +1 ATR threshold is crossed the first bar where high >= threshold.
        if not addon_attempt_made and atr_at_entry_price > 0:
            threshold_price = entry_price + threshold_atr * atr_at_entry_price
            if cur_high >= threshold_price:
                addon_attempt_made = True
                # Combined exposure at the moment of the addon attempt is
                # populated later — we just record the event here and let the
                # caller stitch in the cross-bot context.
                addon_events.append({
                    "bot": bot_name,
                    "date": cur_date,
                    "bar_idx": i,
                    "trigger_price": float(threshold_price),
                    "high": float(cur_high),
                    "entry_price": float(entry_price),
                    "atr_at_entry_price": float(atr_at_entry_price),
                    "base_size_pct": float(base_size_pct),
                    "addon_size_pct": float(addon_size_pct),
                    # Addon would enter at the trigger price (next-bar entry
                    # approximation; conservative because live live latency
                    # tends to slip the fill above the trigger).
                    "addon_entry_price": float(threshold_price),
                })
                # Tentatively mark addon active for THIS simulation pass; the
                # cap-aware variant pass will mask it per-cap.
                addon_active = True
                addon_entry_price = float(threshold_price)
                exposure_addon[i] = addon_size_pct
                # Pay addon entry friction on the day of trigger.
                addon_pnl_pct[i] += -cost_one_way * addon_size_pct
        elif addon_active:
            # Addon held this bar — book exposure and daily MTM on addon size.
            exposure_addon[i] = addon_size_pct
            marginal = (cur_close - prev_close) / prev_close
            swap_drag = swap_pct_per_day * addon_size_pct
            addon_pnl_pct[i] += marginal * addon_size_pct - swap_drag

        # ----- Stops / exits on the MAIN position -----
        # Approximate the BE lock semantics: once the addon fires, the main
        # SL moves to entry.  Until then, ATR stop applies.
        if atr_at_entry_price > 0:
            if addon_active:
                main_stop_price = entry_price  # BE lock active
            else:
                main_stop_price = entry_price - atr_stop_mult * atr_at_entry_price
        else:
            main_stop_price = -math.inf  # no stop yet (no ATR)

        exit_reason: str | None = None
        exit_price: float | None = None

        if cur_low < main_stop_price:
            exit_reason = "stop"
            exit_price = main_stop_price
        elif new_sig == 0:
            exit_reason = "death_cross"
            exit_price = cur_close

        if exit_reason is not None:
            # Book addon exit on the same bar — addon SL is the original
            # entry (BE).  If main exits via stop ABOVE BE (impossible for
            # long stops below entry), addon stays positive.  In practice
            # for a long-only model the main stop is below entry so the
            # addon would have already retraced through its BE stop.
            if addon_active:
                # Addon exits at max(addon BE stop, current exit_price).
                # For our model, when main exits below entry the addon has
                # likely tagged BE on the retrace; assume addon exits at
                # entry_price (BE).  When main exits via death cross above
                # entry, addon exits at cur_close (positive marginal).
                addon_exit_price = entry_price if exit_price < entry_price else cur_close
                # Book the final exit marginal vs prev_close, minus exit cost.
                addon_exit_marginal = (addon_exit_price - prev_close) / prev_close
                addon_swap = swap_pct_per_day * addon_size_pct
                addon_pnl_pct[i] += (
                    addon_exit_marginal * addon_size_pct
                    - cost_one_way * addon_size_pct
                    - addon_swap
                )
                # Reset addon-active without double-booking exposure (already booked above).
                addon_active = False
                addon_entry_price = 0.0
            trades.append({
                "entry_date": timestamps[entry_idx],
                "exit_date": cur_date,
                "exit_reason": exit_reason,
                "entry_price": float(entry_price),
                "exit_price": float(exit_price),
            })
            in_position = False
            entry_price = 0.0
            entry_idx = -1
            atr_at_entry_price = 0.0
            addon_attempt_made = False

    exposure_base_s = pd.Series(exposure_base, index=timestamps)
    exposure_addon_s = pd.Series(exposure_addon, index=timestamps)
    addon_pnl_s = pd.Series(addon_pnl_pct, index=timestamps)
    return {
        "exposure_base": exposure_base_s,
        "exposure_addon": exposure_addon_s,
        "addon_pnl_pct": addon_pnl_s,
        "addon_events": addon_events,
        "trades": trades,
    }


def run_simulation() -> dict:
    """Build per-bot daily series, then walk the joint calendar tagging which
    addon events would be blocked at each cap value."""
    btc_bars = fetch_yfinance(_yf_symbol_for(BTC_CONFIG["symbol"]))
    logger.info(
        "BTC bars: %d rows %s -> %s",
        len(btc_bars), btc_bars["timestamp"].iloc[0], btc_bars["timestamp"].iloc[-1],
    )
    btc_out = _per_bot_loop(
        bars=btc_bars,
        fast=BTC_CONFIG["fast"],
        slow=BTC_CONFIG["slow"],
        base_size_pct=BTC_CONFIG["size_pct"],
        atr_stop_mult=BTC_CONFIG["atr_mult"],
        addon_fraction=BTC_SOP_FRACTION if BTC_SOP_ENABLED else 0.0,
        threshold_atr=BTC_SOP_THRESHOLD_ATR,
        cost_rt_bps=BTC_COST_BPS_RT,
        slip_bps_side=BTC_SLIP_BPS_SIDE,
        swap_pct_per_day=BTC_SWAP_PCT_PER_DAY,
        bot_name="btc",
    )

    pair_results: dict[str, dict] = {}
    for cfg in FOREX_PAIRS:
        bars = fetch_yfinance(cfg["yf_symbol"])
        logger.info("Forex %s bars: %d rows", cfg["name"], len(bars))
        pair_results[cfg["name"]] = _per_bot_loop(
            bars=bars,
            fast=cfg["fast"],
            slow=cfg["slow"],
            base_size_pct=cfg["size_pct"],
            atr_stop_mult=cfg["atr_mult"],
            addon_fraction=FOREX_SOP_FRACTION if FOREX_SOP_ENABLED else 0.0,
            threshold_atr=FOREX_SOP_THRESHOLD_ATR,
            cost_rt_bps=FOREX_COST_BPS_RT,
            slip_bps_side=FOREX_SLIP_BPS_SIDE,
            swap_pct_per_day=-FOREX_JPY_CARRY_PCT_PER_DAY_ESTIMATE,  # carry income
            bot_name=f"forex.{cfg['name']}",
        )

    # Build the joint calendar — union of all bots' indices.
    all_idx_set: set[pd.Timestamp] = set(btc_out["exposure_base"].index)
    for r in pair_results.values():
        all_idx_set |= set(r["exposure_base"].index)
    cal = pd.DatetimeIndex(sorted(all_idx_set))

    equity_exp = _equity_in_position_series(cal)

    # Reindex every bot's series onto the joint calendar.
    btc_base = btc_out["exposure_base"].reindex(cal).fillna(0.0)
    btc_addon = btc_out["exposure_addon"].reindex(cal).fillna(0.0)
    btc_addon_pnl = btc_out["addon_pnl_pct"].reindex(cal).fillna(0.0)
    pair_base = {n: r["exposure_base"].reindex(cal).fillna(0.0) for n, r in pair_results.items()}
    pair_addon = {n: r["exposure_addon"].reindex(cal).fillna(0.0) for n, r in pair_results.items()}
    pair_addon_pnl = {n: r["addon_pnl_pct"].reindex(cal).fillna(0.0) for n, r in pair_results.items()}

    # Joint per-bar exposure WITH all addons firing freely (no cap).
    forex_base_total = sum(pair_base.values(), pd.Series(0.0, index=cal))
    forex_addon_total = sum(pair_addon.values(), pd.Series(0.0, index=cal))
    total_unblocked = (
        equity_exp + btc_base + btc_addon + forex_base_total + forex_addon_total
    )

    # ----- Cap-aware re-pass -----
    # For each addon-attempt event, compute combined exposure AT THE INSTANT
    # of the attempt as (equity_exp + main_legs + already-active addons).
    # Then test each cap value to see if it would block.
    events: list[dict] = []
    events.extend(btc_out["addon_events"])
    for r in pair_results.values():
        events.extend(r["addon_events"])
    events.sort(key=lambda e: (e["date"], e["bot"]))

    # Active-addon tracking per cap variant: bot -> bool.  We re-walk events
    # in date order; an addon attempt's blocked/allowed status depends on
    # which sibling addons are ALREADY active under the same cap.  Addon
    # "active" lifespan = while its base trade is open (looked up from trades).
    bot_open_intervals = _build_open_intervals(btc_out, pair_results)

    cap_results = {cap: {"allowed_events": [], "blocked_events": []} for cap in CAP_VARIANTS}

    for ev in events:
        date = ev["date"]
        bot = ev["bot"]
        addon_size = ev["addon_size_pct"]
        # Combined exposure at this date excluding the proposed addon.
        eq_now = float(equity_exp.loc[date]) if date in equity_exp.index else EQUITY_MAX_POS_PCT
        btc_b = float(btc_base.loc[date]) if date in btc_base.index else 0.0
        fx_b = float(forex_base_total.loc[date]) if date in forex_base_total.index else 0.0
        base_combined = eq_now + btc_b + fx_b

        for cap in CAP_VARIANTS:
            # Sum already-active addons (other bots only) under this cap.
            active_addons_pct = _active_addon_total_for_cap(
                cap=cap, as_of=date, this_bot=bot,
                cap_results=cap_results[cap]["allowed_events"],
                bot_open_intervals=bot_open_intervals,
            )
            projected = base_combined + active_addons_pct + addon_size
            allowed = projected <= cap + 1e-9
            row = {
                **ev,
                "combined_pre_addon": base_combined + active_addons_pct,
                "projected_post_addon": projected,
                "cap": cap,
                "allowed": bool(allowed),
            }
            if allowed:
                cap_results[cap]["allowed_events"].append(row)
            else:
                cap_results[cap]["blocked_events"].append(row)

    # PnL impact: per cap, sum the addon_pnl across the calendar but mask
    # the days when the addon was blocked under that cap.  The unblocked
    # series IS the pnl when no cap blocks any addon.
    addon_pnl_by_cap: dict[float, pd.Series] = {}
    for cap in CAP_VARIANTS:
        # Per-bot mask: 1.0 if addon present AND allowed under cap, else 0.
        mask_btc = _mask_for_cap(
            cap=cap, bot="btc", calendar=cal,
            allowed=cap_results[cap]["allowed_events"],
            blocked=cap_results[cap]["blocked_events"],
            bot_open_intervals=bot_open_intervals,
        )
        cap_pnl = btc_addon_pnl * mask_btc
        for name in pair_results.keys():
            mask = _mask_for_cap(
                cap=cap, bot=f"forex.{name}", calendar=cal,
                allowed=cap_results[cap]["allowed_events"],
                blocked=cap_results[cap]["blocked_events"],
                bot_open_intervals=bot_open_intervals,
            )
            cap_pnl = cap_pnl + pair_addon_pnl[name] * mask
        addon_pnl_by_cap[cap] = cap_pnl

    return {
        "calendar": cal,
        "events": events,
        "cap_results": cap_results,
        "addon_pnl_by_cap": addon_pnl_by_cap,
        "btc_out": btc_out,
        "pair_results": pair_results,
        "equity_exp": equity_exp,
        "btc_base": btc_base,
        "btc_addon": btc_addon,
        "forex_base_total": forex_base_total,
        "forex_addon_total": forex_addon_total,
        "total_unblocked": total_unblocked,
    }


def _build_open_intervals(btc_out: dict, pair_results: dict[str, dict]) -> dict[str, list[tuple]]:
    """Map bot_name -> list of (entry_date, exit_date) intervals.

    Used by the cap-aware re-pass to know whether a bot's main position
    (and therefore its addon, if it had fired) is open on a given date.
    """
    intervals: dict[str, list[tuple]] = {}
    intervals["btc"] = [(t["entry_date"], t["exit_date"]) for t in btc_out["trades"]]
    for name, r in pair_results.items():
        intervals[f"forex.{name}"] = [(t["entry_date"], t["exit_date"]) for t in r["trades"]]
    return intervals


def _active_addon_total_for_cap(
    *,
    cap: float,
    as_of: pd.Timestamp,
    this_bot: str,
    cap_results: list[dict],
    bot_open_intervals: dict[str, list[tuple]],
) -> float:
    """Sum addon_size_pct of OTHER bots whose addon is currently active.

    An addon is active under this cap iff:
      (a) its attempt was allowed for this cap, AND
      (b) the bot's underlying base trade is still open as of `as_of`.
    """
    total = 0.0
    for row in cap_results:
        if row["bot"] == this_bot:
            continue
        # Was the bot's base trade still open on `as_of`?
        if not _bot_in_position(bot_open_intervals.get(row["bot"], []), as_of):
            continue
        # The addon must have fired strictly before `as_of` to count.
        if row["date"] > as_of:
            continue
        total += float(row["addon_size_pct"])
    return total


def _bot_in_position(intervals: list[tuple], date: pd.Timestamp) -> bool:
    """Return True if `date` falls inside any (entry, exit] interval."""
    for entry, exit_ in intervals:
        if entry < date <= exit_:
            return True
    return False


def _mask_for_cap(
    *,
    cap: float,
    bot: str,
    calendar: pd.DatetimeIndex,
    allowed: list[dict],
    blocked: list[dict],
    bot_open_intervals: dict[str, list[tuple]],
) -> pd.Series:
    """Per-bar mask: 1.0 on days the addon is allowed AND its base trade is open."""
    mask = pd.Series(0.0, index=calendar)
    bot_events = [e for e in allowed if e["bot"] == bot]
    intervals = bot_open_intervals.get(bot, [])
    # For each allowed addon event, mark every day from event date until the
    # underlying trade's exit_date.
    for ev in bot_events:
        ev_date = ev["date"]
        exit_date = None
        for entry, exit_ in intervals:
            if entry <= ev_date <= exit_:
                exit_date = exit_
                break
        if exit_date is None:
            continue
        day_mask = (mask.index >= ev_date) & (mask.index <= exit_date)
        mask.loc[day_mask] = 1.0
    return mask


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


def annualized_income(addon_pnl_series: pd.Series, equity: float) -> float:
    """Convert a per-bar decimal-PnL series into $/yr at the given equity.

    Sum the PnL across the window, divide by years, multiply by equity and
    the FTMO 80% trader split.
    """
    if len(addon_pnl_series) == 0:
        return 0.0
    n_years = len(addon_pnl_series) / 365.25
    total_pnl_pct = float(addon_pnl_series.sum())
    if n_years <= 0:
        return 0.0
    cagr_addon = total_pnl_pct / n_years
    return equity * cagr_addon * TRADER_PROFIT_SPLIT * LIVE_DEGRADATION_MULTIPLIER


def report(result: dict) -> str:
    cap_results = result["cap_results"]
    addon_pnl_by_cap = result["addon_pnl_by_cap"]
    cal = result["calendar"]
    n_years = len(cal) / 365.25

    bot_event_counts: dict[str, int] = defaultdict(int)
    for ev in result["events"]:
        bot_event_counts[ev["bot"]] += 1

    lines: list[str] = []
    lines.append("=" * 84)
    lines.append("CAP-vs-ADDON BINDING SIMULATION")
    lines.append("=" * 84)
    lines.append(
        f"Window: {cal.min().date()} -> {cal.max().date()}  ({n_years:.1f} years)"
    )
    lines.append(
        f"Initial equity: ${INITIAL_EQUITY:,.0f}   "
        f"Cap variants tested: {', '.join(f'{c*100:.1f}%' for c in CAP_VARIANTS)}"
    )
    lines.append(
        f"Equity bot exposure model: constant {EQUITY_MAX_POS_PCT*100:.0f}% "
        f"(conservative upper bound)"
    )
    lines.append("")
    lines.append("--- Addon-attempt event counts (total addons triggered, before cap test) ---")
    total_attempts = 0
    for bot in sorted(bot_event_counts):
        lines.append(f"  {bot:24s}: {bot_event_counts[bot]:5d}")
        total_attempts += bot_event_counts[bot]
    lines.append(f"  {'TOTAL':24s}: {total_attempts:5d}")
    lines.append("")

    lines.append("--- Block frequency by cap value ---")
    lines.append(f"  {'Cap':>6s} | {'Allowed':>8s} | {'Blocked':>8s} | {'Block %':>9s}")
    for cap in CAP_VARIANTS:
        n_allowed = len(cap_results[cap]["allowed_events"])
        n_blocked = len(cap_results[cap]["blocked_events"])
        total = n_allowed + n_blocked
        pct = (n_blocked / total * 100.0) if total else 0.0
        lines.append(f"  {cap*100:5.1f}% | {n_allowed:8d} | {n_blocked:8d} | {pct:8.2f}%")
    lines.append("")

    lines.append("--- Annual income captured at each cap ($200K equity, 60% live mult, 80% split) ---")
    lines.append(f"  {'Cap':>6s} | {'Total addon PnL':>18s} | {'Annual income':>16s} | {'Delta vs 0.75':>16s}")
    base_income = annualized_income(addon_pnl_by_cap[0.75], INITIAL_EQUITY)
    for cap in CAP_VARIANTS:
        total_pct = float(addon_pnl_by_cap[cap].sum())
        income = annualized_income(addon_pnl_by_cap[cap], INITIAL_EQUITY)
        delta = income - base_income
        lines.append(
            f"  {cap*100:5.1f}% | {total_pct*100:+17.4f}% | ${income:>14,.0f}/yr | ${delta:>+14,.0f}/yr"
        )
    lines.append("")

    # Theoretical-max exposure context for the operator.
    max_concurrent = float(result["total_unblocked"].max())
    n_unblocked_breach = {
        cap: int((result["total_unblocked"] > cap).sum()) for cap in CAP_VARIANTS
    }
    n_total = len(cal)
    lines.append("--- Unblocked simulation max exposure (no cap enforced) ---")
    lines.append(f"  Max concurrent exposure observed: {max_concurrent*100:.2f}%")
    lines.append(
        f"  Days above 75% / 82.5% / 90% / 100%: "
        f"{n_unblocked_breach[0.75]} / {n_unblocked_breach[0.825]} / "
        f"{n_unblocked_breach[0.90]} / {n_unblocked_breach[1.00]}  "
        f"(of {n_total} bars)"
    )
    lines.append("")

    return "\n".join(lines)


def main() -> None:
    logger.info("Running cap-vs-addon binding simulation...")
    result = run_simulation()
    text = report(result)
    print(text)
    # Persist a JSON dump for the markdown writer.
    out_dir = Path("docs/audit")
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "2026_05_23_cap_addon_sim.txt"
    summary_path.write_text(text, encoding="utf-8")
    logger.info("Wrote %s", summary_path)


if __name__ == "__main__":
    main()
