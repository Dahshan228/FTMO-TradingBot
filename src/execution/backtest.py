"""Backtest harness — feeds historical data through the real ExecutionEngine."""

from __future__ import annotations

import math
from dataclasses import dataclass

import pandas as pd

from src.execution.engine import ExecutionEngine


@dataclass
class BacktestResult:
    equity_curve: pd.Series        # equity value per bar, indexed by timestamp
    trades: list[dict]             # from engine.trade_log
    summary: dict                  # total_return, sharpe, max_drawdown, win_rate, profit_factor, num_trades


def _swap_cost_for_trade(trade: dict, swap_pct_per_day: float) -> float:
    """Calendar-days-held × daily swap rate for a closed trade.

    Sign convention: POSITIVE rate = cost (subtracted from PnL); NEGATIVE
    rate = income (added back to PnL via negative subtraction). Zero
    disables swap modeling.

    Applied symmetrically to long and short. The live-measured equity rate
    (0.0098%/day per ``src/risk/swap_rates.py``) is on long positions; shorts
    typically receive a small positive carry net of broker spread, so this
    is mildly pessimistic on the short side. Equity bot's historical
    direction skew is small enough (3-class signal with bull-market label
    bias) that the asymmetry is in the noise.

    Returns 0.0 when rate is exactly zero or trade timestamps are missing.
    """
    if swap_pct_per_day == 0:
        return 0.0
    entry_time = trade.get("entry_time")
    exit_time = trade.get("exit_time")
    if entry_time is None or exit_time is None:
        return 0.0
    try:
        days_held = max(0, (exit_time.date() - entry_time.date()).days)
    except AttributeError:
        return 0.0
    return swap_pct_per_day * days_held


def _cost_fraction_for_bar(
    *,
    base_cost_fraction: float,
    slip_fraction: float,
    atr_val: float,
    close: float,
    atr_scale: float,
    atr_ref_pct: float,
    max_multiplier: float,
) -> float:
    """Regime-scaled round-trip cost fraction for a trade closing on a bar.

    Base cost = commission/spread (``base_cost_fraction - slip_fraction``) +
    baseline slippage (``slip_fraction``). When ``atr_scale > 0``, the
    slippage portion scales linearly with realized vol — (ATR/close) /
    atr_ref_pct — so stops triggered in a 2x-vol regime pay roughly 2x
    slippage. Constant-bps slippage understates the real cost of trading in
    stressed regimes and biases promotion-gate stats optimistic.
    """
    if atr_scale <= 0 or close <= 0 or atr_val <= 0 or atr_ref_pct <= 0:
        return base_cost_fraction
    realized_vol_pct = atr_val / close
    vol_ratio = realized_vol_pct / atr_ref_pct
    # multiplier(1) = 1 when vol == ref; interpolates linearly from there.
    multiplier = 1.0 + atr_scale * (vol_ratio - 1.0)
    multiplier = max(1.0, min(multiplier, max_multiplier))
    fixed_portion = base_cost_fraction - slip_fraction
    return fixed_portion + slip_fraction * multiplier


def run_backtest(
    prices: pd.DataFrame,
    signals: pd.Series,
    atr: pd.Series,
    config: dict,
    initial_equity: float = 100_000,
    win_rate: float = 0.55,
    avg_win: float = 0.02,
    avg_loss: float = 0.015,
    cost_bps: float = 10.0,
    slippage_bps: float = 2.0,
    daily_bar_mode: bool = False,
    slippage_atr_scale: float = 1.0,
    slippage_atr_ref_pct: float = 0.01,
    slippage_max_multiplier: float = 5.0,
    regimes: pd.Series | None = None,
    force_close_eod: bool = True,
    swap_pct_per_day: float = 0.0,
) -> BacktestResult:
    """Run a backtest by feeding bars through ExecutionEngine.

    Parameters
    ----------
    prices:
        DataFrame with columns: timestamp, open, high, low, close, volume.
    signals:
        Signal scores per bar, aligned with prices rows.
    atr:
        ATR values per bar, aligned with prices rows.
    config:
        Full config dict with execution, model, risk sections.
    initial_equity:
        Starting portfolio value in dollars.
    win_rate, avg_win, avg_loss:
        Kelly sizing parameters forwarded to ExecutionEngine.
    cost_bps:
        Round-trip transaction cost in basis points — spread + commission.
        10 bps ≈ 0.10% covers typical SPY round-trip.
    slippage_bps:
        Per-side execution slippage in basis points (applied on both entry
        and exit). Models the gap between the bar close that triggered the
        engine decision and the actual fill price on a 15-min bar. Default
        2 bps/side = 4 bps round-trip on top of ``cost_bps``. Promotion-gate
        Kelly/Sharpe must account for this — live trading pays it whether or
        not we model it, and silently understating cost inflates sizing.
    slippage_atr_scale:
        If > 0, per-trade slippage scales linearly with realized vol
        (ATR/close) relative to ``slippage_atr_ref_pct``. High-vol days widen
        spreads and shred stops; constant-bps slippage understates that
        cost. 1.0 means "at 2x ref vol, slippage doubles". 0 disables.
    slippage_atr_ref_pct:
        Reference realized vol (ATR/close fraction, e.g. 0.01 = 1%) at which
        ``slippage_bps`` applies unchanged. Typical SPY daily ATR%.
    slippage_max_multiplier:
        Cap on the vol-scaled slippage multiplier so a single outlier bar
        can't wipe the whole equity curve via the cost model.
    force_close_eod: bool
        When True, match live behaviour (``force_close_eod=true`` in config):
        any open position is closed at the first bar of a new calendar date.
        On daily-bar datasets every bar IS one date, so this is a no-op;
        the flag only has an effect on intraday datasets where multiple bars
        share the same date. The backtest auto-detects which case applies by
        inspecting whether all bar dates are unique — if so, EOD closes are
        suppressed as redundant.
    swap_pct_per_day: float
        Daily overnight financing rate as a decimal fraction (e.g.
        ``0.000098`` = 0.0098%/day for US500 long; ``0.00072`` for BTC long).
        Multiplied by calendar days held to compute the swap drag on each
        closed trade, then subtracted from PnL alongside transaction costs.
        Default 0 disables swap modeling (back-compat with callers that
        already absorb swap in their live-degradation multiplier). Use
        constants in ``src.risk.swap_rates`` to feed this.
    """
    engine = ExecutionEngine(
        config, win_rate=win_rate, avg_win=avg_win, avg_loss=avg_loss,
        daily_bar_mode=daily_bar_mode,
    )

    equity = initial_equity
    equity_values: list[float] = []
    timestamps: list = []

    # Cost fractions for a round-trip on a given notional.
    # ``base_cost_fraction``  = full round-trip cost (entry slip + exit slip + commission).
    # ``slip_fraction``       = round-trip slippage portion (vol-scaled separately).
    #
    # For a partial-profit sequence the trade_log gets two entries — a partial
    # leg (size = partial_fraction × N) and a residual leg (size = (1-partial)
    # × N). Charge ``base_cost_fraction`` on EACH leg's size: this is
    # mathematically equivalent to "charge entry on full N + one exit per leg
    # on each leg's size" because each leg's notional contribution to the
    # entry cost is exactly proportional to its size. Total cost paid on a
    # partial sequence equals total cost paid on a single full close at the
    # same N — which matches reality (one entry plus equal exit notional).
    #
    # The earlier per-leg split ("entry on first leg, exit-only on second leg")
    # systematically undercharged partial trades by 0.25*cost_bps + 0.5*slippage_bps
    # — for the live config (cost=2, slip=1) that's ~1 bps less per partial,
    # biasing Optuna toward partial-heavy configurations.
    base_cost_fraction = (cost_bps + 2.0 * slippage_bps) / 10_000.0
    slip_fraction = 2.0 * slippage_bps / 10_000.0  # round-trip slippage only

    prices_reset = prices.reset_index(drop=True)
    n_bars = len(prices_reset)
    signals_vals = signals.values
    atr_vals = atr.values
    # Per-bar regime feed. None disables the engine's regime filter entirely
    # (preserves backwards compat with tests that build bars without a VIX/SMA
    # context). When supplied, must be row-aligned with ``prices``.
    regime_vals = regimes.values if regimes is not None else None

    # Detect whether the dataset is intraday (multiple bars share a date).
    # On daily-bar datasets every bar has a unique date, so EOD close is a
    # no-op. On intraday datasets, fire when the calendar date changes.
    bar_dates = prices_reset["timestamp"].apply(
        lambda t: t.date() if hasattr(t, "date") else pd.Timestamp(t).date()
    )
    is_intraday = len(bar_dates.unique()) < n_bars  # True iff some dates repeat

    # Track the entry key so we know when a new position has been opened.
    _pos_entry_key: tuple | None = None

    for i in range(n_bars):
        row = prices_reset.iloc[i]
        timestamp = row["timestamp"]
        open_ = float(row["open"])
        high = float(row["high"])
        low = float(row["low"])
        close = float(row["close"])
        signal = float(signals_vals[i])
        atr_val = float(atr_vals[i])
        bar_date = bar_dates.iloc[i]

        # --- EOD force-close (Fix 3) ---
        # On intraday datasets, close any open position when the calendar date
        # changes. Close at the PRIOR bar's close (last bar of the prior
        # session), NOT this bar's open — live closes 15 min before NYSE
        # close at the second-to-last bar's close, never holding through the
        # overnight gap. Closing at this-day's open would book the gap into
        # backtest PnL, biasing strategies that depend on overnight rallies.
        if force_close_eod and is_intraday and engine.position is not None:
            pos_entry_date = bar_dates.iloc[engine.position.entry_bar]
            if bar_date != pos_entry_date:
                # Check whether the position has already been partially closed
                # on a prior bar of the same day — still force-close remainder.
                eod_prev_log_len = len(engine.trade_log)
                eod_fill_price = (
                    float(prices_reset.iloc[i - 1]["close"])
                    if i > 0 else float(open_)
                )
                eod_fill_ts = (
                    prices_reset.iloc[i - 1]["timestamp"]
                    if i > 0 else timestamp
                )
                engine._close_position(i - 1 if i > 0 else i, eod_fill_ts,
                                        eod_fill_price, "eod_close")
                # Re-bind ``open_`` for the cost calc so cost notation reflects
                # the actual fill (not this bar's open which we no longer use).
                open_ = eod_fill_price
                eod_cost_fraction = _cost_fraction_for_bar(
                    base_cost_fraction=base_cost_fraction,
                    slip_fraction=slip_fraction,
                    atr_val=atr_val,
                    close=open_,
                    atr_scale=slippage_atr_scale,
                    atr_ref_pct=slippage_atr_ref_pct,
                    max_multiplier=slippage_max_multiplier,
                )
                eod_new_log_len = len(engine.trade_log)
                for trade in engine.trade_log[eod_prev_log_len:eod_new_log_len]:
                    # Charge full round-trip cost on the leg's size — see the
                    # comment block by base_cost_fraction. Aggregated across
                    # all legs of a partial sequence, this equals exactly one
                    # full round-trip on the original notional.
                    applied = eod_cost_fraction
                    swap_cost = _swap_cost_for_trade(trade, swap_pct_per_day)
                    total = applied + swap_cost
                    trade["pnl"] -= total
                    trade["gross_pnl"] = trade["pnl"] + total
                    trade["cost"] = applied
                    trade["swap_cost"] = swap_cost
                    pnl_dollars = trade["pnl"] * trade["size"] * equity
                    equity += pnl_dollars
                _pos_entry_key = None

        prev_log_len = len(engine.trade_log)

        # Detect new position entry (before on_bar, capture key afterwards).
        prev_pos_key = (
            (engine.position.entry_bar, engine.position.entry_time)
            if engine.position is not None else None
        )

        # Mark-to-market any open position before on_bar so the engine's
        # can_trade() gate sees the current unrealized drawdown — matching
        # the live loop's _update_unrealized_pnl. Without this, kill-switch
        # and daily-loss trip only on realized exits and backtest Kelly
        # stats end up more optimistic than live behaviour.
        pos = engine.position
        if pos is not None:
            if pos.side == "long":
                unreal_raw = (close - pos.entry_price) / pos.entry_price
            else:
                unreal_raw = (pos.entry_price - close) / pos.entry_price
            engine._risk_manager.update_unrealized(unreal_raw * pos.size)
        else:
            engine._risk_manager.update_unrealized(0.0)

        regime_val = (
            str(regime_vals[i]) if regime_vals is not None and regime_vals[i] is not None else None
        )
        actions = engine.on_bar(
            bar_idx=i,
            timestamp=timestamp,
            open_=open_,
            high=high,
            low=low,
            close=close,
            signal=signal,
            atr=atr_val,
            regime=regime_val,
        )

        # Detect whether a new position was opened this bar (entry happened).
        new_pos_key = (
            (engine.position.entry_bar, engine.position.entry_time)
            if engine.position is not None else None
        )
        if new_pos_key is not None and new_pos_key != prev_pos_key:
            _pos_entry_key = new_pos_key

        # Charge full round-trip cost on each leg of a partial-profit sequence.
        # Per-leg base_cost_fraction × leg_size sums across legs to exactly one
        # full round-trip on the original notional (entry on full N + exits on
        # leg sizes whose total equals N). Vol-scaling applied to the slippage
        # portion only — commission shouldn't scale with realized vol.
        full_rt_cost = _cost_fraction_for_bar(
            base_cost_fraction=base_cost_fraction,
            slip_fraction=slip_fraction,
            atr_val=atr_val,
            close=close,
            atr_scale=slippage_atr_scale,
            atr_ref_pct=slippage_atr_ref_pct,
            max_multiplier=slippage_max_multiplier,
        )

        new_log_len = len(engine.trade_log)
        for trade in engine.trade_log[prev_log_len:new_log_len]:
            cost_fraction = full_rt_cost
            swap_cost = _swap_cost_for_trade(trade, swap_pct_per_day)
            total = cost_fraction + swap_cost
            trade["pnl"] -= total
            trade["gross_pnl"] = trade["pnl"] + total
            trade["cost"] = cost_fraction
            trade["swap_cost"] = swap_cost
            pnl_dollars = trade["pnl"] * trade["size"] * equity
            equity += pnl_dollars

        if engine.position is None and prev_pos_key is not None:
            _pos_entry_key = None

        # Mark-to-market any open position so the equity curve reflects
        # unrealized drawdowns, not just realized PnL at close time. Without
        # this, Sharpe and max_drawdown are understated (equity only moves on
        # trade close) and the promotion gate sees optimistic risk stats.
        pos = engine.position
        if pos is not None:
            if pos.side == "long":
                unreal = (close - pos.entry_price) / pos.entry_price
            else:
                unreal = (pos.entry_price - close) / pos.entry_price
            mtm_equity = equity * (1.0 + unreal * pos.size)
        else:
            mtm_equity = equity

        # Preserve initial_equity on bar 0 when nothing happened (matches the
        # prior behaviour for cooldown_bars > 0 configs).
        if i == 0 and new_log_len == prev_log_len and pos is None:
            equity_values.append(initial_equity)
        else:
            equity_values.append(mtm_equity)

        timestamps.append(timestamp)

    # Force-close any open position at end of run
    if engine.position is not None:
        last_row = prices_reset.iloc[-1]
        last_close = float(last_row["close"])
        last_ts = last_row["timestamp"]
        prev_log_len = len(engine.trade_log)
        engine.on_bar(
            bar_idx=n_bars,
            timestamp=last_ts,
            open_=last_close,
            high=last_close,
            low=last_close,
            close=last_close,
            signal=0.0,
            atr=atr_vals[-1],
        )
        # If on_bar with signal=0 didn't close (signal reversal only fires on
        # negative signal for long), close directly via _close_position
        if engine.position is not None:
            engine._close_position(n_bars, last_ts, last_close, "end_of_data")

        eod_full_rt_cost = _cost_fraction_for_bar(
            base_cost_fraction=base_cost_fraction,
            slip_fraction=slip_fraction,
            atr_val=float(atr_vals[-1]),
            close=last_close,
            atr_scale=slippage_atr_scale,
            atr_ref_pct=slippage_atr_ref_pct,
            max_multiplier=slippage_max_multiplier,
        )
        new_log_len = len(engine.trade_log)
        for trade in engine.trade_log[prev_log_len:new_log_len]:
            applied = eod_full_rt_cost
            swap_cost = _swap_cost_for_trade(trade, swap_pct_per_day)
            total = applied + swap_cost
            trade["pnl"] -= total
            trade["gross_pnl"] = trade["pnl"] + total
            trade["cost"] = applied
            trade["swap_cost"] = swap_cost
            pnl_dollars = trade["pnl"] * trade["size"] * equity
            equity += pnl_dollars
        # Update last bar equity
        equity_values[-1] = equity

    equity_curve = pd.Series(equity_values, index=pd.Index(timestamps, name="timestamp"))
    summary = _compute_summary(engine.trade_log, equity_curve, initial_equity)

    return BacktestResult(
        equity_curve=equity_curve,
        trades=engine.trade_log,
        summary=summary,
    )


def _compute_summary(
    trades: list[dict],
    equity_curve: pd.Series,
    initial_equity: float,
) -> dict:
    """Compute summary statistics from trades and equity curve."""
    final_equity = float(equity_curve.iloc[-1])
    total_return = (final_equity - initial_equity) / initial_equity

    # Per-bar returns from equity curve. Annualize using a constant inferred
    # from the equity_curve's index spacing — hardcoding sqrt(252) was wrong
    # for intraday: 15-min bars produce ~26× more samples than daily, so
    # Sharpe was divided by ~5.1 vs reality. Either daily-trained gates
    # rejected every intraday strategy or vice-versa. Auto-detection keeps
    # promotion-gate Sharpe consistent across resolutions.
    returns = equity_curve.pct_change().dropna()
    bars_per_year = 252.0  # default: daily
    try:
        if isinstance(equity_curve.index, pd.DatetimeIndex) and len(equity_curve.index) > 5:
            deltas = equity_curve.index.to_series().diff().dropna()
            median_delta = deltas.median()
            seconds = median_delta.total_seconds()
            if seconds > 0:
                # 252 trading days × 6.5 hr/day × 60 min/hr × 60 s/min
                trading_seconds_per_year = 252 * 6.5 * 3600
                bars_per_year = trading_seconds_per_year / seconds
    except Exception:
        bars_per_year = 252.0
    if len(returns) > 1 and returns.std() > 0:
        sharpe = float(returns.mean() / returns.std() * math.sqrt(bars_per_year))
    else:
        sharpe = 0.0

    # Max drawdown
    running_max = equity_curve.cummax()
    drawdowns = (equity_curve - running_max) / running_max
    max_drawdown = float(drawdowns.min())

    # Trade-level stats
    num_trades = len(trades)
    if num_trades == 0:
        return {
            "total_return": total_return,
            "sharpe": sharpe,
            "max_drawdown": max_drawdown,
            "win_rate": 0.0,
            "profit_factor": float("inf"),
            "num_trades": 0,
        }

    pnls = [t["pnl"] for t in trades]
    winners = [p for p in pnls if p > 0]
    losers = [p for p in pnls if p <= 0]

    win_rate = len(winners) / num_trades

    sum_winners = sum(winners)
    sum_losers = abs(sum(losers))
    if sum_losers == 0:
        profit_factor = float("inf")
    else:
        profit_factor = sum_winners / sum_losers

    return {
        "total_return": total_return,
        "sharpe": sharpe,
        "max_drawdown": max_drawdown,
        "win_rate": win_rate,
        "profit_factor": profit_factor,
        "num_trades": num_trades,
    }
