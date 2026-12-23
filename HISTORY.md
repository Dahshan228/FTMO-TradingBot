# Project History

Change log, research findings, and rejected experiments. The main `README.md` reflects current state only; this file is the audit trail.

---

## Phase 1-5: Foundation (Alpaca era)

Single-symbol SPY swing bot via Alpaca paper. Built the LightGBM signal pipeline, full-Kelly execution engine, ATR stops + trailing + partial profit + time stop, news-gate, NYSE calendar, drift detection, dashboard, and broker abstraction (BrokerAdapter + AlpacaAdapter).

## Phase 6: Dashboard control plane

ControlBus (SQLite command queue), Alpaca TradingStream + OrderEventStore, system status + heartbeat panels, persistent backtest baseline.

## Phase 7: Robustness & safety

Re-entry guard, rolling Kelly window, walk-forward stride, news-gate fail-closed, `Position.qty` (lot) tracking, MTM gating, ATR staleness fallbacks, degraded-mode alerts, halt-flag persistence, ATR-scaled flat zone, manual pause, partial-fill reconciliation, NYSE 2024-2030 calendar.

## Phase 8: Regime + job manager

Regime classifier (`trend_up` / `trend_down` / `chop` / `crisis`) with entry gating. Dashboard-driven supervisor.

## Phase 9: FTMO multi-bot

MT5 adapter, FTMO compliance layer (5%/10% loss limits, 8-10% stagnation, 30-day inactivity), BTC trend bot, forex multi-pair bot, combined exposure cap, daily snapshot job, SQLite backup job, drawdown band tracker, inactivity tracker.

## Phase 10: FX_DBL_BTC15 redeploy (2026-05-03)

Sizing bump driven by swap-aware analysis: forex JPY pairs earn +0.005-0.008%/day positive carry, which offsets the extra BTC swap drag from the size bump.

| Param | Before | After |
|---|---|---|
| BTC position size | 12% | 15% |
| Forex per-pair size | 5% | 10% |
| Combined exposure cap | 60% | 75% |

Selected over 8 alternatives (`scripts/forex_redeploy_backtest.py`). Bumping BTC alone gave more income but pushed 2018 max DD to -6.84% (ate the FTMO 8-10% stagnation buffer). Doubling forex alone preserved the hedge but only added +$117/yr. Combining both is the only path that improves income AND hedge while staying inside FTMO buffers.

Live income lift: +$1,079/yr (+23%) at $100K. Sharpe -0.05 (small). 2017 BTC bull +9.6pp better, 2022 hedge year +0.9pp better, 2018 chop -1.3pp worse.

Other Phase 10 changes:
- Pre-close entry gate (FTMO weekend gap rule — block new forex entries within 2h of Friday 17:00 ET close)
- `modify_stops` NO_CHANGES retcode handled silently

## Phase 11: GBPUSD removal (2026-05-05)

Forex pairs reduced from 3 to 2 after walk-forward showed GBPUSD's contribution was essentially zero across 16 years.

## Phase 12: Regime-gate refresh (2026-05-07)

Walk-forward backtest now passes per-bar regime series so saved fold metrics match live engine behavior. Fixed a paperwork divergence where the live engine's `crisis` regime block was inactive during walk-forward, materially understating expected performance.

| Fold | Before | After |
|---|---|---|
| 2020 | -3.48% | +5.13% |
| 2022 | -3.36% | -0.72% |

Combined live CAGR +7.28% → +7.81%; live income +$5,803/yr → +$6,249/yr. The `production.lgb` boosters were unchanged — only the metrics computed against them changed. Production training pipeline (`src/model/run_training.py`) now passes the regime series by default so future retrains stay calibrated to live behavior.

## CHFJPY added (2026-05-08)

3rd forex pair, +$163/yr live. Safe-haven cross with near-zero correlation (≤0.04) to GBPJPY/USDJPY, standalone Sharpe 0.58, +$554 contribution to the 2022 hedge year. Brought combined exposure to exactly 75% (the cap). Sensitivity sweep showed edge concentrated 2020-2025 — drop if 12 months live shows no profitable trades.

## Phase 13: Wave 2B tuning (2026-05-11)

Exhaustive research session covering 28 candidates across all 3 bots. Five changes shipped, combined backtest lift roughly +$5,565/yr at $200K + 2pp MaxDD reduction. Tests 1361 → 1376.

### Shipped

1. **BTC main BE lock** (`broker.btc.scale_on_profit.lock_main_at_be: true`)
   When B6's +1 ATR trigger fires, the main position's SL also moves to entry price. Composes with B6's addon-BE-stop: on a retrace, both legs close near BE instead of just the addon. +$310/yr at $100K, zero MaxDD impact (interaction-additive).

2. **BTC 3/50 MA** (was 5/75)
   Walk-forward validated: IS rank #8 by income but **OOS rank #1** in 2020-2026 unseen window. +$2,003/yr OOS at $100K, Sharpe 1.054 → 1.182, 3/4 regime windows positive.

3. **BTC ATR=1.5x stop** (was 2.0x)
   Sweep on 3/50 stack: +$281/yr, Sharpe 1.431 → 1.465, MaxDD 10.8% → 9.5%, all 3 sub-windows positive.

4. **Forex B6 addon=0.75** (was 0.5)
   Per-pair sweep shows all 3 pairs (GBPJPY/USDJPY/CHFJPY) improve both income AND Sharpe with the larger addon. Combined +$580/yr at $200K. Distinct from BTC where larger addon LOWERS Sharpe — forex's positive carry rewards bigger in-trend positions; BTC's negative swap punishes them.

5. **Cross-bot consensus sizing** (`risk.consensus_sizing_enabled: true`)
   New entries scale by direction agreement across the 3 bots: `|c|=3 → 1.00x, |c|=2 → 0.85x, |c|=1 → 0.65x, |c|=0 → 0.50x`. Each bot publishes its direction (-1/0/+1) to SQLite on every tick; entry path reads other bots' state and applies multiplier to new entries only. Backtest: -1.6% income for **-16.4% MaxDD reduction**, +0.06 Sharpe, 2018 worst-year DD -12.21% → -10.13%. New module `src/risk/consensus_sizing.py` + 15 tests.

### Rejected (don't re-propose without new data)

Anything that **exits or shrinks the position cuts the right tail.** Working levers are additive (B6, main BE, consensus sizing); failed levers all break trend capture.

- Wednesday-flat swap mitigation, weekend-flat, time-decay sizing
- MFE ratchet (all variants), partial profit-taking, HIGH-MFE tracking, time-based stagnation exit
- Forecast-to-Fill (confidence-weighted sizing), Donchian ensemble, barbell trend lookback
- Forex MA sweep (already at optimum), forex ATR sweep (already at optimum)
- DD-conditional sizing at memory thresholds (4%/7%); 3%/5% works but consensus sizing dominates it
- Equity Kelly cap reduction (linear trade-off, not alpha)
- Equity regularization sweep (even mild config kills signal — Optuna optimum is structural)
- XGBoost as equity replacement (Optuna 50-trial: -0.40 Sharpe gap)
- Alternative-data equity features (OVX/GVZ/GLD/yield-curve all pass correlation screen but 25-feature Optuna retrain still -0.43 Sharpe gap vs 22-feature production)
- BTC dominance / ETH cross-signal gate, cross-asset correlation gate (VIX, SPY-TLT, SPY DD)
- BTC vol-regime parameter switching (best variant +$3,450 but Sharpe drops 0.20)
- Combined exposure cap sweep (cap never binds at current sizing — concurrent peak is 67%)
- B6 trigger sweep (trigger value doesn't matter; addon fraction is the lever)
- Equity holding-period sweep (`time_stop` never the binding constraint)
- Equity model retraining with new features (with or without Optuna)

The equity bot's 22-feature LightGBM is at a structural ceiling. Multiple independent paths (CPCV PBO 0.588, regularization sweep, XGBoost Optuna, new-features Optuna) confirm material improvement would require multi-week external data infrastructure (news sentiment NLP, options order flow, etc.).

---

## Deep audit (2026-05-10)

Five-agent audit found three CRITICAL and twelve HIGH defensive gaps; all fixed in the same session. Highlights:

- **Equity bot fail-closed on FTMO equity-fetch failures.** `_ftmo_consecutive_fetch_failures` counter mirrors the BTC/forex pattern — pauses after 3 consecutive `get_account()` exceptions.
- **Flatten-on-halt alerts on non-fill.** When an FTMO-triggered close order fails, Discord alert with `MANUAL INTERVENTION REQUIRED` fires immediately.
- **Dashboard pause/close broadcasts to all three bots.** Basic View's `Close Position` and `Pause Trading` buttons now use `_broadcast` so BTC and forex also respond.
- **Pending-entry intent guards the combined-exposure cap** against concurrent BTC + forex entries. Each bot writes a `pending_entry:<provider>` row (30s TTL) before its broker round-trip; the cap check sums other bots' in-flight notional.
- **MT5OrderStream tolerates transient empty `positions_get` polls** (2-poll threshold).
- **Supervisors refuse to start if another instance is already alive** (PID liveness check before writing `supervisor_pid`).
- **FTMO baseline read has freshness retry.** BTC at 17:01 Prague / forex at 17:02 retry up to 5×1s if the equity-bot baseline `updated_at` is >600s old.
- **Equity bot quietly skips on `MarketClosedError`** instead of Discord-spamming during broker maintenance.
- **BTC/forex halt fail-closed on persistent `_get_current_price` or `is_connected` raises** (3-strike thresholds).
- **`production_execution.json` overrides logged at WARNING.**
- **BTC/forex runners warn loudly** if `settings.yaml` is missing a tuning key.
- **Stale H1 bar refused for stop checks.** `btc_runner._get_current_price` rejects bars older than 2 hours.

---

## Full audit + fixes (2026-05-11)

Six-slice audit + fix sweep. 9 CRITICAL + 20 HIGH shipped. Notable fixes:

- $100K-key drift (some code paths assumed initial=100K hardcoded)
- Partial + trail leak (partial-fill state could leak into trailing logic)
- B6 race (concurrent main-close + addon-fill)
- News-gate stale-pass (gate could accept stale calendar with no warning)
- Consensus first-day-undersize (no published directions yet → 0.50x on day 1)

Tests 1376 → 1433.

---

## Phase 14: Pre-funding hardening + news-sentiment R&D (2026-05-15)

**Shipped (production):**

- **Live-vs-backtest divergence alerter** (`src/risk/divergence_monitor.py` + `scripts/divergence_alert.py`) — 5 daily rules check live performance against backtest envelopes (CAGR, MaxDD, Sharpe, swap drag, win rate). Discord alert when a rule trips. Catches degradation early without an operator having to eyeball metrics.
- **Shadow validation framework** (`src/strategies/shadow*.py` + `src/broker/shadow_main.py` + `scripts/run_forever_shadow.py` + `config/shadow_strategies.yaml`) — fourth supervisor runs candidate strategies paper-side against live MT5 ticks so we can validate variants without spending Challenge capital. Three shadow strategies seeded for the migration window.
- **Per-symbol swap-rate registry** (`src/risk/swap_rates.py`) — single source of truth for overnight swap rates per symbol, with optional override from live broker telemetry. Used by backtests and the divergence alerter.
- **Pre-funded migration dry-run** (`scripts/test_funded_migration.py`) — exercises the `.sim` → live symbol swap end-to-end so the actual funding-day cutover is a script invocation, not a checklist of edits.

Tests 1434 → 1469.

**R&D only (NOT promoted):**

- **GDELT news-sentiment pipeline** (`src/features/news_sentiment.py` + `scripts/fetch_gdelt_*.py` + `scripts/generate_synthetic_gdelt.py` + 16 tests). Built end-to-end: GDELT BigQuery fetcher → sentiment feature builder → Phase 3 LightGBM retraining comparison → Phase 4 CPCV integration. Real GDELT data, Optuna-tuned. PBO improved 0.588 → 0.494 (CAUTION → still flagged) but Mean Sharpe **degraded -13.6%**. Did not promote. Code kept as scaffolding for a future approach with a different signal-extraction layer.
- **Algorithmic BTC swap mitigation, exhaustively closed.** 36 candidate variants (Wednesday-flat, time-decay sizing, weekend-flat re-validation against 12-day live divergence, 1h-bar tactical exit, vol-conditional hold, swap-aware regime gate, etc.) + 2 broker-side checks (D2 broker-rate audit confirming 20% live worse than modeled, D3 FTMO server-setting review). All FAILED. The -$3,940/yr swap drag at $200K is the structural cost of long-only BTC on FTMO CFDs; trend-capture asymmetry trumps swap-payment minimization. 1h cache `data/btc_1h.csv` (62K bars) retained for future research only.

Equity bot's structural ceiling confirmed for a 3rd independent time (CPCV → regularization sweep → XGBoost-Optuna → new-features-Optuna). Material lift requires multi-week alternative-data infrastructure.

---

## Review and corrections (2026-12-23)

Re-ran everything on data through December 2026.

- **Fixed: backtest returns were booked on the wrong dates.** The equity curve starts after the slow-MA warm-up, but five scripts lined it up with the first bar. BTC returns landed 50 days early and forex 20-30 days early, so the bots were not compared on the same days. Yearly tables and combined drawdowns from before this date are affected. A bot's own total return is not. The helper now lives beside `backtest_btc_trend`. `mean_rev_backtest.py` had a separate one-bar version of the same mistake.
- **Fixed: the FTMO daily loss limit was hardcoded at 5%.** It is now `broker.mt5.daily_loss_pct`, read by all three bots, the dashboard, the health check, the divergence alert and the combined backtest. FTMO moved some Swing accounts to 3% on 2026-12-17.
- **Equity model retrained: gate FAILED** (`sharpe_adequate`, `positive_edge`). Median Sharpe 0.30, 2026 fold -2.08%.
- **Corrected result, 2015 to 2026-12-23:** +10.02% gross CAGR, Sharpe 1.14, max DD 10.08%. Losing years: 2018, 2022, 2026. Year-by-year table in `README.md`.
- **Rejected: diversified trend portfolio.** One untuned design (21/63/252-day trend, volatility-scaled) across US indices, gold, silver, oil, BTC and seven FX majors lost 2.9% a year over 2015-2025 after estimated financing costs.

Conclusion: the system is sound engineering without a proven edge. More tuning on 2015-2025 will not change that.

Tests 1645 → 1656.

---

## Combined portfolio backtest (year-by-year)

> **Superseded.** This table predates the 2026-12-23 date fix, stop modeling and swap recalibration. Kept as a record.

Re-run end-to-end via `python -m scripts.forex_redeploy_backtest` post-FX_DBL_BTC15 redeploy with regime-gated equity refresh (2026-05-07).

| Year | Combined gross | Max DD | Notes |
|---|---|---|---|
| 2015 | +5.37% | -4.08% | |
| 2016 | +17.91% | -5.33% | |
| 2017 | +41.19% | -6.88% | BTC bull |
| 2018 | -7.04% | -7.69% | BTC chop + larger Kelly post-refresh |
| 2019 | +19.62% | -4.15% | |
| 2020 | +40.65% | -3.39% | BTC bull + equity gate flips fold positive |
| 2021 | +3.69% | -4.67% | |
| 2022 | +0.83% | -2.99% | regime-gated equity positive in bear year |
| 2023 | +19.94% | -2.53% | |
| 2024 | +9.63% | -2.42% | |
| 2025 | +3.04% | -2.50% | |

**Aggregate 2015-2025:** +12.97% gross CAGR / +7.81% live (60% live multiplier captures slippage + spread + swap drag). 11/12 profitable years; only 2018 down (-7.04%, well under FTMO 10%). Worst single day -2.81%. Max DD 13.50% peak-to-trough on a built-up account; first-year max DD from a fresh start is -7.69% (2018 chop), leaving ~0.3pp under FTMO 8% stagnation alarm.

| Metric | Gross (theoretical) | Live (60% mult) |
|---|---|---|
| CAGR | +12.97% | +7.81% |
| Avg annual income (80% split, $100K) | $10,415 | $6,249 |
| **Median year income (80% split, $100K)** | $6,000 | **$3,600** |
| Sharpe (annualized) | — | **1.38** |
| Max drawdown | — | 13.50% |

---

## Demo vs funded reconciliation (2026-04-27 → 2026-05-06, 9 days)

Verified that FTMO Demo P&L is an accurate proxy for funded performance. Demo runs on `OANDA-Demo-1` — OANDA's real demo server, sourcing prices, swap rates, commissions, and margin behavior from the same liquidity provider FTMO uses on funded.

| Bot | Closed | Commission | Swap | Total fees | Notes |
|---|---:|---:|---:|---:|---|
| Equity (US500) | 1 | $0.00 | -$6.08 | **-$6.08** | US500.sim has zero commission — fees baked into spread |
| BTC (BTCUSD) | 0 (1 open since day 1) | -$3.75 | -$78.03 | **-$81.78** | Swap ~$8.67/day on 0.15 lots — single biggest cost |
| Forex (3 pairs) | 6 closed, 1 open | -$1.42 | -$0.49 | **-$1.91** | Negligible at current size |
| **Total** | | **-$5.17** | **-$84.60** | **-$89.77** | |

**Live BTC swap divergence (2026-05-08, 12-day analysis):** actual rate ~-0.072%/day vs -0.060%/day modeled — about 20% worse than backtests. On 0.15 lots that's ~$10.40/day, ~$3,800/yr if continuously held. The original FX_DBL_BTC15 backtest used the modeled rate; live projections adjusted down accordingly. Does NOT trigger weekend-flat reconsideration (requires +50% deterioration; we're at +20%).

What matches between demo and funded: spreads, commissions, swap rates, margin requirements, leverage (1:30 Swing), symbol behavior, market hours, weekend gap behavior, slippage on normal conditions, FTMO 5%/10% loss limits.

What may differ: symbol naming (`.sim` suffix dropped — handled by migration checklist), stress-condition slippage (~0.1-0.3% extra drag/yr), order-routing scrutiny (FTMO reviews funded for non-realistic patterns; daily cadence bots are fine).

Bottom line: demo P&L can be used as a live proxy, with the 60% live multiplier from the combined backtest applied.

---

## Scale-on-Profit (B6) backstory

Added 2026-05-08 after Wave 2A research. Default `enabled: false` so legacy deployments are unaffected; opt in per environment.

### Why this is structurally different from the failed pyramiding test (#13)

The 2026-04 pyramiding test stacked ATR-based stops on each add, accumulating drawdown risk across the stack. B6's break-even stop on the add caps the add-on's worst-case at zero gross PnL — if price retraces all the way to entry, the broker fires the add's BE SL while the original position keeps its own ATR stop and continues to manage drawdown. That contract is what made walk-forward 4/4 sub-windows positive on every BTC and forex pair (Wave 2A subagent backtests at `scripts/test_btc_b6.py`, `scripts/test_forex_b6.py`).

### Realistic income lift (cap-gate-throttled)

| Bot | Backtest live $/yr at $100K | Realistic w/ 75% cap | At $200K realistic |
|---|---:|---:|---:|
| BTC (1.0 ATR + 50%) | $5,942 | $3,000-4,800 | $6,000-9,500 |
| Forex (3 pairs combined) | $1,605 | $800-1,300 | $1,600-2,600 |
| **Total** | $7,547 | **$3,800-6,100** | **$7,600-12,100** |

Backtest's loose-cap check assumed every triggered add-on fires; production gate (sentinel `this_provider="mt5_btc_addon"` / `"mt5_forex_addon"`) throttles add-ons to 50-80% of trigger events during multi-bot busy periods.

**Equity bot B6 was deliberately skipped** — its $280/yr backtest lift didn't justify ExecutionEngine surgery on the project's most-tested code path, and the CPCV result already flagged the equity bot's edge as fragile (PBO 0.588).

---

## Failed alpha levers (Previously rejected, do not retry)

From the original V5.x post-mortem and subsequent research sessions:

**V5.x (legacy reward shaping):** sortino term, pnl_reward, conviction multiplier, peak-capture bonus, flat-bonus, drawdown penalty, early-exit penalty, tiny-move penalty, trade_quality scoring.

**Intraday LightGBM:** 39 walk-forward folds, average Sharpe -5.75 to -12.81; needs paid intraday feeds.

**Meta-labeling (3 versions):** daily cadence × 25-30 trades/year too few samples for Lopez de Prado technique.

**Multi-symbol equity:** NDX/DJI/GDAXI all failed promotion gate; 2022 combined would blow FTMO 10% at full Kelly.

**Silver/gold trend:** gold lost -2% over 13 years walk-forward; both lack BTC's persistent trend behavior.

**Long+short BTC:** Sharpe degraded 0.93 → 0.42 vs long-only; squeezes hurt.

**Crude oil trend (2026-05-05):** best config $201/yr live after CFD roll + swap drag; not worth a slot.

**Mean-reversion (2026-05-05):** best config $373-700/yr live; income too small to justify 4th bot at $100K scale; revisit at $500K+ funded.

**GDELT news sentiment (2026-05-15):** end-to-end pipeline (fetcher + features + retraining + CPCV) on real GDELT data + Optuna tuning. PBO improves (0.588 → 0.494) but Mean Sharpe degrades -13.6% vs production 22-feature LightGBM. Equity model is at a structural ceiling; raw GDELT tone/volume is too noisy at daily cadence to add signal.

**Algorithmic BTC swap mitigation (2026-05-15):** 36 algorithmic variants + 2 broker-side checks confirmed dead. BTC's -$3,940/yr swap drag at $200K is structural to long-only BTC CFDs on FTMO. Right-tail capture trumps swap minimization. Don't re-attempt without a new framework.
