# SPY Trading Bot

Algorithmic trading bot for SPY (S&P 500 ETF). Uses a LightGBM signal model to predict direction and a rule-based execution engine for position management, sizing, and risk control. Targets swing trades with 2-5 day holds.

Built after 6 failed iterations with RecurrentPPO reinforcement learning. LightGBM achieves 40-60% walk-forward pass rates vs <15% for RL.

## Architecture

**Two-stage hybrid system:**

1. **Signal Model** — LightGBM 3-class classifier (UP / FLAT / DOWN) trained on 20 years of daily data with purged walk-forward cross-validation (13 folds, stride=1). Outputs a score in [-1, +1].
2. **Execution Engine** — Pure rule-based. Handles Kelly-criterion sizing, ATR-based stops (stop-loss, take-profit, trailing, partial profit, time stop), cooldown periods, and risk management.

```
Historical Data (20yr, 10 tickers)
    |
    v
Feature Engine (22 cross-asset + price/vol features)
    |
    v
LightGBM Training (13-fold walk-forward CV + Optuna tuning)
    |
    v
SHAP Audit + Promotion Gate (6 hard criteria)
    |
    v
Atomic Promotion → models/production.lgb + sidecar JSONs

Live Trading Loop (15-min bars):
    |
    v
MultiTickerFetcher → Feature Values → Signal Score [-1, +1]
    |
    v
ExecutionEngine (Kelly sizing, ATR stops, regime gating, news gate)
    |
    v
Alpaca Broker (paper or live, idempotent submit, supervised fill stream)
    |
    v
State Persistence + Dashboard + Discord Alerts (async)
```

## Current Production Model (v11)

Promoted 2026-04-25 after the audit + recalibration round. Walk-forward across 13 years:

| Metric | Value |
|---|---|
| Profitable folds | 10/13 |
| Median Sharpe | 1.57 |
| Worst-fold drawdown | 0.59% |
| EV per trade (net) | +97 bps |
| Profit factor | 2.90 |
| Win rate / payoff | 64% / 1.36 |
| SHAP-stable features | 17/22 (77%) |
| Total trades (across all folds) | 375 |

All 6 promotion gate criteria pass. Tuned execution: SL 2.60×ATR, TP 4.97×ATR, trail 4.85%, partial 2.4% at 3.9%, time-stop 260 daily-bar-equivalents (~10 trading days). Signal threshold: 0.058. Drift baseline: mean +0.21, std 0.11, n=3772.

## Features

### Signal Model (22 features)

| Group | Features |
|---|---|
| Volatility | `vix_level`, `vix_term_structure`, `rv_iv_spread`, `atr_norm` |
| Cross-asset | `spy_tlt_corr_20d` (returns, not prices), `hyg_lqd_spread`, `dxy_momentum_5d` |
| Price/volume | `volume_change`, `gap_pct`, `sma_20_ratio`, `rsi_14`, `macd_signal` |
| Regime | `regime_score` (trend_up / trend_down / chop / crisis, NaN-propagating on missing data) |
| Derived vol/momentum | `vol_zscore_60d` (epsilon-floored std), `mom_3d`, `range_expansion`, `vix_change_5d`, `close_pos_20d` |
| Options-implied | `vvix_level`, `vvix_to_vix_ratio`, `skew_level`, `skew_zscore_60d` (epsilon-floored) |

ATR-adaptive labels (UP/FLAT/DOWN) with ex-dividend masking on the lookahead window.

### Training Pipeline

1. **13-fold walk-forward CV** with stride=1 (every year tested OOS) and 14-day embargo
2. **Optuna tuning** (250 trials) — objective is `median(sharpe) - 0.5·std(sharpe) - 0.2·sparse_folds` (sparse-fold penalty stops the search from converging on near-zero-trade configs that win on lucky outliers)
3. **SHAP stability audit** — per-feature flip-budget calibrated to 40% (regime-conditional macro features can flip with VIX regimes), majority-stable threshold 50%
4. **Promotion gate** (all 6 must pass):
   - ≥10/13 folds profitable
   - Median Sharpe ≥ 0.4
   - Max drawdown ≤ 15%
   - **EV per trade ≥ 30 bps net** (calibrated to actual 4 bps RT cost stack — earlier 50 bps assumed 10-20 bps cost noise from a different config)
   - Profit factor ≥ 1.2
   - SHAP majority-stable (≥50%)
5. **Atomic promotion** to `models/production.lgb` + sidecar JSONs (params, threshold, sizing stats, execution params) only if all gates pass. Multi-file replace bracketed by `.promotion_in_progress` sentinel; live loop's reload waits up to 3s on the sentinel.

### Execution Engine

- **Tenth-Kelly sizing** with rolling-window recalibration (every 20 closed trades, 60-trade lookback)
- **ATR-based stops**: SL/TP, trailing (with **gap-through fill check** — backtest now matches live fill behavior on overnight gaps), partial profit (cost math fixed: each leg charges full RT on its size, summing to one full RT on the original notional), time stop
- **Cooldown** (8 bars / 120 min) + **same-day re-entry guard** with signal-delta gate
- **Regime gating** (default blocks: `crisis`)
- **News gate** (fail-closed; skips malformed entries instead of failing entire calendar)

### Risk Management

- **Daily loss limit**: 3% (stricter than FTMO 5%)
- **Kill switch**: 6% peak-relative drawdown halts permanently (stricter than FTMO 10%)
- **Circuit breaker**: 3 stop-loss exits within 60 min triggers a 2-hour halt
- **MTM kill check** runs the halt check inside the bar handler but **defers the broker flatten outside the decision lock** so the 5s fill wait can't starve the EOD close handler
- **Halt flag persistence** across restarts; `_cumulative_pnl` / `_peak_cumulative_pnl` / `_stop_loss_times` rehydrated on reconcile
- **Data-fetch circuit breaker**: 3 consecutive fetch failures auto-pauses entries
- **News gate fail-closed**: missing/empty calendar blocks new entries
- **ATR staleness fallback**: rejects ATR > 1 trading day old, alerts on degraded mode

### Live Trading

- **Alpaca paper / live** via alpaca-py SDK
- **Idempotent order submission**: every order carries a `client_order_id`; on retry-after-timeout we fetch the existing order instead of duplicating; 4xx (other than 429) errors are not retried
- **Websocket streaming** for 15-min bars (IEX or SIP); on clean disconnect the loop exits non-zero so the supervisor restarts cleanly
- **Bar aggregator flush watchdog** runs every 30s — emits the in-progress window past wall-clock end so a quiet EOD bar never gets dropped
- **Supervised order/fill stream**: TradingStream wrapped in an exponential-backoff supervisor thread (no longer silently dies on disconnect)
- **Multi-ticker yfinance fetcher** with hard 30s per-fetch timeout (thread-level)
- **NYSE calendar** (full-day + half-day, 2024-2030)
- **State persistence**: position, qty (incl. partial-fill reconciliation), risk state, halt flags
- **Drift auto-pause** with regime gate (skips during `crisis` regime — drift z-score legitimately spikes during regime shifts and pausing then would convert volatility into missed exits)

### Dashboard & Control Plane

- **Streamlit dashboard** at `http://localhost:8501`
- **System status panel**: live/offline/paused, heartbeat age, bar source, model file
- **Job manager**: spawns the supervised live loop as a subprocess, tracks PID, enables Start/Stop from UI
- **Control bus** (SQLite): kill switch, pause/resume, close position, reload model, refresh calendar, reconcile, shutdown — all audited
- **Order events** stream from TradingStream
- **Backtest divergence panel**: live signal mean/std vs `signal_baseline.json`, z-score drift visualization
- **Native auto-refresh** via `st.rerun()` (no full page reload — preserves session state and avoids form double-submits)
- **Reverse-read log tail** (handles multi-MB `trading.log` without OOM)

### Notifications

- **Discord webhooks**: queued via daemon thread + bounded queue — never blocks the bar handler. URL is type-only-logged on errors so an exception trace can't leak the webhook secret.
- Disabled gracefully if `DISCORD_WEBHOOK_URL` is unset.

## Project Structure

```
src/
  config.py                    # YAML config loader + env var loading
  data/
    database.py                # SQLite WAL-mode storage
    fetcher.py                 # yfinance historical data fetcher
    backfill.py                # Bulk historical backfill
  features/
    engine.py                  # 22 cross-asset / price / regime / options-implied features
    labels.py                  # ATR-adaptive 3-class labels (UP/FLAT/DOWN), triple-barrier alt
    regime.py                  # Market regime classifier
  model/
    train.py                   # LightGBM training + walk-forward CV + Optuna tuning
    predict.py                 # Signal score from class probs
    validate.py                # Promotion gate (6 hard criteria, recalibrated)
    shap_audit.py              # SHAP stability across folds (40% flip budget, 50% majority threshold)
    backtest.py                # Signal backtester
    run_training.py            # Full training pipeline + atomic promote
    baseline.py                # Drift baseline (training-period score distribution)
    compute_baseline.py        # CLI: python -m src.model.compute_baseline
  execution/
    sizing.py                  # Tenth-Kelly + rolling window + adaptive threshold
    stops.py                   # ATR SL/TP, trailing (with gap-through), partial profit, time stop
    engine.py                  # Entry/exit orchestration, cooldown, regime gating
    backtest.py                # Full backtest harness (cost math fixed)
  risk/
    risk_manager.py            # Circuit breaker, kill switch, daily loss
  broker/
    adapter.py                 # AlpacaAdapter (idempotent submit_order via client_order_id)
    mock_adapter.py            # MockAdapter for testing
    news_gate.py               # Calendar event filter (skip-bad-entries, timezone-aware)
    market_calendar.py         # NYSE calendar (2024-2030)
    state.py                   # SQLite state persistence (with set_state_many for batched writes)
    discord.py                 # Async daemon-thread webhook queue
    live_data.py               # Multi-ticker fetcher (30s thread-timeout per fetch)
    live_loop.py               # APScheduler bar loop + flush watchdog + supervised order stream
    metrics.py                 # Slippage, signal distribution, divergence
    control_bus.py             # SQLite command queue
    order_stream.py            # Async TradingStream wrapper + OrderEventStore
    job_manager.py             # Dashboard-spawned supervisor + maintenance jobs
    _job_wrapper.py            # Subprocess sentinel writes
    dashboard_data.py          # Pure data-loading (testable, no Streamlit)
    dashboard.py               # Streamlit UI + control plane (env-gated auto-refresh)
    calendar_updater.py        # FMP economic calendar refresh (UTC → ET conversion)
    update_calendar.py         # CLI: python -m src.broker.update_calendar
    stream.py                  # BarAggregator (with stale-window flush) + Alpaca/Mock streams
    main.py                    # CLI entry — supports --live with TTY OR env-var confirmation
scripts/
  run_forever.py               # Supervisor (auto-restart on crash, exponential backoff)
  retrain_scheduler.py         # Scheduled retraining (atomic multi-file promote with sentinel)
config/
  settings.yaml                # All configuration parameters
  economic_calendar.json       # High-impact events (UTC fetched, ET stored, timezone-tagged)
  signal_baseline.json         # Drift baseline (regenerated on each promotion)
tests/                         # 757 tests across the module suite
```

## Prerequisites

- Python 3.12
- An [Alpaca](https://alpaca.markets/) brokerage account (free paper trading account works)

## Installation

```bash
git clone https://github.com/your-username/SPY-TradingBot.git
cd SPY-TradingBot

python -m venv venv

# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate

pip install -r requirements.txt
```

## Configuration

### Environment Variables

```bash
# Required for paper or live trading
ALPACA_API_KEY=your_alpaca_api_key
ALPACA_SECRET_KEY=your_alpaca_secret_key

# Optional — Discord trade notifications
DISCORD_WEBHOOK_URL=https://discord.com/api/webhooks/...

# Optional — automated economic calendar refresh
FMP_API_KEY=your_financial_modeling_prep_key

# Required only when running --live from a non-TTY context (CI/CD, supervisor scripts)
# In an interactive terminal you'll be prompted to type 'YES' instead.
SPY_BOT_LIVE_CONFIRMED=YES
```

**Where to get them:**
- **Alpaca keys**: [alpaca.markets](https://alpaca.markets/) → Paper Trading → API Keys
- **Discord webhook**: Server Settings → Integrations → Webhooks → New Webhook
- **FMP API key**: [financialmodelingprep.com](https://financialmodelingprep.com/) (free tier works)

### Settings (`config/settings.yaml`)

Every parameter is in YAML — never hardcoded. Key sections:

| Section | Controls |
|---|---|
| `broker` | Alpaca URL, symbol (SPY), timeframe (15Min) |
| `data` | Tickers, history start, DB path, `auto_adjust=false` (live-feed parity) |
| `model` | Path, signal threshold, walk-forward stride, label method, feature list, ATR-scaled flat zone |
| `execution` | Kelly fraction (0.10), ATR multipliers, trailing/partial/time-stop, cooldown, `regime_blocks: [crisis]` |
| `risk` | Circuit breaker (3 stops/60min), kill switch (6%), daily loss limit (3%), `flatten_on_halt: true` |
| `news` | `enabled: true`, `block_minutes_before: 30`, `block_minutes_after: 15` |
| `live` | Bar interval, market hours, websocket toggle, drift auto-pause params, kelly recalibration cadence |
| `backtest` | `cost_bps: 2.0`, `slippage_bps: 1.0` (per side, vol-scaled with `slippage_atr_scale: 0.5`) |
| `alerts` | Discord toggles for trade/error/daily summary |

### Economic Calendar

Stored as `config/economic_calendar.json`. Each entry is in **US/Eastern** with an explicit `timezone` field:

```json
{"date": "2026-04-29", "time": "14:00", "event": "FOMC Decision", "impact": "high", "timezone": "America/New_York"}
```

FMP returns events in UTC; the updater converts to ET before writing so news_gate's ET interpretation lines up with actual release times. Refresh:

```bash
python -m src.broker.update_calendar
```

(Requires `FMP_API_KEY`. Bot also auto-refreshes weekly on Sunday 18:00 ET.)

## Running

### 1. Train the Signal Model

```bash
python -m src.model.run_training --tune --n-trials 250
```

Pipeline:
1. Loads 20 years of daily bars for 10 tickers (SPY, ^VIX, ^VIX9D, ^VIX3M, TLT, HYG, LQD, DXY=F, ^VVIX, ^SKEW)
2. Computes 22 features
3. Generates ATR-adaptive labels with ex-dividend masking
4. Optuna tunes LightGBM hyperparams + signal threshold + execution params
5. Walk-forward CV across 13 folds (every year tested OOS)
6. SHAP stability audit
7. **6-criteria promotion gate** — atomic promote to `production.lgb` + sidecars only if every criterion passes

If the gate fails, current production stays untouched. Re-run with `--n-trials` higher if Optuna hit a bad local optimum.

### 2. Compute Signal Baseline

```bash
python -m src.model.compute_baseline
```

Saves `config/signal_baseline.json`. Drift detection compares live signal mean/std to this baseline.

### 3. Run Paper Trading — Recommended Path

**Use the dashboard's job manager.** Start the dashboard:

```bash
streamlit run src/broker/dashboard.py
```

Open `http://localhost:8501`, switch to **Advanced view**, click **Start Bot**. The dashboard spawns `scripts.run_forever` as a supervised subprocess and tracks its PID. Stop with the **Stop Bot** button.

### 3b. Run Paper Trading — CLI

If you prefer the CLI:

```bash
python -m scripts.run_forever
```

This is the supervisor wrapper that auto-restarts on crash (exponential backoff: 30s → 60s → 120s, capped at 5 min, 10 restarts/hour brake). The supervisor process itself runs in your terminal.

For a single-process run without the supervisor (development / debugging):

```bash
python -m src.broker.main
```

### 4. Run Live Trading (Real Money)

**WARNING**: real money. Tested with paper for at least 30 trades first.

Interactive (terminal):
```bash
python -m src.broker.main --live   # prompts for YES
```

Non-interactive (supervisor / CI):
```bash
SPY_BOT_LIVE_CONFIRMED=YES python -m src.broker.main --live
```

(Without a TTY and without the env var, `--live` aborts so you can't accidentally run real-money mode unattended.)

### 5. Tests

```bash
pytest tests/ -v          # all 757 tests
pytest tests/ -k kelly    # filter
pytest tests/test_engine.py
```

The suite covers every module: data, features, labels, training, prediction, validation, execution, stops, sizing, risk, broker adapters, live loop, state, news gate, control bus, order stream, dashboard, metrics, integration.

## Trading Modes

The bot supports two brokers (Alpaca and MT5) and several modes per broker.
The active mode is set in `config/settings.yaml` under `broker.<provider>.mode`.

| `provider` | `mode` | What it is | Real money? |
|---|---|---|---|
| `alpaca` | `paper` | Alpaca paper trading API (default) | No |
| `alpaca` | `live` | Alpaca live API | **Yes** |
| `mt5` | `demo` | MT5 demo account (e.g., FTMO Free Trial) | No |
| `mt5` | `challenge` | FTMO paid Challenge / Verification (still demo capital) | No |
| `mt5` | `funded` | FTMO Funded account (post-Challenge) | **Yes** |

Real-money modes require explicit confirmation at startup -- either interactive
(`Type 'YES' to confirm`) or via `SPY_BOT_LIVE_CONFIRMED=YES` env var for
non-interactive runs.

### Switching modes

* Alpaca paper -> Alpaca live: set `broker.alpaca.mode: live` and
  `broker.alpaca.base_url: https://api.alpaca.markets`. Or pass `--live` as
  a CLI flag (mutates both at startup).
* FTMO demo -> Challenge: buy a Challenge from FTMO, update `.env` with the
  new credentials, set `broker.mt5.mode: challenge` and `broker.mt5.symbol: US500`
  (drop the `.sim` suffix), update `broker.mt5.server` to whatever FTMO assigns
  (typically `FTMO-Server2`).
* FTMO Challenge -> Funded: pass the Challenge, get new credentials, set
  `broker.mt5.mode: funded` and `broker.mt5.server: FTMO-Server3` (or whatever
  FTMO assigns).

## Recent Improvements (audit + remediation, 2026-04-25)

A full read of every module surfaced 22 actionable issues; all fixed. Highlights:

**Correctness**
- News gate timezone bug — FMP returns UTC, news_gate parsed as ET → block windows fired ~4h late. Calendar updater now converts UTC → ET before writing; old entries migrated.
- Order idempotency — `client_order_id` generated before the retry loop; duplicate-id rejections fetch the existing order instead of creating a second one. 4xx errors no longer retried.
- Regime classifier propagates NaN on missing inputs instead of substituting 0 → "chop" (a fabricated regime during data outages).
- `spy_tlt_corr_20d` now correlates returns, not raw closes (trending series produced near-constant correlation).
- Promotion gate recalibrated: SHAP threshold 75% → 50% (true majority), flip budget 25% → 40% (regime features can flip), EV gate 50 bps → 30 bps (matches actual 4 bps cost stack).
- Optuna objective penalizes folds with <5 trades (was rewarding lucky-outlier configs).
- Backtest cost math fixed for partial-profit legs (was undercharging by ~25%).

**Operational robustness**
- Bar aggregator now flushes the in-progress window on a 30s wall-clock watchdog (no more silently dropped EOD bars on quiet sessions).
- Order stream wrapped in supervised exponential-backoff loop (was a daemon that silently died on disconnect).
- Decision lock released before broker submits — kill switch can't starve the EOD bar handler during a 5s fill wait.
- Websocket clean-return triggers a non-zero exit so the supervisor restarts (was silently exiting `start()`).
- Discord notifications via daemon thread + bounded queue (no more 5s blocking on outage; webhook URL no longer leakable in error logs).
- yfinance per-fetch hard timeout (30s thread-level ceiling).
- Drift auto-pause skips during `crisis` regime (false-positive risk during legitimate regime shifts).
- Heartbeat writes ~20 keys in one transaction via `set_state_many` (less SQLite contention with the websocket bar handler).
- Multi-file model promotion bracketed by `.promotion_in_progress` sentinel; reload waits up to 3s.
- News gate skips malformed entries instead of failing entire calendar.
- Trailing stop checks gap-through fill (open vs trail price), matching SL semantics.
- Dashboard auto-refresh uses `st.rerun()` (no full page reload, no form double-submit).
- `--live` falls back to `SPY_BOT_LIVE_CONFIRMED=YES` env var when run non-interactively.
- Dashboard log tail reverse-reads from EOF (no more loading 100MB+ log files into memory).
- Generic `_retry` skips 4xx and "no position" 404s (saves ~3s on every startup `get_position` probe).

## How the Signal Model Works

### Signal Score

The model outputs class probabilities `P(DOWN), P(FLAT), P(UP)`, converted to a single score:

```
signal_score = P(UP) - P(DOWN)     # range [-1, +1]
```

The execution engine enters when `|signal_score| > tuned_threshold` AND outside the ATR-adaptive flat zone (widens with realized vol so high-vol regimes need stronger conviction).

## How the Execution Engine Works

On each 15-min bar during market hours:

1. **Mark-to-market** any open position so risk checks see current unrealized drawdown
2. **Check MTM kill switch / daily loss** — set halt flags, queue flatten for OUTSIDE the lock
3. **Check news gate** — if blocked, skip new entries (exits still fire)
4. **In a position?** Run all stops (SL → TP → trailing → partial → time)
5. **Flat?** Check signal vs threshold + ATR-adaptive flat zone, calculate Kelly size, check regime, submit if all green
6. **Submit orders** with idempotent `client_order_id`
7. **Persist state** atomically
8. **Notify** via Discord (queued, non-blocking)
9. **Outside the lock**: run the flatten if MTM halt queued one

### Stop Hierarchy

| Stop | Trigger (production v11) | Action |
|---|---|---|
| Stop-loss | Price hits entry − 2.60×ATR | Full exit (with gap-through fill) |
| Take-profit | Price hits entry + 4.97×ATR | Full exit |
| Trailing stop | Price drops 4.85% from peak | Full exit (with gap-through fill) |
| Partial profit | Position gains 3.9% | Sell 2.4% of position |
| Time stop | 260 daily-bar-equivalents (~10 trading days) since entry | Full exit at close |

## Key Design Decisions

| Decision | Rationale |
|---|---|
| SPY only | Master one market before expanding |
| LightGBM over RL | Sample-efficient, interpretable; 40-60% walk-forward pass rate vs <15% for RL |
| Daily features, 20yr history | Regime coverage (2008, COVID, 2022 bear) matters more than bar count |
| Tenth-Kelly sizing | Prop-firm-safe even when realized edge varies |
| Risk limits stricter than FTMO | 3% daily / 6% kill switch (FTMO: 5% / 10%) |
| 15-min live bars | Balances signal quality with reaction time |
| `auto_adjust=false` for prices | Live Alpaca feed is raw; training must match or ATR/labels diverge from real fills |
| EV gate at 30 bps | Calibrated to actual 4 bps RT cost stack — leaves ~7.5x clean-alpha cushion above modeled costs |
| Charge full RT cost per partial leg | Each leg's notional contributes proportionally to entry+exit; sums to one full RT on original notional |

## Troubleshooting

### Model file not found
```
WARNING: Model file not found at models/production.lgb — signals will return 0.0
```
Run `python -m src.model.run_training --tune` first.

### Promotion gate failed
The training run completed but the model didn't pass the gate. Re-run with more trials (`--n-trials 500`), or inspect `models/promotion.json` to see which criterion failed.

### Websocket streaming disabled
```
WARNING: Websocket streaming disabled: 'ALPACA_API_KEY'
```
Set `ALPACA_API_KEY` and `ALPACA_SECRET_KEY`. The bot also handles clean stream-disconnects by exiting non-zero so the supervisor restarts.

### Calendar refresh disabled
```
WARNING: FMP_API_KEY not set — automated calendar refresh disabled
```
Optional. The bot loads the existing `config/economic_calendar.json` regardless. Refresh manually via `python -m src.broker.update_calendar` once you have a key.

### `_check_calendar_coverage` warning past 2030
The NYSE calendar table covers through 2030-12-31. Extend `src/broker/market_calendar.py` before that runs out — the bot fails closed past coverage.

### DB has position but broker does not
Normal after a position is closed externally (e.g., manually via Alpaca). The bot auto-reconciles on startup.

### `--live` aborts non-interactively
```
ERROR: --live requires interactive confirmation OR SPY_BOT_LIVE_CONFIRMED=YES
```
Run from an interactive terminal and type `YES`, or set the env var explicitly.

## License

Private repository. All rights reserved.
