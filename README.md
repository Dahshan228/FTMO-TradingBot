# SPY Trading Bot

Algorithmic trading bot for SPY (S&P 500 ETF). Uses a LightGBM signal model to predict direction and a rule-based execution engine for position management, sizing, and risk control. Targets swing trades with 2-5 day holds.

Built after 6 failed iterations with RecurrentPPO reinforcement learning. LightGBM achieves 40-60% walk-forward pass rates vs <15% for RL.

## Architecture

**Two-stage hybrid system:**

1. **Signal Model** - LightGBM 3-class classifier (UP / FLAT / DOWN) trained on 20 years of daily data with purged walk-forward cross-validation (7 folds). Outputs a score in [-1, +1].
2. **Execution Engine** - Pure rule-based. Handles Kelly-criterion sizing, ATR-based stops (stop-loss, take-profit, trailing, partial profit, time stop), cooldown periods, and risk management.

```
Historical Data (20yr, 8 tickers)
    |
    v
Feature Engine (12 cross-asset features)
    |
    v
LightGBM Training (7-fold walk-forward CV)
    |
    v
SHAP Audit + Promotion Gate (6 hard criteria)
    |
    v
Validated Model (fold_7.lgb)

Live Trading Loop (15-min bars):
    |
    v
MultiTickerFetcher --> Feature Values --> Signal Score [-1, +1]
    |
    v
ExecutionEngine (Kelly sizing, ATR stops, risk checks)
    |
    v
Alpaca Broker (paper or live orders)
    |
    v
State Persistence + Dashboard + Discord Alerts
```

## Features

### Signal Model
- **12 cross-asset features**: VIX level, VIX term structure, realized vs implied volatility spread, normalized ATR, SPY-TLT correlation, HYG-LQD credit spread, DXY momentum, volume change, overnight gap, SMA ratio, RSI, MACD signal
- **ATR-adaptive labels**: Dynamic thresholds based on recent volatility, not fixed pip values
- **Purged walk-forward CV**: 7 folds with 5-day embargo between train and test sets to prevent lookahead bias
- **SHAP stability audit**: Features must show stable importance across all folds
- **Promotion gate**: Model must pass 6 hard criteria before deployment (profitable folds, Sharpe >= 0.4, max drawdown <= 15%, edge > 1.0, profit factor >= 1.2, SHAP stability)

### Execution Engine
- **Tenth-Kelly sizing**: Conservative position sizing (kelly_fraction = 0.10, max 10% of account)
- **Rolling Kelly window**: Recent-trades estimate smooths out stale long-term stats
- **ATR-based stops**: Stop-loss at 1.5x ATR, take-profit at 3.0x ATR
- **Trailing stop**: 1.5% from peak
- **Partial profit**: Takes 50% off at 4% gain
- **Time stop**: Exits after 20 bars if no stop hit
- **Cooldown**: 8 bars / 120 minutes between trades
- **Re-entry guard**: Blocks same-direction re-entry after a loss until signal refreshes
- **Regime gating**: Blocks entries in configured regimes (default: `crisis`)

### Risk Management
- **Daily loss limit**: 3% (stricter than FTMO's 5%)
- **Kill switch**: 6% cumulative loss halts all trading permanently (stricter than FTMO's 10%)
- **Circuit breaker**: 3 stop-loss exits within 60 minutes triggers a 2-hour trading halt
- **Halt flag persistence**: Kill switch / circuit-breaker state survives restarts
- **Data-fetch circuit**: Repeated fetch failures open a cooldown to avoid thrashing
- **MTM equity gating**: Risk checks use mark-to-market equity, not stale balance
- **News gate fail-closed**: Missing calendar blocks new entries rather than waving them through

### Live Trading
- **Alpaca integration**: Paper and live trading via alpaca-py SDK
- **Websocket streaming**: Real-time 15-minute bars via Alpaca websocket (IEX or SIP feed), falls back to polling
- **News gate**: Blocks entries 30 minutes before and 15 minutes after high-impact economic events (FOMC, CPI, NFP, etc.)
- **NYSE calendar**: Full-day holidays + half-day early closes (2024-2030), fails-closed past coverage
- **State persistence**: Position and risk state saved to SQLite, survives restarts
- **Broker reconciliation**: Detects and resolves mismatches between local state and broker position on startup, including partial fills
- **Staleness checks**: Detects stale bars / stale ATR and degrades to safe-mode rather than acting on bad data
- **Supervisor wrapper**: `scripts/run_forever.py` auto-restarts the live loop on crash

### Dashboard & Control Plane
- **Streamlit dashboard** at `http://localhost:8501`
- **System status panel**: Live/offline/paused badges, heartbeat monitoring, bar source indicator, model file status
- **Control commands**: Kill switch, pause/resume, close position, reload model, refresh calendar, reconcile, shutdown
- **Job manager**: Start/stop the live-loop supervisor and launch one-shot maintenance jobs (retrain, compute baseline, refresh calendar) directly from the dashboard
- **Order/fill events**: Real-time table of all order activity from Alpaca's TradingStream
- **Command audit log**: Full history of every control command with status and timestamps
- **Live log tail**: Stream `trading.log` directly in the dashboard
- **Backtest divergence**: Live signal distribution vs saved baseline, z-score drift detection

### Notifications
- **Discord webhooks**: Trade alerts, error notifications, and daily performance summaries
- Gracefully disabled if `DISCORD_WEBHOOK_URL` is not set

## Project Structure

```
src/
  config.py                    # YAML config loader + env var loading
  data/
    database.py                # SQLite WAL-mode storage
    fetcher.py                 # yfinance historical data fetcher
    backfill.py                # Bulk historical data backfill
  features/
    engine.py                  # 12 cross-asset features
    labels.py                  # ATR-adaptive 3-class labels (UP/FLAT/DOWN)
    regime.py                  # Market regime classifier (trend_up / trend_down / chop / crisis)
  model/
    train.py                   # LightGBM training + purged walk-forward CV
    predict.py                 # Signal score from model probabilities
    validate.py                # Promotion gate (6 hard criteria)
    shap_audit.py              # SHAP stability across folds
    backtest.py                # Signal backtester
    run_training.py            # Full training pipeline orchestrator
    baseline.py                # Signal baseline for drift detection
    compute_baseline.py        # CLI entry point for baseline computation
  execution/
    sizing.py                  # Kelly criterion sizing (tenth-Kelly + rolling window)
    stops.py                   # ATR-based SL/TP, trailing, partial profit, time stop
    engine.py                  # Entry/exit orchestration, cooldown, re-entry guard, regime gating
    backtest.py                # Full backtest harness using real engine
  risk/
    risk_manager.py            # Circuit breaker, kill switch, daily loss limit
  broker/
    adapter.py                 # BrokerAdapter ABC + AlpacaAdapter
    mock_adapter.py            # MockAdapter for testing
    news_gate.py               # Economic calendar event filter (fail-closed on missing data)
    market_calendar.py         # NYSE holidays + half-day early closes (2024-2030)
    state.py                   # Position/risk state persistence (SQLite)
    discord.py                 # Discord webhook notifications
    live_data.py               # Multi-ticker daily fetcher for live features
    live_loop.py               # APScheduler bar loop + control polling + heartbeat + staleness checks
    metrics.py                 # Slippage, signal distribution, backtest divergence
    control_bus.py             # SQLite-backed command queue (dashboard <-> loop)
    order_stream.py            # Async order/fill stream + event store
    job_manager.py             # Dashboard-spawned supervisor + maintenance jobs
    _job_wrapper.py            # Internal subprocess wrapper for job sentinel writes
    dashboard_data.py          # Data-loading functions (testable, no Streamlit)
    dashboard.py               # Streamlit dashboard UI + control plane
    calendar_updater.py        # Auto-refresh economic_calendar.json from FMP
    update_calendar.py         # CLI entry point for calendar refresh
    stream.py                  # BarAggregator + BarStream ABC + Alpaca/Mock streams
    main.py                    # CLI entry point for live trading
scripts/
  run_forever.py               # Supervisor — wraps live loop with auto-restart
  retrain_scheduler.py         # Scheduled retraining job
config/
  settings.yaml                # All configuration parameters
  economic_calendar.json       # High-impact event dates (FOMC, CPI, NFP, etc.)
tests/                         # 700 tests across the module suite
data/                          # SQLite database (created at runtime)
models/                        # Trained LightGBM models (created after training)
```

## Prerequisites

- Python 3.11+
- An [Alpaca](https://alpaca.markets/) brokerage account (free paper trading account works)

## Installation

```bash
# Clone the repository
git clone https://github.com/your-username/SPY-TradingBot.git
cd SPY-TradingBot

# Create a virtual environment
python -m venv venv

# Activate it
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

## Configuration

### Environment Variables

Create a `.env` file in the project root (or set these in your shell):

```bash
# Required for live/paper trading
ALPACA_API_KEY=your_alpaca_api_key
ALPACA_SECRET_KEY=your_alpaca_secret_key

# Optional - Discord trade notifications
DISCORD_WEBHOOK_URL=https://discord.com/api/webhooks/...

# Optional - automated economic calendar refresh
FMP_API_KEY=your_financial_modeling_prep_key
```

**Where to get these:**
- **Alpaca keys**: Sign up at [alpaca.markets](https://alpaca.markets/), go to Paper Trading > API Keys
- **Discord webhook**: Server Settings > Integrations > Webhooks > New Webhook > Copy URL
- **FMP API key**: Sign up at [financialmodelingprep.com](https://financialmodelingprep.com/) (free tier available)

### Settings

All trading parameters are in `config/settings.yaml`. Key sections:

| Section | What it controls |
|---------|-----------------|
| `broker` | Alpaca connection, symbol (SPY), timeframe (15Min) |
| `data` | Tickers to fetch (SPY, VIX, TLT, HYG, LQD, DXY, etc.), history start date, DB path |
| `model` | Model type/path, signal threshold, flat zone, feature list |
| `execution` | Kelly fraction, max position %, ATR stop multipliers, trailing stop, cooldown |
| `risk` | Circuit breaker count/window, kill switch %, daily loss limit % |
| `news` | Event blocking windows (minutes before/after high-impact events) |
| `live` | Bar interval, market hours, timezone, websocket settings |
| `alerts` | Discord notification toggles (trade, error, daily summary) |

### Economic Calendar

High-impact events are stored in `config/economic_calendar.json`. The bot blocks new entries around these events:

```json
[
  {"date": "2026-05-07", "time": "14:00", "event": "FOMC Decision", "impact": "high"},
  {"date": "2026-05-13", "time": "08:30", "event": "CPI", "impact": "high"}
]
```

You can update this manually or use the auto-refresh command (requires `FMP_API_KEY`):

```bash
python -m src.broker.update_calendar
```

## Running

### 1. Train the Signal Model

This fetches 20 years of historical data for all 8 tickers, computes features, trains the LightGBM model with 7-fold walk-forward cross-validation, runs a SHAP stability audit, and checks the promotion gate.

```bash
python -m src.model.run_training
```

**What happens:**
1. Downloads daily OHLCV data for SPY, VIX, VIX9D, VIX3M, TLT, HYG, LQD, DXY from yfinance
2. Stores data in `data/trading.db` (SQLite, WAL mode)
3. Computes 12 cross-asset features
4. Generates ATR-adaptive labels (UP/FLAT/DOWN)
5. Trains LightGBM across 7 walk-forward folds (each fold trains on all prior data, tests on next period)
6. Runs SHAP stability audit to verify feature importance is consistent across folds
7. Checks promotion gate (6 hard criteria the model must pass)
8. Saves the final model to `models/fold_7.lgb`

**Output**: Prints fold-by-fold metrics (Sharpe, drawdown, win rate, profit factor) and promotion gate results. The model is only saved if it passes the gate.

### 2. Compute Signal Baseline

After training, compute a baseline of the model's signal distribution for drift detection:

```bash
python -m src.model.compute_baseline
```

Saves the baseline (mean, standard deviation, sample count) to `config/signal_baseline.json`. The dashboard uses this to detect if live signals are drifting from expected behavior.

### 3. Run Paper Trading

Start the live trading loop in paper mode (simulated money, real market data):

```bash
python -m src.broker.main
```

**What happens:**
1. Connects to Alpaca paper trading API
2. Loads the trained model from `models/fold_7.lgb`
3. Restores any saved position and risk state from the database
4. Reconciles local state with broker position
5. Starts the APScheduler loop:
   - **Every 15 minutes** during market hours (9:30 AM - 4:00 PM ET): fetches latest bars, computes features, generates signal, runs execution engine, submits orders
   - **Every 5 seconds**: polls the control bus for dashboard commands
   - **Every 10 seconds**: writes heartbeat to state table
   - **End of day**: force-closes any open position, sends daily summary
6. Starts websocket streams for real-time bars and order fill notifications
7. Logs everything to `trading.log` and stdout

**Startup output example:**
```
Starting SPY Trading Bot in PAPER mode
Symbol: SPY
Timeframe: 15Min
Risk limits: 3% daily / 6% kill switch
Websocket bar streaming enabled (iex, 15Min)
Order/fill stream enabled (TradingStream)
```

### 4. Run Live Trading

**WARNING: This uses real money.**

```bash
python -m src.broker.main --live
```

You will be prompted to type `YES` to confirm. The bot connects to Alpaca's live API instead of paper.

### 4b. Run Under the Supervisor (Recommended)

`scripts/run_forever.py` wraps the live loop with automatic restart on crash and is the entry point the dashboard's **Start Supervisor** button uses. To run it manually:

```bash
python -m scripts.run_forever
```

This is the same process you launch from the dashboard's job manager panel.

### 5. Launch the Dashboard

In a separate terminal (while the trading loop is running):

```bash
streamlit run src/broker/dashboard.py
```

Opens at `http://localhost:8501`. The dashboard provides:

- **System Status**: Live/offline/paused indicator, heartbeat age, bar source (websocket/polling), model file path, environment variable status
- **Control Buttons**: Kill switch, pause/resume, close position, reload model, refresh calendar, reconcile, shutdown (kill switch and shutdown require typing "YES" to confirm)
- **Job Manager**: Start/stop the supervisor and launch one-shot jobs (retrain, compute baseline, refresh calendar)
- **Order Events**: Table of all orders, fills, partial fills, rejections, and cancellations
- **Command Audit Log**: History of all control commands with status (pending/executing/completed/failed) and timestamps
- **Log Viewer**: Live tail of `trading.log`
- **Backtest Divergence**: Compares live signal distribution to baseline, shows z-score for drift detection

### 6. Run Tests

```bash
# Run all 700 tests
pytest tests/ -v

# Run a specific test file
pytest tests/test_engine.py -v

# Run tests matching a pattern
pytest tests/ -k "kelly" -v

# Run with coverage (if pytest-cov installed)
pytest tests/ --cov=src -v
```

The test suite covers every module: data pipeline, feature computation, label generation, model training, prediction, validation, execution engine, stops, sizing, risk management, broker adapters, live loop, state persistence, news gate, control bus, order stream, dashboard data loading, metrics, and full integration tests.

## How the Signal Model Works

### Features (12 total)

| # | Feature | Source | What it measures |
|---|---------|--------|-----------------|
| 1 | `vix_level` | ^VIX | Current implied volatility |
| 2 | `vix_term_structure` | ^VIX9D / ^VIX3M | Short-term vs long-term vol expectations (contango/backwardation) |
| 3 | `rv_iv_spread` | SPY + ^VIX | Realized vol (20-day) minus implied vol — vol risk premium |
| 4 | `atr_norm` | SPY | ATR(14) / close price — normalized recent range |
| 5 | `spy_tlt_corr_20d` | SPY + TLT | 20-day rolling correlation — risk-on/risk-off regime |
| 6 | `hyg_lqd_spread` | HYG - LQD | High-yield minus investment-grade bonds — credit stress |
| 7 | `dxy_momentum_5d` | DXY | 5-day dollar index momentum — macro pressure |
| 8 | `volume_change` | SPY | Volume / 20-day avg volume — participation intensity |
| 9 | `gap_pct` | SPY | Overnight gap (open vs prior close) |
| 10 | `sma_20_ratio` | SPY | Close / SMA(20) — trend position |
| 11 | `rsi_14` | SPY | 14-day RSI — momentum/mean-reversion |
| 12 | `macd_signal` | SPY | MACD line minus signal line — trend momentum |

### Training Pipeline

1. **Walk-forward cross-validation**: 7 folds. Each fold trains on all data up to a cutoff, tests on the next period. 5-day embargo between train and test to prevent information leakage.
2. **Hyperparameter tuning**: Optuna optimizes LightGBM hyperparameters using median walk-forward Sharpe as the objective.
3. **SHAP audit**: Computes SHAP values per fold and checks that feature importance rankings are stable. Prevents the model from relying on spurious features that only work in specific regimes.
4. **Promotion gate**: The trained model must pass all 6 criteria simultaneously:
   - At least 5 of 7 folds are profitable
   - Median Sharpe ratio >= 0.4
   - Maximum drawdown <= 15%
   - Edge (win_rate x payoff_ratio) > 1.0
   - Profit factor >= 1.2
   - SHAP stability passes

### Signal Score

The model outputs probabilities for three classes: P(DOWN), P(FLAT), P(UP). These are converted to a single score:

```
signal_score = P(UP) - P(DOWN)
```

This gives a value in [-1, +1]. The execution engine only enters trades when `|signal_score| > signal_threshold` (default: 0.3) and the score is outside the ATR-adaptive flat zone.

## How the Execution Engine Works

On each 15-minute bar during market hours:

1. **Check risk limits**: If kill switch active, daily loss exceeded, or circuit breaker triggered, skip.
2. **Check news gate**: If a high-impact event is within the blocking window, skip new entries.
3. **If in a position**: Check all stops (stop-loss, take-profit, trailing, partial profit, time stop). Exit if any trigger.
4. **If flat**: Check signal score. If above threshold and outside flat zone, calculate Kelly-sized position and enter.
5. **Submit orders** via Alpaca adapter.
6. **Save state** to SQLite.
7. **Send notifications** via Discord (if configured).

### Stop Hierarchy

| Stop Type | Trigger | Action |
|-----------|---------|--------|
| Stop-loss | Price hits entry - 1.5x ATR | Full exit |
| Take-profit | Price hits entry + 3.0x ATR | Full exit |
| Trailing stop | Price drops 1.5% from peak | Full exit |
| Partial profit | Position gains 4%+ | Sells 50% of position |
| Time stop | 20 bars since entry | Full exit |

## Data Flow

```
yfinance (SPY, VIX, VIX9D, VIX3M, TLT, HYG, LQD, DXY)
    |
    v
SQLite Database (data/trading.db, WAL mode)
    |
    v
Feature Engine --> 12 features per timestamp
    |
    v
LightGBM Model --> signal_score in [-1, +1]
    |
    v
Execution Engine:
    - Signal filtering (threshold + flat zone)
    - Kelly position sizing
    - ATR stop calculation
    |
    v
Risk Manager:
    - Daily loss check
    - Kill switch check
    - Circuit breaker check
    |
    v
Alpaca Adapter --> Order submission
    |
    v
State Manager --> SQLite persistence
    |
    v
Discord Notifier + Dashboard
```

## Key Design Decisions

| Decision | Rationale |
|----------|-----------|
| SPY only | Master one market before expanding to others |
| LightGBM over RL | Sample-efficient, interpretable, 40-60% vs <15% walk-forward pass rate |
| Daily features, 20yr history | Regime coverage (2008 crash, 2020 COVID, 2022 bear) matters more than bar count |
| Tenth-Kelly sizing | Conservative enough for prop-firm risk limits |
| Risk limits stricter than FTMO | 3% daily (FTMO: 5%), 6% kill switch (FTMO: 10%) |
| 15-minute bars | Balances signal quality with reaction time |
| No RL, no conviction multipliers | All proven harmful in 6 prior failed iterations |

## Troubleshooting

### Model file not found
```
WARNING: Model file not found at models/fold_7.lgb — signals will return 0.0
```
Run `python -m src.model.run_training` first to train and save the model.

### Websocket streaming disabled
```
WARNING: Websocket streaming disabled: 'ALPACA_API_KEY'
```
Set `ALPACA_API_KEY` and `ALPACA_SECRET_KEY` environment variables. The bot falls back to polling if websocket fails.

### Calendar refresh disabled
```
WARNING: FMP_API_KEY not set — automated calendar refresh disabled
```
Optional. Set `FMP_API_KEY` for automated weekly calendar updates, or manually edit `config/economic_calendar.json`.

### DB has position but broker does not
```
WARNING: DB has position but broker does not — clearing DB position
```
Normal after a position is closed externally (e.g., manually via Alpaca dashboard). The bot auto-reconciles on startup.

## License

Private repository. All rights reserved.
