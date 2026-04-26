# SPY / FTMO Trading Bot

Algorithmic multi-strategy trading bot. Originally built for SPY swing trading via Alpaca paper; extended into a multi-broker, multi-strategy platform that trades **US500 CFD + BTC** on FTMO MT5 accounts, with full FTMO compliance enforcement.

Two strategies run side-by-side:
1. **Equity LightGBM** — daily-cadence ML model on `^GSPC` (S&P 500 cash index), trades US500 CFD on FTMO
2. **BTC Trend** — rule-based 50/200 golden cross with ATR stops, trades BTCUSD on FTMO

Backtest portfolio (2015-2025, FTMO-safe sizing): **+25.6% gross CAGR / +15.4% live**, worst year -2.5%, best year +269% (2017 BTC bull). Designed to ride asymmetric crypto bull cycles via FTMO scaling while equity LightGBM provides stable baseline alpha.

---

## Quick start

```bash
# Install
pip install -r requirements.txt

# Set credentials in .env (copy from .env.example)
ALPACA_API_KEY=...
ALPACA_SECRET_KEY=...
FTMO_MT5_ACCOUNT=...
FTMO_MT5_PASSWORD=...
FTMO_MT5_SERVER=OANDA-Demo-1   # or whatever FTMO assigns

# Train models (one-time, ~3 min for ^GSPC tuned)
python -m src.data.backfill --primary GSPC
python -m src.model.run_training --primary GSPC --tune --save-dir models_gspc_full_kelly
python -m src.model.compute_baseline --primary GSPC --model models_gspc_full_kelly/production.lgb --out config/signal_baseline.json

# Launch (4 terminals — supervisors auto-restart on crash)
python -m scripts.run_forever         # Terminal 1: equity bot
python -m scripts.run_forever_btc     # Terminal 2: BTC bot
python -m scripts.run_forever_forex   # Terminal 3: Forex bot
streamlit run src/broker/dashboard.py # Terminal 4: dashboard
```

---

## Architecture

```
                        FTMO MT5 Account ($100K Demo)
                             ↑           ↑           ↑
                             |           |           |
              ┌──────────────┘     ┌─────┘           └──────────┐
              |                    |                            |
    ┌─────────┴─────────┐  ┌───────┴────────────┐  ┌────────────┴───────────┐
    |   EQUITY BOT      |  |     BTC BOT        |  |    FOREX BOT           |
    |   src.broker.main |  | src.broker.btc_main|  | src.broker.forex_main  |
    ├───────────────────┤  ├────────────────────┤  ├────────────────────────┤
    | LightGBM ^GSPC    |  | Rule-based 30/150  |  | Multi-pair 20-50/100-  |
    | Full Kelly 30%    |  | Long-only, 12%     |  |   200 trend, long-only |
    | NYSE cash hours   |  | 24/7 daily check   |  | 5% per pair, 24/5 dly  |
    | News-gated        |  | ATR 4x stop        |  | ATR 3-5x per-pair stop |
    | provider="mt5"    |  | provider="mt5_btc" |  | provider="mt5_forex"   |
    └─────────┬─────────┘  └─────────┬──────────┘  └────────────┬───────────┘
              |                      |                          |
              └──────────────────────┼──────────────────────────┘
                                     |
                          ┌──────────┴───────────┐
                          | SHARED INFRASTRUCTURE|
                          ├──────────────────────┤
                          | MT5Adapter           |
                          | FTMO Compliance      |
                          | SQLite (provider-    |
                          |   scoped state)      |
                          | Combined exposure    |
                          |   cap (60%)          |
                          | Discord webhook      |
                          | Streamlit dashboard  |
                          └──────────────────────┘
```

All three bots:
- Connect to the same MT5 terminal
- See the same FTMO account-level equity (combined P&L)
- Maintain independent state (`provider="mt5"` / `"mt5_btc"` / `"mt5_forex"` in SQLite)
- Independently enforce FTMO 5% daily / 10% overall loss limits
- Send notifications to the same Discord webhook (clear bot tags)
- Combined max exposure: ~57% of equity (30% equity + 12% BTC + 15% forex) — under the 60% cap and well below FTMO 1:5 leverage

---

## Production model state (^GSPC, full Kelly)

Trained on 20 years of S&P 500 cash-index data, walk-forward validated 13 folds. Optuna-tuned hyperparameters + execution rules. **Promotion gate PASSED.**

| Metric | Value |
|---|---|
| Profitable folds | 11/13 |
| Median Sharpe | 1.27 |
| Worst single-fold DD | 4.28% (2020 COVID) |
| EV per trade (gross) | 33.5 bps |
| Win rate / payoff | 62.7% / 1.06 |
| Profit factor | 1.81 |
| SHAP-stable features | 16/22 (73%) |
| Total trades (13 yrs) | 343 |

Tuned execution: SL 2.63×ATR, TP 2.30×ATR, trail 3.0%, partial 23.4% at 8.2%, time-stop 208 daily-bar-equivalents (~8 trading days). Signal threshold: 0.079.

Model artifacts: `models_gspc_full_kelly/production.lgb` + sidecar JSONs (sizing stats, signal threshold, execution params, baseline).

---

## BTC strategy (rule-based, no ML)

| Rule | Setting |
|---|---|
| Entry | Long when **30d MA > 150d MA** on BTC daily bars |
| Exit | Death cross (30d < 150d) OR ATR stop hit |
| Direction | Long-only (BTC short squeezes are vicious) |
| Position size | **12% of equity per trade** (optimized — under FTMO 10% DD with margin) |
| Stop loss | **4× 14-day ATR**, attached at order entry (wider than 3x to hold through chop) |
| Bar source | MT5 D1 with yfinance fallback if <200 bars |
| Signal cadence | Daily at 00:15 UTC + hourly check |
| Stop monitoring | Every 5 minutes |

**Optimized 2026-04-26** via 4-D parameter sweep + 4-window walk-forward verification. Selected over the original 50/200 + 10% + 3x because it produced +42% more annual income with 3% DD margin to FTMO 10% (worst walk-forward DD 7.1% vs old 5.7%). All four 3-year walk-forward windows positive (no regression).

Walk-forward validation (rolling 3-year non-overlapping windows, 10% sizing):
- 2015-2017: +18.8% CAGR, 4.0% max DD
- 2018-2020: +10.8% CAGR, 5.3% max DD
- 2021-2023: +1.4% CAGR, 5.7% max DD
- 2024-2025: +0.4% CAGR, 4.3% max DD

Worst single year ever: -1.8% (2022 bear, death cross protected). Best single year: +27.3% (2017 bull). Strategy never blew up across any 3-year window.

---

## Combined portfolio backtest (2015-2025)

| Year | ^GSPC LightGBM | BTC trend (10%) | **Combined** |
|---|---|---|---|
| 2015 | +2.67% | +7.91% | **+12.09%** |
| 2016 | +2.75% | +15.17% | **+17.69%** |
| 2017 | +0.40% | +269.39% | **+268.92%** ← FTMO scaling cascade |
| 2018 | +0.06% | +8.03% | **+10.21%** |
| 2019 | +4.55% | +5.53% | **+12.29%** |
| 2020 | -3.48% | +51.77% | **+50.33%** ← BTC saved equity bear year |
| 2021 | +3.68% | -2.55% | **+2.37%** |
| 2022 | -3.36% | +2.84% | **-2.49%** ← only down year, well under FTMO 10% |
| 2023 | +3.64% | +8.50% | **+15.29%** |
| 2024 | +5.12% | +10.16% | **+17.31%** |
| 2025 | +3.95% | -2.51% | **+0.53%** |

**Aggregated (current production config — 30/150 MA, 12% size, 4x ATR):** **34.8% gross CAGR, 20.9% live** (-40% degradation), **10/11 profitable years**, worst year -2.50%, best year +254% (2017 BTC bull). On $100K FTMO funded with 80% trader split: **$16,697/year average**.

Prior table above (25.6% gross / 15.4% live) used the unoptimized 50/200 + 10% + 3x config. Numbers in the table cells are still illustrative of year-by-year shape; absolute magnitudes scale ~+42% with the optimized config.

---

## Trading modes

The bot supports two brokers and several modes per broker. The active mode is set in `config/settings.yaml` under `broker.<provider>.mode`.

| `provider` | `mode` | What it is | Real money? |
|---|---|---|---|
| `alpaca` | `paper` | Alpaca paper trading API | No |
| `alpaca` | `live` | Alpaca live API | **Yes** |
| `mt5` | `demo` | MT5 demo account (FTMO Free Trial) | No |
| `mt5` | `challenge` | FTMO paid Challenge / Verification | No |
| `mt5` | `funded` | FTMO Funded account (post-Challenge) | **Yes** |

Real-money modes (`alpaca-live`, `mt5-funded`) require explicit confirmation at startup — interactive `Type 'YES'` prompt or `SPY_BOT_LIVE_CONFIRMED=YES` env var.

### Switching modes

* **Alpaca paper → Alpaca live:** set `broker.alpaca.mode: live` and `broker.alpaca.base_url: https://api.alpaca.markets`. Or pass `--live` (mutates both at startup).
* **FTMO Demo → Challenge:** buy a Challenge from FTMO, update `.env` with new credentials, set `broker.mt5.mode: challenge`, `broker.mt5.symbol: US500` (drop `.sim`), update `broker.mt5.server` to whatever FTMO assigns (typically `FTMO-Server2`).
* **FTMO Challenge → Funded:** pass the Challenge, get new credentials, set `broker.mt5.mode: funded` and update server name (typically `FTMO-Server3`).

---

## Deployment runbook (Sunday-night launch)

### Pre-flight (Saturday or earlier)

```bash
# 1. Verify all tests pass
pytest tests/ -q
# Expected: 931 passed

# 2. Verify settings
python -c "
import yaml
cfg = yaml.safe_load(open('config/settings.yaml'))
print('provider:', cfg['broker']['provider'])
print('mt5.symbol:', cfg['broker']['mt5']['symbol'])
print('mt5.mode:', cfg['broker']['mt5']['mode'])
print('btc.symbol:', cfg['broker']['btc']['symbol'])
print('execution.kelly_fraction:', cfg['execution']['kelly_fraction'])
print('model.path:', cfg['model']['path'])
"

# 3. Verify .env has all 7 credentials (don't print values)
grep -oE '^[A-Z_]+' .env | sort
# Expected: ALPACA_API_KEY, ALPACA_SECRET_KEY, DISCORD_WEBHOOK_URL, FMP_API_KEY,
#           FTMO_MT5_ACCOUNT, FTMO_MT5_PASSWORD, FTMO_MT5_SERVER

# 4. Verify model artifacts present
ls models_gspc_full_kelly/production*

# 5. Verify MT5 terminal connection
python -c "
import MetaTrader5 as mt5
mt5.initialize()
ai = mt5.account_info()
print('account:', ai.login, 'equity:', ai.equity, 'server:', ai.server)
mt5.shutdown()
"
# Expected: account number, equity ~$100,000, FTMO/OANDA server
```

### Sunday-night launch sequence

**1. Confirm MT5 terminal is running and Algo Trading is enabled:**
- MT5 GUI open, logged into FTMO Demo
- Toolbar `Algo Trading` button is GREEN (not red)
- `Tools → Options → Expert Advisors`: "Allow algo trading" checked

**2. Launch equity bot in Terminal 1:**
```bash
python -m src.broker.main 2>&1 | tee trading.log
```

Watch for:
- `MT5Adapter connected: account=... server=... symbol=US500.sim`
- `FTMO compliance loaded: initial_balance=100000, profit_target=10%`
- `Bar streaming enabled (provider=mt5, ...)`
- `Order/fill stream enabled`
- `Scheduler started`
- Discord notification: `FTMO DEMO`

**3. Launch BTC bot in Terminal 2 (after equity bot stable for ~30s):**
```bash
# Recommended: use the supervisor (auto-restart on crash, MT5 health check)
python -m scripts.run_forever_btc

# Or, single-process for development / debugging:
python -m src.broker.btc_main 2>&1 | tee btc_trading.log
```

Watch for:
- Same connection/FTMO messages
- `BTCTrendRunner initialized`
- First daily signal check at next 00:05 UTC

**4. Open dashboard in Terminal 3:**
```bash
streamlit run src/broker/dashboard.py
```
Browser opens at http://localhost:8501. Header should show `[MT5] OANDA-Demo-1`.

### Monitor first 24 hours

| What to watch | Where | Healthy? |
|---|---|---|
| Bar arrival timing | dashboard heartbeat | ≤ 16 min stale during NYSE cash session |
| MT5 disconnects | trading.log + btc_trading.log | zero `Bar stream stalled` warnings |
| FTMO gate trips | log lines `FTMO ... LIMIT HIT` | none expected |
| Position sizing | first entry log | matches `quantize_size` calculation |
| SL attached | `_verify_sl_attached` log | `OK` not `defensive modify_stops` |
| Discord notifications | webhook channel | bot startup, then per-trade only |

### Critical: do NOT do these

- Don't run multiple equity bot instances against the same FTMO account (dual `provider="mt5"` state writes will collide)
- Don't manually close positions opened by the bot via MT5 GUI without first pausing the bot via dashboard (state desync)
- Don't change `.env` while bots are running (cached at startup)
- Don't change `kelly_fraction` or `max_position_pct` mid-position (sizing math goes weird until next entry)

---

## Project structure

```
src/
  config.py                          # YAML + env var loader
  data/
    database.py                      # SQLite WAL storage
    fetcher.py                       # yfinance historical data
    backfill.py                      # Bulk backfill (--primary supported)
    intraday_backfill.py             # MT5 intraday bars (M5/M15/M30/H1)
    intraday_fetcher.py              # not currently used (intraday explored, not deployed)
    mt5_fetcher.py                   # MT5 historical wrapper
  features/
    engine.py                        # 22 daily features (cross-asset, regime, options-implied)
    labels.py                        # ATR-adaptive 3-class labels
    regime.py                        # Market regime classifier
    intraday_engine.py               # Intraday features (built but no edge found in v1 tests)
    intraday_labels.py               # Intraday labels
  model/
    train.py                         # LightGBM training + walk-forward CV + Optuna
    predict.py                       # Signal score from class probs
    validate.py                      # Promotion gate (6 hard criteria)
    shap_audit.py                    # SHAP stability audit
    backtest.py                      # Signal backtester
    baseline.py                      # Drift baseline persistence
    compute_baseline.py              # CLI: python -m src.model.compute_baseline
    run_training.py                  # Full training + atomic promote (--primary supported)
    run_intraday_training.py         # Intraday training pipeline (built but unused)
    meta_label.py                    # Meta-labeling (Lopez de Prado) — built but didn't generalize on this data
    run_metalabel_training.py        # Meta-labeling CLI
  execution/
    sizing.py                        # Kelly sizing + adaptive threshold
    stops.py                         # ATR SL/TP/trailing/partial/time stops
    engine.py                        # Entry/exit orchestration (Position now uses qty: float for lots)
    backtest.py                      # Full execution-engine backtest
  risk/
    risk_manager.py                  # Inner-ring kill switch + circuit breaker
    ftmo_compliance.py               # FTMO 5%/10% gate overlay + state persistence
  strategies/                        # NEW
    btc_trend.py                     # 50/200 golden cross strategy + ATR stop
    btc_runner.py                    # Live BTC bot main loop
  broker/
    adapter.py                       # BrokerAdapter ABC + AlpacaAdapter (legacy)
    mock_adapter.py                  # Test stub for Alpaca path
    mt5_adapter.py                   # MetaTrader5 SDK wrapper (idempotent submit, hedging-mode aware)
    mock_mt5_adapter.py              # Test stub for MT5 path
    mt5_stream.py                    # Poll-based bar/order streams for MT5
    stream.py                        # Alpaca BarAggregator + AlpacaBarStream
    order_stream.py                  # Alpaca TradingStream + OrderEventStore
    state.py                         # SQLite state persistence (provider-scoped)
    cfd_calendar.py                  # 23/5 CFD trading hours + holidays
    market_calendar.py               # NYSE 2024-2030
    news_gate.py                     # Economic calendar event filter
    discord.py                       # Async Discord webhook
    live_data.py                     # Multi-ticker fetcher (yfinance / mt5 hybrid)
    live_loop.py                     # Equity bot main loop (hybrid hours, FTMO gates 23/5)
    metrics.py                       # Slippage / signal distribution / divergence
    control_bus.py                   # SQLite command queue (dashboard ↔ bot)
    job_manager.py                   # Dashboard-spawned supervisor
    _job_wrapper.py                  # Subprocess sentinel writes
    dashboard_data.py                # Pure data-loading helpers (testable)
    dashboard.py                     # Streamlit UI + control plane
    calendar_updater.py              # FMP economic calendar refresh
    update_calendar.py               # CLI: python -m src.broker.update_calendar
    mode.py                          # Trading mode taxonomy + safety classification
    main.py                          # Equity bot CLI entry point
    btc_main.py                      # NEW: BTC bot CLI entry point
scripts/
  run_forever.py                     # Supervisor (equity bot, MT5 health check)
  retrain_scheduler.py               # Scheduled retraining
config/
  settings.yaml                      # All parameters (broker, model, execution, risk, btc)
  economic_calendar.json             # FOMC/CPI/NFP events (UTC fetched, ET stored)
  signal_baseline.json               # Drift baseline (regenerated per promotion)
tests/                               # 931 tests across all modules
docs/
  superpowers/specs/                 # Feature specs
  superpowers/plans/                 # Implementation plans
```

---

## Configuration reference (`config/settings.yaml`)

| Section | Controls |
|---|---|
| `broker.provider` | `alpaca` or `mt5` (selects active broker) |
| `broker.alpaca.mode` | `paper` or `live` |
| `broker.alpaca.base_url` | API endpoint |
| `broker.alpaca.symbol` | `SPY` |
| `broker.mt5.mode` | `demo`, `challenge`, or `funded` |
| `broker.mt5.symbol` | `US500.sim` (Demo) or `US500` (paid Challenge/Funded) |
| `broker.mt5.server` | FTMO MT5 server name (from email) |
| `broker.mt5.challenge_initial_balance` | Account starting balance for FTMO accounting |
| `broker.mt5.profit_target_pct` | 0.10 (Phase 1), 0.05 (Phase 2), 0 (Funded) |
| `broker.btc.symbol` | `BTCUSD.sim` |
| `broker.btc.position_size_pct` | 0.10 (10% of equity per BTC trade) |
| `broker.btc.atr_stop_mult` | 3.0 |
| `broker.btc.fast_ma_window` | 50 |
| `broker.btc.slow_ma_window` | 200 |
| `data.tickers` | List of yfinance symbols to backfill (SPY + macros) |
| `data.history_start` | Backfill start date |
| `model.path` | Active model file (currently `models_gspc_full_kelly/production.lgb`) |
| `execution.kelly_fraction` | 1.0 (full Kelly — was 0.10 tenth-Kelly historically) |
| `execution.max_position_pct` | 0.30 (cap on Kelly-derived position size) |
| `execution.regime_blocks` | `[crisis]` (regimes that block new entries) |
| `risk.daily_loss_limit_pct` | 0.03 (inner ring; FTMO outer ring is 0.05) |
| `risk.kill_switch_pct` | 0.06 (inner ring; FTMO outer ring is 0.10) |
| `news.enabled` | `true` (block entries within 30 min of high-impact events) |

---

## Risk management

**Four layers of defense per bot** (BTC bot has additional inner-kill ring above FTMO):

1. **ATR stop loss** (server-side, attached to position) — primary stop, broker fires automatically
2. **Inner kill switch** — bot-side, 4% on BTC position / 6% peak-relative for equity (faster than FTMO floor)
3. **FTMO daily loss** — 5% from prev-day close → bot pauses
4. **FTMO overall loss** — 10% from initial balance → bot kills + flattens

Plus **combined-exposure cap** — both bots check each other's open positions before entering; if combined would exceed 40% of equity, the new entry is skipped.

Two-ring detail:

**Inner ring (RiskManager, equity bot only):**
- Kill switch: 6% peak-relative drawdown → permanent halt until reset
- Daily loss limit: 3% from start-of-day equity → pause until next reset
- Circuit breaker: 3 stop-loss exits within 60 min → 2-hour cooldown

**Outer ring (FTMOCompliance, both bots):**
- Daily loss: 5% from `max(prev-day-close, initial-balance)` → pause
- Overall loss: 10% from initial balance → kill + flatten
- Consistency rule: warns when single day > 50% of total profit
- Daily baseline reset at 17:00 Europe/Prague server time
- **Both checks fire on every CFD bar (23/5)** — not just NYSE cash hours

The inner ring fires first in normal conditions (3% < 5%, 6% < 10%). The outer ring is the FTMO-specific safety net for the asymmetric edge case where a winning streak makes the inner ring more permissive than FTMO's prev-day-close baseline.

---

## How signals work

### Equity bot (LightGBM)

Each NYSE cash-hours 15-min bar:
1. **Mark-to-market** any open position
2. **Check inner-ring + FTMO gates** — halt if tripped
3. **Check news gate** — skip entries within 30 min of FOMC/CPI/NFP
4. **In a position?** Run all stops (SL → TP → trailing → partial → time)
5. **Flat?** Compute signal score = P(UP) − P(DOWN) ∈ [-1, +1]. Enter if `|signal| > 0.079` (tuned threshold) AND outside ATR-adaptive flat zone AND regime not blocked
6. **Submit order** with idempotent magic-number tracking (MT5) + SL/TP attached
7. **Verify SL attached** post-fill, defensive `modify_stops` if missing
8. **Persist state** atomically

### BTC bot (rule-based)

Once per day at 00:05 UTC + hourly:
1. Fetch latest BTC daily bars from MT5 (yfinance fallback if <200 bars)
2. Compute 50d MA and 200d MA
3. **In a long position?**
   - Death cross fired (50 < 200) → close at market
   - Otherwise check ATR stop (every 5 min): if low < entry − 3×ATR, close
4. **Flat?**
   - Golden cross active (50 > 200) → enter long with SL at entry − 3×ATR
   - Otherwise stay flat

---

## Notifications

Discord webhooks (optional). Set `DISCORD_WEBHOOK_URL` to enable.

Both bots send to the same webhook. Each notification has a clear bot prefix in the message body:
- Equity bot: `FTMO DEMO`, `FTMO CHALLENGE`, etc. via mode helper
- BTC bot: similar mode tagging
- Trade alerts include symbol so you can distinguish

Webhook URL is type-only-logged on errors (the secret never appears in stack traces).

---

## Tests

```bash
pytest tests/                       # all 931 tests
pytest tests/ -k mt5                # filter
pytest tests/strategies/            # BTC bot tests only
pytest tests/risk/                  # FTMO compliance tests
```

Coverage spans: data fetcher, feature engine, labels, training, prediction, validation, execution engine, sizing, stops, risk manager, FTMO compliance, all broker adapters (Alpaca + MT5 + mocks), live loop (Alpaca + MT5 paths), bar streams, order streams, state persistence, news gate, mode taxonomy, BTC strategy + runner, dashboard data, control bus.

The tests use `mock_mt5` fixture (in `tests/conftest.py`) to stub the MetaTrader5 module via `sys.modules` — tests run on any platform without an MT5 terminal.

---

## Troubleshooting

### "Model file not found"
Run `python -m src.model.run_training --primary GSPC --tune` first, then point `model.path` in `settings.yaml` at the new directory (default: `models_gspc_full_kelly/production.lgb`).

### "FTMO server reports HEDGING mode" warning at MT5 bot startup
Expected and correct. FTMO Free Trial demos default to hedging mode; the adapter auto-routes closes to MT5's close-by-ticket path. Production challenge accounts may be netting mode (no warning then).

### "0 bars in last 24h" from `get_bars`
MT5's `copy_rates_range` returns 0 bars when the window's `end` time falls in a market-closed gap (weekends, post-session). The adapter pads `end` by +1 day to avoid this. If you still see 0 bars, the symbol likely isn't subscribed in MT5 Market Watch — right-click the symbol in Market Watch → Show.

### "MT5Adapter connected: ... server=OANDA-Demo-1"
Expected for FTMO Free Trial. FTMO whitelabels OANDA's MT5 infrastructure for Demo accounts. Server name is OANDA's; the account, rules, and compliance accounting are all FTMO. Paid Challenge accounts run on `FTMO-Server2` / `FTMO-Server3`.

### BTC bot can't fetch 200 daily bars from MT5
Expected for new FTMO Demo accounts (limited crypto history). Yfinance fallback should kick in automatically — verify by checking `btc_trading.log` for "Falling back to yfinance".

### Both bots opened positions and account is at -8%
Check Discord for `FTMO DAILY LIMIT HIT` alerts. Both bots should have detected and paused. If neither did:
1. Check `dashboard` → System Status panel
2. Manually pause via `dashboard` → Control Plane → Pause
3. Investigate `trading.log` and `btc_trading.log` for missed gate checks

### Promotion gate failed during training
The training run completed but the model didn't pass the gate. Re-run with more trials (`--n-trials 500`), or inspect `models_gspc_full_kelly/promotion.json` to see which criterion failed.

### `--live` aborts non-interactively
```
ERROR: --live requires interactive confirmation OR SPY_BOT_LIVE_CONFIRMED=YES
```
Run from interactive terminal and type `YES`, or set `SPY_BOT_LIVE_CONFIRMED=YES` env var. Same for `BTC_BOT_LIVE_CONFIRMED` for the BTC bot.

### Calendar coverage past 2030
Both NYSE (`market_calendar.py`) and CFD (`cfd_calendar.py`) tables cover 2024-2030. Extend before that runs out — both fail closed past coverage.

### "DB has position but broker does not"
Normal after a position is closed externally (e.g., manually via MT5 GUI). The bot auto-reconciles on startup.

### BTC bot crashed
With the supervisor (`python -m scripts.run_forever_btc`), it auto-restarts on crash with exponential backoff (30s → 60s → 120s, capped at 5 min, 10 restarts/hour brake). Without the supervisor, restart manually. Halt state, position state, and FTMO baseline persist across restarts via SQLite.

### "Combined exposure cap reached" log message
Bot tried to open a position but combined exposure across both bots would exceed `risk.combined_exposure_cap_pct` (default 40%). The entry is skipped — this is the multi-bot safety net protecting against correlated drawdowns. Wait until the existing position closes or partially exits, then the new entry can fire.

### "BTC inner kill switch fired"
BTC bot's per-position emergency exit fired at -4% loss on the position (independent of FTMO 5% daily). This is the inner-ring safety, designed to catch flash crashes before FTMO floor is hit. Position is closed; bot continues monitoring. If it fires repeatedly, the model may be misjudging entries — review the recent BTC chart and consider pausing.

### "BTC MT5 connection lost — halting"
BTC bot detected MT5 terminal disconnect (60s health check). Bot halts (won't enter new positions). Existing positions are protected by server-side SL. To recover: restore MT5 connection, then clear halt flag manually via SQL (`DELETE FROM state WHERE key = 'mt5_btc:halted'`) or via the dashboard control plane.

### Halt flag set, can't trade
BTC bot's halt persists across restarts (intentional — operator must explicitly clear). To clear:
```sql
sqlite3 data/trading.db "DELETE FROM state WHERE key = 'mt5_btc:halted'"
```
Then restart the bot. For the equity bot, use the dashboard's "Resume" button.

---

## Key design decisions

| Decision | Rationale |
|---|---|
| Two bots, not one multi-strategy bot | Cleaner state isolation, independent failure domains, simpler reasoning. Both share FTMO account naturally via account-level equity. |
| Full Kelly sizing (was tenth-Kelly) | Tenth-Kelly produced ~0.27% annual — too small for FTMO economics. Full Kelly is mathematically optimal for compounding. Worst-fold backtest DD 4.28% stays under FTMO 5% daily limit. |
| BTC long-only, not long-short | BTC short squeezes are vicious; documented historical losses on shorts during bull runs. Long-only with death-cross exit captures the asymmetric upside without short-side blowups. |
| BTC at 10% size, equity at 26% (full Kelly) | Combined max exposure 36% well under FTMO 1:5 (500%) leverage cap. Worst combined backtest year -2.49% (FTMO 10% safe). |
| Train on `^GSPC` not SPY for MT5 path | `^GSPC` is the cash index US500 CFD references. ETF arb / dividend lag absent. yfinance has 50+ years free data. |
| Rule-based BTC strategy, not ML | 50/200 golden cross is universally robust. No parameters to overfit. Survives all 4 walk-forward windows positive at safe sizing. |
| Server-side SL on every order | FTMO requires it. Bonus: stops fire even if bot is offline. |
| Provider-scoped state (`provider="mt5"` vs `"mt5_btc"`) | Two bots share the same SQLite DB without state collisions. Provider column on every state row. |
| Two-ring risk (inner 3%/6% + outer FTMO 5%/10%) | Inner usually fires first; outer catches the asymmetric winning-streak edge case where prev-day-close baseline makes inner more permissive. |
| Hybrid hours for equity bot | Entries gated to NYSE cash session (matches model training data). Stop checks 23/5 — overnight gap protection without out-of-distribution entries. |
| `auto_adjust=false` for prices | Live MT5/Alpaca feed is raw; training must match or ATR/labels diverge from real fills. |

---

## Realistic expectations

This is **not a get-rich-quick bot.** What it is:

- **Real backtest alpha**: 25.6% gross CAGR / 15.4% live across 11 years. Worst year -2.5%.
- **Asymmetric upside**: BTC bull years (2017, 2020) deliver +50% to +269% portfolio returns. These trigger FTMO scaling cascades.
- **Modest baseline**: in flat-equity / flat-crypto years, expect 1-5% annual. The big years carry the average.

On a $100K FTMO funded account at 80% trader split (with optimized BTC config):
- Average year: **$16,697/year**
- Bull year (2017-style): **$130K-260K** in one year
- After multiple FTMO scalings to $1M funded: **~$170K/year** at average pace

**The path to real money:** survive bad years intact, capture bull cycles, let FTMO scaling compound the account over time.

---

## License

Private repository. All rights reserved.
