# FTMO Trading Bot

Multi-strategy algorithmic trading bot for FTMO MT5 prop accounts. Three independent bots run side-by-side on a shared account, with full FTMO rule compliance baked into the infrastructure (5%/10% loss limits, 30-day inactivity rule, 8-10% stagnation rule, post-target evaluation flow).

Originally built as a single-symbol SPY swing bot via Alpaca paper; extended into a multi-broker FTMO platform with hardened risk management, dashboard control plane, and persistent equity-curve tracking.

Three strategies run side-by-side:
1. **Equity LightGBM** — daily-cadence ML model on `^GSPC` (S&P 500 cash index), trades **US500 CFD** on FTMO
2. **BTC Trend** — rule-based fast golden cross (3/50, tightened 2026-05-11 from 5/75 via walk-forward), 1.5× ATR stop, trades **BTCUSD** on FTMO
3. **Forex Trend** — multi-pair golden cross with per-pair ATR stops, trades **GBPJPY / USDJPY / CHFJPY** on FTMO (GBPUSD removed 2026-05-05; CHFJPY added 2026-05-08 as a near-zero-correlation safe-haven cross — Sharpe 0.58, +$554 in 2022 hedge)

**Scale-on-Profit add-on (B6)** — added 2026-05-08. Once a position clears +1 ATR profit, the bot adds a leg with its stop placed at the original entry price (break-even on the add). BTC uses 50% addon fraction; forex uses 75% (per-pair sweep 2026-05-11 showed all 3 forex pairs improve both income and Sharpe with the bigger addon). Walk-forward 4/4 sub-windows positive on every pair. Distinct from the failed pyramiding test #13 (which stacked ATR stops); the break-even-stop semantic caps add-on worst-case at zero gross PnL. Combined-exposure gate prevents the multi-bot stack from breaching the 75% cap when add-ons fire.

**Main-position BE lock (Wave 2B, 2026-05-11)** — when B6's +1 ATR trigger fires on BTC, the main position's stop is also moved to break-even. Composes with B6's addon-BE-stop: on a retrace, BOTH legs close near BE instead of just the addon. Backtest: +$310/yr at $100K with zero MaxDD impact (interaction-additive effect). Opt-in via `lock_main_at_be: true`.

**Cross-bot consensus sizing (2026-05-11)** — each bot publishes its direction (-1/0/+1) to SQLite; new entries are scaled by the agreement count across all 3 bots (|c|=3 → 1.0x, |c|=2 → 0.85x, |c|=1 → 0.65x, |c|=0 → 0.50x). Backtest: -1.6% income for **-16.4% MaxDD reduction** (12.66% → 10.58%), Sharpe +0.06, 2018 worst-year DD -12.21% → -10.13%. The strongest defensive trade in the bot — directly hedges the equity bot's CPCV-fragile signal at the portfolio level. Opt-in via `risk.consensus_sizing_enabled: true`.

Backtest portfolio (2015-2025, FTMO-safe sizing, FX_DBL_BTC15 redeploy as of 2026-05-03, regime-gated equity refresh 2026-05-07): **+13.0% gross CAGR / +7.8% live** baseline. With the 2026-05-11 stack (3/50 MA + ATR=1.5x + B6 + main BE + forex addon=0.75 + consensus sizing), backtest live income lifts roughly **+$5,565/yr at $200K capital** over the prior-session baseline, with 2pp MaxDD reduction. Designed to ride asymmetric crypto bull cycles via FTMO scaling while LightGBM + forex provide stable baseline alpha and overnight-carry income.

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
                        FTMO MT5 Account (Demo or $200K Challenge)
                             ↑           ↑           ↑
                             |           |           |
              ┌──────────────┘     ┌─────┘           └──────────┐
              |                    |                            |
    ┌─────────┴─────────┐  ┌───────┴────────────┐  ┌────────────┴───────────┐
    |   EQUITY BOT      |  |     BTC BOT        |  |    FOREX BOT           |
    |   src.broker.main |  | src.broker.btc_main|  | src.broker.forex_main  |
    ├───────────────────┤  ├────────────────────┤  ├────────────────────────┤
    | LightGBM ^GSPC    |  | Rule-based 5/75    |  | Multi-pair fast trend  |
    | Full Kelly 30%    |  | Long-only, 15%     |  |   long-only, 24/5 dly  |
    | NYSE cash hours   |  | 24/7 daily check   |  | 10% per pair (3 pairs) |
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
                          |   cap (75%)          |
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
- Combined max exposure: 75% of equity (30% equity + 15% BTC + 30% forex / 3 pairs × 10%) — exactly at the self-imposed 75% cap after CHFJPY addition (2026-05-08); FTMO Swing 1:30 forex leverage means ~$2.5K/$100K margin used (2.5%), still well below FTMO leverage limit

---

## Production model state (^GSPC, full Kelly)

Trained on 20 years of S&P 500 cash-index data, walk-forward validated 13 folds. Optuna-tuned hyperparameters + execution rules. **Promotion gate PASSED.**

| Metric | Value |
|---|---|
| Profitable folds | 11/13 |
| Median Sharpe | 0.66 |
| Worst single-fold DD | 3.83% (2025) |
| EV per trade (gross) | 40 bps |
| Win rate / payoff | 63.3% / 1.02 |
| Profit factor | 1.81 |
| SHAP-stable features | 16/22 (73%) |
| Total trades (13 yrs) | 381 |

Tuned execution: SL 2.63×ATR, TP 2.30×ATR, trail 3.0%, partial 23.4% at 8.2%, time-stop 208 daily-bar-equivalents (~8 trading days). Signal threshold: 0.079.

**Walk-forward fold metrics refreshed 2026-05-07** to include the engine's `crisis` regime gate, which the live engine has always applied but earlier walk-forward runs missed. Refresh flipped the 2020 fold from -3.48% to +5.13% (50 crisis-blocked bars during the COVID March crash) and 2022 from -3.36% to -0.72%, with combined live income up ~$450/yr. The `production.lgb` boosters are unchanged — only the metrics computed against them changed. Production training pipeline (`src/model/run_training.py`) now passes the regime series by default so future retrains stay calibrated to live behaviour.

Model artifacts: `models_gspc_full_kelly/production.lgb` + sidecar JSONs (sizing stats, signal threshold, execution params, baseline).

---

## BTC strategy (rule-based, no ML)

| Rule | Setting |
|---|---|
| Entry | Long when **5d MA > 75d MA** on BTC daily bars |
| Exit | Death cross (5d < 75d) OR ATR stop hit |
| Direction | Long-only (BTC short squeezes are vicious) |
| Position size | **15% of equity per trade** (FX_DBL_BTC15 redeploy 2026-05-03; was 12%) |
| Stop loss | **2× 14-day ATR**, attached at order entry (matches the fast 5/75 cadence) |
| Bar source | MT5 D1 with yfinance fallback if <200 bars |
| Signal cadence | Daily at 00:15 UTC + hourly check |
| Stop monitoring | Every 5 minutes |
| Scale-on-Profit (B6, opt-in) | When unrealized profit ≥ 1.0 × ATR_at_entry: add 7.5%-of-equity leg with SL at original entry (break-even). One add per main position. |

**Optimized 2026-04-26** via 4-D parameter sweep + 4-window walk-forward verification. Selected over the original 50/200/3x/10% because the 5/75/2x/15% config produced +42% more annual income with 3% DD margin to FTMO 10% (worst walk-forward DD 7.1% vs old 5.7%). All four 3-year walk-forward windows positive (no regression). Parameter-sensitivity sweep 2026-05-08 confirmed the config sits on a smooth ridge (no nearby alternative beats it by >$200/yr); not a lucky peak.

Walk-forward validation (rolling 3-year non-overlapping windows, 10% sizing):
- 2015-2017: +18.8% CAGR, 4.0% max DD
- 2018-2020: +10.8% CAGR, 5.3% max DD
- 2021-2023: +1.4% CAGR, 5.7% max DD
- 2024-2025: +0.4% CAGR, 4.3% max DD

Worst single year ever: -1.8% (2022 bear, death cross protected). Best single year: +27.3% (2017 bull). Strategy never blew up across any 3-year window.

---

## Scale-on-Profit add-on (B6)

Added 2026-05-08 after Wave 2A research. Default `enabled: false` in `settings.yaml` so legacy deployments are unaffected; opt in per environment via `broker.btc.scale_on_profit.enabled: true` and `broker.forex.scale_on_profit.enabled: true`.

### Mechanic

For each open position (BTC main, or any forex pair main):
1. Every monitor tick, compute unrealized profit in ATR units against the ATR captured at entry
2. If profit ≥ `threshold_atr × ATR_at_entry` (default 1.0): trigger candidate
3. Run combined-exposure check including the proposed add-on size — skip if would breach 75%
4. If allowed: submit market buy for `addon_fraction × position_size_pct` of equity (default 0.5 → 7.5% for BTC, 5% per forex pair) with **SL placed at the original entry price** (break-even on the add)
5. Track add-on as a separate broker ticket nested in the position dict; persist across restart
6. On main-position close (death cross / ATR / FTMO halt / control bus), the runner cascades to close the add-on ticket too. If the broker's break-even SL on the add-on already fired, the orphan-close attempt logs a warning and continues.

### Why this is structurally different from the failed pyramiding test (#13)

The 2026-04 pyramiding test stacked ATR-based stops on each add, accumulating drawdown risk across the stack. B6's break-even stop on the add caps the add-on's worst-case at zero gross PnL — if price retraces all the way to entry, the broker fires the add's BE SL while the original position keeps its own ATR stop and continues to manage drawdown. That contract is what made walk-forward 4/4 sub-windows positive on every BTC and forex pair (Wave 2A subagent backtests, scripts at `scripts/test_btc_b6.py`, `scripts/test_forex_b6.py`).

### Realistic income lift (cap-gate-throttled)

| Bot | Backtest live $/yr at $100K | Realistic w/ 75% cap | At $200K realistic |
|---|---:|---:|---:|
| BTC (1.0 ATR + 50%) | $5,942 | $3,000-4,800 | $6,000-9,500 |
| Forex (3 pairs combined) | $1,605 | $800-1,300 | $1,600-2,600 |
| **Total** | $7,547 | **$3,800-6,100** | **$7,600-12,100** |

Backtest's loose-cap check assumed every triggered add-on fires; production gate (sentinel `this_provider="mt5_btc_addon"` / `"mt5_forex_addon"` so the gate counts each bot's existing main position) throttles add-ons to 50-80% of trigger events during multi-bot busy periods. **Equity bot B6 was deliberately skipped** — its $280/yr backtest lift didn't justify ExecutionEngine surgery on the project's most-tested code path, and the CPCV result already flagged the equity bot's edge as fragile (PBO 0.588).

### Validation path before live capital

1. Apply for fresh FTMO Free Trial demo
2. Set both `scale_on_profit.enabled: true` flags in `settings.yaml`
3. Run for at least a few days; longer is better for observing addon trigger
4. Watch Discord for unexpected FTMO triggers, addon close failures, or position-count mismatches
5. If clean: buy paid Challenge with B6 active; if any kill-criteria fires, set both flags back to `false` and restart bots (running addons close via the main-close cascade)

Walk-forward / parameter sensitivity / verification all in `scripts/test_btc_b6.py`, `scripts/test_forex_b6.py`, `scripts/test_combined_b6.py`. Implementation in `src/execution/scale_on_profit.py` (pure helpers) plus integrations in `btc_runner.py` and `forex_runner.py`.

---

## Combined portfolio backtest (2015-2025)

Re-run end-to-end via `python -m scripts.forex_redeploy_backtest` after the **FX_DBL_BTC15 redeploy on 2026-05-03** (BTC 12 → 15%, forex 5 → 10% per pair, combined cap 60 → 75%). The redeploy was driven by swap-aware analysis: forex JPY pairs earn ~+0.005-0.008%/day positive carry, which offsets the extra BTC swap drag from the size bump (net swap impact +0.05%/yr). Hedge value also doubles — 2022 backtest goes from -2.75% (old PROD) to -1.85% (FX_DBL_BTC15).

| Year | Combined gross | Max DD |
|---|---|---|
| 2015 | **+5.37%** | -4.08% |
| 2016 | **+17.91%** | -5.33% |
| 2017 | **+41.19%** ← BTC bull | -6.88% |
| 2018 | **-7.04%** ← BTC chop year + larger Kelly post-refresh | -7.69% |
| 2019 | **+19.62%** | -4.15% |
| 2020 | **+40.65%** ← BTC bull + equity gate flips fold to positive | -3.39% |
| 2021 | **+3.69%** | -4.67% |
| 2022 | **+0.83%** ← regime-gated equity now positive in bear year | -2.99% |
| 2023 | **+19.94%** | -2.53% |
| 2024 | **+9.63%** | -2.42% |
| 2025 | **+3.04%** | -2.50% |

**Aggregate (2015-2025):** **+12.97% gross CAGR, +7.81% live** (60% live multiplier captures slippage + spread + swap drag). **11/12 profitable years**, only 2018 down (-7.04%) — well under FTMO 10%. Worst single day -2.81% (FTMO 5% daily floor untouched). Max DD 13.50% peak-to-trough on a built-up account — first-year max DD from a fresh start is -7.69% (2018 chop scenario), leaving ~0.3pp under FTMO 8% stagnation alarm. The smaller stagnation buffer is the visible cost of the slightly higher Kelly produced by the regime-gated sizing stats.

| Metric | Gross (theoretical) | Live (60% mult) |
|---|---|---|
| CAGR | +12.97% | +7.81% |
| Average annual income (80% split, $100K) | $10,415 | $6,249 |
| **Median year income (80% split, $100K)** | $6,000 | **$3,600** |
| Sharpe (annualized) | — | **1.38** |
| Max drawdown | — | 13.50% |

**Why FX_DBL_BTC15 over the prior PROD (BTC 12% + fx 5%):**

| Metric | OLD PROD (12/5) | **FX_DBL_BTC15** | Delta |
|---|---|---|---|
| Live income/yr | $4,724 | **$5,803** | **+$1,079 (+23%)** |
| Sharpe | 1.34 | 1.29 | -0.05 (small) |
| 2017 BTC bull | +31.6% | **+41.2%** | +9.6pp |
| 2020 BTC bull | +21.9% | **+29.1%** | +7.2pp |
| 2022 hedge year | -2.75% | **-1.85%** | +0.9pp BETTER |
| 2018 chop year | -4.43% | -5.76% | -1.3pp worse |
| Swap drag | (baseline) | **+0.05%/yr** | net positive |

The configuration was selected over 8 alternatives (see `scripts/forex_redeploy_backtest.py`). Bumping BTC alone (NO_FX_BTC18) gave more income but pushed 2018 max DD to -6.84% — eating the FTMO 8-10% stagnation buffer. Doubling forex alone (FX_DOUBLED) preserved hedge but only added +$117/yr. Combining both is the only path that materially improves both income AND hedge while staying inside FTMO buffers.

**Combined exposure cap (75%) is now exactly at the operating maximum.** Max simultaneous stack 30% equity + 15% BTC + 30% forex (3 pairs × 10%) = **75%** after CHFJPY addition on 2026-05-08. At FTMO Swing 1:30 forex leverage, that's ~$2.5K margin used / $100K equity = **2.5% margin used**, well below FTMO's leverage ceiling. The cap is no longer a headroom buffer — any future bot/pair additions would require either retiring an existing slot or raising the cap.

---

## FTMO compliance infrastructure

The bot enforces every FTMO US T&C clause that affects a multi-strategy account. The visible safeguards on the dashboard:

### Drawdown band tracker (Clause 12.2.3(b) — 8-10% stagnation)

> *"you maintain a loss in the FTMO Challenge Account in the amount between 8% and 10% (included) of the Initial Simulated Capital for a period longer than thirty (30) calendar days"* → account is terminated.

Sitting at -9% drawdown for 30 days terminates the account regardless of whether you breach -10%. This is a separate failure mode from the daily/overall loss limits.

The dashboard's Performance section shows a **drawdown band pill**:

| Band | Drawdown | Status |
|---|---|---|
| Green | DD < 5% | Safe |
| Yellow | 5% ≤ DD < 8% | Watching |
| Orange | DD ≥ 8%, days_in_danger < 20 | Recovery window |
| Red | DD ≥ 8%, days_in_danger ≥ 20 | Termination imminent |

Auto-flatten at -8% would lock realized losses and stop trading — that's exactly how the stagnation rule terminates accounts. The right behavior is to alert and let the bots keep grinding toward recovery. The daily snapshot job sends a Discord one-shot when DD crosses into the orange band, with an escalating message when it reaches red.

### Inactivity tracker (Clause 12.2.3(a) — 30-day no-trade rule)

> *"you do not open at least one simulated trade on the Trading Platform for a period of thirty (30) consecutive calendar days"* → account is terminated.

Slow trend-followers can hold a single position for 60+ days without opening anything new. Holding doesn't reset the timer — only NEW entries do. The dashboard shows a **days-since-last-entry pill**:

| Band | Days since last entry | Status |
|---|---|---|
| Green | < 15 days | Safe |
| Yellow | 15-25 days | Watching |
| Red | 25+ days | Open a trade or account terminates |

Reads from `closed_trades.open_time` + currently-open position records in `state` table. Equity bot adds ~25-40 trades/year which usually backfills BTC/forex gaps; backtest had 41 instances of >30-day BTC+forex-only gaps over 13 years (12.9% of windows), but combined with the equity bot the realistic risk drops to ~1-3% per 30-day window.

You **cannot** open a fake trade just to reset the timer — FTMO explicitly detects this ("performing simulated trades designed to circumvent this rule will be deemed to fulfill this condition").

### Daily snapshot job

`scripts/daily_snapshot.py` runs once a day at 17:00 ET (1h after NYSE close, after MT5 settles) inside the equity bot's APScheduler. It writes two append-only tables:

- **`daily_snapshots`** — one row per date per provider with balance, equity, margin used/free/level, open P/L, # positions
- **`closed_trades`** — one row per closed MT5 position (idempotent on `position_id`), pulled from `mt5.history_deals_get()`

Without this, MT5's terminal history is the only ledger of account performance — there's no way to reconstruct an equity curve, compute live-vs-backtest divergence, or audit which strategy made the money.

The snapshot also feeds the FTMO drawdown tracker and triggers the Discord stagnation alert.

### Performance dashboard section

Reads from `daily_snapshots` and `closed_trades`. Shows:
- Headline KPIs: closed trades, win rate, total P/L, expectancy, best/worst trade
- 90-day equity curve (line chart) — balance + equity overlaid
- Per-symbol breakdown (trades, win rate, total P/L, expectancy)
- Recent closed trades table from MT5 history

This is the real performance view; the legacy `trades` table isn't written by production paths (BTC/forex bots write directly to MT5).

### Request FTMO Evaluation control

Clause 5.8.6: *"We have no obligation to evaluate a phase of the FTMO Challenge if you have not closed all simulated trades and pending orders."* When you cross the profit target, every position must be flat to be evaluated.

Dashboard → Danger Zone → **Request FTMO Evaluation** button. Type YES → broadcasts `close_position` + `pause` to all 3 bots. Once positions are flat, request the phase evaluation in your FTMO client area.

### Pre-purchase checklist

Before buying a paid Challenge:
1. **Confirm in writing with FTMO US support** that automated trading via your own custom code on your own infrastructure satisfies Clause 7.2 ("personal use only"). The original FTMO is famously EA-friendly but the US arm (JV Prop Corporation) has stricter wording.
2. **FTMO Swing, not Standard** — your forex and BTC bots hold positions over weekends. FTMO Standard restricts weekend holds; Swing explicitly allows them. The lower 1:30 leverage on Swing is not a constraint at our sizes (3-4% margin used).
3. **2-Step over 1-Step** for slow trend strategies — 1-Step has 3% daily loss (zero buffer above our internal 3% kill) and EOD trailing drawdown (punishes any pullback after gains). 2-Step has 5% daily and static 10% drawdown — much friendlier to slow strategies.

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
* **FTMO Demo → Challenge:** buy a Challenge from FTMO, update `.env` with new credentials, set `broker.mt5.mode: challenge`, strip `.sim` from EVERY symbol (see migration checklist below), update `broker.mt5.server` to whatever FTMO assigns (typically `FTMO-Server2`).
* **FTMO Challenge → Funded:** pass the Challenge, get new credentials, set `broker.mt5.mode: funded` and update server name (typically `FTMO-Server3`).

#### Demo → Funded symbol migration checklist

FTMO Demo uses a `.sim` suffix on every symbol; funded accounts drop the suffix. Same MT5 server (OANDA-Demo-1) sources both books, but the suffix scopes which one your trade lands on.

| Bot | Demo | Funded |
|---|---|---|
| Equity | `US500.sim` | `US500` |
| BTC | `BTCUSD.sim` | `BTCUSD` |
| Forex pairs | `GBPJPY.sim`, `USDJPY.sim`, `CHFJPY.sim` | `GBPJPY`, `USDJPY`, `CHFJPY` |

**Migration steps when you fund:**
1. Edit `config/settings.yaml` — strip `.sim` from `broker.mt5.symbol`, `broker.btc.symbol`, every `broker.forex.pairs[].symbol`
2. Set `broker.mt5.mode: funded` (or pass `--live` at launch)
3. Update `.env` with funded credentials if they differ
4. Run `python -m scripts.preflight` — the funded-symbol guard will FAIL with a list if any `.sim` is left in config
5. Smoke test with equity bot first (one trade, verify it lands on `US500` not `US500.sim`) before re-enabling BTC + forex

The MT5Adapter's `_resolve_symbol` will refuse to launch with `.sim` symbols against a funded server (raises `BrokerAPIError("No symbol matching ...")`) — fail-fast, not silent mistrade. The preflight guard catches it earlier.

### Demo as a live-performance proxy

**Demo P&L is an accurate metric for funded performance.** Verified 2026-05-06 by reconciling 9 days of FTMO Demo trading against the broker's actual deal history.

**Why it's representative:** the demo runs on `OANDA-Demo-1` — OANDA's real demo server, sourcing prices, swap rates, commissions, and margin behavior from the same liquidity provider FTMO uses on funded. FTMO funded accounts are also "simulated trading" per their T&Cs, so the broker-side execution model is structurally identical between demo and funded.

**Live fee reconciliation (2026-04-27 → 2026-05-06, 9 days):**

| Bot | Closed | Commission | Swap | Total fees | Notes |
|---|---:|---:|---:|---:|---|
| Equity (US500) | 1 | $0.00 | -$6.08 | **-$6.08** | US500.sim has **zero commission** — fees baked into spread |
| BTC (BTCUSD) | 0 (1 open since day 1) | -$3.75 | -$78.03 | **-$81.78** | Swap ~$8.67/day on 0.15 lots — single biggest cost |
| Forex (3 pairs) | 6 closed, 1 open | -$1.42 | -$0.49 | **-$1.91** | Negligible at current size |
| **Total** | | **-$5.17** | **-$84.60** | **-$89.77** | |

The BTC swap is the dominant fee. **Live data (2026-05-08, 12-day analysis via `scripts/live_divergence_analysis.py`) shows actual rate is ~-0.072%/day** — about 20% worse than the -0.060%/day modeled in backtests. On 0.15 lots that's ~$10.40/day, ~$3,800/yr if continuously held. The original FX_DBL_BTC15 backtest used the modeled rate; revised projections in the income tables below have been adjusted down accordingly. The rate divergence does NOT trigger weekend-flat reconsideration (which requires +50% deterioration; we're at +20%).

**What matches between demo and funded:**
- Spreads, commissions, swap rates (real provider feed)
- Margin requirements and leverage (1:30 Swing forex)
- Symbol behavior, market hours, weekend gap behavior
- Slippage on normal market conditions
- The 5%/10% FTMO loss limits and 8-10% stagnation / 30-day inactivity rules

**Three caveats — what may differ live:**
1. **Symbol naming** — `.sim` suffix dropped. Already handled by the migration checklist above and the `_resolve_symbol` fail-fast guard in `mt5_adapter.py`.
2. **Slippage in stress conditions** — demo execution is typically faster and tighter than funded, especially during news, low liquidity, or fast moves. Bot uses `deviation: 20` points which is fine normally but expect occasional extra slippage on real funded during gaps. Estimated drag: 0.1-0.3% per year extra.
3. **Order-routing scrutiny** — FTMO reviews funded trades for "non-realistic" patterns (latency arb, tick scalping, hedging across accounts). None of the bots' strategies do this — daily / 15-min cadence, normal sizing — so this isn't a real risk, but the funded environment is monitored where the demo isn't.

The **60% live-degradation multiplier** in the combined backtest (13.0% gross → 7.8% live CAGR — see the post-regime-refresh table above) is the buffer for these gaps. Slippage and stress-execution differences fit inside that already-conservative haircut.

**Bottom line:** demo P&L can be used directly as a live-performance proxy, with the 60% live multiplier applied per the combined backtest section.

---

## Deployment runbook (Sunday-night launch)

### Pre-flight (Saturday or earlier)

The single source of truth for "are we ready" is the preflight script — runs ~30 environment, config, credential, model-artifact, and MT5-connectivity checks in one shot.

```bash
python -m scripts.preflight
# Expected: PASSED 56  WARNINGS 0  FAILED 0  -> "GO"
```

If anything FAILs, fix it before launch. WARNs are advisory (e.g., a missing optional env var).

```bash
# Optional sanity checks (preflight already covers these):

# Run full test suite
pytest tests/ -q
# Expected: 1376+ passed

# Verify .env credentials present
grep -oE '^[A-Z_]+' .env | sort
# Expected: ALPACA_API_KEY, ALPACA_SECRET_KEY, DISCORD_WEBHOOK_URL,
#           FTMO_MT5_ACCOUNT, FTMO_MT5_PASSWORD, FTMO_MT5_SERVER
```

### Sunday-night launch — PREFERRED: dashboard one-click

**Single terminal, single click.**

**1. Confirm MT5 terminal is running and Algo Trading is enabled:**
- MT5 GUI open, logged into your FTMO Demo / Challenge / Funded account
- Toolbar `Algo Trading` button is GREEN (not red)
- `Tools → Options → Expert Advisors`: "Allow algo trading" checked
- Right-click each symbol in Market Watch → Show: `US500.sim`, `BTCUSD.sim`, `GBPJPY.sim`, `USDJPY.sim`, `CHFJPY.sim`

**2. Launch dashboard:**
```bash
streamlit run src/broker/dashboard.py
```
Browser opens at http://localhost:8501. Header should show `[MT5] OANDA-Demo-1`.

**3. In the Bots panel click `▶ Start All`**

The dashboard spawns all three supervisors as detached subprocesses (they survive a dashboard restart). To stop everything: `■ Stop All`. To start/stop one bot at a time, use the per-bot rows below the master buttons.

Discord should fire one `Bot Started` notification per bot.

### Sunday-night launch — FALLBACK: manual 4-terminal

Use this if the dashboard is unavailable or you want to stream each bot's stdout to a separate window.

**1. Confirm MT5 terminal is running** (same as above).

**2. Launch equity bot in Terminal 1:**
```bash
python -m scripts.run_forever                # supervisor (recommended)
# OR
python -m src.broker.main 2>&1 | tee trading.log
```

Watch for:
- `MT5Adapter connected: account=... server=... symbol=US500.sim`
- `FTMO compliance loaded: initial_balance=100000, profit_target=10%`
- `Bar streaming enabled (provider=mt5, ...)`
- `Order/fill stream enabled`
- `Scheduler started`
- Discord notification: `[Equity] Bot Started — FTMO DEMO`

**3. Launch BTC bot in Terminal 2 (after equity bot stable for ~30s):**
```bash
python -m scripts.run_forever_btc            # supervisor (recommended)
# OR
python -m src.broker.btc_main 2>&1 | tee btc_trading.log
```

Watch for:
- Same connection/FTMO messages
- `BTCTrendRunner starting: symbol=BTCUSD.sim ...`
- First daily signal check at next 00:15 UTC
- Discord: `[BTC] Bot Started`

**4. Launch Forex bot in Terminal 3:**
```bash
python -m scripts.run_forever_forex          # supervisor (recommended)
# OR
python -m src.broker.forex_main 2>&1 | tee forex_trading.log
```

Watch for:
- `ForexTrendRunner starting: pairs=GBPJPY.sim,USDJPY.sim,CHFJPY.sim ...`
- One per-pair config line
- First daily signal check at next 00:20 UTC
- Discord: `[FOREX] Bot Started`

**5. Open dashboard in Terminal 4:**
```bash
streamlit run src/broker/dashboard.py
```
The dashboard's Bots panel will reflect the running PIDs even though it didn't spawn them.

### Monitor first 24 hours

| What to watch | Where | Healthy? |
|---|---|---|
| Bar arrival timing | dashboard heartbeat | ≤ 16 min stale during NYSE cash session |
| MT5 disconnects | `trading.log` + `btc_trading.log` + `forex_trading.log` | zero `Bar stream stalled` warnings |
| FTMO gate trips | log lines `FTMO ... LIMIT HIT` | none expected |
| Position sizing | first entry log per bot | matches `quantize_size` calculation; forex lots ≤ 1.0 |
| SL attached | `_verify_sl_attached` log | `OK` not `defensive modify_stops` |
| Discord notifications | webhook channel | one `Bot Started` per bot, then per-trade only |
| Forex symbol routing | first forex order in `forex_trading.log` | `symbol=GBPJPY.sim` (NOT `US500.sim`) |
| Combined exposure | dashboard FTMO panel | usually 0%; spikes to ≤ 75% under maximum-positions stack |

### Critical: do NOT do these

- Don't run multiple equity bot instances against the same FTMO account (dual `provider="mt5"` state writes will collide). Same for BTC (`mt5_btc`) and forex (`mt5_forex`) — exactly one of each.
- Don't manually close positions opened by the bot via MT5 GUI without first pausing the bot via dashboard (state desync — startup reconcile will halt or clear depending on direction)
- Don't change `.env` while bots are running (cached at startup)
- Don't change `kelly_fraction` or `max_position_pct` mid-position (sizing math goes weird until next entry)
- Don't switch `mt5.mode: funded` without stripping `.sim` from every symbol — see migration checklist above. Preflight will fail with the offending list before launch.

---

## Manual maintenance (what the bots do NOT do for you)

The bots automate the trading loop and most operational hygiene (heartbeat, daily snapshot, DB backup, weekly calendar runway check, FTMO baseline reset, drift check, auto-reconcile, stream watchdog). Everything below is **on the operator** — they will not happen automatically.

### Every session (Sunday-night launch + after any reboot)

| Task | Why it's manual |
|---|---|
| Open MT5 terminal, log into FTMO account | Bots connect to a running terminal; they don't launch MT5 |
| Verify `Algo Trading` toolbar button is GREEN | If red, MT5 silently rejects every order — bots think they sent it |
| Verify all symbols are in Market Watch (`US500.sim`, `BTCUSD.sim`, `GBPJPY.sim`, `USDJPY.sim`, `CHFJPY.sim`) | MT5 returns 0 bars for unsubscribed symbols, bot enters degraded mode |
| Launch the 3 supervisors (dashboard "Start All" or 3 terminals) | No auto-start on OS boot — by design, so unsupervised crashes can't relaunch into a broken state |
| Confirm Discord "Bot Started" notifications fire (one per bot) | Silent startup = bot isn't connected to webhook |
| Confirm dashboard shows green heartbeat for all 3 bots | Stale heartbeat = bot crashed during init |

### Daily check (~30 seconds)

| Task | Where |
|---|---|
| Glance at dashboard heartbeat (all 3 green) | Dashboard header |
| Check FTMO drawdown band pill (green/yellow/orange/red) | Dashboard Performance section |
| Check inactivity pill (green/yellow/red — 30-day rule) | Dashboard Performance section |
| Skim Discord channel for alerts | Discord |

### Weekly / event-driven

| Task | When | How |
|---|---|---|
| **FTMO Demo renewal** | Every 14 days from your first trade | Re-register a fresh Free Trial in FTMO client area, update `.env` with new credentials, **delete `data/trading.db` and its WAL/SHM sidecars** so the new demo doesn't carry over phantom state, restart bots |
| **Clear halt flag** after a kill switch / inner-kill / MT5-disconnect trip | When bot is paused and dashboard shows halted | Dashboard "Resume" button (equity) OR `sqlite3 data/trading.db "DELETE FROM state WHERE key = 'mt5_btc:halted'"` (BTC) / same with `'mt5_forex:halted'` (forex). Investigate WHY it tripped before clearing. |
| **Request FTMO Evaluation** when profit target hits | Dashboard shows balance ≥ initial × (1 + target_pct) | Dashboard → Danger Zone → "Request FTMO Evaluation" → type YES → wait for all positions flat → submit phase evaluation in FTMO client area |
| **Profit withdrawal** (Funded only) | Whenever you want to take money out | FTMO client area → Withdrawal request. Bots don't touch your money flow |

### Quarterly / rare

| Task | Trigger | Command |
|---|---|---|
| **Model retraining** | Every 3 months OR after a `signal drift detected` Discord alert | `python -m scripts.retrain_scheduler` — runs full training, applies promotion gate, swaps artifacts atomically, refreshes baseline, sends `reload_model` to live loop |
| **Signal baseline recomputation** | After any manual retrain (auto-done by `retrain_scheduler`) | `python -m src.model.compute_baseline --primary GSPC --model models_gspc_full_kelly/production.lgb --out config/signal_baseline.json` |
| **Demo → Funded symbol migration** | When you fund a Challenge | Strip `.sim` from every `broker.*.symbol` in `settings.yaml`, set `broker.mt5.mode: funded`, update `.env` and `broker.mt5.server`. Run `python -m scripts.preflight` to catch any leftover `.sim`. See **migration checklist** above. |
| **Calendar coverage extension** | Before 2031 (both calendars cover 2024-2030) | Extend `src/broker/market_calendar.py` (NYSE) and `src/broker/cfd_calendar.py` (CFD 23/5). Both fail closed past coverage — bots will halt if you don't. |
| **Log file cleanup** | When `trading.log` / `btc_trading.log` / `forex_trading.log` / `dashboard.log` get large | Manually rotate or truncate. No log-rotation daemon configured. |
| **Test suite verification** | Before any non-trivial config change | `pytest tests/ -q` — should be 1376+ passing |
| **`.env` credential rotation** | When FTMO / Discord credentials change | Stop bots → edit `.env` → restart bots (credentials are cached at startup, no hot-reload) |
| **Economic calendar refresh** | Quarterly, or when runway-alert Discord ping fires | Open `config/economic_calendar.json`, append upcoming high-impact events from Fed/BLS/BEA/ECB/BoJ/BoE (URLs in `StaticFileProvider` docstring), commit. `NewsGate.reload()` picks it up on next weekly tick. |

### What you do NOT need to touch

These run themselves — leaving them alone is the right answer:

- Daily MT5 account snapshot (17:00 ET) — feeds dashboard performance + drawdown tracker
- Daily SQLite backup to `data/backups/` (17:30 ET, 14-day retention)
- Weekly economic calendar runway check (Sunday 18:00 ET) — alerts via Discord when forward coverage drops below `news.runway_alert_threshold_days`
- FTMO daily baseline reset (17:00 Europe/Prague — broker EOD)
- Heartbeat (every 10s)
- Drift detection (every 60 min)
- Engine ↔ broker reconcile (every 30 min)
- Stream-stall watchdog (every 60s, streaming mode only)
- BTC stop monitor (every 5 min)
- Forex per-pair stop monitor (every 5 min)
- Weekly Discord summary (Friday 16:15 ET)

---

## Project structure

```
src/
  config.py                          # YAML + env var loader
  data/
    database.py                      # SQLite WAL storage
    fetcher.py                       # yfinance historical data
    backfill.py                      # Bulk backfill (--primary supported)
    mt5_fetcher.py                   # MT5 historical wrapper
  features/
    engine.py                        # 22 daily features (cross-asset, regime, options-implied)
    labels.py                        # ATR-adaptive 3-class labels
    regime.py                        # Market regime classifier
  model/
    train.py                         # LightGBM training + walk-forward CV + Optuna
    predict.py                       # Signal score from class probs
    validate.py                      # Promotion gate (6 hard criteria)
    shap_audit.py                    # SHAP stability audit
    backtest.py                      # Signal backtester
    baseline.py                      # Drift baseline persistence
    compute_baseline.py              # CLI: python -m src.model.compute_baseline
    run_training.py                  # Full training + atomic promote (--primary supported)
  execution/
    sizing.py                        # Kelly sizing + adaptive threshold
    stops.py                         # ATR SL/TP/trailing/partial/time stops
    engine.py                        # Entry/exit orchestration (Position now uses qty: float for lots)
    scale_on_profit.py               # B6 add-on: pure trigger / size / break-even-stop helpers
    backtest.py                      # Full execution-engine backtest
  strategies/
    btc_trend.py                     # Golden-cross primitives (reused by forex)
    btc_runner.py                    # BTC live runner (single symbol)
    forex_runner.py                  # Forex live runner (multi-pair, mt5_forex)
  broker/
    adapter.py                       # BrokerAdapter ABC + AlpacaAdapter (legacy)
    mock_adapter.py                  # Test stub for Alpaca path
    mt5_adapter.py                   # MetaTrader5 SDK wrapper (per-symbol resolution + cache)
    mock_mt5_adapter.py              # Test stub for MT5 path
    mt5_stream.py                    # Poll-based bar/order streams for MT5
    stream.py                        # Alpaca BarAggregator + AlpacaBarStream
    order_stream.py                  # Alpaca TradingStream + OrderEventStore
    state.py                         # SQLite state persistence (provider-scoped)
    cfd_calendar.py                  # 23/5 CFD trading hours + holidays
    market_calendar.py               # NYSE 2024-2030
    news_gate.py                     # Economic calendar event filter
    discord.py                       # Async Discord webhook (FOREX-aware formatting)
    live_data.py                     # Multi-ticker fetcher (yfinance / mt5 hybrid)
    live_loop.py                     # Equity bot main loop (hybrid hours, FTMO gates 23/5)
    metrics.py                       # Slippage / signal distribution / divergence
    control_bus.py                   # SQLite command queue (dashboard ↔ bot)
    job_manager.py                   # Multi-bot supervisor manager (equity/btc/forex kinds)
    _job_wrapper.py                  # Subprocess sentinel writes
    dashboard_data.py                # Pure data-loading helpers (load_btc_state + load_forex_state)
    dashboard.py                     # Streamlit UI (Bots panel: Start All / per-bot)
    calendar_updater.py              # Gov-direct calendar refresh + runway alert
    mode.py                          # Trading mode taxonomy + safety classification
    main.py                          # Equity bot CLI entry point
    btc_main.py                      # BTC bot CLI entry point
    forex_main.py                    # Forex bot CLI entry point
  risk/
    risk_manager.py                  # Inner-ring kill switch + circuit breaker
    ftmo_compliance.py               # FTMO 5%/10% gate + state persistence
    combined_exposure.py             # Cross-bot exposure aggregation (incl. forex + B6 add-ons)
    consensus_sizing.py              # Cross-bot direction-consensus modulator on new-entry size
scripts/
  run_forever.py                     # Equity supervisor
  run_forever_btc.py                 # BTC supervisor
  run_forever_forex.py               # Forex supervisor
  _supervisor_common.py              # Shared MT5-health / restart helpers
  preflight.py                       # Launch-readiness checks
  health_check.py                    # Operational checks (CLI: python -m scripts.health_check)
  daily_snapshot.py                  # MT5 account + closed-trade snapshot (runs daily at 17:00 ET)
  backup_state_db.py                 # Daily SQLite backup to data/backups/, 14-day retention (runs at 17:30 ET)
  combined_backtest.py               # 3-bot portfolio backtest (real strategy engines)
  scenario_backtest.py               # Config-variant comparison (PROD vs A/B variants)
  forex_param_sweep.py               # 4-D forex parameter sweep
  forex_frequency_diagnostic.py      # Forex slow-vs-fast Sharpe diagnostic
  forex_redeploy_backtest.py         # FX_DBL_BTC15 sizing analysis (2026-05-03 redeploy)
  forex_deep.py                      # Per-pair walk-forward + swap-aware (drove 2026-05-05 GBPUSD removal)
  oil_trend_sweep.py                 # Oil trend research (FAILED — see memory)
  mean_rev_backtest.py               # RSI(2) mean-reversion sweep
  mean_rev_deep.py                   # MR with proper FTMO swap (income too small to deploy)
  walk_forward_validation.py         # Walk-forward validation harness
  retrain_scheduler.py               # Scheduled retraining
  readme_to_pdf.py                   # Generate README.pdf via headless Chrome
config/
  settings.yaml                      # All parameters (broker.{mt5,btc,forex}, model, execution, risk)
  economic_calendar.json             # FOMC/CPI/NFP events (UTC fetched, ET stored)
  signal_baseline.json               # Drift baseline (regenerated per promotion)
tests/                               # 1376 tests across all modules
docs/
  superpowers/specs/                 # Feature specs
  superpowers/plans/                 # Implementation plans (incl. forex bot)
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
| `broker.btc.symbol` | `BTCUSD.sim` (Demo) or `BTCUSD` (Funded) |
| `broker.btc.position_size_pct` | 0.15 (15% of equity per BTC trade — FX_DBL_BTC15 redeploy 2026-05-03) |
| `broker.btc.atr_stop_mult` | 1.5 (tightened 2026-05-11 from 2.0; better Sharpe + lower DD on 3/50 stack) |
| `broker.btc.fast_ma_window` | 3 (tightened 2026-05-11 from 5; walk-forward validated) |
| `broker.btc.slow_ma_window` | 50 (tightened 2026-05-11 from 75; walk-forward validated, +$2K/yr OOS) |
| `broker.btc.inner_kill_pct` | 0.04 (4% per-position emergency exit) |
| `broker.btc.scale_on_profit.enabled` | `true` (enabled 2026-05-08 for fresh-demo validation). Adds 7.5%-of-equity leg with break-even SL when main hits +1 ATR. |
| `broker.btc.scale_on_profit.threshold_atr` | 1.0 (ATR multiples of profit before add fires; 0.5 = aggressive) |
| `broker.btc.scale_on_profit.addon_fraction` | 0.5 (BTC's negative swap punishes larger addons; tested 0.75 = Sharpe regression) |
| `broker.btc.scale_on_profit.lock_main_at_be` | `true` (enabled 2026-05-11). When B6 trigger fires, also move main SL to entry. +$310/yr at $100K, 0pp DD. |
| `broker.forex.pairs` | List of `{symbol, fast_ma_window, slow_ma_window, position_size_pct, atr_stop_mult}` per pair |
| `broker.forex.timeframe` | `D1` (daily bars) |
| `broker.forex.signal_check_minute_utc` | 20 (5 min offset from BTC at 00:15 to space out daily-bar fetches) |
| `broker.forex.inner_kill_pct` | 0.04 |
| `broker.forex.pre_close_entry_buffer_minutes` | 120 (FTMO forbidden-practices rule: no new entries within 2h of Friday 17:00 ET close) |
| `broker.forex.scale_on_profit.enabled` | `true` (enabled 2026-05-08); same B6 mechanic per-pair as BTC |
| `broker.forex.scale_on_profit.threshold_atr` | 1.0 (applies to all pairs uniformly) |
| `broker.forex.scale_on_profit.addon_fraction` | 0.75 (bumped 2026-05-11 from 0.5; per-pair sweep showed all 3 pairs improve income AND Sharpe). Each pair adds 7.5% of equity when triggered. |
| `risk.combined_exposure_cap_pct` | 0.75 (cap across all 3 bots — addon-aware; bumped from 0.60 for FX_DBL_BTC15 redeploy 2026-05-03) |
| `risk.consensus_sizing_enabled` | `true` (enabled 2026-05-11). Scales NEW entries by cross-bot direction agreement: \|c\|=3 → 1.00x, \|c\|=2 → 0.85x, \|c\|=1 → 0.65x, \|c\|=0 → 0.50x. Backtest: -1.6% income for -16.4% MaxDD. |
| `data.tickers` | List of yfinance symbols to backfill (SPY + macros) |
| `data.history_start` | Backfill start date |
| `model.path` | Active model file (currently `models_gspc_full_kelly/production.lgb`) |
| `execution.kelly_fraction` | 1.0 (full Kelly — was 0.10 tenth-Kelly historically) |
| `execution.max_position_pct` | 0.30 (cap on Kelly-derived position size) |
| `execution.regime_blocks` | `[crisis]` (regimes that block new entries) |
| `risk.daily_loss_limit_pct` | 0.03 (inner ring; FTMO outer ring is 0.05) |
| `risk.kill_switch_pct` | 0.06 (inner ring; FTMO outer ring is 0.10) |
| `news.enabled` | `true` (block entries within 30 min of high-impact events) |
| `news.calendar_path` | `config/economic_calendar.json` (hand-maintained from gov sources; see `StaticFileProvider` docstring) |
| `news.runway_alert_threshold_days` | 30 (Discord alert when forward calendar coverage drops below this) |
| `live.bar_refresh_window_days` | 2 (days of bars to refetch each tick) |
| `live.bar_buffer_size` | 128 (in-memory ring buffer for bars) |
| `live.max_notional_pct` | 0.30 (entry-time notional cap; matches `execution.max_position_pct`) |
| `live.failure_escalate_at` | 5 (consecutive tick failures before Discord escalation) |
| `live.order_fill_timeout_s` | 5.0 (max wait before treating order as non-fill) |

---

## Risk management

**Four layers of defense per bot** (BTC and Forex bots have an additional inner-kill ring above FTMO):

1. **ATR stop loss** (server-side, attached to position) — primary stop, broker fires automatically
2. **Inner kill switch** — bot-side, 4% per BTC/forex position, 6% peak-relative for equity (faster than FTMO floor)
3. **FTMO daily loss** — 5% from prev-day close → bot halts
4. **FTMO overall loss** — 10% from initial balance → bot kills + flattens

Plus **combined-exposure cap** — every bot checks the others' open positions (including any active B6 add-ons) before entering. If the projected total would exceed `risk.combined_exposure_cap_pct` (default **75%**), the entry is skipped. The cap aggregates: equity bot's open position, BTC bot's open position + add-on, AND every open forex pair + each pair's add-on. Worst-case stack post-CHFJPY addition (2026-05-08), no B6: 30% equity + 15% BTC + 30% forex (3 pairs × 10%) = **75%** (exactly at cap). With B6 active, theoretical max stack rises to 30% + 22.5% + 45% = **97.5%**, so the cap actively throttles add-ons during multi-bot busy periods (this is by design — keeps the multi-bot stress drawdown survivable against -10% correlated tail events at FTMO's 10% overall floor). Worst-case all-stops-fire-same-day at 75%: ~1.7% account loss, well inside FTMO 5% daily floor.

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

### Hardening (deep audit, 2026-05-10)

Five-agent audit found three CRITICAL and twelve HIGH defensive gaps; all were fixed in the same session. Highlights:

- **Equity bot now fail-closed on FTMO equity-fetch failures.** A `_ftmo_consecutive_fetch_failures` counter mirrors the BTC/forex pattern — the bot pauses after 3 consecutive `get_account()` exceptions instead of admitting entries blind.
- **Flatten-on-halt alerts on non-fill.** When an FTMO-triggered close order fails to fill, a Discord alert with `MANUAL INTERVENTION REQUIRED` fires immediately rather than silently leaving the position open past halt.
- **Dashboard pause/close broadcasts to all three bots.** Basic View's `Close Position` and `Pause Trading` buttons used to default to `target="equity"`; they now use `_broadcast` so BTC and forex also respond.
- **Pending-entry intent guards the combined-exposure cap** against concurrent BTC + forex entries. Each bot writes a `pending_entry:<provider>` row (30s TTL) before its broker round-trip; the cap check sums other bots' in-flight notional.
- **MT5OrderStream tolerates transient empty `positions_get` polls** (2-poll threshold) — no more phantom close + re-fill events in the audit trail.
- **Supervisors refuse to start if another instance is already alive** (PID liveness check before writing `supervisor_pid`) — eliminates the double-spawn race.
- **FTMO baseline read has freshness retry.** BTC at 17:01 Prague / forex at 17:02 retry up to 5×1s if the equity-bot baseline updated_at is >600s old.
- **Equity bot quietly skips on `MarketClosedError`** (matches BTC/forex) instead of Discord-spamming during broker maintenance.
- **BTC/forex now halt fail-closed on persistent `_get_current_price` or `is_connected` raises** (3-strike thresholds).
- **`production_execution.json` overrides are logged at WARNING level** so the operator sees yaml-vs-tuned diffs at startup (e.g., `time_stop_bars: yaml=104 -> tuned=208`).
- **BTC/forex runners now warn loudly** if `settings.yaml` is missing a tuning key — protects against silent revert to pre-redeploy slow config.
- **Stale H1 bar refused for stop checks.** `btc_runner._get_current_price` rejects bars older than 2 hours so the bot can't ride a real drawdown on stale data during a weekend/maintenance window.

See `memory/project_deep_audit_2026_05_10.md` for the full audit + fix manifest.

### Tuning + defensive layer (research session 2026-05-11)

Exhaustive research session covering 28 distinct candidates across all 3 bots. Five changes shipped:

- **BTC main BE lock** (`broker.btc.scale_on_profit.lock_main_at_be: true`) — when B6's +1 ATR trigger fires, the main position's SL also moves to entry price. Composes with B6's addon-BE-stop. Backtest: +$310/yr at $100K, 0pp DD impact.
- **BTC 3/50 MA windows** (was 5/75) — walk-forward validated: IS rank #8 by income but **OOS rank #1** in 2020-2026 unseen window. +$2,003/yr OOS at $100K, Sharpe 1.054 → 1.182, 3/4 regime windows positive.
- **BTC ATR=1.5x stop** (was 2.0x) — sweep on 3/50 stack: +$281/yr, Sharpe 1.431 → 1.465, MaxDD 10.8% → 9.5%, all 3 sub-windows positive.
- **Forex B6 addon=0.75** (was 0.5) — per-pair sweep shows all 3 pairs (GBPJPY/USDJPY/CHFJPY) improve both income AND Sharpe with the larger addon. Combined +$580/yr at $200K. Distinct from BTC where larger addon LOWERS Sharpe — forex's positive carry rewards bigger in-trend positions, BTC's negative swap punishes them.
- **Cross-bot consensus sizing** (`risk.consensus_sizing_enabled: true`) — entries scale by direction agreement across the 3 bots: |c|=3 → 1.00x, |c|=2 → 0.85x, |c|=1 → 0.65x, |c|=0 → 0.50x. Each bot publishes its direction (-1/0/+1) to SQLite on every tick; entry path reads other bots' state and applies multiplier to NEW entries only. Backtest: -1.6% income for **-16.4% MaxDD reduction**, +0.06 Sharpe, 2018 worst-year DD -12.21% → -10.13%. New module `src/risk/consensus_sizing.py` + 15 tests.

**Net session impact at $200K**: ~+$5,565/yr income and 2pp MaxDD reduction.

#### What was tested and confirmed dead (don't re-propose)

Anything that **exits or shrinks the position cuts the right tail.** Working levers are additive (B6, main BE, consensus sizing); failed levers all break trend capture:

- Wednesday-flat swap mitigation, weekend-flat, time-decay sizing
- MFE ratchet (all variants), partial profit-taking, HIGH-MFE tracking, time-based stagnation exit
- Forecast-to-Fill (confidence-weighted sizing), Donchian ensemble, barbell trend lookback
- Forex MA sweep (already at optimum), forex ATR sweep (already at optimum)
- DD-conditional sizing at memory thresholds (4%/7%); 3%/5% works but consensus sizing dominates it
- Equity Kelly cap reduction (linear trade-off, not alpha)
- Equity regularization sweep (even mild config kills signal — Optuna optimum is structural)
- XGBoost as equity replacement (matched + Optuna 50-trial: -0.40 Sharpe gap)
- Alternative-data equity features (OVX/GVZ/GLD/yield-curve all pass correlation screen but 25-feature Optuna retrain still -0.43 Sharpe gap vs 22-feature production)
- BTC dominance / ETH cross-signal gate, cross-asset correlation gate (VIX, SPY-TLT, SPY DD)
- BTC vol-regime parameter switching (best variant +$3,450 but Sharpe drops 0.20)
- Combined exposure cap sweep (cap never binds at current sizing — concurrent peak is 67%)
- B6 trigger sweep (trigger value doesn't matter; addon fraction is the lever)
- Equity holding-period sweep (time_stop never the binding constraint)
- Equity model retraining with new features (without OR with Optuna)

The equity bot's 22-feature LightGBM is at a structural ceiling — multiple independent paths (CPCV PBO 0.588, regularization sweep, XGBoost Optuna, new-features Optuna) confirm material improvement would require multi-week external data infrastructure (news sentiment NLP, options order flow, etc.).

See `memory/project_exhaustive_research_2026_05_11.md` for the full results.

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

Once per day at 00:15 UTC + hourly:
1. Fetch latest BTC daily bars from MT5 (yfinance fallback if <200 bars; entries blocked while on yfinance)
2. Compute 3d MA and 50d MA (tightened 2026-05-11 via walk-forward; OOS lift +$2,003/yr at $100K from the prior 5/75)
3. **In a long position?**
   - Death cross fired (3 < 50) → close at market (cascades to close any active B6 add-on)
   - Otherwise check ATR stop (every 5 min): if low < entry − 1.5×ATR, close (tightened 2026-05-11 from 2.0× — better Sharpe + lower DD)
   - Otherwise check inner kill (every 5 min): if unrealized loss ≥ 4% of position notional, close
   - Otherwise (B6 enabled, every 5 min): if unrealized profit ≥ 1.0 × ATR_at_entry AND no add-on yet AND combined exposure cap allows → submit add-on buy with SL at original entry price (addon = 50% of original size)
   - Otherwise (`lock_main_at_be: true`, every 5 min): when the +1 ATR trigger fires (same as B6), also move the MAIN's SL to entry price. Composes with B6's addon BE.
4. **Flat?**
   - Golden cross active (3 > 50) → enter long at 15% × consensus-mult size with SL at entry − 1.5×ATR
   - Otherwise stay flat

### Forex bot (rule-based, multi-pair)

Once per day at 00:20 UTC + hourly. Same logic as BTC but parametric over 3 pairs (GBPUSD removed 2026-05-05; CHFJPY added 2026-05-08) running in parallel under one scheduler:

| Pair | fast / slow MA | size | ATR stop |
|---|---|---|---|
| GBPJPY.sim | 5 / 20 | 10% | 2× |
| USDJPY.sim | 5 / 20 | 10% | 2× |
| CHFJPY.sim | 10 / 30 | 10% | 3× |

For each pair independently:
1. Fetch daily bars (MT5 with yfinance fallback)
2. **In a position?** Death cross → close (cascades to close any active B6 add-on). ATR stop / inner kill (every 5 min) → close. B6 (every 5 min, opt-in): if unrealized profit ≥ 1.0 × ATR_at_entry AND no addon yet AND combined-exposure check passes → add **7.5%-of-equity** leg (75% of the 10% base size — tuned 2026-05-11) with SL at the pair's original entry.
3. **Flat?** Golden cross → enter long at the per-pair size × consensus-mult with per-pair ATR-stop multiplier. Combined-exposure check before submitting. Pre-close gate also blocks fresh entries within 120 min of Friday 17:00 ET close.

Strategy windows picked via the 4-D `forex_param_sweep` (slow set 2026-04-26) and the `forex_frequency_diagnostic` (fast switch 2026-04-26). Per-pair sizing bumped 5% → 10% on 2026-05-03 (FX_DBL_BTC15 redeploy) — re-validate via `python -m scripts.forex_redeploy_backtest`.

---

## Notifications

Discord webhooks (optional). Set `DISCORD_WEBHOOK_URL` to enable.

All three bots send to the same webhook. Trade titles carry a bot prefix:
- `[Equity]` — LightGBM bot trades on US500
- `[BTC]` — golden-cross BTC trades
- `[FOREX]` — multi-pair forex trades; trade body also includes `Symbol:` line for disambiguation across pairs

Price formatting:
- Equity / BTC: `$1234.56` (2 decimals, dollar prefix — appropriate for indices and BTC)
- Forex: `1.10523` (5 decimals, no dollar — appropriate for FX quote ratios)

Webhook URL is type-only-logged on errors (the secret never appears in stack traces).

---

## Tests

```bash
pytest tests/                       # all 1376 tests
pytest tests/ -k mt5                # filter
pytest tests/strategies/            # BTC + forex runner tests
pytest tests/risk/                  # FTMO compliance + combined exposure tests
pytest tests/test_job_manager*.py   # multi-bot supervisor dispatch tests
pytest tests/test_daily_snapshot.py # daily snapshot + closed-trade rollup tests
```

Coverage spans: data fetcher, feature engine, labels, training, prediction, validation, execution engine, sizing, stops, risk manager, FTMO compliance, **combined exposure (multi-bot incl. forex)**, all broker adapters (Alpaca + MT5 + mocks; **MT5 multi-symbol routing**), live loop (Alpaca + MT5 paths), bar streams, order streams, state persistence, news gate, mode taxonomy, **BTC + forex strategies + runners**, dashboard data (incl. forex panel + Discord forex formatting), **multi-bot job manager + supervisor scripts**, control bus.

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
Bot tried to open a position (or fire a B6 add-on) but combined exposure across all 3 bots would exceed `risk.combined_exposure_cap_pct` (default 75%). The entry / add-on is skipped — this is the multi-bot safety net protecting against correlated drawdowns. Wait until the existing position closes or partially exits, then the new entry can fire. With B6 active across multiple bots, this gate fires more often (by design — see the Risk Management section).

### "BTC inner kill switch fired"
BTC bot's per-position emergency exit fired at -4% loss on the position (independent of FTMO 5% daily). This is the inner-ring safety, designed to catch flash crashes before FTMO floor is hit. Position is closed; bot continues monitoring. If it fires repeatedly, the model may be misjudging entries — review the recent BTC chart and consider pausing.

### "BTC MT5 connection lost — halting"
BTC bot detected MT5 terminal disconnect (60s health check). Bot halts (won't enter new positions). Existing positions are protected by server-side SL. To recover: restore MT5 connection, then clear halt flag manually via SQL (`DELETE FROM state WHERE key = 'mt5_btc:halted'`) or via the dashboard control plane.

### Halt flag set, can't trade
BTC and Forex bots' halts persist across restarts (intentional — operator must explicitly clear). To clear:
```sh
# BTC
sqlite3 data/trading.db "DELETE FROM state WHERE key = 'mt5_btc:halted'"
# Forex
sqlite3 data/trading.db "DELETE FROM state WHERE key = 'mt5_forex:halted'"
```
Then restart the affected bot (or click `Start` for that bot in the dashboard). For the equity bot, use the dashboard's "Resume" button.

### Forex bot crashed
With `python -m scripts.run_forever_forex` (or the dashboard "Start All"), it auto-restarts on crash with the same exponential backoff as the BTC supervisor. Per-pair position state, halt flag, and FTMO baseline persist across restarts.

### Forex `--live` aborts non-interactively
```
ERROR: Funded mode requires interactive confirmation OR FOREX_BOT_LIVE_CONFIRMED=YES
```
Run from interactive terminal and type `YES`, or set `FOREX_BOT_LIVE_CONFIRMED=YES` env var (parallel to `BTC_BOT_LIVE_CONFIRMED` and `SPY_BOT_LIVE_CONFIRMED`).

### Forex bot logs `forex_signal_check_HH:MM` but no entries
Either (a) no golden cross is active on any configured pair, (b) entry blocked by combined-exposure cap (look for `combined exposure ...% would exceed cap` log line), or (c) bot fell back to yfinance bars (entries blocked until MT5 catches up — `forex_trading.log` will show `degraded — yfinance fallback`).

### "No symbol matching pattern *EURUSD.sim*" error at forex bot startup
You're on a funded server with `.sim` symbols still in config. Run preflight (`python -m scripts.preflight`) — the funded-symbol guard will list every offending entry. See the **Demo → Funded symbol migration checklist** above.

### "MissingTickerError: compute_features missing required tickers: ['SPY']"
The equity bot's signal pipeline expects the dict key `SPY`, but when `provider=mt5` the fetcher pulls the primary ticker as `US500.sim` (or whatever `broker.mt5.symbol` is configured to). `_fetch_multi` now aliases the MT5 primary symbol back to `SPY` after a successful fetch — if you see this error, your bot process is running pre-fix code: stop and restart it.

### Dashboard says ORPHAN / "RUNNING (no supervisor)"
Bot process is alive (heartbeat fresh) but no supervisor PID is recorded as running. This happens when (a) the bot was launched in a terminal manually, (b) the supervisor crashed earlier and the bot kept running, or (c) the dashboard was restarted while bots were already running. The bot is operationally fine — only the auto-restart safety net is missing.

To restore full supervisor coverage: dashboard → Stop All → Start All. (You can't simply launch a supervisor on top of running bots — it would spawn duplicate bots.)

### Stop All button "buggy" / dashboard shows bots running after Stop
Was a Windows-specific bug in `_pid_alive` where `os.kill(dead_pid, 0)` raised `SystemError` (instead of the expected `OSError`), crashing the post-kill state cleanup. Fixed by catching `SystemError` too. If you're on a build before the fix, you can manually clear stale supervisor PIDs:
```sh
sqlite3 data/trading.db "UPDATE state SET value='' WHERE key IN ('supervisor_pid','btc_supervisor_pid','forex_supervisor_pid','supervisor_started_at','btc_supervisor_started_at','forex_supervisor_started_at')"
```

### "FTMO drawdown crossed -8% threshold" Discord alert
Daily snapshot job detected equity ≥ 8% below initial balance. The bots keep trading — that's intentional, since auto-flattening at -8% would lock realized losses + halt entries, which is exactly how FTMO Clause 12.2.3(b) terminates accounts. Check the dashboard's drawdown band pill: orange = recoverable, red = day 20+ of the 30-day timer (manual review required).

### "FTMO inactivity" pill turning red on dashboard
No bot has opened a new trade in 25+ days. Clause 12.2.3(a) terminates the account at 30 days. You **cannot** open a fake trade to reset the timer (FTMO detects and penalizes this). Either wait for a genuine signal or accept that the strategy mix isn't producing entries this period.

### Daily snapshot table empty
Either (a) the equity bot hasn't run a full 17:00 ET cycle yet, or (b) MT5 wasn't reachable at snapshot time. Run manually: `python -m scripts.daily_snapshot`. Idempotent — safe to re-run.

---

## Key design decisions

| Decision | Rationale |
|---|---|
| Three bots, not one multi-strategy bot | Cleaner state isolation, independent failure domains, simpler reasoning. All share FTMO account naturally via account-level equity. |
| Full Kelly sizing (was tenth-Kelly) | Tenth-Kelly produced ~0.27% annual — too small for FTMO economics. Full Kelly is mathematically optimal for compounding. Worst-fold backtest DD 4.28% stays under FTMO 5% daily limit. |
| BTC long-only, not long-short | BTC short squeezes are vicious; documented historical losses on shorts during bull runs. Long-only with death-cross exit captures the asymmetric upside without short-side blowups. |
| BTC at 15% size, equity at 30% (full Kelly), forex at 10% per pair × 3 pairs | Combined max exposure 75% after CHFJPY addition 2026-05-08 (was 65% with 2 pairs). FTMO Swing 1:30 forex leverage means ~2.5% margin used at 75% notional. Worst-case backtest year -7.04% (2018 chop, post-regime-gate), still well under FTMO 10%. |
| Forex: 3 pairs (GBPJPY + USDJPY + CHFJPY) | GBPUSD was removed 2026-05-05 after walk-forward analysis showed it produced essentially zero net contribution across 16 years. CHFJPY was added 2026-05-08 — safe-haven cross with near-zero correlation (≤0.04) to GBPJPY/USDJPY, standalone Sharpe 0.58, and +$554 contribution to the 2022 hedge year. The 3-pair config takes the combined exposure stack to exactly 75% (the cap). See `scripts/test_jpy_expansion.py` for analysis. |
| Forex strategy reuses BTC primitives | `golden_cross_signals` and `_atr_pct` from `btc_trend.py` are generic. No separate forex strategy module — DRY win, less surface area. |
| Per-symbol `_resolve_symbol` cache in MT5Adapter | Original adapter was hardcoded single-symbol; multi-pair forex required per-call routing. Cache prevents `mt5.symbols_get` on every order. |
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

- **Real backtest alpha**: 13.0% gross CAGR / 7.8% live across 11 years (FX_DBL_BTC15 + regime-gated equity refresh 2026-05-07). Worst year -7.0% (2018 BTC chop).
- **Asymmetric upside**: BTC bull years (2017, 2020) deliver +41% portfolio returns each. These trigger FTMO scaling cascades.
- **Modest baseline**: in flat-equity / flat-crypto years, expect 5-9% annual. The bull years carry the average.
- **Hedge value**: forex sized 10% per pair earns ~+0.005-0.008%/day positive carry on JPY pairs; in 2022-style correlated equity-crypto drawdowns, forex's positive carry + the regime-gated equity bot together flipped 2022 from -1.85% to **+0.83%** in the latest refresh.

On a $100K FTMO funded account at 80% trader split (FX_DBL_BTC15 config + regime-gated equity, after the 2026-05-08 BTC-swap correction):
- Average year (live, swap-adjusted, no B6): **~$5,600/year** ($10,415 gross, then 60% live multiplier × 80% trader split, minus ~$650 extra BTC swap drag)
- Median year (live, swap-adjusted, no B6): **~$3,000/year**
- **With B6 enabled**: add ~$3,800-6,100/yr at $100K (cap-gate-throttled). Average year becomes ~$9,400-11,700.
- Bull year (2017/2020-style, +41% gross): **~$33K/year** in one year (BTC swap drag is small relative to bull-year capture; B6 trigger frequency rises in bulls so add-on lift is highest then)
- At $200K Challenge (2× the dollar amount): all numbers double linearly
- After multiple FTMO scalings to $400K via FTMO + The5ers to $1M+ multi-firm: **~$50-70K/year** at average pace
- Note: pre-swap-correction projection was ~$6,249/yr; the discovered BTC swap rate (-0.072%/day vs -0.060% modeled) accounts for the ~$650/yr downward revision

**The path to real money:** survive bad years intact, capture bull cycles, let FTMO scaling compound the account over time. The 2026-05-03 redeploy added ~$1,100/yr live income (+23%) by bumping BTC and forex sizing in tandem so positive forex carry offsets the extra BTC swap drag. The 2026-05-07 regime-gate refresh added a further ~$450/yr (+8%) by ensuring saved fold metrics reflect the live engine's crisis-block behaviour. The 2026-05-08 B6 add-on adds another ~$3,800-6,100/yr (+68 to +109%) once enabled and demo-validated.

---

## License

Private repository. All rights reserved.
