# SPY Trading Bot — Design Specification

**Date:** 2026-04-09
**Status:** Approved
**Context:** Fresh rebuild after 6 failed V5.x iterations on the original Tradingbot project. Every design decision below is informed by those failures.

---

## 1. Goal

Build a profitable, single-symbol (SPY/US500) algorithmic trading bot targeting swing trades (2-5 day holds). The bot will use a LightGBM signal model with rule-based execution, validated through purged walk-forward CV, and deployed first on Alpaca (paper), then FTMO (live).

**Realistic target:** Sharpe 0.4-0.7 after costs. Anything higher in backtest is suspect.

---

## 2. Why This Architecture (Evidence)

### Model Type: LightGBM

| Criterion | XGBoost/LightGBM | LSTM/Transformer | RL (RecurrentPPO) |
|---|---|---|---|
| Min viable samples | ~2K-20K | ~50K+ | ~1M+ steps |
| Walk-forward pass rate | 40-60% | 15-30% | <15% |
| Feature importance stability | High | Low | Undefined |
| Overfitting resistance | High | Medium | Low |
| Interpretability | Full (SHAP) | Partial | Near-zero |
| Competition evidence | Dominant | Ensemble only | None |

Sources: Grinsztajn et al. (NeurIPS 2022), Millea meta-analysis (2023, 139 DRL papers), Numerai/Kaggle/QuantConnect leaderboards. Our own V5.x: 0/5 walk-forward every run with RecurrentPPO.

### Trading Frequency: Swing (2-5 day holds)

| Frequency | Cost as % of Move | Walk-Forward Half-Life |
|---|---|---|
| Scalping | 67% of ATR | Months |
| Intraday (15-min) | 10-67% of ATR | 12-24 months |
| **Swing (2-5 day)** | **<5% of ATR** | **3-5 years** |

V5.x had 55bps gross edge but trained at 30bps cost (3x Alpaca reality). At 10bps real cost, that edge would have netted +45%. The edge was real — cost and model type killed it.

### Architecture: Hybrid (ML signal + rule-based execution)

Industry standard at systematic funds (AHL, Two Sigma, Winton). No published evidence that RL execution beats fixed rules at retail scale. XGBoost signal + RL execution adds 3-7bps at best and reintroduces instability.

---

## 3. Data Pipeline

### Historical Data (Training)

- **Source:** yfinance (free)
- **Instrument:** SPY
- **Timeframe:** Daily bars, 20+ years (2006-2026)
- **Cross-asset:** VIX, TLT, HYG, DXY (all from yfinance)
- **Why not 15-min for history:** yfinance only provides ~60 days of intraday. 20 years of daily bars covers all major regimes (2008 crash, 2020 COVID, 2022 bear, bull runs). Our signal predicts at daily horizon anyway.

### Live Data (Trading)

- **Source:** Alpaca API (free tier)
- **Timeframe:** 15-min bars, aggregated to daily features in real-time
- **Cross-asset:** Same tickers via Alpaca
- **Storage:** SQLite with WAL mode (battle-tested pattern from V5.x)

### Why Hybrid Approach

Train on daily features over 20 years. For live trading, compute the same daily features from 15-min bars in real-time (running ATR, running VWAP). This gives fresher signals than waiting for daily close, while training has 20 years of regime coverage.

---

## 4. Feature Set — 15 Features

Every feature backed by multi-study replication or proven stable in V5.x (importance > 0).

### Daily Features (from 20yr history)

| # | Feature | Category | Evidence |
|---|---|---|---|
| 1 | `vix_level` | Volatility regime | Strongest documented predictor |
| 2 | `vix_term_structure` | Volatility regime | VIX9D/VIX/VIX3M ratio — regime classifier |
| 3 | `rv_iv_spread` | Volatility regime | Realized vol vs implied vol — mean reversion predictor |
| 4 | `atr_norm` | Volatility | V5.x importance +0.278 (critical) |
| 5 | `spy_tlt_corr_20d` | Cross-asset | Correlation breaks predict regime shifts |
| 6 | `hyg_lqd_spread` | Cross-asset | Credit stress signal |
| 7 | `dxy_momentum_5d` | Cross-asset | Dollar strength impacts SPY |
| 8 | `volume_change` | Volume | V5.x importance +0.094 |
| 9 | `gap_pct` | Price action | V5.x importance +0.088 |
| 10 | `sma_20_ratio` | Trend | V5.x importance +0.072 |
| 11 | `rsi_14` | Mean reversion | Standard, interpretable |
| 12 | `macd_signal` | Momentum | V5.x importance +0.085 |

### Intraday Features (Alpaca 15-min, aggregated daily for live)

**Note:** These 3 features are NOT available in the 20-year training data (yfinance has no historical intraday). The model is trained and validated on the 12 daily features only. Intraday features are a V2 enhancement — added to the live model only after the base 12-feature model passes the promotion gate, and only if they demonstrably improve signal quality on the 2-year Alpaca backtest.

| # | Feature | Evidence |
|---|---|---|
| 13 | `vwap_deviation` | Documented intraday mean reversion signal |
| 14 | `session_volume_profile` | Volume concentration relative to price |
| 15 | `overnight_return` | Gap between close and next open — predictive |

### Deliberately Excluded

- `close_pct_change` — HARMFUL in V5.x (-0.125)
- `vol_profile`, `rel_volume_tod`, `time_of_day`, `bollinger_pct`, `bar_range` — all harmful in V5.x
- Sentiment as model input — replaced by risk gate (see Section 7)

---

## 5. Model Training & Validation

### Purged Walk-Forward CV

```
Fold 1: Train 2006-2012 -> Test 2013
Fold 2: Train 2006-2014 -> Test 2015
Fold 3: Train 2006-2016 -> Test 2017
Fold 4: Train 2006-2018 -> Test 2019
Fold 5: Train 2006-2020 -> Test 2021
Fold 6: Train 2006-2022 -> Test 2023
Fold 7: Train 2006-2024 -> Test 2025
```

- Expanding window — each fold sees more history
- 5 trading day embargo between train/test (no leakage)
- Target variable: next 1-2 day SPY direction

### Promotion Gate — ALL Must Pass

| Metric | Requirement | Rationale |
|---|---|---|
| Walk-forward folds profitable | >= 5 of 7 | Generalization across regimes |
| Net Sharpe (after 10bps cost) | >= 0.4 | Below this isn't worth trading |
| Max drawdown | <= 15% | FTMO kill switch is 10%, need margin |
| Win rate x payoff ratio | > 1.0 | Mathematically positive edge |
| SHAP stability | No feature flips sign across >1 fold | Catches noise-fitting |
| Profit factor | >= 1.2 | Gross profit / gross loss |

### Failure Protocol

If gate fails: diagnose WHY, fix root cause, rerun. No V5.x-style "try 6 variants and hope."

### Hyperparameter Tuning

- Optuna with cross-validated walk-forward Sharpe as objective
- Key params: `num_leaves`, `learning_rate`, `min_child_samples`, `reg_alpha`, `reg_lambda`
- Tuned once on initial data, then frozen
- No weekly re-optimization

### Live Retraining

- Weekly retrain on expanding window (Sunday before market open)
- If walk-forward degrades below gate thresholds -> auto-halt trading, Discord alert

---

## 6. Execution Engine — Pure Rule-Based

### Entry Logic

```
Signal score from LightGBM: -1.0 to +1.0

LONG  -> signal > +0.3
SHORT -> signal < -0.3
FLAT  -> signal between -0.3 and +0.3

Entry filters (ALL must pass):
  - No economic event within 4 hours
  - Circuit breaker not active
  - Cooldown (8 bars / 120 min) since last trade
  - Daily loss limit not hit
```

### Exit Logic

| Exit Type | Rule |
|---|---|
| Signal reversal | Signal crosses 0 in opposite direction |
| Stop loss | 1.5x ATR below entry |
| Take profit | 3x ATR above entry (2:1 R:R minimum) |
| Trailing stop | Activates at 2x ATR profit, trails at 1x ATR |
| Time stop | Close after 5 trading days if nothing else triggers |
| Risk gate | Economic event approaching -> tighten stop to 0.5x ATR |

### Position Sizing

```
Kelly fraction: f* = (W x R - (1-W)) / R
Conservative: f*/4 (quarter Kelly)

Hard caps:
  - Max 2% account risk per trade (FTMO-safe)
  - Max 1 position at a time
  - Challenge mode: 3% risk per trade
  - Funded mode: 1.5% risk per trade
```

---

## 7. News & Event Risk Gate

**Not a model input. A hard execution filter.**

| Component | Implementation |
|---|---|
| Economic calendar | Pull scheduled high-impact events (FOMC, CPI, NFP, PCE, GDP) — known weeks in advance |
| Pre-event filter | High-impact event within 4 hours -> don't open new positions, optionally tighten stops |
| Breaking news alert | Keyword scan on Alpaca free news feed ("tariff", "war", "emergency", "default", "downgrade") -> trigger circuit breaker |
| No model input | None of this feeds into LightGBM |

VIX features in the model already capture volatility regime. The news gate is belt-and-suspenders for scheduled events and black swans.

---

## 8. Risk Management

Reused from V5.x (battle-tested), tuned for FTMO:

| Rule | Funded Mode | Challenge Mode | FTMO Limit |
|---|---|---|---|
| Per-trade risk | 1.5% | 3% | N/A |
| Daily loss limit | 3% | 4% | 5% |
| Kill switch | 6% | 8% | 10% |
| Circuit breaker | 3 stop-losses in 60 min -> halt 2 hours | Same | N/A |
| Cooldown | 8 bars / 120 min between trades | Same | N/A |
| Max positions | 1 | 1 | N/A |

All our limits are stricter than FTMO requirements — by design.

---

## 9. FTMO Integration

### Account Type: Swing

- Holding over weekends: allowed
- Holding over news: allowed (our gate is a choice, not requirement)
- Leverage: up to 1:30 on indices
- Instrument: US500 (S&P 500 CFD) instead of SPY ETF

### Two Execution Targets

| Stage | Broker | Purpose |
|---|---|---|
| Paper trading | Alpaca | Validation, free, API we know |
| FTMO live | MT5 | Challenge and funded trading |

MT5 adapter built as a stub initially, activated only after paper trading proves profitable.

### Config Profiles

```yaml
# ftmo_profiles.yaml
challenge:
  risk_per_trade: 0.03
  daily_loss_limit: 0.04
  kill_switch: 0.08
  profit_target: 0.10
  time_limit_days: 30

funded:
  risk_per_trade: 0.015
  daily_loss_limit: 0.03
  kill_switch: 0.06
  profit_target: null
  time_limit_days: null
```

---

## 10. Infrastructure

### Project Structure

```
SPY-TradingBot/
├── src/
│   ├── data/
│   │   ├── fetcher.py          # yfinance historical + Alpaca live bars
│   │   ├── features.py         # 15 features, all computed here
│   │   ├── calendar.py         # Economic event calendar + risk gate
│   │   └── database.py         # SQLite WAL
│   ├── model/
│   │   ├── train.py            # LightGBM training + purged walk-forward
│   │   ├── predict.py          # Signal generation (-1 to +1)
│   │   ├── validate.py         # Promotion gate checks
│   │   └── shap_audit.py       # Feature stability across folds
│   ├── execution/
│   │   ├── engine.py           # Entry/exit rules, cooldown, filters
│   │   ├── sizing.py           # Quarter-Kelly + FTMO caps
│   │   └── stops.py            # ATR stops, trailing, time stop
│   ├── risk/
│   │   ├── risk_manager.py     # Daily loss, circuit breaker, kill switch
│   │   └── news_gate.py        # Scheduled events + breaking keyword filter
│   ├── broker/
│   │   ├── alpaca.py           # Paper trading + news API
│   │   └── mt5.py              # FTMO live execution (stub)
│   ├── notifications.py        # Discord alerts
│   ├── monitoring.py           # Health checks
│   └── runtime_state.py        # Crash recovery
├── tests/                      # One test file per module
├── models/                     # Saved LightGBM + promotion certificates
├── data/                       # SQLite DB, cached historical data
├── logs/
├── config/
│   ├── settings.yaml           # All constants in one place
│   └── ftmo_profiles.yaml      # Challenge vs funded risk profiles
├── docs/
└── dashboard/                  # React UI (reuse from V5.x)
```

### Deployment Pipeline

```
Development
  -> Backtest passes promotion gate
    -> Paper trade on Alpaca (minimum 30 days)
      -> Paper profitable + stable
        -> FTMO Challenge on MT5 (30 days)
          -> Challenge passed
            -> FTMO Funded account
```

Each stage has its own promotion gate. No skipping stages.

---

## 11. Reusable Components from V5.x

These are battle-tested and will be adapted (not copied blindly):

- Database pattern (SQLite WAL)
- Risk manager logic (daily limits, circuit breaker, kill switch)
- Position sizing (Kelly criterion)
- Discord notifications
- Crash recovery state persistence
- Dashboard (React+Vite)
- Test patterns

---

## 12. What We Will NOT Do

Lessons from V5.x — these are banned:

- No complex reward functions (sortino, conviction, peak-capture, trade_quality)
- No end-to-end RL for signal generation
- No multi-symbol until SPY is profitable
- No feature engineering without SHAP validation
- No training at unrealistic transaction costs
- No deploying models that fail walk-forward
- No weekly hyperparameter re-tuning
- No Ollama/LLM sentiment as model input
- No adding features without evidence they help OOS
