# Phase 2: Model Training & Validation — Design Specification

**Date:** 2026-04-10
**Status:** Approved
**Depends on:** Phase 1 (config, data pipeline, features, labels) — complete

---

## 1. Goal

Train a LightGBM classifier to predict SPY direction (UP/FLAT/DOWN) from the 12 daily features built in Phase 1. Validate via purged walk-forward CV. Gate deployment behind hard promotion criteria. Every design decision is informed by V5.x failures (0/5 walk-forward with RecurrentPPO).

---

## 2. Signal Design

**3-class LightGBM classifier:** UP / FLAT / DOWN

**Signal score:** `P(UP) - P(DOWN)`, ranging from -1.0 to +1.0

Why 3-class over binary:
- Keeps all training data (~30-40% of rows are FLAT — dropping them wastes samples)
- FLAT class teaches the model "I don't know" — this maps directly to the ±0.3 execution dead zone
- Signal score is continuous and naturally interpretable: strong positive = high UP confidence, near zero = uncertain

**Label source:** `generate_labels()` from Phase 1 with `lookahead=4` (next 4 trading days) and `flat_zone_bps=10` (±10bps threshold).

**Label encoding for LightGBM:** UP=2, FLAT=1, DOWN=0 (ordinal encoding, `num_class=3`).

---

## 3. Purged Walk-Forward CV

### Fold Structure

7 expanding-window folds. Training window grows with each fold to capture more market regimes. Test period is always 1 full calendar year.

```
Fold 1: Train 2006-2012 → [5-day embargo] → Test 2013
Fold 2: Train 2006-2014 → [5-day embargo] → Test 2015
Fold 3: Train 2006-2016 → [5-day embargo] → Test 2017
Fold 4: Train 2006-2018 → [5-day embargo] → Test 2019
Fold 5: Train 2006-2020 → [5-day embargo] → Test 2021
Fold 6: Train 2006-2022 → [5-day embargo] → Test 2023
Fold 7: Train 2006-2024 → [5-day embargo] → Test 2025
```

### Embargo (Purging)

5 trading days removed between the end of training and start of test. This prevents label leakage — since labels look 4 bars ahead, the last 4 training labels overlap with the test period. The 5-day embargo is conservative (4 + 1 buffer).

### Implementation

Each fold:
1. Split data by date into train/test with embargo gap
2. Drop rows with NaN features or labels (warmup period for indicators)
3. Train LightGBM on train set
4. Predict on test set → signal scores
5. Run minimal backtest on test period signals
6. Compute SHAP values on test set
7. Store: model, predictions, backtest metrics, SHAP values

---

## 4. Minimal Backtester

Not a full execution engine — just enough to evaluate signal quality per fold. The real execution engine (Phase 3) will have ATR stops, trailing stops, Kelly sizing, etc. This backtester answers one question: "Does the signal have edge after costs?"

### Rules

- **Entry LONG:** signal > +0.3
- **Entry SHORT:** signal < -0.3
- **No position:** signal between -0.3 and +0.3
- **Exit:** signal crosses the opposite threshold OR position held for 5 bars (time stop)
- **Position size:** 100% of equity (no sizing — we're measuring signal quality, not risk management)
- **Transaction cost:** 10bps per round trip (5bps entry + 5bps exit)
- **Max 1 position at a time**

### Metrics Computed

Per fold:
- Net return (after costs)
- Sharpe ratio (annualized, using daily returns)
- Max drawdown
- Win rate
- Average win / average loss (payoff ratio)
- Profit factor (gross profit / gross loss)
- Number of trades

Aggregate:
- Folds profitable (count)
- Median Sharpe across folds
- Worst-fold max drawdown

---

## 5. Hyperparameter Tuning

### Method

Optuna with TPE sampler. Objective: median walk-forward Sharpe across all 7 folds (not single-fold Sharpe — that overfits to one regime).

### Search Space

| Parameter | Range | Type |
|---|---|---|
| `num_leaves` | 15-63 | int |
| `learning_rate` | 0.01-0.3 | log-uniform |
| `min_child_samples` | 20-200 | int |
| `n_estimators` | 100-1000 | int |
| `reg_alpha` | 1e-3 - 10 | log-uniform |
| `reg_lambda` | 1e-3 - 10 | log-uniform |
| `subsample` | 0.6-1.0 | float |
| `colsample_bytree` | 0.6-1.0 | float |

### Fixed Parameters

```python
{
    "objective": "multiclass",
    "num_class": 3,
    "metric": "multi_logloss",
    "verbosity": -1,
    "seed": 42,
    "n_jobs": -1,
}
```

### Protocol

- 100 Optuna trials
- Best params frozen after tuning — no re-tuning per fold or per week
- Tuning runs the full 7-fold walk-forward for each trial (expensive but correct)

---

## 6. SHAP Stability Audit

### Purpose

Detect noise-fitting. If a feature's SHAP contribution flips sign across folds, the model is fitting noise in that feature, not a stable pattern.

### Implementation

Per fold:
1. Compute SHAP values on the test set using `shap.TreeExplainer`
2. Record mean SHAP value per feature (signed — positive means "pushes toward UP")

Across folds:
1. For each feature, check if the sign of mean SHAP is consistent
2. **Flag:** any feature that flips sign in >1 fold out of 7
3. **Report:** feature importance ranking (mean |SHAP|) averaged across folds

### Output

A stability report dict:
```python
{
    "feature_name": {
        "mean_importance": float,      # mean |SHAP| across folds
        "sign_flips": int,             # how many folds disagree on sign
        "stable": bool,                # True if sign_flips <= 1
        "per_fold_shap": [float, ...]  # signed mean SHAP per fold
    }
}
```

### Action on Failure

If any feature is unstable (sign_flips > 1), the promotion gate fails. The fix is to investigate that feature — likely remove it and retrain. Do NOT add more features to compensate.

---

## 7. Promotion Gate

All criteria must pass. If any fails, the model does not proceed to paper trading.

| Metric | Requirement | How Measured |
|---|---|---|
| Walk-forward folds profitable | >= 5 of 7 | Net return > 0 after 10bps costs |
| Net Sharpe (after costs) | >= 0.4 | Median across 7 folds |
| Max drawdown | <= 15% | Worst single fold |
| Win rate x payoff ratio | > 1.0 | Aggregate across all folds |
| Profit factor | >= 1.2 | Aggregate gross profit / gross loss |
| SHAP stability | No feature flips sign in >1 fold | SHAP audit report |

### Failure Protocol

1. Log which criteria failed and by how much
2. Diagnose root cause (don't guess — look at per-fold metrics, SHAP report)
3. Fix root cause (e.g., remove unstable feature, adjust label threshold)
4. Rerun full pipeline
5. No V5.x-style "try 6 variants and hope"

---

## 8. File Structure

```
src/model/
    __init__.py
    train.py          # LightGBM training + purged walk-forward CV + Optuna tuning
    predict.py        # Signal generation: model → P(UP) - P(DOWN) score
    validate.py       # Promotion gate — checks all 6 criteria
    shap_audit.py     # SHAP stability analysis across folds
    backtest.py       # Minimal backtester for walk-forward evaluation
tests/
    test_train.py     # Walk-forward splits, embargo, model training
    test_predict.py   # Signal score computation, edge cases
    test_validate.py  # Gate pass/fail logic
    test_shap_audit.py # Stability detection
    test_backtest.py  # Entry/exit logic, cost application, metric computation
models/              # Created at runtime
    fold_1.lgb        # Saved model per fold
    ...
    fold_7.lgb
    best_params.json  # Frozen Optuna results
    promotion.json    # Gate results — pass/fail + all metrics
    shap_report.json  # Feature stability report
```

---

## 9. Interface with Phase 1

### Inputs consumed

- `compute_features(bars)` → DataFrame with 12 feature columns
- `generate_labels(spy_bars)` → Series of UP/FLAT/DOWN
- `Database.get_bars(ticker)` → raw bar data for all tickers

### Outputs produced

- Trained LightGBM models (one per fold, saved to `models/`)
- Signal predictions per test-period row
- Promotion gate results (pass/fail + metrics)
- SHAP stability report

### Interface to Phase 3 (Execution Engine)

`predict.py` exposes:
```python
def predict_signal(features: pd.Series) -> float:
    """Given a single row of 12 features, return signal score in [-1, +1]."""
```

Phase 3 calls this with today's features and applies execution rules (ATR stops, Kelly sizing, etc.) to the score.

---

## 10. What This Phase Does NOT Include

- Full execution engine (ATR stops, trailing stops, Kelly sizing) — Phase 3
- Live data integration (Alpaca 15-min bars) — Phase 3
- Risk management (circuit breaker, kill switch, daily limits) — Phase 4
- News/event gate — Phase 4
- Dashboard/notifications — Phase 5
- Weekly retraining pipeline — Phase 5
