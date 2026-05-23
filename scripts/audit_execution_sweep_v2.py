"""Sidecar-bracketed execution-knob sweep — 2026-05-22 Section 2.

The first sweep (``scripts/audit_execution_sweep.py``) bracketed knobs
around stale YAML defaults (signal_threshold=0.30, time_stop_bars=104,
cooldown_bars=8) and unsurprisingly found nothing — the live engine has
been reading Optuna-tuned sidecars since the full-Kelly retrain.

This v2 sweep brackets every knob around the actual production sidecar
values from ``models_gspc_full_kelly/production_execution.json`` +
``production_signal_threshold.json``:

  * signal_threshold        center 0.0794
  * atr_stop_loss_mult      center 2.626
  * atr_take_profit_mult    center 2.301
  * trailing_stop_pct       center 0.0302
  * partial_profit_threshold center 0.0821
  * partial_profit_pct      center 0.234
  * time_stop_bars (daily)  center 8 (208 live / 26)
  * cooldown_bars (daily)   center 1

Hypothesis: the April-25 Optuna run did NOT include the regime gate
(that was fixed 2026-05-07). The current sidecar values may compensate
for the missing gate and now sit at a stale local optimum. With the
gate active, there may be headroom on individual knobs.

Output appended to ``docs/audit/2026_05_22_execution_sweep.md`` as
Section 2.

Run: ``python -m scripts.audit_execution_sweep_v2``
"""
from __future__ import annotations

import copy
import json
import logging
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.config import load_config
from src.model.train import walk_forward_splits

# Reuse machinery from the v1 sweep.
from scripts.audit_execution_sweep import (
    BASELINE_MEDIAN_SHARPE,
    BASELINE_WORST_DD,
    INITIAL_EQUITY,
    LIVE_DEGRADATION,
    MIN_LIFT_LIVE_USD,
    PRODUCTION_DIR,
    REPORT_PATH,
    TRADER_SPLIT,
    _build_regime_series,
    _load_inputs,
    _production_backtest_config,
    _run_one,
)

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
)
logger = logging.getLogger(__name__)
logging.getLogger("src.features.regime").setLevel(logging.ERROR)


# All knobs sit under execution.* in the daily-cadence cloned config.
# signal_threshold is the one knob under model.*.
KNOB_GRIDS: dict[str, list[float | int]] = {
    "signal_threshold":         [0.04, 0.06, 0.08, 0.10, 0.12, 0.15, 0.20],
    "atr_stop_loss_mult":       [1.8, 2.2, 2.6, 3.0, 3.4],
    "atr_take_profit_mult":     [1.5, 1.8, 2.3, 2.8, 3.3],
    "trailing_stop_pct":        [0.015, 0.022, 0.030, 0.040, 0.050],
    "partial_profit_threshold": [0.04, 0.06, 0.08, 0.10, 0.12],
    "partial_profit_pct":       [0.10, 0.20, 0.23, 0.35, 0.50],
    "time_stop_bars":           [4, 6, 8, 10, 12, 16],
    "cooldown_bars":            [0, 1, 2, 3, 5],
}

# Where the knob lives in the config dict.
KNOB_PATH: dict[str, tuple[str, str, type]] = {
    "signal_threshold":         ("model",     "signal_threshold",         float),
    "atr_stop_loss_mult":       ("execution", "atr_stop_loss_mult",       float),
    "atr_take_profit_mult":     ("execution", "atr_take_profit_mult",     float),
    "trailing_stop_pct":        ("execution", "trailing_stop_pct",        float),
    "partial_profit_threshold": ("execution", "partial_profit_threshold", float),
    "partial_profit_pct":       ("execution", "partial_profit_pct",       float),
    "time_stop_bars":           ("execution", "time_stop_bars",           int),
    "cooldown_bars":            ("execution", "cooldown_bars",            int),
}


def _apply_knob_v2(cfg: dict, knob: str, value) -> dict:
    section, key, caster = KNOB_PATH[knob]
    out = copy.deepcopy(cfg)
    out.setdefault(section, {})[key] = caster(value)
    return out


def _assess(*, summary: dict, baseline: dict) -> tuple[float, str]:
    """Compare sweep row vs the actual sidecar-replay baseline.

    The v1 sweep used BASELINE_MEDIAN_SHARPE / BASELINE_WORST_DD constants
    pinned to the OLD pre-regime-gate fold_metrics.json. After the
    2026-05-07 regime-gate paperwork fix the sidecar baseline shifted to
    Sharpe 0.66 (same) / DD 4.07% (vs old 3.83%). Comparing the swept row
    to a stale constant produces false "risk regression" verdicts when
    the swept row is actually better than the live baseline. Anchor the
    comparison to the actual sidecar replay instead.
    """
    delta = summary["income_live"] - baseline["income_live"]
    # No regression vs the sidecar baseline (small tolerance for rounding).
    sharpe_ok = summary["median_sharpe"] >= baseline["median_sharpe"] - 1e-3
    dd_ok = summary["worst_dd"] <= baseline["worst_dd"] + 1e-4
    gate_ok = summary["gate_passed"]
    big_lift = delta >= MIN_LIFT_LIVE_USD

    if big_lift and sharpe_ok and dd_ok and gate_ok:
        return delta, "real win"
    if big_lift and gate_ok and not (sharpe_ok and dd_ok):
        return delta, "lift but risk regression"
    if big_lift and not gate_ok:
        return delta, "lift but gate fail"
    if delta >= 100.0:
        return delta, "marginal / noise"
    if delta <= -MIN_LIFT_LIVE_USD:
        return delta, "regression"
    return delta, "neutral / noise"


def _format_table(
    knob: str,
    rows: list[dict],
    baseline: dict,
    production_value,
) -> str:
    lines: list[str] = []
    lines.append(f"### {knob} sweep (sidecar value: `{production_value}`)\n")
    lines.append(
        "| Value | Live income / yr | Δ vs prod | Median Sharpe | Worst DD | "
        "Profitable folds | Trades | Gate | Verdict |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|")
    valid_rows = [r for r in rows if r["summary"]["gate_passed"]]
    best_row = (
        max(valid_rows, key=lambda r: r["summary"]["income_live"])
        if valid_rows else None
    )
    for r in rows:
        s = r["summary"]
        delta = s["income_live"] - baseline["income_live"]
        gate_str = "PASS" if s["gate_passed"] else "FAIL"
        marker = " *" if best_row is r else ""
        lines.append(
            f"| `{r['value']}`{marker} | ${s['income_live']:>8,.0f} | "
            f"{delta:+,.0f} | {s['median_sharpe']:+.2f} | "
            f"{s['worst_dd']*100:.2f}% | {s['profitable_folds']}/{s['num_folds']} | "
            f"{s['num_trades']} | {gate_str} | {r['verdict']} |"
        )
    if best_row is not None:
        s = best_row["summary"]
        delta = s["income_live"] - baseline["income_live"]
        sharpe_ok = s["median_sharpe"] >= baseline["median_sharpe"] - 1e-3
        dd_ok = s["worst_dd"] <= baseline["worst_dd"] + 1e-4
        lines.append("")
        if delta >= MIN_LIFT_LIVE_USD and sharpe_ok and dd_ok:
            lines.append(
                f"Best-gate-pass row `{best_row['value']}` is a **real win** "
                f"({delta:+,.0f} live, Sharpe {s['median_sharpe']:.2f}, "
                f"DD {s['worst_dd']*100:.2f}%, gate PASS)."
            )
        else:
            lines.append(
                f"Best-gate-pass row `{best_row['value']}` improves income by "
                f"{delta:+,.0f}/yr but **not a clean shippable win** "
                f"(needs lift>=${MIN_LIFT_LIVE_USD:,.0f}/yr, Sharpe>="
                f"{baseline['median_sharpe']:.2f}, DD<={baseline['worst_dd']*100:.2f}%)."
            )
    else:
        lines.append("")
        lines.append(
            "No row passed the promotion gate — knob value is dominated by baseline."
        )
    return "\n".join(lines)


def main() -> None:
    overall_t0 = time.time()
    config = load_config()
    production_bt_cfg = _production_backtest_config(config)

    kelly_path = PRODUCTION_DIR / "production_sizing_stats.json"
    with open(kelly_path) as f:
        kelly_stats = json.load(f)

    shap_path = PRODUCTION_DIR / "shap_report.json"
    with open(shap_path) as f:
        shap_report = json.load(f)

    logger.info("Loading data and computing features...")
    features_df, labels, ohlc_df, atr = _load_inputs(config)

    logger.info("Building per-bar regime series (VIX + SMA200)...")
    regime_series_full = _build_regime_series(ohlc_df)

    stride = int(config.get("model", {}).get("walk_forward_stride", 1))
    folds = walk_forward_splits(features_df, labels, stride=stride)
    logger.info(f"Built {len(folds)} walk-forward folds (stride={stride}).")

    feature_cols = [c for c in features_df.columns if c != "timestamp"]
    ts = pd.to_datetime(features_df["timestamp"])
    valid_labels = labels.notna()

    boosters: list[lgb.Booster] = []
    for i in range(len(folds)):
        boosters.append(lgb.Booster(model_file=str(PRODUCTION_DIR / f"fold_{i+1}.lgb")))
    logger.info(f"Loaded {len(boosters)} per-fold boosters.")

    logger.info("Running baseline (sidecars-applied) replay...")
    baseline_summary = _run_one(
        cfg=production_bt_cfg,
        folds=folds,
        features_df=features_df,
        ohlc_df=ohlc_df,
        atr=atr,
        regime_series_full=regime_series_full,
        boosters=boosters,
        feature_cols=feature_cols,
        ts=ts,
        valid_labels=valid_labels,
        kelly_stats=kelly_stats,
        shap_report=shap_report,
    )
    logger.info(
        "Baseline: live_income=$%.0f median_sharpe=%.2f worst_dd=%.2f%% "
        "profitable=%d/%d gate=%s trades=%d",
        baseline_summary["income_live"],
        baseline_summary["median_sharpe"],
        baseline_summary["worst_dd"] * 100,
        baseline_summary["profitable_folds"],
        baseline_summary["num_folds"],
        "PASS" if baseline_summary["gate_passed"] else "FAIL",
        baseline_summary["num_trades"],
    )

    # Sidecar effective values, after daily conversion.
    sidecar_values: dict[str, float | int] = {
        "signal_threshold":         production_bt_cfg["model"]["signal_threshold"],
        "atr_stop_loss_mult":       production_bt_cfg["execution"]["atr_stop_loss_mult"],
        "atr_take_profit_mult":     production_bt_cfg["execution"]["atr_take_profit_mult"],
        "trailing_stop_pct":        production_bt_cfg["execution"]["trailing_stop_pct"],
        "partial_profit_threshold": production_bt_cfg["execution"]["partial_profit_threshold"],
        "partial_profit_pct":       production_bt_cfg["execution"]["partial_profit_pct"],
        "time_stop_bars":           production_bt_cfg["execution"]["time_stop_bars"],
        "cooldown_bars":            production_bt_cfg["execution"]["cooldown_bars"],
    }
    logger.info("Sidecar-effective values (after daily conversion):")
    for k, v in sidecar_values.items():
        logger.info(f"   {k} = {v}")

    sweep_results: dict[str, list[dict]] = {}
    for knob, grid in KNOB_GRIDS.items():
        logger.info(f"--- Sweeping {knob}: {grid} ---")
        rows: list[dict] = []
        for v in grid:
            cfg_v = _apply_knob_v2(production_bt_cfg, knob, v)
            t0 = time.time()
            summary = _run_one(
                cfg=cfg_v,
                folds=folds,
                features_df=features_df,
                ohlc_df=ohlc_df,
                atr=atr,
                regime_series_full=regime_series_full,
                boosters=boosters,
                feature_cols=feature_cols,
                ts=ts,
                valid_labels=valid_labels,
                kelly_stats=kelly_stats,
                shap_report=shap_report,
            )
            delta, verdict = _assess(summary=summary, baseline=baseline_summary)
            rows.append({"value": v, "summary": summary, "delta_income": delta, "verdict": verdict})
            logger.info(
                "   %s=%s  live=$%.0f  d=%+.0f  Sharpe=%+.2f  DD=%.2f%%  "
                "profit=%d/%d  trades=%d  gate=%s  -> %s  (%.1fs)",
                knob, str(v),
                summary["income_live"], delta,
                summary["median_sharpe"], summary["worst_dd"] * 100,
                summary["profitable_folds"], summary["num_folds"],
                summary["num_trades"],
                "PASS" if summary["gate_passed"] else "FAIL",
                verdict, time.time() - t0,
            )
        sweep_results[knob] = rows

    # ----------------------------------------------------------------------
    # Real wins
    # ----------------------------------------------------------------------
    real_wins: list[tuple[str, object, float, dict]] = []
    marginal_wins: list[tuple[str, object, float, dict]] = []  # gate-pass, lift>=$100
    for knob, rows in sweep_results.items():
        # Skip rows at the sidecar value itself (delta = 0 noise).
        sidecar_v = sidecar_values[knob]
        for r in rows:
            if isinstance(sidecar_v, (int, float)) and abs(float(r["value"]) - float(sidecar_v)) < 1e-6:
                continue  # the sidecar-itself row is the baseline; skip it
            s = r["summary"]
            delta = r["delta_income"]
            sharpe_ok = s["median_sharpe"] >= baseline_summary["median_sharpe"] - 1e-3
            dd_ok = s["worst_dd"] <= baseline_summary["worst_dd"] + 1e-4
            if (
                delta >= MIN_LIFT_LIVE_USD
                and sharpe_ok
                and dd_ok
                and s["gate_passed"]
            ):
                real_wins.append((knob, r["value"], delta, s))
            elif s["gate_passed"] and delta >= 100.0:
                marginal_wins.append((knob, r["value"], delta, s))

    # ----------------------------------------------------------------------
    # Append Section 2 to the existing markdown report
    # ----------------------------------------------------------------------
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    existing = REPORT_PATH.read_text(encoding="utf-8") if REPORT_PATH.exists() else ""
    # Make idempotent: strip any prior Section 2 so re-runs replace it cleanly.
    sec2_marker = "\n\n---\n\n## Section 2"
    idx = existing.find(sec2_marker)
    if idx >= 0:
        existing = existing[:idx].rstrip() + "\n"

    sec2: list[str] = []
    sec2.append("\n\n---\n\n## Section 2 — Sidecar-bracketed sweep\n")
    sec2.append(
        "The Section 1 sweep above bracketed the YAML defaults "
        "(`signal_threshold=0.30`, `time_stop_bars=104` live / `8` daily, "
        "`cooldown_bars=8` live / `1` daily) and found nothing. That's expected — "
        "the live engine has been reading Optuna-tuned sidecars since the "
        "full-Kelly retrain (April 25, **before** the 2026-05-07 regime-gate "
        "paperwork fix). Section 2 brackets the actual sidecar values to test "
        "whether the April-25 optimum is now stale post-regime-gate.\n"
    )
    sec2.append("### Sidecar-effective baseline (same baseline as Section 1)\n")
    bs = baseline_summary
    sec2.append(
        f"| Knob | YAML default | Sidecar override | Sidecar effective (daily walk-forward) |\n"
        f"|---|---|---|---|\n"
        f"| `signal_threshold` | `0.30` | `0.07941` | `{sidecar_values['signal_threshold']:.4f}` |\n"
        f"| `atr_stop_loss_mult` | `1.5` | `2.62638` | `{sidecar_values['atr_stop_loss_mult']:.3f}` |\n"
        f"| `atr_take_profit_mult` | `3.0` | `2.30063` | `{sidecar_values['atr_take_profit_mult']:.3f}` |\n"
        f"| `trailing_stop_pct` | `0.015` | `0.03019` | `{sidecar_values['trailing_stop_pct']:.4f}` |\n"
        f"| `partial_profit_threshold` | `0.04` | `0.08208` | `{sidecar_values['partial_profit_threshold']:.4f}` |\n"
        f"| `partial_profit_pct` | `0.50` | `0.23402` | `{sidecar_values['partial_profit_pct']:.4f}` |\n"
        f"| `time_stop_bars` | `4` (daily) | `208` live / `8` daily | `{sidecar_values['time_stop_bars']}` |\n"
        f"| `cooldown_bars` | `1` (daily) | none (`8` live in YAML) | `{sidecar_values['cooldown_bars']}` |\n"
        "\n"
        f"Baseline: **${bs['income_live']:,.0f}/yr** live at $200K, "
        f"Sharpe {bs['median_sharpe']:.2f}, "
        f"DD {bs['worst_dd']*100:.2f}%, "
        f"{bs['profitable_folds']}/{bs['num_folds']} folds profitable, "
        f"gate **{'PASS' if bs['gate_passed'] else 'FAIL'}**.\n"
    )
    sec2.append("### Sweeps\n")
    sec2.append("Star (`*`) marks the best gate-passing row per knob.\n")
    for knob in KNOB_GRIDS:
        rows = sweep_results[knob]
        sec2.append(_format_table(knob, rows, baseline_summary, sidecar_values[knob]))
        sec2.append("")

    sec2.append("### Top candidates per knob (by income lift, gate-status agnostic):\n")
    for knob, rows in sweep_results.items():
        top = sorted(rows, key=lambda r: -r["summary"]["income_live"])[:2]
        sec2.append(f"* `{knob}`:")
        for r in top:
            s = r["summary"]
            delta = r["delta_income"]
            gate_str = "PASS" if s["gate_passed"] else "FAIL"
            sec2.append(
                f"  * `{r['value']}` -> ${s['income_live']:,.0f}/yr "
                f"({delta:+,.0f} vs prod), Sharpe {s['median_sharpe']:+.2f}, "
                f"DD {s['worst_dd']*100:.2f}%, gate {gate_str}"
            )
    sec2.append("")

    # ----------------------------------------------------------------------
    # Shippable changes summary
    # ----------------------------------------------------------------------
    sec2.append("## Shippable changes\n")
    if real_wins:
        sec2.append(
            "Univariate sweeps below clear the full acceptance bar "
            f"(lift >= ${MIN_LIFT_LIVE_USD:,.0f}/yr at $200K vs sidecar baseline, "
            f"no Sharpe regression vs baseline {baseline_summary['median_sharpe']:.2f}, "
            f"no DD regression vs baseline {baseline_summary['worst_dd']*100:.2f}%, "
            f"gate PASS):\n"
        )
        for knob, v, delta, s in sorted(real_wins, key=lambda x: -x[2]):
            section, key, _ = KNOB_PATH[knob]
            cfg_path = f"`{section}.{key} = {v}`"
            if knob == "time_stop_bars":
                # Live engine reads 15-min bar units; sidecar JSON stores live units.
                live_v = int(v) * 26  # 26 = 390 / 15
                hint = (
                    f" — sidecar JSON stores **live 15-min units**, so write "
                    f"`time_stop_bars: {live_v}` to "
                    f"`models_gspc_full_kelly/production_execution.json` "
                    f"(daily walk-forward sees `{v}` after the 1/26 conversion)."
                )
            else:
                hint = ""
            sec2.append(
                f"* {cfg_path}: +${delta:,.0f}/yr live, "
                f"Sharpe {s['median_sharpe']:.2f} (baseline {baseline_summary['median_sharpe']:.2f}), "
                f"DD {s['worst_dd']*100:.2f}% (baseline {baseline_summary['worst_dd']*100:.2f}%), "
                f"{s['profitable_folds']}/{s['num_folds']} folds, "
                f"{s['num_trades']} trades.{hint}"
            )
        sec2.append("")
        sec2.append(
            "**Recommended diff** (do not auto-apply — operator confirms):\n"
            "* Edit `models_gspc_full_kelly/production_execution.json` (or "
            "`production_signal_threshold.json`) with the winning value(s). "
            "The live engine and `refresh_metrics_with_regime.py` both read "
            "the sidecar JSON at startup, so a sidecar edit is sufficient — no "
            "settings.yaml change required.\n"
            "* Re-run `python -m scripts.refresh_metrics_with_regime` to refresh "
            "fold_metrics.json so the dashboard / divergence alerter pick up "
            "the new baseline.\n"
        )
        # Joint Optuna recommendation
        if len(real_wins) >= 2:
            sec2.append(
                "### Joint Optuna re-run RECOMMENDED\n"
                f"{len(real_wins)} univariate knobs improve income with the "
                "regime gate now active. The April-25 sidecar values were "
                "tuned WITHOUT the regime gate — when the gate enters, the "
                "execution-rule optimum shifts. Univariate sweeps cannot see "
                "joint interactions (e.g. shorter time-stop x looser trailing "
                "x stricter signal threshold can compound). A fresh joint "
                "Optuna run with the regime gate enabled would likely find a "
                "better global optimum.\n"
                "\n"
                "Suggested command (full retrain — NOT free):\n"
                "```\n"
                "python -m src.model.run_training --primary GSPC --tune --n-trials 200\n"
                "```\n"
                "The Optuna search inside `src/model/train.py::tune_hyperparameters` "
                "already searches signal_threshold + the six execution-rule knobs "
                "alongside the LGB params. Confirm `regimes=regime_series` is "
                "passed through (this is the path that broke pre-2026-05-07). "
                "Expected lift: at least the sum of the univariate lifts above, "
                "likely more from joint interactions; conservative cap ~2x the "
                "univariate sum.\n"
            )
        else:
            sec2.append(
                "### Joint Optuna re-run: marginal\n"
                "Only one univariate knob clears the bar. Joint Optuna would "
                "likely find a marginally better optimum but the cost of a full "
                "retrain (Optuna + walk-forward + SHAP + promotion gate + "
                "baseline refresh) probably exceeds the expected lift. Ship the "
                "one univariate change and revisit Optuna only if 2+ knobs ever "
                "show shippable lift in future sweeps.\n"
            )
    elif marginal_wins:
        sec2.append(
            "**No clean shippable wins** (no univariate change clears the "
            f"${MIN_LIFT_LIVE_USD:,.0f}/yr + Sharpe + DD + gate bar).\n"
            "\n"
            "Marginal gate-pass rows with >=$100/yr lift (below the shippable "
            "bar but worth noting):\n"
        )
        for knob, v, delta, s in sorted(marginal_wins, key=lambda x: -x[2]):
            sec2.append(
                f"* `{knob}={v}` -> +${delta:,.0f}/yr live, Sharpe "
                f"{s['median_sharpe']:.2f}, DD {s['worst_dd']*100:.2f}%, "
                f"gate PASS"
            )
        sec2.append("")
        sec2.append(
            "### Joint Optuna re-run: marginal\n"
            "No single univariate knob clears the shippable bar. Joint Optuna "
            "might find a stronger combined optimum, but with no univariate "
            "signal pointing in any direction the expected lift is small. "
            "Defer; revisit if the marginal rows trend stronger in a future "
            "data refresh.\n"
        )
    else:
        sec2.append(
            "**No shippable changes.** Every univariate sweep around the "
            "April-25 sidecar values is either neutral, gate-failing, or "
            "regressive. The sidecar Optuna result, despite predating the "
            f"regime-gate paperwork fix, still sits at (or extremely near) "
            "the univariate optimum on every knob individually.\n"
            "\n"
            "### Joint Optuna re-run: NOT recommended\n"
            "When no univariate axis shows lift, the joint optimum is "
            "unlikely to move materially. Skip the retrain.\n"
        )

    sec2.append("")
    sec2.append(
        f"Section 2 wall-clock: {time.time() - overall_t0:.1f}s "
        f"({sum(len(g) for g in KNOB_GRIDS.values())} replays @ 13 folds each).\n"
    )

    REPORT_PATH.write_text(existing + "\n".join(sec2), encoding="utf-8")
    logger.info(f"Appended Section 2 to {REPORT_PATH}")
    print(f"\nSection 2 written to {REPORT_PATH}")
    print(
        f"Baseline live income at $200K: ${baseline_summary['income_live']:,.0f}/yr  "
        f"(Sharpe {baseline_summary['median_sharpe']:.2f}, "
        f"DD {baseline_summary['worst_dd']*100:.2f}%, "
        f"gate {'PASS' if baseline_summary['gate_passed'] else 'FAIL'})"
    )
    print(f"Shippable wins: {len(real_wins)} | Marginal: {len(marginal_wins)}")
    for knob, v, delta, s in sorted(real_wins, key=lambda x: -x[2]):
        print(f"  REAL  {knob}={v}  +${delta:,.0f}/yr  Sharpe {s['median_sharpe']:.2f}  DD {s['worst_dd']*100:.2f}%")
    for knob, v, delta, s in sorted(marginal_wins, key=lambda x: -x[2])[:5]:
        print(f"  marg  {knob}={v}  +${delta:,.0f}/yr  Sharpe {s['median_sharpe']:.2f}  DD {s['worst_dd']*100:.2f}%")


if __name__ == "__main__":
    sys.exit(main())
