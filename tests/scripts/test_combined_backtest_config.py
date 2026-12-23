"""Pre-deploy guard: combined_backtest + walk_forward_validation must read
config/settings.yaml, never hardcode strategy params.

These tests catch the failure mode where a script's hardcoded constants
drift behind the live config (Wave 2B 2026-05-11 shipped BTC 3/50 + ATR 1.5,
removed GBPUSD on 2026-05-05, added CHFJPY on 2026-05-08). A pre-deploy
backtest run with stale constants would give wrong Go/No-Go numbers.
"""
from __future__ import annotations

import pytest

from src.config import load_config


@pytest.fixture(scope="module")
def yaml_cfg() -> dict:
    return load_config()


def test_combined_backtest_btc_config_matches_settings_yaml(yaml_cfg: dict) -> None:
    """combined_backtest.BTC_CONFIG must match settings.yaml broker.btc."""
    from scripts import combined_backtest as cb

    btc_yaml = yaml_cfg["broker"]["btc"]
    assert cb.BTC_CONFIG["fast"] == int(btc_yaml["fast_ma_window"])
    assert cb.BTC_CONFIG["slow"] == int(btc_yaml["slow_ma_window"])
    assert cb.BTC_CONFIG["atr_mult"] == float(btc_yaml["atr_stop_mult"])
    assert cb.BTC_CONFIG["size_pct"] == float(btc_yaml["position_size_pct"])


def test_combined_backtest_models_inner_kill_from_settings(yaml_cfg: dict) -> None:
    """The backtest must model the live per-position inner kill.

    The live runners cap losses at broker.{btc,forex}.inner_kill_pct (4%)
    via the 5-minute monitor, which BINDS over the ATR stop on ~77% of BTC
    days (audit 2026-06-09). A backtest without it validates a stop the
    live system does not trade.
    """
    from scripts import combined_backtest as cb

    assert cb.BTC_CONFIG["inner_kill_pct"] == float(
        yaml_cfg["broker"]["btc"]["inner_kill_pct"]
    )
    assert cb.FOREX_INNER_KILL_PCT == float(
        yaml_cfg["broker"]["forex"]["inner_kill_pct"]
    )


def test_combined_backtest_initial_equity_matches_challenge_balance(
    yaml_cfg: dict,
) -> None:
    """INITIAL_EQUITY must come from broker.mt5.challenge_initial_balance,
    not the stale $100K literal."""
    from scripts import combined_backtest as cb

    assert cb.INITIAL_EQUITY == float(
        yaml_cfg["broker"]["mt5"]["challenge_initial_balance"]
    )


def test_combined_backtest_exposure_cap_matches_settings(yaml_cfg: dict) -> None:
    """Combined exposure cap must come from settings.yaml risk section."""
    from scripts import combined_backtest as cb

    assert cb.COMBINED_EXPOSURE_CAP_PCT == float(
        yaml_cfg["risk"]["combined_exposure_cap_pct"]
    )


def test_combined_backtest_forex_pairs_match_settings(yaml_cfg: dict) -> None:
    """Forex pair list must match settings.yaml: 3 pairs, no GBPUSD,
    CHFJPY present with 10/30 MA."""
    from scripts import combined_backtest as cb

    yaml_pairs = yaml_cfg["broker"]["forex"]["pairs"]
    assert len(cb.FOREX_PAIRS) == 3
    assert len(yaml_pairs) == 3

    pair_names = {p["name"] for p in cb.FOREX_PAIRS}
    assert "GBPUSD" not in pair_names, (
        "GBPUSD was removed 2026-05-05 — script must not reintroduce it"
    )
    assert "CHFJPY" in pair_names, (
        "CHFJPY was added 2026-05-08 — script must include it"
    )

    chfjpy = next(p for p in cb.FOREX_PAIRS if p["name"] == "CHFJPY")
    assert chfjpy["fast"] == 10
    assert chfjpy["slow"] == 30


def test_combined_backtest_no_hardcoded_gbpusd_in_module() -> None:
    """Defense in depth — no GBPUSD literal in the resolved config dict."""
    from scripts import combined_backtest as cb

    for p in cb.FOREX_PAIRS:
        for v in p.values():
            assert "GBPUSD" not in str(v).upper(), (
                f"Stale GBPUSD reference in resolved FOREX_PAIRS entry: {p}"
            )


def test_combined_backtest_fails_loud_on_missing_key(monkeypatch, tmp_path) -> None:
    """If a required key is missing from a hand-crafted config, the helper
    must raise RuntimeError — never silently fall back to defaults."""
    from scripts import combined_backtest as cb

    bad_cfg: dict = {"broker": {"btc": {}}}
    with pytest.raises(RuntimeError, match="fast_ma_window"):
        cb._build_btc_config(bad_cfg)


def test_walk_forward_validation_no_gbpusd_in_tests() -> None:
    """walk_forward_validation.TESTS must not include GBPUSD anymore."""
    from scripts import walk_forward_validation as wf

    symbols = [t[0] for t in wf.TESTS]
    assert "GBPUSD=X" not in symbols, (
        "GBPUSD removed 2026-05-05 — walk-forward must not include it"
    )


def test_walk_forward_validation_btc_new_matches_settings_yaml(yaml_cfg: dict) -> None:
    """The 'NEW' BTC config in TESTS must reflect live settings.yaml,
    not a frozen historical literal."""
    from scripts import walk_forward_validation as wf

    btc_test = next((t for t in wf.TESTS if t[0] == "BTC-USD"), None)
    assert btc_test is not None, "BTC test missing from walk-forward TESTS"
    _, _old_cfg, new_cfg, _costs = btc_test

    btc_yaml = yaml_cfg["broker"]["btc"]
    assert new_cfg["fast"] == int(btc_yaml["fast_ma_window"])
    assert new_cfg["slow"] == int(btc_yaml["slow_ma_window"])
    assert new_cfg["atr_mult"] == float(btc_yaml["atr_stop_mult"])
    assert new_cfg["size_pct"] == float(btc_yaml["position_size_pct"])


def test_walk_forward_validation_includes_chfjpy(yaml_cfg: dict) -> None:
    """CHFJPY added 2026-05-08 must appear in walk-forward TESTS with
    NEW config 10/30 MA + 3.0 ATR."""
    from scripts import walk_forward_validation as wf

    chf_test = next((t for t in wf.TESTS if t[0] == "CHFJPY=X"), None)
    assert chf_test is not None, "CHFJPY missing from walk-forward TESTS"
    _, _old_cfg, new_cfg, _costs = chf_test
    assert new_cfg["fast"] == 10
    assert new_cfg["slow"] == 30
    assert new_cfg["atr_mult"] == 3.0


def test_daily_returns_land_on_the_day_they_happened() -> None:
    """Returns used to be booked slow_window bars early (50 days for BTC)."""
    import numpy as np
    import pandas as pd
    from scripts import combined_backtest as cb

    close = np.full(120, 100.0)
    close[80:] = np.linspace(101, 140, 40)  # first rise is on bar 80
    dates = pd.date_range("2024-01-01", periods=120)
    bars = pd.DataFrame({"timestamp": dates, "open": close, "high": close + 0.01,
                         "low": close - 0.01, "close": close})
    curve = cb.backtest_btc_trend(bars, 0.15, 3, 50, 1.5, 0, 0)["equity_curve"]
    rets = cb.daily_returns_from_equity_curve(curve, dates)

    assert rets.index[-1] == dates[-1]
    # Buys at bar 80's close, so bar 81 is the first day in profit.
    assert rets[rets > 0].index[0] == dates[81]


def test_combined_backtest_daily_loss_limit_matches_settings(yaml_cfg: dict) -> None:
    from scripts import combined_backtest as cb

    assert cb.FTMO_DAILY_LOSS_PCT == float(yaml_cfg["broker"]["mt5"]["daily_loss_pct"])
