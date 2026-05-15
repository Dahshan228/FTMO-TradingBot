from __future__ import annotations

import yaml


def test_strip_sim_suffix_keeps_other_keys():
    from scripts.test_funded_migration import strip_sim_from_settings
    settings = {
        "broker": {
            "mt5": {"symbol": "US500.sim", "mode": "demo", "other": "x"},
            "btc": {"symbol": "BTCUSD.sim", "size_pct": 0.15},
            "forex": {
                "pairs": [
                    {"symbol": "GBPJPY.sim", "size_pct": 0.10},
                    {"symbol": "USDJPY.sim", "size_pct": 0.10},
                    {"symbol": "CHFJPY.sim", "size_pct": 0.10},
                ],
            },
        },
        "data": {"db_path": "x"},
    }
    out = strip_sim_from_settings(settings)
    assert out["broker"]["mt5"]["symbol"] == "US500"
    assert out["broker"]["mt5"]["mode"] == "funded"
    assert out["broker"]["btc"]["symbol"] == "BTCUSD"
    assert [p["symbol"] for p in out["broker"]["forex"]["pairs"]] == \
        ["GBPJPY", "USDJPY", "CHFJPY"]
    # Non-symbol keys preserved
    assert out["broker"]["mt5"]["other"] == "x"
    assert out["data"]["db_path"] == "x"


def test_strip_sim_idempotent():
    from scripts.test_funded_migration import strip_sim_from_settings
    settings = {"broker": {"mt5": {"symbol": "US500", "mode": "funded"}}}
    out = strip_sim_from_settings(settings)
    assert out["broker"]["mt5"]["symbol"] == "US500"
    assert out["broker"]["mt5"]["mode"] == "funded"


def test_diff_detects_sim_changes():
    from scripts.test_funded_migration import (
        strip_sim_from_settings, diff_symbols,
    )
    orig = {
        "broker": {
            "mt5": {"symbol": "US500.sim", "mode": "demo"},
            "btc": {"symbol": "BTCUSD.sim"},
            "forex": {"pairs": [{"symbol": "GBPJPY.sim"}]},
        },
    }
    new = strip_sim_from_settings(orig)
    diffs = diff_symbols(orig, new)
    paths = {p for p, _, _ in diffs}
    assert "broker.mt5.symbol" in paths
    assert "broker.mt5.mode" in paths
    assert "broker.btc.symbol" in paths
    assert "broker.forex.pairs[0].symbol" in paths


def test_diff_empty_when_no_changes():
    from scripts.test_funded_migration import diff_symbols
    settings = {
        "broker": {
            "mt5": {"symbol": "US500", "mode": "funded"},
            "btc": {"symbol": "BTCUSD"},
            "forex": {"pairs": [{"symbol": "GBPJPY"}]},
        },
    }
    assert diff_symbols(settings, settings) == []
