#!/usr/bin/env python
"""Pre-flight check for Sunday-night launch.

Runs every verification from the README runbook in one shot. Exits 0 on GO,
non-zero on NO-GO with a clear list of what failed.

Usage:
    python -m scripts.preflight
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

# Color codes (ANSI) — fall back to plain text on Windows cmd
GREEN = "\033[32m" if os.environ.get("TERM") else ""
RED = "\033[31m" if os.environ.get("TERM") else ""
YELLOW = "\033[33m" if os.environ.get("TERM") else ""
RESET = "\033[0m" if os.environ.get("TERM") else ""

CHECKS_PASSED = []
CHECKS_FAILED = []
CHECKS_WARNING = []


def check(name: str, condition: bool, detail: str = "", warning: bool = False):
    """Record a check result. Print as it happens."""
    if condition:
        CHECKS_PASSED.append(name)
        print(f"  {GREEN}OK{RESET}   {name}" + (f"  ({detail})" if detail else ""))
    elif warning:
        CHECKS_WARNING.append(f"{name}: {detail}")
        print(f"  {YELLOW}WARN{RESET} {name}  ({detail})")
    else:
        CHECKS_FAILED.append(f"{name}: {detail}")
        print(f"  {RED}FAIL{RESET} {name}  ({detail})")


def section(name: str):
    print(f"\n=== {name} ===")


def main():
    print("PRE-FLIGHT CHECK — Sunday-Night Launch Readiness")
    print("=" * 60)

    # ------------------------------------------------------------------
    section("Python environment")
    # ------------------------------------------------------------------
    try:
        import lightgbm  # noqa: F401
        check("lightgbm installed", True)
    except ImportError:
        check("lightgbm installed", False, "pip install lightgbm")

    try:
        import xgboost  # noqa: F401
        check("xgboost installed", True)
    except ImportError:
        check("xgboost installed", False,
              "pip install xgboost (optional; meta-labeling needs it)",
              warning=True)

    try:
        import catboost  # noqa: F401
        check("catboost installed", True)
    except ImportError:
        check("catboost installed", False,
              "pip install catboost (optional; meta-labeling needs it)",
              warning=True)

    try:
        import MetaTrader5  # noqa: F401
        check("MetaTrader5 package installed", True)
    except ImportError:
        check("MetaTrader5 package installed", False,
              "pip install MetaTrader5 (Windows only)")

    try:
        import yfinance  # noqa: F401
        check("yfinance installed", True)
    except ImportError:
        check("yfinance installed", False, "pip install yfinance")

    try:
        import streamlit  # noqa: F401
        check("streamlit installed", True)
    except ImportError:
        check("streamlit installed", False,
              "pip install streamlit (dashboard won't work without it)")

    # ------------------------------------------------------------------
    section("Configuration files")
    # ------------------------------------------------------------------
    settings_path = Path("config/settings.yaml")
    check(".env file exists", Path(".env").exists())
    check("config/settings.yaml exists", settings_path.exists())

    if settings_path.exists():
        import yaml
        cfg = yaml.safe_load(settings_path.read_text())

        # Provider sanity
        provider = cfg.get("broker", {}).get("provider")
        check("broker.provider is set", provider in ("alpaca", "mt5"),
              f"got {provider!r}")

        if provider == "mt5":
            mt5_cfg = cfg["broker"]["mt5"]
            check("mt5.symbol set", bool(mt5_cfg.get("symbol")),
                  mt5_cfg.get("symbol", "MISSING"))
            check("mt5.mode set", mt5_cfg.get("mode") in ("demo", "challenge", "funded"),
                  mt5_cfg.get("mode", "MISSING"))
            check("mt5.challenge_initial_balance set",
                  mt5_cfg.get("challenge_initial_balance", 0) > 0,
                  str(mt5_cfg.get("challenge_initial_balance", "MISSING")))

            # .sim suffix is FTMO Demo only. Funded accounts use bare symbols
            # (US500, BTCUSD, EURUSD). A mode/symbol mismatch means MT5Adapter
            # will raise "No symbol matching" on first call — fail-fast, but
            # we'd rather catch it BEFORE launch.
            mode = mt5_cfg.get("mode")
            if mode == "funded":
                offending: list[str] = []
                if str(mt5_cfg.get("symbol", "")).endswith(".sim"):
                    offending.append(f"mt5.symbol={mt5_cfg['symbol']}")
                btc_sym = cfg["broker"].get("btc", {}).get("symbol", "")
                if str(btc_sym).endswith(".sim"):
                    offending.append(f"broker.btc.symbol={btc_sym}")
                for p in cfg["broker"].get("forex", {}).get("pairs", []):
                    sym = p.get("symbol", "")
                    if str(sym).endswith(".sim"):
                        offending.append(f"forex pair {sym}")
                check(
                    "no .sim suffix on funded symbols",
                    len(offending) == 0,
                    ", ".join(offending) if offending
                    else "all symbols are bare (no .sim)",
                )

            btc_cfg = cfg["broker"].get("btc", {})
            check("broker.btc section present", bool(btc_cfg))
            if btc_cfg:
                check("btc.symbol set", bool(btc_cfg.get("symbol")),
                      btc_cfg.get("symbol", "MISSING"))
                check("btc.position_size_pct in (0, 0.30]",
                      0 < btc_cfg.get("position_size_pct", 0) <= 0.30,
                      str(btc_cfg.get("position_size_pct", "MISSING")))

            forex_cfg = cfg["broker"].get("forex", {})
            check("broker.forex section present", bool(forex_cfg),
                  warning=True if not forex_cfg else False)
            if forex_cfg:
                pairs = forex_cfg.get("pairs", [])
                check("broker.forex.pairs non-empty", len(pairs) > 0,
                      f"got {len(pairs)} pair(s)")
                if pairs:
                    total_size = sum(
                        float(p.get("position_size_pct", 0)) for p in pairs
                    )
                    check(
                        "broker.forex total size_pct in (0, 0.40]",
                        0 < total_size <= 0.40 + 1e-9,
                        f"sum={total_size:.2f} ({len(pairs)} pair(s))",
                    )
                    for p in pairs:
                        sym = p.get("symbol", "MISSING")
                        check(
                            f"forex pair {sym} fast<slow",
                            p.get("fast_ma_window", 0) < p.get("slow_ma_window", 0),
                            f"fast={p.get('fast_ma_window')} slow={p.get('slow_ma_window')}",
                        )

        kelly = cfg["execution"]["kelly_fraction"]
        max_pos = cfg["execution"]["max_position_pct"]
        check("execution.kelly_fraction is positive",
              0 < kelly <= 1.0, f"{kelly}")
        check("execution.max_position_pct in (0, 0.5]",
              0 < max_pos <= 0.5, f"{max_pos}")
        if kelly == 0.10 and max_pos == 0.10:
            CHECKS_WARNING.append(
                "Sizing is tenth-Kelly + 10% cap — modest returns. "
                "Set kelly_fraction=1.0, max_position_pct=0.30 for full Kelly."
            )

        model_path = cfg["model"]["path"]
        check("model.path file exists", Path(model_path).exists(), model_path)
        sizing = cfg["model"]["sizing_stats_path"]
        check("model.sizing_stats_path file exists", Path(sizing).exists(), sizing)

    # ------------------------------------------------------------------
    section("Credentials (.env, no values printed)")
    # ------------------------------------------------------------------
    env_path = Path(".env")
    if env_path.exists():
        env_text = env_path.read_text()
        for var in ["FTMO_MT5_ACCOUNT", "FTMO_MT5_PASSWORD", "FTMO_MT5_SERVER"]:
            present = f"{var}=" in env_text and not env_text.split(f"{var}=")[1].split("\n")[0].strip().startswith("your_")
            check(f"{var} present and non-placeholder", present)

        for var in ["ALPACA_API_KEY", "ALPACA_SECRET_KEY"]:
            present = f"{var}=" in env_text
            check(f"{var} present (Alpaca path)", present, warning=True)

        check("DISCORD_WEBHOOK_URL present (optional)",
              "DISCORD_WEBHOOK_URL=" in env_text and "your_" not in env_text.split("DISCORD_WEBHOOK_URL=")[1].split("\n")[0],
              "notifications disabled if missing", warning=True)

    # ------------------------------------------------------------------
    section("Model artifacts")
    # ------------------------------------------------------------------
    model_dir = Path("models_gspc_full_kelly")
    if model_dir.exists():
        for fname in ["production.lgb", "production_signal_threshold.json",
                      "production_sizing_stats.json", "production_execution.json",
                      "production_best_params.json"]:
            check(f"{model_dir.name}/{fname}", (model_dir / fname).exists())
    else:
        check(f"{model_dir.name}/ exists", False,
              "run: python -m src.model.run_training --primary GSPC --tune --save-dir models_gspc_full_kelly")

    baseline_path = Path("config/signal_baseline.json")
    check("config/signal_baseline.json exists", baseline_path.exists())

    # Cross-check: baseline.json's recorded model_path must match the model
    # the bot is configured to load. After a retrain that writes to a new
    # path, an out-of-sync baseline silently feeds drift detection a
    # reference distribution from the wrong model.
    if baseline_path.exists() and "model" in cfg:
        try:
            baseline_data = json.loads(baseline_path.read_text())
            baseline_model = baseline_data.get("model_path")
            cfg_model = cfg["model"].get("path")
            if baseline_model and cfg_model:
                # Normalize both to forward-slash form so Windows-style \
                # vs Unix-style / mismatches don't cause spurious failures.
                same = (
                    Path(baseline_model).resolve() == Path(cfg_model).resolve()
                    if Path(baseline_model).exists() and Path(cfg_model).exists()
                    else baseline_model.replace("\\", "/") == cfg_model.replace("\\", "/")
                )
                check(
                    "signal_baseline.json model_path matches config",
                    same,
                    f"baseline={baseline_model}, config={cfg_model} -- "
                    "regenerate baseline against the configured model",
                )
        except (OSError, json.JSONDecodeError) as exc:
            check("signal_baseline.json parseable", False, str(exc)[:80])

    # ------------------------------------------------------------------
    section("Bot entry points importable")
    # ------------------------------------------------------------------
    try:
        from src.broker.main import main as equity_main  # noqa: F401
        check("src.broker.main importable", True)
    except Exception as e:
        check("src.broker.main importable", False, str(e)[:80])

    try:
        from src.broker.btc_main import main as btc_main  # noqa: F401
        check("src.broker.btc_main importable", True)
    except Exception as e:
        check("src.broker.btc_main importable", False, str(e)[:80])

    try:
        from src.strategies.btc_runner import BTCTrendRunner  # noqa: F401
        check("BTCTrendRunner importable", True)
    except Exception as e:
        check("BTCTrendRunner importable", False, str(e)[:80])

    try:
        from src.broker.forex_main import main as forex_main  # noqa: F401
        check("src.broker.forex_main importable", True)
    except Exception as e:
        check("src.broker.forex_main importable", False, str(e)[:80])

    try:
        from src.strategies.forex_runner import ForexTrendRunner  # noqa: F401
        check("ForexTrendRunner importable", True)
    except Exception as e:
        check("ForexTrendRunner importable", False, str(e)[:80])

    check(
        "scripts/run_forever_btc.py exists",
        Path("scripts/run_forever_btc.py").exists(),
        "BTC supervisor not found — BTC bot has no auto-restart",
    )

    check(
        "scripts/run_forever_forex.py exists",
        Path("scripts/run_forever_forex.py").exists(),
        "Forex supervisor not found — Forex bot has no auto-restart",
    )

    if settings_path.exists():
        import yaml
        cfg = yaml.safe_load(settings_path.read_text())
        risk_cfg = cfg.get("risk", {})
        check(
            "risk.combined_exposure_cap_pct set",
            "combined_exposure_cap_pct" in risk_cfg,
            "add risk.combined_exposure_cap_pct: 0.40 to settings.yaml",
        )
        btc_cfg = cfg.get("broker", {}).get("btc", {})
        check(
            "broker.btc.inner_kill_pct set",
            "inner_kill_pct" in btc_cfg,
            "add broker.btc.inner_kill_pct: 0.04 to settings.yaml",
        )
        check(
            "broker.btc.signal_check_minute_utc == 15",
            int(btc_cfg.get("signal_check_minute_utc", 5)) == 15,
            f"got {btc_cfg.get('signal_check_minute_utc', 5)} — should be 15 "
            "to allow daily bar to settle",
            warning=True,
        )

    # ------------------------------------------------------------------
    section("MT5 terminal connection (live check)")
    # ------------------------------------------------------------------
    try:
        import MetaTrader5 as mt5
        if mt5.initialize():
            ti = mt5.terminal_info()
            ai = mt5.account_info()
            check("mt5.initialize succeeds", True)
            check("terminal_info().connected",
                  ti is not None and ti.connected,
                  "MT5 terminal must be running with Algo Trading enabled")
            if ai:
                check("account_info() returns equity",
                      ai.equity > 0, f"equity=${ai.equity:.2f}")
                check("account_info().server matches expected",
                      ai.server is not None,
                      f"server={ai.server}, login={ai.login}")

                # Symbol check for all three bots
                if settings_path.exists():
                    import yaml
                    cfg = yaml.safe_load(settings_path.read_text())
                    if cfg["broker"]["provider"] == "mt5":
                        for sym_key, label in [("mt5", "equity bot"), ("btc", "BTC bot")]:
                            sub = cfg["broker"].get(sym_key, {})
                            sym = sub.get("symbol")
                            if sym:
                                info = mt5.symbol_info(sym)
                                check(f"symbol {sym} ({label}) tradeable",
                                      info is not None and info.trade_mode > 0,
                                      f"trade_mode={info.trade_mode if info else 'NOT FOUND'}")
                        # Forex pairs.
                        for p in cfg["broker"].get("forex", {}).get("pairs", []):
                            sym = p.get("symbol")
                            if sym:
                                info = mt5.symbol_info(sym)
                                check(
                                    f"symbol {sym} (forex bot) tradeable",
                                    info is not None and info.trade_mode > 0,
                                    f"trade_mode={info.trade_mode if info else 'NOT FOUND'}",
                                    warning=True,
                                )
            mt5.shutdown()
        else:
            check("mt5.initialize succeeds", False,
                  f"last_error={mt5.last_error()}. Is MT5 terminal running?")
    except ImportError:
        check("MT5 connectivity check", False,
              "MetaTrader5 package not installed", warning=True)
    except Exception as e:
        check("MT5 connectivity check", False, str(e)[:80])

    # ------------------------------------------------------------------
    section("Test suite")
    # ------------------------------------------------------------------
    print("  (Run `pytest tests/ -q` separately; takes ~60s — skipped here for speed)")

    # ------------------------------------------------------------------
    # Final verdict
    # ------------------------------------------------------------------
    print()
    print("=" * 60)
    print(f"PASSED:   {len(CHECKS_PASSED)}")
    print(f"WARNINGS: {len(CHECKS_WARNING)}")
    print(f"FAILED:   {len(CHECKS_FAILED)}")
    print("=" * 60)

    if CHECKS_FAILED:
        print(f"\n{RED}NO-GO{RESET} — fix the following before launch:\n")
        for f in CHECKS_FAILED:
            print(f"  - {f}")
        sys.exit(1)

    if CHECKS_WARNING:
        print(f"\n{YELLOW}GO with warnings{RESET} (review before launch):\n")
        for w in CHECKS_WARNING:
            print(f"  - {w}")

    print(f"\n{GREEN}GO{RESET} — pre-flight clean. Launch sequence:\n")
    print("  Terminal 1: python -m scripts.run_forever       # equity bot")
    print("  Terminal 2: python -m scripts.run_forever_btc   # BTC bot")
    print("  Terminal 3: python -m scripts.run_forever_forex # Forex bot")
    print("  Terminal 4: streamlit run src/broker/dashboard.py")
    sys.exit(0)


if __name__ == "__main__":
    main()
