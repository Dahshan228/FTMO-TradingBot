"""Pre-funded migration dry-run.

Validates that the `.sim` -> live symbol migration is safe by:
  1. Loading the current `config/settings.yaml`
  2. Producing an in-memory copy with all `.sim` symbols stripped + mt5.mode flipped to 'funded'
  3. Running structural preflight checks on the migrated config
  4. Reporting a clean diff and any preflight issues

Read-only: never modifies settings.yaml on disk and never attaches to a live broker.

Run: python -m scripts.test_funded_migration
"""
from __future__ import annotations

import argparse
import copy
import logging
import sys
from pathlib import Path

import yaml

logger = logging.getLogger(__name__)


def strip_sim_from_settings(settings: dict) -> dict:
    out = copy.deepcopy(settings)
    broker = out.get("broker") or {}
    mt5 = broker.get("mt5") or {}
    if isinstance(mt5.get("symbol"), str):
        mt5["symbol"] = mt5["symbol"].removesuffix(".sim")
    mt5["mode"] = "funded"
    btc = broker.get("btc") or {}
    if isinstance(btc.get("symbol"), str):
        btc["symbol"] = btc["symbol"].removesuffix(".sim")
    forex = broker.get("forex") or {}
    pairs = forex.get("pairs") or []
    for p in pairs:
        if isinstance(p.get("symbol"), str):
            p["symbol"] = p["symbol"].removesuffix(".sim")
    return out


def diff_symbols(orig: dict, new: dict) -> list[tuple[str, str, str]]:
    """Return list of (path, old, new) tuples for changed symbols/mode."""
    out = []
    o_mt5 = (orig.get("broker") or {}).get("mt5") or {}
    n_mt5 = (new.get("broker") or {}).get("mt5") or {}
    if o_mt5.get("symbol") != n_mt5.get("symbol"):
        out.append(("broker.mt5.symbol", o_mt5.get("symbol", ""),
                    n_mt5.get("symbol", "")))
    if o_mt5.get("mode") != n_mt5.get("mode"):
        out.append(("broker.mt5.mode", o_mt5.get("mode", ""),
                    n_mt5.get("mode", "")))
    o_btc = (orig.get("broker") or {}).get("btc") or {}
    n_btc = (new.get("broker") or {}).get("btc") or {}
    if o_btc.get("symbol") != n_btc.get("symbol"):
        out.append(("broker.btc.symbol", o_btc.get("symbol", ""),
                    n_btc.get("symbol", "")))
    o_pairs = ((orig.get("broker") or {}).get("forex") or {}).get("pairs") or []
    n_pairs = ((new.get("broker") or {}).get("forex") or {}).get("pairs") or []
    for i, (op, np_) in enumerate(zip(o_pairs, n_pairs)):
        if op.get("symbol") != np_.get("symbol"):
            out.append((f"broker.forex.pairs[{i}].symbol",
                        op.get("symbol", ""), np_.get("symbol", "")))
    return out


def preflight_issues(migrated: dict) -> list[str]:
    issues: list[str] = []
    forex_pairs = (((migrated.get("broker") or {}).get("forex")
                    or {}).get("pairs") or [])
    if not forex_pairs:
        issues.append("forex.pairs is empty after migration")
    for i, p in enumerate(forex_pairs):
        sym = p.get("symbol", "")
        if sym.endswith(".sim") or not sym.isalnum():
            issues.append(f"forex pair {i} symbol invalid: {sym!r}")
    mt5_sym = ((migrated.get("broker") or {}).get("mt5") or {}).get("symbol", "")
    if mt5_sym.endswith(".sim"):
        issues.append(f"broker.mt5.symbol still ends with .sim: {mt5_sym!r}")
    btc_sym = ((migrated.get("broker") or {}).get("btc") or {}).get("symbol", "")
    if btc_sym.endswith(".sim"):
        issues.append(f"broker.btc.symbol still ends with .sim: {btc_sym!r}")
    mt5_mode = ((migrated.get("broker") or {}).get("mt5") or {}).get("mode", "")
    if mt5_mode != "funded":
        issues.append(f"broker.mt5.mode is {mt5_mode!r}, expected 'funded'")
    return issues


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(description="Pre-funded migration dry-run")
    parser.add_argument("--settings", default="config/settings.yaml")
    args = parser.parse_args()

    src = Path(args.settings)
    if not src.exists():
        print(f"FAIL: settings not found: {src}", file=sys.stderr)
        return 2
    orig = yaml.safe_load(src.read_text()) or {}
    migrated = strip_sim_from_settings(orig)
    diffs = diff_symbols(orig, migrated)

    print("=" * 78)
    print("FUNDED MIGRATION DRY-RUN")
    print("=" * 78)
    if not diffs:
        print("\n  No `.sim` symbols found and mode already 'funded' — already migrated?")
        return 0

    print("\n  Symbol changes that would be applied:")
    for path, old, new in diffs:
        print(f"    {path:<40}  {old!r}  ->  {new!r}")

    issues = preflight_issues(migrated)
    print("\n  Preflight checks against migrated config:")
    if not issues:
        print("    All checks PASS.")
    else:
        for s in issues:
            print(f"    FAIL: {s}")

    print("\n  This was a DRY-RUN. settings.yaml is unchanged on disk.")
    print("  To apply: edit settings.yaml manually with the changes above,")
    print("  update .env with funded credentials, then `python -m scripts.preflight`.")
    print("=" * 78)
    return 0 if not issues else 1


if __name__ == "__main__":
    sys.exit(main())
