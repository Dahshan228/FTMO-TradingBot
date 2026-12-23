# Operating Guide

Daily-use reference for running the FTMO multi-bot stack. Consolidates the
Sunday launch plan, migration checklist, supervisor management, divergence
alert response, and failure playbook. Source of truth — when memory and this
file disagree, this file wins.

---

## 1. Daily workflow (steady state)

Once running, the operator's daily tasks are:

| When | What | Command |
|---|---|---|
| Once per day, any time | Take daily snapshot + run divergence check | `python -m scripts.daily_snapshot` |
| Pre-NYSE open (optional) | Eyeball dashboard for overnight P&L | `streamlit run src/broker/dashboard.py` |
| On Discord alert | Follow alert response playbook (§7) | — |
| Weekly | Verify all 4 supervisors still running | `tasklist | findstr python` on Windows |
| Monthly | SQLite backup verification | `ls data/backups` — verify last 14 dailies present |

The `daily_snapshot` script chains both the equity/account snapshot AND the
divergence alerter. Run it once per day, idempotent (safe to re-run).

**Reminder**: 2026-05-15 audit found the 2026-05-11 snapshot was missing —
operator gap. Set a daily phone reminder until this becomes habit.

---

## 2. Launch sequence (from cold)

### 2.1 Pre-flight (required, ~30 seconds)

```bash
python -m scripts.preflight
```

Must show **GO**. Common WARN-but-OK signals:
- `DISCORD_WEBHOOK_URL` is placeholder — fine for testing; required for prod
- Calendar runway < 30 days — refresh manually (see §6)

Common FAIL signals that block launch:
- `.sim` symbols configured against `mt5.mode=funded` — migrate symbols (§3)
- MT5 not connectable — open MT5 desktop app first
- Missing FTMO env vars — populate `.env` from `.env.example`

### 2.2 MT5 desktop terminal verification

- MT5 app open and logged into your FTMO account (Free Trial demos run on server OANDA-Demo-1)
- Algo Trading button **GREEN** in toolbar
- Tools → Options → Expert Advisors → "Allow algo trading" checked
- All 5 symbols visible in Market Watch:
  - US500.sim (equity bot)
  - BTCUSD.sim (BTC bot)
  - GBPJPY.sim, USDJPY.sim, CHFJPY.sim (forex bot, 3 pairs)
  - Right-click → Show All if any are hidden

### 2.3 Bot supervisor launch (4 terminals)

```bash
# Terminal 1 — equity bot (LightGBM, 30%)
python -m scripts.run_forever

# Terminal 2 — BTC trend bot (15%)
python -m scripts.run_forever_btc

# Terminal 3 — forex trend bot (3 pairs × 10%)
python -m scripts.run_forever_forex

# Terminal 4 — shadow validation runner (no risk, observation only)
python -m scripts.run_forever_shadow
```

Each supervisor handles auto-restart with exponential backoff if its bot
crashes. They are PID-fenced — running the same command twice exits the
second with code 2 (no double-spawn).

### 2.4 Dashboard (5th terminal, optional)

```bash
streamlit run src/broker/dashboard.py
```

Open `http://localhost:8501`. The dashboard reads state from SQLite — bots
write, dashboard reads. Closing the dashboard does NOT stop the bots.

### 2.5 Healthy-startup signals (first 60 seconds)

- **Equity bot logs**: "MT5Adapter connected", "FTMO compliance loaded", "Bar streaming enabled", "Scheduler started"
- **BTC bot logs**: connection messages + "BTCTrendRunner starting" + first daily check at next 00:15 UTC
- **Forex bot logs**: connection messages + "ForexTrendRunner starting" + per-pair config + first daily check at next 00:20 UTC
- **Shadow bot logs**: "Shadow runner starting", lists 3 strategies
- **Discord notification**: `[FTMO DEMO]` (not `[LIVE]`)

If logs show `phantom fill` or duplicate fill events on startup, the
priming fix from 2026-05-15 is working — known existing positions log as
"primed at startup" instead of emitting phantom entries.

---

## 3. Migration to funded (when Challenge passes)

When FTMO upgrades the account from Demo/Challenge to Funded:

### 3.1 Dry-run first (read-only, no changes)

```bash
python -m scripts.test_funded_migration
```

Shows the diff that would be applied — no edits. Verify the output is clean
before touching `settings.yaml`.

### 3.2 Edit `config/settings.yaml`

Strip `.sim` from every symbol:

| Path | Demo | Funded |
|---|---|---|
| `broker.mt5.symbol` | `US500.sim` | `US500` |
| `broker.btc.symbol` | `BTCUSD.sim` | `BTCUSD` |
| `broker.forex.pairs[0].symbol` | `GBPJPY.sim` | `GBPJPY` |
| `broker.forex.pairs[1].symbol` | `USDJPY.sim` | `USDJPY` |
| `broker.forex.pairs[2].symbol` | `CHFJPY.sim` | `CHFJPY` |

Also set:
```yaml
broker.mt5.mode: funded
```

### 3.3 Update `.env` with funded credentials

```
FTMO_MT5_ACCOUNT=<funded account number>
FTMO_MT5_PASSWORD=<funded password>
FTMO_MT5_SERVER=<funded server>
```

### 3.4 Verify

```bash
python -m scripts.preflight
```

Must pass without `.sim`-on-funded warnings. The `MT5Adapter._resolve_symbol`
will refuse to launch with `.sim` symbols against a funded server (fail-fast,
not silent mistrade).

### 3.5 Test one bot first

Start equity only. Verify in MT5 that the order routes to `US500` (no suffix).
Then start BTC. Then forex.

---

## 4. Supervisor management

### 4.1 Stopping a bot cleanly

Each supervisor handles `SIGTERM` cleanly — press `Ctrl+C` in its terminal.
The supervisor flushes state and exits. Bot positions remain open at the
broker (FTMO server-side SL/TP still fires).

### 4.2 Forced restart

Some failure modes set the bot's `halted` flag in SQLite, which blocks new
entries:

```bash
# Equity bot halt
sqlite3 data/trading.db "DELETE FROM state WHERE key = 'mt5:halted'"

# BTC bot halt
sqlite3 data/trading.db "DELETE FROM state WHERE key = 'mt5_btc:halted'"

# Forex bot halt
sqlite3 data/trading.db "DELETE FROM state WHERE key = 'mt5_forex:halted'"
```

After clearing the halt, restart the supervisor terminal.

### 4.3 Verify supervisors are alive

Windows:
```powershell
tasklist | findstr python
```

Should show ~4-5 python.exe processes (1 per supervisor + dashboard).

---

## 5. Daily snapshot + divergence alerter

### 5.1 What it does

`scripts/daily_snapshot.py`:
1. Reads current MT5 account state and writes a row to `daily_snapshots`
2. Reads recent closed trades and writes to `closed_trades` table
3. Chains `scripts/divergence_alert.py` which evaluates 5 rules per bot

### 5.2 The 5 divergence rules

| Rule | Trigger | What it means |
|---|---|---|
| R1 | 30d P&L < 25% of expected pace | Bot underperforming; check signal quality |
| R2 | Rolling 20-trade slippage > 2× backtest assumption | Live cost model is wrong; recalibrate |
| R3 | BTC swap %/day > 25% off model | Broker raised financing; recalibrate |
| R4 | Trades/30d outside [50%, 200%] of backtest mean | Signal frequency drift; check regime |
| R5 | 30d worst DD within 1pp of the FTMO daily limit (`broker.mt5.daily_loss_pct`) | Close to compliance violation |

Each rule writes a `DivergenceFinding` with severity `ok` / `warn` / `alert`.
`alert` triggers a Discord webhook post.

### 5.3 Responding to alerts

| Alert | First action |
|---|---|
| R1 P&L pace alert | Pull `python -m scripts.live_divergence_analysis` for full picture. Often false-positive on fresh demos. |
| R2 slippage alert | Check `order_events` table for unusual fill prices. Compare to backtest's 5bps/side assumption. |
| R3 swap alert | Check current daily swap from MT5 right-click symbol → Specification. If broker raised it, update `divergence_alert.swap_pct_per_day_btc` in settings.yaml. |
| R4 frequency alert | Compare current 30d trade count to backtest mean. May indicate signal-input drift (feature data quality) or regime change. |
| R5 DD alert | URGENT. Pause all bots immediately. Investigate root cause before resuming. |

---

## 6. Maintenance jobs (occasional)

### 6.1 Economic calendar refresh (quarterly)

Manual gov-direct refresh — no automated provider. Edit
`config/economic_calendar.json` from:
- Fed: federalreserve.gov/monetarypolicy/fomccalendars.htm (FOMC)
- BLS: bls.gov/schedule/news_release/empsit.htm (NFP) + bls.gov/schedule/news_release/cpi.htm (CPI)
- BEA: bea.gov/news/schedule (GDP)
- ECB / BoJ / BoE: similar gov sources

The calendar's `runway_low_at_n_events` alert (configured in
settings.yaml) fires when fewer than N events remain ahead — triggers a
manual refresh reminder.

### 6.2 Model retrain (when promotion gate slips)

Only if CPCV verdict on next retrain becomes `FRAGILE` AND validation fails:

```bash
python -m src.model.run_training --primary GSPC --tune
python -m src.model.compute_baseline --primary GSPC --model models_gspc_full_kelly/production.lgb --out config/signal_baseline.json
```

Current model is production-promoted; do not retrain casually.

### 6.3 State DB backup

`scripts/backup_state_db.py` runs daily by cron/task scheduler (operator
choice). 14-day retention. Verify monthly that `data/backups/` has recent
files.

---

## 7. Discord alert playbook

| Alert | Meaning | Action |
|---|---|---|
| `[FTMO DEMO] FTMO DAILY LIMIT HIT` | Account equity fell below the day-start balance minus `daily_loss_pct` of the initial balance | Bot auto-paused. Investigate via dashboard. Clear halt flag (§4.2) only after root cause known. |
| `[FTMO DEMO] Combined exposure cap reached` | Sum of bot exposures hit 75% | New entries skipped. Healthy behavior. No action. |
| `[FTMO DEMO] BTC inner kill switch fired` | BTC position lost -4% (per-position limit) | Position closed. If recurring, pause and review trend filter. |
| `[FTMO DEMO] Forex inner kill {SYM}` | Same as BTC but for forex pair | Same response. |
| `[FTMO DEMO] BTC MT5 connection lost — halting` | 3 consecutive `is_connected()` failures | Restore MT5, clear `mt5_btc:halted` flag, restart supervisor. |
| `[FTMO DEMO] Forex MT5 connection lost — halting` | Same pattern, forex side | Clear `mt5_forex:halted`. |
| `[FTMO DEMO] Equity bot pausing after 3 FTMO fetch failures` | FTMO API down or auth issue | Verify MT5 connection, check `.env` credentials. |
| `[FTMO DEMO] Drift z-score > 3.0 auto-pause` | Live signal diverged from baseline | Reload model: dashboard → "Reload Model", or restart equity supervisor. |
| Divergence R1-R5 (§5.3) | Live vs backtest | Follow R1-R5 table. |

---

## 8. Critical Windows host configuration

The bots run 24/7 (BTC any time, equity during NYSE) so the host machine
must not sleep or hibernate:

- Settings → System → Power → Screen and sleep → "Never"
- Elevated PowerShell: `powercfg /hibernate off`

If Windows reboots:
1. Re-launch MT5 desktop
2. Re-enable Algo Trading (button must turn GREEN)
3. Re-launch the 4 supervisor terminals (or 5 with dashboard)

The supervisors do NOT auto-start on boot by design (operator preference,
see memory `feedback_no_autostart.md`).

---

## 9. Failure mode: weekend gotcha (forex)

Forex markets close Friday 17:00 ET and reopen Sunday 17:00 ET (22:00 UTC).
If the operator launches all 4 supervisors BEFORE forex reopens (e.g.,
Sunday afternoon ET), the forex bot tries to enter at the next hourly tick
and gets `MARKET_CLOSED` from MT5. Each failed attempt sends a Discord error.

Mitigations:
1. Launch after 5pm ET Sunday (preferred)
2. Start equity+BTC immediately and add forex after 22:00 UTC
3. Ignore the Discord errors — they clear automatically once forex opens

This is noise, not a safety issue.

---

## 10. Database / state recovery

### 10.1 If `data/trading.db` corrupts

```bash
# Restore from most recent backup
cp data/backups/trading.db.<YYYY-MM-DD> data/trading.db
# Stop all bots first; SQLite WAL files (-shm, -wal) should also be removed if stale
rm -f data/trading.db-shm data/trading.db-wal
# Restart supervisors
```

### 10.2 If a bot's `state` key gets desynced

Look for keys under the bot's provider scope (`mt5`, `mt5_btc`, `mt5_forex`).
Inspect:
```bash
sqlite3 data/trading.db "SELECT key, value FROM state WHERE key LIKE 'mt5_btc:%'"
```

Common state keys:
- `<provider>:halted` — empty string = not halted; any value = halted reason
- `<provider>:btc_position` (BTC bot) — JSON of current open position
- `<provider>:position:<symbol>` (forex bot) — per-pair position state
- `<provider>:risk_unrealized_pnl` — live mark-to-market

Manual fix: `UPDATE state SET value = '...' WHERE key = ...`. Use sparingly
and only when you understand the schema.

---

## 11. Pre-funded dress rehearsal

Before paying the Challenge fee and switching to live capital, run a 48-72hr
stress test to verify the alerting chain works under noise.

### 11.1 Setup (5 minutes)

```bash
# Verify Discord webhook is alive
python -m scripts.test_discord_webhook
# Expect: HTTP 204, message visible in Discord channel.

# Back up production settings
cp config/settings.yaml config/settings.production.yaml

# Merge aggressive thresholds (or replace the divergence_alert block)
# Source: config/settings.dress_rehearsal.yaml
```

The dress-rehearsal thresholds intentionally fire at near-baseline: 95%
of-pace, 1.0x slippage multiplier, 5% swap drift, narrow 95-105% trade
frequency band, 4pp floor proximity. Real-world drift WILL trip these.

### 11.2 Run for 48-72 hours

```bash
# All 4 supervisors running normally
python -m scripts.run_forever        # equity
python -m scripts.run_forever_btc    # BTC
python -m scripts.run_forever_forex  # forex
python -m scripts.run_forever_shadow # shadow

# Daily snapshot + divergence (twice daily during rehearsal for faster signal)
python -m scripts.daily_snapshot
```

Watch for:
- Discord receives every warn/alert (no silent drops)
- Dashboard divergence panel matches Discord content
- No supervisor crashes from the aggressive thresholds
- Snapshot JSON files appear in `data/divergence_snapshots/`

### 11.3 Things that SHOULD happen during rehearsal

- Multiple WARN/ALERT pings (this is the point — the chain is loud)
- Slippage warnings on any non-zero observed slippage
- P&L pace alerts when 24hr realized < 95% prorated expectation
- Trade frequency alerts on any quiet day

### 11.4 Things that SHOULD NOT happen

- Supervisor crash from divergence eval
- Discord rate-limit response (Discord allows 5 webhooks/sec; our rate is < 1/hour)
- Database lock errors when daily_snapshot runs concurrently with bots
- Stale snapshots (every day in the rehearsal window must produce one)

### 11.5 Restore production settings after rehearsal

```bash
cp config/settings.production.yaml config/settings.yaml
# Restart supervisors to pick up the production thresholds again
```

### 11.6 Pass / fail decision

PASS if all 5 rules produced at least one alert during the window AND each
alert reached Discord within 5 minutes of the snapshot run AND no supervisor
crashed AND the dashboard panel matched Discord content.

FAIL if any of the above didn't happen. Investigate before going funded.

---

## 12. References

- Strategy details + config rationale: `CLAUDE.md`
- Current model state: `models_gspc_full_kelly/promotion.json` and `cpcv_report.json`
- Memory index (decisions / research history): `~/.claude/projects/.../memory/MEMORY.md`
- Recent shipped features: `HISTORY.md`
- Backtest scripts: `scripts/test_btc_*.py`, `scripts/test_forex_*.py`, `scripts/combined_backtest.py`
