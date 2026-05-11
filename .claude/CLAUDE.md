# CLAUDE.md — Power Trading System Brain

Read this at the start of every session. It is the single source of truth for context,
rules, and current focus. For deep architecture detail see `.claude/docs/`.

---

## What This Project Is

Algorithmic trading research system for AESO (Alberta) electricity markets.
Generates trading signals on ICE NGX Alberta electricity futures using a multi-model ensemble.

**Status:** Backtested (36-fold OOS, 2023–2026). Live deployment blocked on ICE NGX feed.
**Top strategy:** quantile_width — Sharpe 2.58, $1,675,034 CAD total P&L.
**This is NOT deep learning.** Stack: XGBoost + EGARCH (Julia) + EVT + PCMCI+ causal discovery.

---

## Active Focus (as of 2026-05)

Primary work is on the **AESO live dashboard** and **ST Forecast sub-system**:

- `AESO/dashboard/` — React + Flask dashboard (localhost:5173)
- `AESO/ST_Forecast/` — XGBoost quantile price forecast (P10/P50/P90 for 1h/2h ahead)
- `AESO/api_live.py` — pipeline orchestrator (daily rebuild + train; every 15 min predict)
- `AESO/pipeline/backfill_aeso.py` — historical AESO data backfill

The main backtest pipeline (`run_pipeline.py`, Julia models) is complete and not under active development.

---

## Project Root Layout

```
power_trading/
├── AESO/               PRIMARY — full architecture (see docs/architecture.md)
├── PJM/                Secondary mirror; ready but needs API credentials
├── ERCOT/              STUB — not built
├── venv/               Python 3.11 virtualenv (all scripts: ..\venv\Scripts\python.exe)
├── .env                API keys: AESO_API_KEY, EIA_API_KEY
├── project_mapping.txt Authoritative full architecture reference
└── .claude/            THIS DIRECTORY
```

---

## Critical Rules

1. **OOS holdout is sacred.** `oas_holdout_start: 2025-01-01` in config. No model training
   may touch data after this date inside the backtest pipeline.

2. **Point-in-time discipline.** Every features row has `interval_ts` (observation) and
   `available_at` (published). FIX-4 halts pipeline if `available_at > bid_deadline`.
   Never remove or bypass this check.

3. **Upsert, never bulk-delete.** Raw API data in `raw_api` uses INSERT OR REPLACE.
   Never DROP or DELETE the raw_api table.

4. **Regime label alignment across folds (FIX-9).** Labels must be aligned post-fit by mean
   price ordering. Never assume label consistency between walk-forward folds.

5. **Julia models required for top Sharpe.** Skipping Julia degrades Sharpe ~2.58 → ~1.8.
   Always warn before suggesting `--skip-julia`.

6. **Working directory matters.** ST_Forecast scripts must use `-m` module syntax from
   `AESO/ST_Forecast/` so the package root is on sys.path.

---

## Databases

| DB | Path | Used by |
|----|------|---------|
| Dashboard / ST cache | `AESO/data/sqlite/cache.db` | dashboard, api_live, ST forecast |
| Main backtest | `AESO/data/power_trading.db` | run_pipeline, backtest, all Julia models |
| PJM | `PJM/data/power_trading.db` | PJM pipeline |

Both SQLite files use WAL mode. Never open with `isolation_level=None` on the backtest DB.

---

## Model Dependency Chain (strict order for backtest pipeline)

```
features  →  classifier_output (REQUIRED)
          →  regime_output     (REQUIRED; Julia)
          →  garch_output      (optional; Julia)
          →  har_rv_output     (optional)
          →  ensemble_output   (REQUIRED by backtest)
          →  forecast_output   (S7/S8 only)
          →  BACKTEST
```

ST Forecast is a parallel track — separate tables, separate pipeline, does NOT feed backtest.

---

## Dashboard Quick Reference

```powershell
# Start (ONE command — api_live.py + Vite launch together)
cd "AESO\dashboard" && npm run dev
#   API  → http://localhost:3001   (Flask, auto-refreshes every 15 min)
#   UI   → http://localhost:5173   (React / Vite)

# Stop
Get-Process node,python | Stop-Process -Force

# Fallback: old Node/Express server (if Flask has issues)
cd "AESO\dashboard" && npm run dev-node

# Manual single refresh (without starting dashboard)
cd AESO && ..\venv\Scripts\python api_live.py   # runs one cycle then serves

# Backfill 48h of historical forecasts (run once after fresh train)
cd AESO\ST_Forecast
..\..\venv\Scripts\python -m models.forecast_st --config config/st_forecast.yaml --backfill-hours 48
```

> `api_live.py` replaces both `server.js`/`query.py` and `refresh_live.py`.
> It runs daily rebuild + retrain automatically after MT midnight.
> No separate `refresh_live.py` process needed.

---

## Common Pipeline Commands

```powershell
# New machine — full ST forecast setup (6 steps, saves pickle)
cd AESO && ..\venv\Scripts\python run_pipeline.py --setup

# Daily retrain (manual — api_live.py does this automatically after midnight)
cd AESO && ..\venv\Scripts\python run_pipeline.py --retrain

# Resume after a failure at step N
cd AESO && ..\venv\Scripts\python run_pipeline.py --setup --from-step N

# Full research backtest pipeline (Julia models required)
cd AESO && ..\venv\Scripts\python run_pipeline.py --backtest --config config/aeso_current.yaml

# OOS backtest (36 folds, expanding window — recommended)
..\venv\Scripts\python backtest/walk_forward_oos.py --config config/aeso_current.yaml --run --folds 36 --parallel

# ST Forecast: build → train → predict
cd AESO\ST_Forecast
..\..\venv\Scripts\python -m pipeline.build_features_rt --config config/st_forecast.yaml
..\..\venv\Scripts\python -m models.forecast_st --config config/st_forecast.yaml --train
..\..\venv\Scripts\python -m models.forecast_st --config config/st_forecast.yaml --predict

# Causal DAG re-estimation (quarterly; next due ~2026-09-04)
cd AESO && ..\venv\Scripts\python models/causal/rpcmci.py --config config/aeso_current.yaml --run --summarise

# QA checks
..\venv\Scripts\python check/check_db.py
..\venv\Scripts\python check/diagnose_oos.py
```

---

## Module Index

| Module | Path | Purpose |
|--------|------|---------|
| skills/code_review.md | `.claude/skills/` | Code review checklist |
| skills/refactor.md | `.claude/skills/` | Safe refactoring patterns |
| skills/release.md | `.claude/skills/` | Deploy / run pipeline |
| skills/debug_pipeline.md | `.claude/skills/` | Pipeline debugging workflow |
| hooks/guardrails.md | `.claude/hooks/` | Hard rules, automatic checks |
| hooks/pre_edit.md | `.claude/hooks/` | Pre-edit verification checklist |
| docs/architecture.md | `.claude/docs/` | Condensed system architecture |
| docs/dashboard.md | `.claude/docs/` | Dashboard internals and data flow |
| docs/dependencies.md | `.claude/docs/` | Cross-module dependency map |
| docs/known_issues.md | `.claude/docs/` | Full issue tracker |
| docs/backtest_report.md | `.claude/docs/` | Full OOS backtest results (36-fold, 2023–2026) |
| docs/aeso_rules.md | `.claude/docs/` | AESO market rules and product reference |
| src/start_dashboard.ps1 | `.claude/src/` | Start the live dashboard |
| src/run_refresh.ps1 | `.claude/src/` | Run the hourly pipeline |
| src/health_check.py | `.claude/src/` | System health check script |
