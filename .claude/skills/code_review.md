# Skill: Code Review

## Layer Identification
- **Layer 1 — Ingestion/Features:** `pipeline/ingest.py`, `build_features.py`, `features.py`
- **Layer 2 — Models:** `classifier.py`, `regime.jl`, `garch.jl`, `combiner.py`, `price_forecast.py`
- **Layer 3 — Backtest:** `walk_forward_*.py`, `oos_analysis.py`
- **Layer 4 — ST Forecast:** `ST_Forecast/pipeline/`, `ST_Forecast/models/`
- **Dashboard:** `AESO/dashboard/`

## Data Integrity
- No lookahead bias: feature at row T must not use data published after T (`available_at` vs `interval_ts`)
- No OOS contamination: no training step touches rows after `oas_holdout_start: 2025-01-01`
- Raw API writes use INSERT OR REPLACE — never bulk DELETE `raw_api`
- Timestamp formats: AESO is MPT naive `"YYYY-MM-DD HH:MM:SS"`. `csd_hist` is `"M/D/YYYY H:MM"`. `csd` real-time has UTC offset — strip with `replace(tzinfo=None)` + `floor("H")` before joining

## Model Changes
- Regime label alignment preserved (FIX-9): labels ordered by mean price post-fit
- New features checked for leakage via `validate.py`
- XGBoost quantile models use `objective='reg:quantileerror'`; classifier uses `multi:softprob`
- Combiner graceful degrade still works when garch/har_rv missing

## Pipeline / Orchestration
- ST_Forecast scripts run from `AESO/ST_Forecast/` with `-m` flag
- `build_features_rt --incremental` loads ≥30 context rows for lag-24 accuracy
- `refresh_live.py` daily flag uses `date.today()` (not datetime) for midnight reset
- `backfill_aeso.py` end_date is `date.today()` (not `date.today() - 1`)

## Dashboard
- `query.py` uses `cur.description` (cursor attribute), not `conn.description`
- Forecast chart timestamps = `interval_ts + horizon_h hours` (actual target time)
- Chart sort/filter uses `toMs(ts)` with `.replace(' ', 'T')` — handles MPT space-separated strings
