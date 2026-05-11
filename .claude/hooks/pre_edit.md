# Hooks: Pre-Edit Checklist

Run through the relevant section before editing any critical file.

## Any Pipeline File

- [ ] Which DB does this write to? (`cache.db` vs `power_trading.db` — they are separate)
- [ ] Does this file have callers listed in `docs/dependencies.md`? Check them.
- [ ] Is this file imported by OOS runners? If yes, flag it before editing.

## `pipeline/build_features.py`

- [ ] Read the existing column list before adding/removing anything
- [ ] After change: run `check/check_features_coverage.py` to verify completeness
- [ ] After column change: update `query.py` `build_history()` `want` list if needed
- [ ] After schema change: `build_features_rt.py` and saved model pickle may be stale

## `ST_Forecast/pipeline/build_features_rt.py`

- [ ] `_apply_features(df, conn)` must return df — no DB side effects inside it
- [ ] Incremental mode loads last `n_update + CONTEXT` rows — verify CONTEXT ≥ 30
- [ ] After any column addition: retrain model (`--train`) — pickle stores feature_cols list

## `ST_Forecast/models/forecast_st.py`

- [ ] `_write_forecast()` PK is `(interval_ts, horizon_h)` — upsert on both
- [ ] `predict()` stores base `interval_ts`, not target time — `query.py` adds the offset
- [ ] After training logic changes: delete old `.pkl` to force clean retrain

## `dashboard/query.py`

- [ ] `build_forecast()` must GROUP BY `(interval_ts, horizon_h)` and compute `actual_ts = base + horizon_h hours`
- [ ] `build_history()` LIMIT is 48 — frontend slices to 24; don't reduce below 48
- [ ] All cursor usage: assign `cur = conn.execute(...)` then use `cur.description`

## `dashboard/src/App.jsx`

- [ ] `toMs(ts)` helper must use `.replace(' ', 'T')` for MPT space-separated strings
- [ ] Forecast cutoff filter uses `toMs()` numeric comparison
- [ ] `fcs` lookup uses `f.horizonH` (not `f.horizon`)
- [ ] Chart data sort uses `toMs(a.ts) - toMs(b.ts)`

## `backtest/walk_forward_retail_v2.py`

- [ ] This file is shared — PJM imports it too
- [ ] Holiday calendar expires end of 2026 — flag if touching date logic
- [ ] Strategy definitions (S1-S8) are the source of truth for all backtest runs
