# Hooks: Guardrails

Hard rules. These apply automatically to every session without being asked.

## Automatic Checks Before Any Edit

### Editing `build_features.py` or `features.py`
- Confirm no new column reads data published after `interval_ts` (lookahead)
- Confirm the `features` table column list in `query.py` `build_history()` is updated if columns change
- Confirm `build_features_rt.py` feature joins still work if `features` schema changes

### Editing `build_features_rt.py`
- After any schema change to `features_st`, the saved model pickle is stale — user must retrain
- `--incremental` mode requires CONTEXT ≥ 30 rows; do not reduce this below 26 (lag-24 + 2 targets)
- `_apply_features()` must remain side-effect free (no DB writes) — only `build_features_st()` and `build_features_st_incremental()` write to DB

### Editing `forecast_st.py`
- `PRIMARY KEY (interval_ts, horizon_h)` — upsert on both columns, not just interval_ts
- `interval_ts` stored is the observation base row, not the target hour
  The target hour = `interval_ts + horizon_h`. `query.py` must apply this offset when rendering the chart
- After training changes, run `--backfill-hours 48` to repopulate historical forecast overlay

### Editing `walk_forward_retail_v2.py` or `oos_analysis.py`
- STOP. These are shared by AESO and PJM. Any change affects 36-fold backtest results.
- Confirm change is intentional and note the expected Sharpe impact before proceeding.

### Editing `walk_forward_oos.py` (either market)
- OOS holdout `2025-01-01` must never be moved forward
- Fold boundaries must remain in the same expanding-window logic

### Editing `combiner.py`
- Combiner must never FATAL on missing garch/har_rv — graceful degrade to modifier=1.0
- FATAL is only acceptable when `classifier_output` is missing

### Editing Dashboard (`query.py`, `server.js`, `App.jsx`)
- `query.py` reads from `AESO/data/sqlite/cache.db` — not `power_trading.db`
- `build_forecast()` must group by `(interval_ts, horizon_h)` — not just `interval_ts`
- `build_weather()` and `build_signals()` must use `cur.description`, not `conn.description`

## Things That Must Never Happen

| Action | Why |
|--------|-----|
| DROP TABLE raw_api | Destroys all historical API payloads; no recovery |
| Train any model on data after 2025-01-01 in backtest | OOS contamination |
| Remove FIX-4 available_at check | Re-introduces lookahead bias |
| Remove FIX-9 regime label alignment | Fold results become inconsistent |
| Push API keys (.env) to version control | Security |
| Run `walk_forward_oos.py` without `--run` flag confirmed | Accidental 36-fold re-run takes hours |
