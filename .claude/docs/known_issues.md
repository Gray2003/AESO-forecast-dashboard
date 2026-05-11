# Docs: Known Issues

## Blocking — Live Deployment

**ICE NGX live data feed not integrated.**
Backtest uses synthesised contract prices. Live trading needs real broker/exchange API.
No workaround. Blocked until feed is obtained.

## Open Model Issues

**P50 bias +$16–23/MWh (systematic overestimation).**
Causes: gas crisis training data (2021-2022 high-price period inflates learned price levels);
risk premium not stripped from forward prices.
Tried: conformal calibration, EVT correction. Neither resolved it.
Planned: rolling 12-month retrain window, per-period bias correction term.

**P10–P90 coverage slightly below 80%.**
Target is 80%; actual is 78.9–79.7%, concentrated in spike periods.
Planned: regime-stratified conformal calibration.

**PCMCI+ sometimes prunes known causal variables.**
Workaround: `patch_dag.py` force-adds `supply_cushion`, `ramp_deficit`, `gas_gen`, `wind_gen` post-estimation.
Planned: rank-based test statistics less sensitive to fractional differencing.

## Operational / Maintenance

**Holiday calendar hardcoded through 2026.**
File: `AESO/backtest/walk_forward_retail_v2.py`.
Action required before January 2027.

**Causal DAG re-estimation due ~2026-09-04.**
Run quarterly: `python models/causal/rpcmci.py --config config/aeso_current.yaml --run --summarise`
Then apply patches: `python patch_dag.py --config config/aeso_current.yaml`

**CSD generation data gap Feb–May 2026.**
`csd_hist` only goes to 2026-01-31 (manual CSV download from AESO Box required).
Workaround active: left join + 95-day forward fill on generation columns in `build_features.py`.
Real-time `csd` source partially fills the gap.

**Julia dependency risk.**
If Julia unavailable: Sharpe degrades ~2.58 → ~1.8. Use `--skip-julia` flag.
Planned: Docker/conda-lock for reproducible Julia environment.

**REM 2027 config is unvalidated placeholder.**
`AESO/config/aeso_rem.yaml` exists but has not been validated.
Do not use for any production run.

**Spread (S2) and Superpeak (S3) strategies underperform.**
S2 Sharpe: 0.32, S3 Sharpe: 0.49. Below threshold for live deployment.
Candidates for removal from production run.

## Resolved (FIX History)

| Fix | Description |
|-----|-------------|
| FIX-4 | Feature leakage audit — `available_at > bid_deadline` check added |
| FIX-8 | OOS window strictly separated from training data |
| FIX-9 | Regime label alignment across folds by mean-price ordering |
| FIX-22 | APScheduler replaced schedule library (non-blocking polling) |
| FIX-26 | Structural break detection halts live entries on regime shift |
| FIX-27 | Assets table from CSD max_capability (replaced rolling-max proxy) |
| FIX-28 | `check_data_freshness()` blocks live trading if data stale |
| Dashboard | `backfill_aeso.py` end_date was `today - 1`; fixed to `today` |
| Dashboard | `build_features.py` inner join with CSD limited features to Jan 31; fixed to left join + ffill |
| Dashboard | `forecast_st_output` both horizons shared same chart timestamp; fixed with `+horizon_h` offset |
| Dashboard | `features_st` not updated in hourly cycle; fixed with `build_features_rt --incremental` |
