# Docs: Module Dependency Map

## Cross-Market Imports (AESO ← PJM)

```
PJM/backtest/walk_forward_oos.py      → AESO/backtest/oos_analysis.py
PJM/backtest/walk_forward_oos_roll.py → AESO/backtest/oos_analysis.py
PJM/backtest/walk_forward_pjm.py      → AESO/pipeline/build_contract_prices.py
```

Any change to `oos_analysis.py` or `build_contract_prices.py` affects PJM too.

## AESO Internal Imports

```
AESO/backtest/walk_forward_oos.py      → AESO/backtest/oos_analysis.py
AESO/backtest/walk_forward_oos_roll.py → AESO/backtest/oos_analysis.py
AESO/backtest/walk_forward_retail_v2.py → AESO/pipeline/build_contract_prices.py

AESO/check/check_signals_v2.py  → AESO/backtest/walk_forward_retail_v2.py
AESO/check/test_with_history.py → AESO/backtest/walk_forward_retail_v2.py
AESO/check/test_fold31_both.py  → AESO/backtest/walk_forward_oos.py
                                → AESO/backtest/walk_forward_oos_roll.py
                                → AESO/backtest/oos_analysis.py
```

## ST_Forecast Imports

```
AESO/ST_Forecast/run_st_pipeline.py       → models/forecast_st.py
                                           → pipeline/ingest_weather.py
                                           → pipeline/build_features_rt.py

AESO/ST_Forecast/pipeline/ingest_weather.py → pipeline/backfill_weather.py

AESO/ST_Forecast/analysis/phase1.py       → pipeline/build_features_rt.py
AESO/ST_Forecast/analysis/phase6.py       → pipeline/build_features_rt.py
AESO/ST_Forecast/analysis/phase7.py       → pipeline/build_features_rt.py

AESO/ST_Forecast/analysis/tune_halflife.py   → models/forecast_st.py
AESO/ST_Forecast/analysis/tune_min_train.py  → models/forecast_st.py
AESO/ST_Forecast/analysis/tune_naive_blend.py → models/forecast_st.py
AESO/ST_Forecast/analysis/tune_xgb_params.py → models/forecast_st.py
```

## Dashboard Call Chain

```
App.jsx → fetch /api/all → api_live.py (Flask) → cache.db
```

`api_live.py` reads: `features`, `forecast_st_output`, `weather_gfs`, `raw_api`,
                     `classifier_output` or `classifier_output_oos`,
                     `regime_output` or `regime_output_backup`

## DB Table Ownership

| Table | Written by | Read by |
|-------|-----------|---------|
| `raw_api` | `ingest.py`, `backfill_aeso.py` | `build_features.py` |
| `features` | `build_features.py` | All models, `build_features_rt.py`, `query.py` |
| `features_st` | `build_features_rt.py` | `forecast_st.py` |
| `forecast_st_output` | `forecast_st.py` | `query.py` |
| `weather_gfs` | `ingest_weather.py`, `backfill_weather.py` | `build_features_rt.py`, `query.py` |
| `classifier_output` | `classifier.py` | `combiner.py`, `query.py` |
| `regime_output` | `regime.jl` | `combiner.py`, `query.py` |
| `ensemble_output` | `combiner.py` | `walk_forward_retail_v2.py` |
| `forecast_output` | `price_forecast.py` | `walk_forward_retail_v2.py` (S7/S8) |
| `fair_value_output` | `fair_value.py` | live trading signals |
