# Docs: System Architecture

Condensed reference. Full detail in `project_mapping.txt` at repo root.

## Four Layers (AESO)

```
Layer 1 — Ingestion & Features
  pipeline/ingest.py          10-min live polling (APScheduler)
  pipeline/backfill_aeso.py   Historical API backfill (chunks ≤365 days)
  pipeline/build_features.py  Materialises features table from raw_api
  pipeline/features.py        Feature computation engine

Layer 2 — Models (strict dependency order)
  models/classifier.py        XGBoost 3-class spike classifier   → classifier_output
  models/regime.jl            TVTP Markov-switching (Julia)       → regime_output
  models/garch.jl             EGARCH(1,1) (Julia)                 → garch_output
  models/har_rv.py            HAR-RV realized vol                 → har_rv_output
  models/combiner.py          Ensemble combiner v4                → ensemble_output
  models/price_forecast.py    P10–P99 quantile XGBoost            → forecast_output

Layer 3 — Backtest
  backtest/walk_forward_oos.py        Expanding-window OOS (RECOMMENDED)
  backtest/walk_forward_retail_v2.py  Strategy library (S1–S8 + ExecutionEngine)
  backtest/oos_analysis.py            Shared analysis engine (AESO + PJM)

Layer 4 — ST Forecast (parallel track, separate from backtest)
  ST_Forecast/pipeline/build_features_rt.py   Features for ST model
  ST_Forecast/models/forecast_st.py            XGBoost quantile 1h/2h forecast
  ST_Forecast/pipeline/ingest_weather.py       GFS weather (Open-Meteo)
```

## Two Databases

| | `cache.db` | `power_trading.db` |
|-|---|---|
| Location | `AESO/data/sqlite/` | `AESO/data/` |
| Used by | Dashboard, ST Forecast, refresh_live | Full backtest pipeline, all models |
| Key tables | `raw_api`, `features`, `features_st`, `forecast_st_output`, `weather_gfs` | `features`, `classifier_output`, `regime_output`, `ensemble_output`, etc. |

## Dashboard Architecture

```
React UI (Vite :5173)
    ↕ fetch /api/all
Flask api_live.py (:3001)
    ↕ sqlite3
AESO/data/sqlite/cache.db
```

## ST Forecast Data Flow

```
AESO API (pool prices + AIL)
    → backfill_aeso.py → raw_api table
    → build_features.py → features table
    → build_features_rt.py → features_st table
                                    ↓
GFS Weather (Open-Meteo)           forecast_st.py (loads pickle)
    → ingest_weather.py             ↓
    → weather_gfs table     forecast_st_output table
                                    ↓
                            query.py → dashboard
```

## Refresh Tiers

| Tier | Trigger | Steps | Duration |
|------|---------|-------|----------|
| Daily | First cycle after midnight | full `build_features` + full `build_features_rt` + `--train` | ~3 min |
| Hourly | Every cycle | `backfill_aeso` + `build_features_rt --incremental` + `ingest_weather` + `--predict` | ~30s |

## Live Trading Path (not yet active — blocked on ICE NGX feed)

```
ingest.py (10-min) → features → ensemble_output
    → decision.py (Kelly sizing, S1-S6)
    OR
    → fair_value.py (NGX spread signals, S7-S8)
```
