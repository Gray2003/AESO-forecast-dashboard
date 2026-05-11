# Skill: Release / Deploy Pipeline

Step-by-step procedures for running the pipeline end-to-end.

## Live Dashboard (Daily Use)

```powershell
# 1. Start dashboard
cd "C:\Users\User\Downloads\Power Project (self)\power_trading\AESO\dashboard"
npm run dev
# Open http://localhost:5173

# 2. Start hourly refresh (separate terminal)
cd "C:\Users\User\Downloads\Power Project (self)\power_trading\AESO"
..\venv\Scripts\python refresh_live.py
```

`refresh_live.py` automatically runs the daily rebuild+train on first cycle each day,
then switches to fast hourly updates (backfill + incremental features + weather + predict).

## Full AESO Backtest Pipeline

```powershell
cd "C:\Users\User\Downloads\Power Project (self)\power_trading\AESO"

# Step 1: Features (gateway — nothing works without this)
..\venv\Scripts\python pipeline/build_features.py --config config/aeso_current.yaml

# Step 2: All models + ensemble (run_pipeline covers steps 1-8)
..\venv\Scripts\python run_pipeline.py --config config/aeso_current.yaml

# Step 3: OOS backtest (36 folds, ~2-3 hours)
..\venv\Scripts\python backtest/walk_forward_oos.py --config config/aeso_current.yaml --run --folds 36 --parallel
```

Without Julia (Sharpe degrades ~2.58 → ~1.8):
```powershell
..\venv\Scripts\python run_pipeline.py --config config/aeso_current.yaml --skip-julia
```

Resume from a specific step:
```powershell
..\venv\Scripts\python run_pipeline.py --config config/aeso_current.yaml --from-step 7
```

## ST Forecast Sub-System (First-Time Setup)

```powershell
cd "C:\Users\User\Downloads\Power Project (self)\power_trading\AESO\ST_Forecast"

# 1. Backfill weather history
..\..\venv\Scripts\python -m pipeline.backfill_weather --config config/st_forecast.yaml

# 2. Build full features_st
..\..\venv\Scripts\python -m pipeline.build_features_rt --config config/st_forecast.yaml

# 3. Train model (saves pickle)
..\..\venv\Scripts\python -m models.forecast_st --config config/st_forecast.yaml --train

# 4. Backfill 48h of historical predictions for chart overlay
..\..\venv\Scripts\python -m models.forecast_st --config config/st_forecast.yaml --backfill-hours 48

# 5. Predict current
..\..\venv\Scripts\python -m models.forecast_st --config config/st_forecast.yaml --predict
```

## Refresh Schedule Summary

| Frequency | What runs | Time |
|-----------|-----------|------|
| Once daily (first cycle after midnight) | `build_features` + `build_features_rt` + `--train` | ~3 min |
| Every hour | `backfill_aeso` + `build_features_rt --incremental` + `ingest_weather` + `--predict` | ~30s |
| Quarterly | Causal DAG re-estimation (`rpcmci.py`) | ~1 hour |
| Annually (before Jan) | Update holiday calendar in `walk_forward_retail_v2.py` | manual |
