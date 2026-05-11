# AESO Live Dashboard — Operations Guide

This covers everything needed to get the AESO live dashboard running on a new machine,
plus daily operations and troubleshooting.

---

## 1. Prerequisites

Install these on the new machine before anything else:

| Software | Version | Notes |
|----------|---------|-------|
| Python | **3.11.x** | Do NOT use 3.12+ — tigramite has compatibility constraints |
| Node.js | 18+ | For the React/Vite dashboard |

---

## 2. New Machine Setup

There are two tracks depending on whether you have an existing copy of the project.

---

### Track A — Moving from another machine (copy entire folder from Git)

Copy the entire `power_trading/` folder to the new machine as-is. All data, databases,
raw CSVs, model pickle, and `.env` are preserved in the copy.

The only things that cannot transfer between machines are the `venv/` and
`AESO/dashboard/node_modules/` directories — these contain compiled binaries tied to the
OS. Recreate them:

```powershell
# From project root (power_trading/)
python -m venv venv
venv\Scripts\pip install -r requirements.txt

cd AESO\dashboard
npm install
cd ..\..
```

That's it. Skip to [Section 3 — Starting the Dashboard](#3-starting-the-dashboard).

---

### Track B — Fresh install with no existing data

Use this only when there is no prior copy of the project to copy from.

#### B1. Create environment

```powershell
# From project root (power_trading/)
python -m venv venv
venv\Scripts\pip install -r requirements.txt

cd AESO\dashboard
npm install
cd ..\..
```

#### B2. API keys

```powershell
copy .env.example .env
```

Fill in `.env`:

```
AESO_API_KEY=<your key>        # developer-apim.aeso.ca — subscribe to CSD v2, Pool Price, EMO
AESO_BASE_URL=https://apimgw.aeso.ca/public
EIA_API_KEY=<your key>         # api.eia.gov — free registration
OPEN_METEO_BASE_URL=https://api.open-meteo.com/v1
```

#### B3. Run the setup pipeline

Backfills historical data, builds all features, trains the XGBoost model, and generates
the first 48h of forecast history for the chart.

```powershell
cd AESO
..\venv\Scripts\python run_pipeline.py --setup
```

| Step | Name | What it does |
|------|------|--------------|
| 1 | Backfill prices | Pulls full historical pool prices + AIL from AESO API into `cache.db` |
| 2 | Build features | Computes all engineered features (`raw_api` → `features` table) |
| 3 | Backfill weather | Pulls historical GFS weather forecasts into `weather_gfs` table |
| 4 | Build ST features | Joins features + weather into `features_st` table |
| 5 | Train ST model | Trains XGBoost P10/P50/P90 quantile models, saves `st_forecast_models.pkl` |
| 6 | Backfill 48h forecasts | Generates forecast overlay rows for the dashboard price chart |

**If a step fails**, fix the issue and resume:

```powershell
..\venv\Scripts\python run_pipeline.py --setup --from-step <N>
```

#### B4. Optional: backfill load outage data

Adds the `load_outage_mw` feature (AESO history from 2013). Run before step 5 if you want it:

```powershell
cd AESO
..\venv\Scripts\python pipeline\ingest_load_outage.py
```

Then resume from step 4: `..\venv\Scripts\python run_pipeline.py --setup --from-step 4`

#### B5. Post-setup QA

```powershell
cd AESO
..\venv\Scripts\python check\check_db.py
..\venv\Scripts\python check\check_st_model.py
```

---

## 3. Starting the Dashboard

### 3a. Initialize the dev environment (every new terminal session)

Run this once from the project root before anything else. It activates the venv, fixes
the npm PATH, and confirms Python + Node versions:

```powershell
.\dev.ps1
```

### 3b. Launch the dashboard

One command starts both the API server and the UI:

```powershell
cd AESO\dashboard
npm run dev
```

| Process | Port | Role |
|---------|------|------|
| `api_live.py` (Flask) | 3001 | Data API + auto-refresh pipeline |
| Vite (React) | 5173 | Dashboard UI |

Open in browser: **http://localhost:5173**

> `api_live.py` replaces the old `server.js` / `query.py` / `refresh_live.py` split.
> You do not need to run those separately.

**Fallback** — if Flask has issues, use the legacy Node/Express server:

```powershell
npm run dev-node
```

---

## 4. What Runs Automatically

Once the dashboard is running, `api_live.py` handles everything:

| Schedule | Task |
|----------|------|
| Every 15 min | Live CSD pull → incremental ST features → weather → predict |
| Daily (after MT midnight) | Full features rebuild + model retrain |

You do not need to manually trigger retrains during normal operation.

---

## 5. Stopping

```powershell
Get-Process node,python | Stop-Process -Force
```

Or press `Ctrl+C` in the terminal where `npm run dev` is running.

---

## 6. Daily / Manual Operations

### Force a refresh immediately

```powershell
Invoke-WebRequest -Method POST http://localhost:3001/api/refresh
```

### Manual retrain (if needed outside normal schedule)

```powershell
cd AESO
..\venv\Scripts\python run_pipeline.py --retrain
```

Retrain steps mirror setup steps 1–6 but use incremental pulls instead of full backfills.
The dashboard can stay running while this runs.

### Single refresh cycle (no UI)

Runs one full hourly pipeline cycle and then starts the API server, without launching the UI.
Useful for testing or running in headless environments:

```powershell
cd AESO
..\venv\Scripts\python api_live.py
```

### Health check

```powershell
cd AESO
..\venv\Scripts\python ..\\.claude\src\health_check.py
```

### Model diagnostics + QA

```powershell
cd AESO
..\venv\Scripts\python check\check_st_model.py
..\venv\Scripts\python check\check_db.py
```

---

## 7. Troubleshooting

| Symptom | Fix |
|---------|-----|
| Red status / stale data in UI | Check terminal for `FAILED`; run force refresh |
| Missing forecast lines on chart | Run `--retrain` then backfill: `--predict --backfill-hours 48` |
| Forecasts look too high | Rebuild `features_st` then retrain |
| No prices shown at all | Rebuild features (step 2 of setup) |
| Port 3001 already in use | Kill existing Node/Python: `Get-Process node,python \| Stop-Process -Force` |
| Setup failed at step N | Fix the error, then: `run_pipeline.py --setup --from-step N` |

### Manual backfill of 48h forecast history

Run this once after any fresh retrain if the chart overlay is blank:

```powershell
cd AESO\ST_Forecast
..\..\venv\Scripts\python -m models.forecast_st --config config/st_forecast.yaml --backfill-hours 48
```

---

## 8. Key Files

| File | Path | Purpose |
|------|------|---------|
| `api_live.py` | `AESO/` | Main server — Flask API + refresh pipeline orchestrator |
| `run_pipeline.py` | `AESO/` | Setup + retrain pipeline runner |
| `forecast_st.py` | `AESO/ST_Forecast/models/` | Train / predict XGBoost quantile model |
| `build_features.py` | `AESO/pipeline/` | Full features rebuild from raw AESO data |
| `build_features_rt.py` | `AESO/ST_Forecast/pipeline/` | Incremental ST features update |
| `health_check.py` | `.claude/src/` | System diagnostics script |
| `cache.db` | `AESO/data/sqlite/` | Dashboard SQLite database |
| `st_forecast_models.pkl` | `AESO/ST_Forecast/models/saved/` | Trained model pickle |
| `.env` | `power_trading/` | API keys (never commit) |
| `st_forecast.yaml` | `AESO/ST_Forecast/config/` | Model config — features, quantiles, XGB params |
| `aeso_current.yaml` | `AESO/config/` | Main pipeline config |