# Skill: Debug Pipeline

Systematic workflow for diagnosing pipeline failures.

## Dashboard Shows Wrong/Stale Data

1. Check status banner in UI — it lists which tables are stale and what command to run
2. Check `features` table freshness:
   ```powershell
   cd AESO
   ..\venv\Scripts\python -c "import sqlite3; c=sqlite3.connect('data/sqlite/cache.db'); print(c.execute('SELECT MAX(interval_ts) FROM features').fetchone())"
   ```
3. If features stale → run `build_features.py`
4. If forecast stale → run `build_features_rt --incremental` then `forecast_st --predict`
5. If weather stale → run `ingest_weather`

## Forecast Shows Wrong Values (e.g., $90 when actual is $20)

Cause: `features_st` is stale — the model is predicting from an old market state.

```powershell
cd AESO\ST_Forecast
# Check features_st max timestamp
..\..\venv\Scripts\python -c "import sqlite3; c=sqlite3.connect('../data/sqlite/cache.db'); print(c.execute('SELECT MAX(interval_ts) FROM features_st').fetchone())"
# If stale, rebuild
..\..\venv\Scripts\python -m pipeline.build_features_rt --config config/st_forecast.yaml
..\..\venv\Scripts\python -m models.forecast_st --config config/st_forecast.yaml --predict
```

## ModuleNotFoundError for ST_Forecast Scripts

Cause: running script directly instead of as a module, or wrong working directory.

```powershell
# WRONG
python AESO/ST_Forecast/pipeline/ingest_weather.py

# CORRECT — must be in ST_Forecast/ and use -m
cd AESO\ST_Forecast
..\..\venv\Scripts\python -m pipeline.ingest_weather --config config/st_forecast.yaml
```

## features Table Stuck at Old Date (e.g., Jan 31 2026)

Cause: CSD generation data (`csd_hist`) gap — the inner join with CSD limited output.
Fix: `build_features.py` now uses left join + 95-day ffill. Run a fresh rebuild.

If gap persists after rebuild, check `csd_hist` max timestamp:
```python
conn.execute("SELECT MAX(interval_ts) FROM raw_api WHERE source='csd_hist'").fetchone()
```
If `csd_hist` is old, new CSD CSV files need to be loaded manually via `load_csd_csv.py`.
Real-time `csd` source fills the gap via ffill for up to 95 days.

## Timezone Errors When Joining CSD Sources

Symptom: `TypeError: Cannot compare tz-naive and tz-aware datetime`

Cause: `csd` real-time source stores timestamps with UTC offset; `csd_hist` is TZ-naive MPT.

Fix in `build_features.py`:
```python
ts_parsed = pd.to_datetime(p.get("timestamp_mpt", ts))
if getattr(ts_parsed, "tzinfo", None) is not None:
    ts_parsed = ts_parsed.replace(tzinfo=None)
ts_parsed = ts_parsed.floor("H")
```

## backfill_aeso.py Not Fetching Today's Prices

Fixed: end_date was `date.today() - timedelta(days=1)`. Now `date.today()`.
If prices are still missing, check `AESO_API_KEY` in `.env`.

## Forecast Chart Lines Not Appearing / Connecting Wrong Points

- Old forecast rows (e.g., from Jan 31) can stretch the x-axis — they get filtered by `cutoffMs` in `PriceChart`
- `connectNulls` must be set on P10/P50/P90 lines for continuity across sparse history
- `interval_ts + horizon_h hours` is the actual chart timestamp, not `interval_ts` alone
