# Docs: Dashboard Internals

## Stack

- **Frontend:** React + Recharts + Vite (port 5173)
- **Backend:** Flask `api_live.py` (port 3001) — single endpoint `GET /api/all`
- **DB:** `AESO/data/sqlite/cache.db`

## API Response Shape

```json
{
  "status":   [ { "id", "ok", "label", "detail", "command" } ],
  "history":  [ { "ts", "price", "forecastPrice", "ail", "supplyC", ... } ],
  "forecast": [ { "ts", "horizonH", "p10", "p50", "p90", "predictedAt" } ],
  "weather":  { "ts", "temp", "feelsLike", "wind80m", "solar", ... },
  "signals":  { "regime", "spikeProbability", "regimeTs", "classifierTs" }
}
```

## Critical: Forecast Timestamps

`forecast_st_output` stores `interval_ts` = the **observation** base row the model used.
`horizon_h` = hours ahead being predicted.

**Actual target time = `interval_ts + horizon_h hours`**

`api_live.py` `_build_forecast()` must compute this offset:
```python
base      = datetime.fromisoformat(str(interval_ts))
actual_ts = (base + timedelta(hours=int(horizon_h))).strftime("%Y-%m-%d %H:%M:%S")
```

Without this, both horizons share the same chart timestamp and collapse to a single point.

## Critical: Cursor vs Connection

`conn.description` does not exist in sqlite3. Always use:
```python
cur = conn.execute("SELECT ...")
row = cur.fetchone()
desc = [d[0] for d in cur.description]   # correct
```

## Chart Data Merge (App.jsx)

```javascript
// 1. Last 24h of actual prices
const recentHistory = history.slice(-24)
const cutoffMs = recentHistory.length ? toMs(recentHistory[0].ts) : 0

// 2. Merge history + forecast by timestamp
const map = new Map()
recentHistory.forEach(r => map.set(r.ts, { ts, price, aeso }))
forecast.forEach(fc => {
  if (toMs(fc.ts) < cutoffMs) return          // drop stale forecast rows
  const existing = map.get(fc.ts) ?? { ts: fc.ts }
  map.set(fc.ts, { ...existing, p10, p50, p90 })
})

// 3. Sort — must parse space-separated MPT strings
const toMs = ts => new Date(String(ts).replace(' ', 'T')).getTime()
const data = [...map.values()].sort((a, b) => toMs(a.ts) - toMs(b.ts))
```

## Metric Card Forecast Lookup

```javascript
// forecast items have horizonH (not horizon)
const fcs = Object.fromEntries(forecast.map(f => [f.horizonH, f]))
const fc1  = fcs[1]   // 1h ahead
const fc2  = fcs[2]   // 2h ahead
```

## Staleness Thresholds (api_live.py _build_status)

| Check | Stale after |
|-------|-------------|
| features table | 25 hours |
| weather_gfs | 12 hours |
| forecast_st_output | 8 hours |

## Start / Stop

```powershell
# Start
cd AESO\dashboard && npm run dev

# Stop
Get-Process node,python -ErrorAction SilentlyContinue | Stop-Process -Force
```
