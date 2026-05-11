"""
AESO/api_live.py — Self-contained live API server for the React dashboard.

Replaces server.js + query.py + refresh_live.py in one process:
  - Daily cycle  (once after MT midnight): full features rebuild + model retrain
  - Hourly cycle (every 55 min):           live CSD → backfill → features_st incr → weather → predict
  - Flask on :3001                          serves /api/all to the React frontend

Usage:
    cd AESO
    ..\venv\Scripts\python api_live.py

    Or just:  cd dashboard && npm run dev    (starts this + Vite together)
"""

import json
import math
import os
import re
import sqlite3
import subprocess
import threading
import time

try:
    import requests as _requests
    _REQUESTS_OK = True
except ImportError:
    _REQUESTS_OK = False
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from flask import Flask, jsonify


HERE      = Path(__file__).resolve().parent          # AESO/
ROOT      = HERE.parent                              # power_trading/

# Load .env so AESO_API_KEY is available without requiring python-dotenv
def _load_dotenv():
    env_file = ROOT / ".env"
    if not env_file.exists():
        return
    for line in env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))
_load_dotenv()
ST        = HERE / "ST_Forecast"
PYTHON    = str(ROOT / "venv" / "Scripts" / "python.exe")
DB_PATH   = HERE / "data" / "sqlite" / "cache.db"
MODEL_PKL = ST / "models" / "saved" / "st_forecast_models.pkl"
DAILY_FLAG = HERE / ".last_daily"

MT = ZoneInfo("America/Edmonton")

HOURLY_INTERVAL = 15 * 60   # seconds between refresh cycles


DAILY_STEPS = [
    ("build_features",    [PYTHON, "pipeline/build_features.py",       "--config", "config/aeso_current.yaml"], HERE),
    ("build_features_st", [PYTHON, "-m", "pipeline.build_features_rt", "--config", "config/st_forecast.yaml"],  ST),
    ("train",             [PYTHON, "-m", "models.forecast_st",         "--config", "config/st_forecast.yaml", "--train"], ST),
]

HOURLY_STEPS = [
    ("csd",         [PYTHON, "pipeline/ingest.py",                  "--config", "config/aeso_current.yaml", "--test-fetch", "--source", "csd"],       HERE),
    ("smp",         [PYTHON, "pipeline/ingest.py",                  "--config", "config/aeso_current.yaml", "--test-fetch", "--source", "smp_live"],  HERE),
    ("backfill",    [PYTHON, "pipeline/backfill_aeso.py",           "--config", "config/aeso_current.yaml"],                    HERE),
    ("features_st", [PYTHON, "-m", "pipeline.build_features_rt",   "--config", "config/st_forecast.yaml", "--incremental"],    ST),
    ("weather",     [PYTHON, "-m", "pipeline.ingest_weather",       "--config", "config/st_forecast.yaml"],                     ST),
    ("predict",     [PYTHON, "-m", "models.forecast_st",            "--config", "config/st_forecast.yaml", "--predict"],        ST),
]


_last_refresh: datetime | None = None
_refresh_running = False
_lock = threading.Lock()


def _needs_daily() -> bool:
    today = datetime.now(MT).date()
    if not DAILY_FLAG.exists():
        return True
    try:
        last = date.fromisoformat(DAILY_FLAG.read_text().strip())
        return last < today
    except Exception:
        return True


def _mark_daily():
    DAILY_FLAG.write_text(datetime.now(MT).date().isoformat())


def _run_steps(steps: list) -> bool:
    """Run a list of (label, cmd, cwd) steps. Returns True if all succeeded."""
    all_ok = True
    for label, cmd, cwd in steps:
        t0 = time.perf_counter()
        try:
            r  = subprocess.run(cmd, cwd=str(cwd), timeout=600)
            ok = r.returncode == 0
            status = "OK" if ok else f"FAILED ({r.returncode})"
        except subprocess.TimeoutExpired:
            ok     = False
            status = "TIMEOUT (>600s)"
        except Exception as e:
            ok     = False
            status = f"ERROR: {e}"
        elapsed = time.perf_counter() - t0
        print(f"    {label:<18} {status}  ({elapsed:.1f}s)", flush=True)
        if not ok:
            all_ok = False
    return all_ok


def _run_cycle(force: bool = False):
    """One full refresh. force=True bypasses daily-flag check (used on startup)."""
    global _last_refresh, _refresh_running

    with _lock:
        if _refresh_running:
            return
        _refresh_running = True

    try:
        now = datetime.now(MT)
        print(f"\n{'='*52}", flush=True)
        print(f"  Refresh  {now.strftime('%Y-%m-%d %H:%M:%S')} MT{' [CATCHUP]' if force else ''}", flush=True)
        print(f"{'='*52}", flush=True)

        if force or _needs_daily():
            print("  [daily] full rebuild + retrain ...", flush=True)
            ok = _run_steps(DAILY_STEPS)
            if ok:
                _mark_daily()

        print("  [hourly] fast path ...", flush=True)
        # Build backfill step with a 2-day rolling window so it only fetches
        # today's unsettled prices, not 3 years of already-cached data.
        two_days_ago = (datetime.now(MT).date() - timedelta(days=2)).isoformat()
        hourly_steps = [
            s if s[0] != "backfill" else
            ("backfill", [PYTHON, "pipeline/backfill_aeso.py",
                          "--config", "config/aeso_current.yaml",
                          "--start", two_days_ago], HERE)
            for s in HOURLY_STEPS
        ]
        _run_steps(hourly_steps)

        # Scrape real-time SMP directly (public page, no API key, ~zero lag)
        _scrape_ets_smp()

        _last_refresh = datetime.now(MT)
        print(f"  Done — next in ~{HOURLY_INTERVAL // 60} min\n", flush=True)

    finally:
        with _lock:
            _refresh_running = False


def _background_loop():
    try:
        _run_cycle(force=True)   # always catch up fully on startup
    except Exception as e:
        print(f"[loop] startup error: {e}", flush=True)
    while True:
        time.sleep(HOURLY_INTERVAL)
        try:
            _run_cycle()
        except Exception as e:
            print(f"[loop] error (continuing): {e}", flush=True)


def _float(v):
    if v is None:
        return None
    try:
        f = float(v)
        return None if (math.isnan(f) or math.isinf(f)) else f
    except (TypeError, ValueError):
        return None


def _age_hours(ts_str) -> float:
    if not ts_str:
        return float("inf")
    try:
        ts = datetime.fromisoformat(str(ts_str).replace("Z", "+00:00"))
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        return (datetime.now(timezone.utc) - ts).total_seconds() / 3600
    except Exception:
        return float("inf")


def _build_status(conn, tbls):
    checks = []

    # features
    if "features" not in tbls:
        checks.append({"id": "features", "ok": False, "label": "Features table",
                       "detail": "Table missing", "command": None})
    else:
        n, ts = conn.execute("SELECT COUNT(*) n, MAX(interval_ts) ts FROM features").fetchone()
        age   = _age_hours(ts)
        ok    = bool(n) and age < 25
        checks.append({"id": "features", "ok": ok, "label": "Features table",
                       "detail": f"{n:,} rows, latest {str(ts)[:16]}" if n else "Empty",
                       "command": None})

    # weather
    if "weather_gfs" not in tbls:
        checks.append({"id": "weather", "ok": False, "label": "Weather (GFS)",
                       "detail": "Table missing", "command": None})
    else:
        ts  = conn.execute("SELECT MAX(interval_ts) FROM weather_gfs").fetchone()[0]
        age = _age_hours(ts)
        checks.append({"id": "weather", "ok": age < 12, "label": "Weather (GFS)",
                       "detail": f"Latest {str(ts)[:16]} ({age:.1f}h ago)", "command": None})

    # model pickle
    if not MODEL_PKL.exists():
        checks.append({"id": "model", "ok": False, "label": "ST Model",
                       "detail": "Pickle not found — run train", "command": None})
    else:
        mtime = datetime.fromtimestamp(MODEL_PKL.stat().st_mtime)
        checks.append({"id": "model", "ok": True, "label": "ST Model",
                       "detail": f"Trained {mtime.strftime('%Y-%m-%d %H:%M')}", "command": None})

    # forecast output
    if "forecast_st_output" not in tbls:
        checks.append({"id": "forecast", "ok": False, "label": "ST Forecast output",
                       "detail": "No predictions yet", "command": None})
    else:
        ts  = conn.execute("SELECT MAX(predicted_at) FROM forecast_st_output").fetchone()[0]
        age = _age_hours(ts)
        ok  = ts is not None and age < 8
        checks.append({"id": "forecast", "ok": ok, "label": "ST Forecast output",
                       "detail": (f"Predicted {str(ts)[:16]} ({age:.1f}h ago)"
                                  if ts else "No predictions"),
                       "command": None})

    # classifier + regime
    has_clf = "classifier_output" in tbls or "classifier_output_oos" in tbls
    has_reg = "regime_output" in tbls or "regime_output_backup" in tbls
    checks.append({"id": "classifier", "ok": has_clf, "label": "Spike Classifier",
                   "detail": "Available" if has_clf else "Unavailable", "command": None})
    checks.append({"id": "regime", "ok": has_reg, "label": "Regime Model",
                   "detail": "Available" if has_reg else "Unavailable", "command": None})

    return checks


def _build_history(conn, tbls):
    if "features" not in tbls:
        return []
    available = {r[1] for r in conn.execute("PRAGMA table_info(features)").fetchall()}
    want = ["interval_ts", "pool_price", "ail", "supply_cushion",
            "wind_gen", "solar_gen", "gas_gen", "hydro_gen",
            "wind_penetration", "gas_share", "ramp_deficit", "load_ramp"]
    sel  = ", ".join(c for c in want if c in available)
    rows = conn.execute(
        f"SELECT {sel} FROM features ORDER BY interval_ts DESC LIMIT 168"
    ).fetchall()
    cols = [c for c in want if c in available]
    out  = []
    for r in reversed(rows):
        d = dict(zip(cols, r))
        out.append({
            "ts":      d.get("interval_ts"),
            "price":   _float(d.get("pool_price")),
            "ail":     _float(d.get("ail")),
            "supplyC":       _float(d.get("supply_cushion")),
            "windGen":       _float(d.get("wind_gen")),
            "solarGen":      _float(d.get("solar_gen")),
            "gasGen":        _float(d.get("gas_gen")),
            "hydroGen":      _float(d.get("hydro_gen")),
            "windPct":       _float(d.get("wind_penetration")),
            "gasPct":        _float(d.get("gas_share")),
            "rampDef":       _float(d.get("ramp_deficit")),
            "loadRamp":      _float(d.get("load_ramp")),
        })

    # Gap-fill layer 1: pool_price_hist already in DB — most reliable source
    if out and "raw_api" in tbls:
        last_ts = out[-1]["ts"]
        try:
            for ts_str, ps in conn.execute(
                "SELECT interval_ts, payload FROM raw_api "
                "WHERE source='pool_price_hist' AND interval_ts > ? "
                "ORDER BY interval_ts",
                (last_ts,)
            ).fetchall():
                try:
                    d     = json.loads(ps)
                    price = _float(d.get("pool_price"))
                    if price is not None and 0 < price < 3000:
                        hr = str(ts_str)[:13] + ":00:00"
                        out.append({
                            "ts": hr, "price": price,
                            "ail": None, "supplyC": None,
                            "windGen": None, "solarGen": None, "gasGen": None, "hydroGen": None,
                            "windPct": None, "gasPct": None, "rampDef": None, "loadRamp": None,
                        })
                except Exception:
                    pass
        except Exception:
            pass

    # Gap-fill layer 2: live AESO API for hours not yet in pool_price_hist
    if out:
        last_ts     = out[-1]["ts"]
        live_actual = _fetch_aeso_pool_price_live().get("actual", [])
        for rec in live_actual:
            if rec["ts"] > last_ts:
                out.append({
                    "ts": rec["ts"], "price": rec["price"],
                    "ail": None, "supplyC": None,
                    "windGen": None, "solarGen": None, "gasGen": None, "hydroGen": None,
                    "windPct": None, "gasPct": None, "rampDef": None, "loadRamp": None,
                })

    return out


_pool_price_cache: dict = {"actual": [], "forecast": [], "fetched_at": 0.0}
_POOL_PRICE_TTL = 30 * 60  # re-fetch every 30 min


def _fetch_aeso_pool_price_live() -> dict:
    """
    Fetch yesterday + today + tomorrow pool price report from the AESO API.
    Returns {"actual": [{ts, price}], "forecast": [{ts, forecastPrice}]}.
    actual   = settled pool prices (past hours, pool_price > 0).
    forecast = AESO published forecast (forecast_pool_price > 0).
    Cached for 30 min; returns stale on error.
    """
    if not _REQUESTS_OK:
        return _pool_price_cache

    now = time.time()
    if now - _pool_price_cache["fetched_at"] < _POOL_PRICE_TTL and (
        _pool_price_cache["actual"] or _pool_price_cache["forecast"]
    ):
        return _pool_price_cache

    try:
        api_key   = os.environ.get("AESO_API_KEY", "")
        base_url  = os.environ.get("AESO_BASE_URL", "https://apimgw.aeso.ca/public")
        yesterday = (datetime.now(MT) - timedelta(days=1)).strftime("%Y-%m-%d")
        tomorrow  = (datetime.now(MT) + timedelta(days=1)).strftime("%Y-%m-%d")
        url       = (f"{base_url}/poolprice-api/v1.1/price/poolPrice"
                     f"?startDate={yesterday}&endDate={tomorrow}")
        headers   = {"API-KEY": api_key} if api_key else {}

        resp    = _requests.get(url, headers=headers, timeout=15)
        resp.raise_for_status()
        data    = resp.json()

        raw     = data.get("return", data)
        records = raw.get("Pool Price Report", raw) if isinstance(raw, dict) else raw

        actual   = []
        forecast = []
        for rec in (records if isinstance(records, list) else []):
            ts = str(rec.get("begin_datetime_mpt", ""))
            if not ts or len(ts) < 13:
                continue
            hr = ts[:13] + ":00:00"

            act_val  = _float(rec.get("pool_price"))
            fcst_val = _float(rec.get("forecast_pool_price"))

            if act_val is not None and 0 < act_val < 3000:
                actual.append({"ts": hr, "price": act_val})
            if fcst_val is not None and 0 < fcst_val < 999:
                forecast.append({"ts": hr, "forecastPrice": fcst_val})

        actual.sort(key=lambda x: x["ts"])
        forecast.sort(key=lambda x: x["ts"])

        _pool_price_cache["actual"]     = actual
        _pool_price_cache["forecast"]   = forecast
        _pool_price_cache["fetched_at"] = now

    except Exception:
        pass  # return stale

    return _pool_price_cache


def _build_aeso_forecast(conn, tbls):
    """
    AESO's published pool price forecast.
    Primary: direct live API call (today + tomorrow, cached 30 min).
    Fallback: pool_price blob stored by hourly cycle, then pool_price_hist backfill.
    Values >= 999 (price-cap artifacts) are always excluded.
    Only returns records from the last 6 h through end of tomorrow.
    """
    now_mt      = datetime.now(MT).replace(minute=0, second=0, microsecond=0)
    hr_start    = (now_mt - timedelta(hours=48)).strftime("%Y-%m-%d %H:00:00")
    hr_end      = (now_mt + timedelta(hours=2)).strftime("%Y-%m-%d %H:00:00")
    # Future-only: strictly next complete hours (skip the in-progress hour).
    # AESO publishes forecast for the current + 2 upcoming hours, but the
    # in-progress hour already has partial actual pricing — only show the
    # next 2 complete future hours to match what AESO's website displays.
    future_start = (now_mt + timedelta(hours=1)).strftime("%Y-%m-%d %H:00:00")
    out = {}

    def _add(ts, val, future_only: bool = False):
        if ts and val is not None and 0 < val < 999:
            hr = str(ts)[:13] + ":00:00"
            if future_only:
                if future_start <= hr <= hr_end:
                    out[hr] = {"ts": hr, "forecastPrice": val}
            elif hr_start <= hr < future_start:
                out[hr] = {"ts": hr, "forecastPrice": val}

    if "raw_api" in tbls:
        # Layer 1: historical forecast from backfill records
        try:
            for interval_ts, payload in conn.execute(
                "SELECT interval_ts, payload FROM raw_api "
                "WHERE source='pool_price_hist' ORDER BY interval_ts DESC LIMIT 96"
            ).fetchall():
                try:
                    d = json.loads(payload)
                    _add(d.get("begin_datetime_mpt") or interval_ts,
                         _float(d.get("forecast_pool_price")))
                except Exception:
                    pass
        except Exception:
            pass

        # Layer 2: live daily blob (historical hours only)
        try:
            row = conn.execute(
                "SELECT payload FROM raw_api WHERE source='pool_price' "
                "ORDER BY interval_ts DESC LIMIT 1"
            ).fetchone()
            if row:
                d       = json.loads(row[0])
                raw     = d.get("return", d) if isinstance(d, dict) else d
                records = raw.get("Pool Price Report", []) if isinstance(raw, dict) else []
                for rec in records:
                    _add(rec.get("begin_datetime_mpt", ""),
                         _float(rec.get("forecast_pool_price")))
        except Exception:
            pass

    # Layer 3: live API — future-only (next 2 complete hours, not in-progress hour)
    live = _fetch_aeso_pool_price_live()
    for rec in live.get("forecast", []):
        _add(rec["ts"], rec.get("forecastPrice"), future_only=True)

    return sorted(out.values(), key=lambda x: x["ts"])


def _build_forecast(conn, tbls):
    if "forecast_st_output" not in tbls:
        return []

    # One point per target hour, deduped: for each actual target timestamp keep
    # the prediction with the most recent predicted_at (freshest model at that time).
    rows = conn.execute("""
        SELECT f.interval_ts, f.horizon_h, f.p10, f.p50, f.p90, f.predicted_at
        FROM forecast_st_output f
        INNER JOIN (
            SELECT interval_ts, horizon_h, MAX(predicted_at) AS latest
            FROM forecast_st_output
            GROUP BY interval_ts, horizon_h
        ) m ON  f.interval_ts  = m.interval_ts
            AND f.horizon_h    = m.horizon_h
            AND f.predicted_at = m.latest
        ORDER BY f.interval_ts DESC, f.horizon_h
        LIMIT 300
    """).fetchall()
    if not rows:
        return []

    # Deduplicate by actual target timestamp (different horizon combos can target same hour)
    seen: dict = {}
    for interval_ts, horizon_h, p10, p50, p90, predicted_at in rows:
        try:
            base      = datetime.fromisoformat(str(interval_ts))
            actual_ts = (base + timedelta(hours=int(horizon_h))).strftime("%Y-%m-%d %H:%M:%S")
        except Exception:
            actual_ts = str(interval_ts)
        if actual_ts not in seen or (predicted_at or "") > (seen[actual_ts]["predictedAt"] or ""):
            seen[actual_ts] = {
                "ts":          actual_ts,
                "horizonH":    int(horizon_h),
                "p10":         _float(p10),
                "p50":         _float(p50),
                "p90":         _float(p90),
                "predictedAt": predicted_at,
            }

    out = sorted(seen.values(), key=lambda x: x["ts"])

    # Anchor: prepend last settled pool price so forecast lines connect to actual history
    if "raw_api" in tbls:
        try:
            anchor = conn.execute("""
                SELECT interval_ts, CAST(json_extract(payload,'$.pool_price') AS REAL)
                FROM raw_api WHERE source='pool_price_hist'
                  AND CAST(json_extract(payload,'$.pool_price') AS REAL) > 0
                ORDER BY interval_ts DESC LIMIT 1
            """).fetchone()
            if anchor:
                anchor_ts    = str(anchor[0])[:13] + ":00:00"
                anchor_price = anchor[1]
                if not out or anchor_ts <= out[0]["ts"]:
                    out.insert(0, {
                        "ts": anchor_ts, "horizonH": 0,
                        "p10": anchor_price, "p50": anchor_price, "p90": anchor_price,
                        "predictedAt": None,
                    })
        except Exception:
            pass

    return out


def _build_weather(conn, tbls):
    if "weather_gfs" not in tbls:
        return None
    cur = conn.execute("SELECT * FROM weather_gfs ORDER BY interval_ts DESC LIMIT 1")
    row = cur.fetchone()
    if not row:
        return None
    d = dict(zip([c[0] for c in cur.description], row))
    return {
        "ts":         d.get("interval_ts"),
        "temp":       _float(d.get("temperature_2m")),
        "feelsLike":  _float(d.get("apparent_temperature")),
        "wind80m":    _float(d.get("wind_speed_80m")),
        "solar":      _float(d.get("shortwave_radiation")),
        "snowDepth":  _float(d.get("snow_depth")),
        "dewPoint":   _float(d.get("dew_point_2m")),
        "cloudCover": _float(d.get("cloud_cover")),
        "pressure":   _float(d.get("surface_pressure")),
    }


def _build_weather_signals(conn, tbls):
    """
    Returns per-variable: 90d correlation vs price, today's early GFS forecast
    (average of 00:00–06:00 MT rows), and 90d std for signal strength.
    Dashboard compares live Open-Meteo values against today's GFS morning forecast.
    """
    if "features" not in tbls or "weather_gfs" not in tbls:
        return []

    VARS = [
        ("temperature_2m",       "Temperature",   "°C"),
        ("apparent_temperature", "Feels Like",    "°C"),
        ("wind_speed_10m",       "Wind (10m)",    "m/s"),
        ("wind_speed_80m",       "Wind (80m)",    "m/s"),
        ("shortwave_radiation",  "Solar",         "W/m²"),
        ("cloud_cover",          "Cloud Cover",   "%"),
        ("snow_depth",           "Snow Depth",    "m"),
    ]

    today      = datetime.now(MT).strftime('%Y-%m-%d')
    early_start = f"{today} 00:00:00"
    early_end   = f"{today} 08:00:00"

    result = []
    for var, label, unit in VARS:
        try:
            early_rows = conn.execute(
                f"SELECT {var} FROM weather_gfs "
                f"WHERE interval_ts >= ? AND interval_ts <= ? AND {var} IS NOT NULL",
                (early_start, early_end),
            ).fetchall()
            today_fcst = (
                round(sum(r[0] for r in early_rows) / len(early_rows), 2)
                if early_rows else None
            )

            rows = conn.execute(f"""
                SELECT f.pool_price, w.{var}
                FROM features f
                INNER JOIN weather_gfs w ON f.interval_ts = w.interval_ts
                WHERE f.interval_ts >= datetime('now', '-90 days')
                  AND f.pool_price IS NOT NULL
                  AND w.{var}      IS NOT NULL
            """).fetchall()

            if len(rows) < 48:
                continue

            prices = [r[0] for r in rows]
            vals   = [r[1] for r in rows]
            n      = len(prices)
            mp     = sum(prices) / n
            mv     = sum(vals)   / n

            num = sum((p - mp) * (v - mv) for p, v in zip(prices, vals))
            sp  = sum((p - mp) ** 2 for p in prices) ** 0.5
            sv  = sum((v - mv) ** 2 for v in vals)   ** 0.5

            corr   = round(num / (sp * sv), 3) if sp > 0 and sv > 0 else None
            std90d = round((sum((v - mv) ** 2 for v in vals) / n) ** 0.5, 3)

            result.append({
                "var":       var,
                "label":     label,
                "unit":      unit,
                "corr":      corr,
                "todayFcst": today_fcst,
                "std90d":    std90d,
            })
        except Exception:
            pass

    return result


def _parse_mpt_ts(s: str) -> str | None:
    """Normalize an MPT timestamp to 'YYYY-MM-DD HH:00:00' hourly bucket."""
    s = str(s).strip()
    # "2026-05-07 15:30"  or ISO with offset
    if len(s) >= 16 and s[4] == "-":
        try:
            return datetime.strptime(s[:16], "%Y-%m-%d %H:%M").strftime("%Y-%m-%d %H:00:00")
        except Exception:
            pass
    # "5/7/2025 9:00"  (MM/DD/YYYY H:MM — csd_hist format)
    try:
        return datetime.strptime(s, "%m/%d/%Y %H:%M").strftime("%Y-%m-%d %H:00:00")
    except Exception:
        pass
    return None


def _get_csd_gen_dict(conn, hours_back: int = 200) -> dict:
    """
    Build {hourly_ts: {wind, solar, gas, hydro}} from raw_api CSD tables.
    Merges csd_hist (historical hourly) then live csd (10-min, more recent).
    Returns a plain dict so callers can join by hourly timestamp.
    """
    gen_map: dict = {}

    try:
        for (ps,) in conn.execute(
            "SELECT payload FROM raw_api WHERE source='csd_hist' "
            "ORDER BY interval_ts DESC LIMIT ?", (hours_back + 24,)
        ).fetchall():
            try:
                d  = json.loads(ps)
                hr = _parse_mpt_ts(d.get("timestamp_mpt", ""))
                if not hr or hr in gen_map:
                    continue
                ft = d.get("fuel_types", {})
                gen_map[hr] = {
                    "wind":  _float(ft.get("WIND",  {}).get("volume")),
                    "solar": _float(ft.get("SOLAR", {}).get("volume")),
                    "gas":   _float(ft.get("GAS",   {}).get("volume")),
                    "hydro": _float(ft.get("HYDRO", {}).get("volume")),
                }
            except Exception:
                pass
    except Exception:
        pass

    # Multiple 10-min rows per hour — last one per hour wins (ASC order)
    try:
        for (ps,) in conn.execute(
            "SELECT payload FROM raw_api WHERE source='csd' ORDER BY interval_ts ASC"
        ).fetchall():
            try:
                d  = json.loads(ps)
                hr = _parse_mpt_ts(d.get("effective_datetime_mpt", ""))
                if not hr:
                    continue
                fm = {f["fuel_type"]: _float(f.get("aggregated_net_generation", 0))
                      for f in d.get("generation_data_list", [])}
                gas = sum((fm.get(k) or 0) for k in (
                    "GAS FIRED STEAM", "COGENERATION", "COMBINED CYCLE", "SIMPLE CYCLE",
                ))
                gen_map[hr] = {
                    "wind":  fm.get("WIND"),
                    "solar": fm.get("SOLAR"),
                    "gas":   gas or None,
                    "hydro": fm.get("HYDRO"),
                    "ail":   _float(d.get("alberta_internal_load")),
                }
            except Exception:
                pass
    except Exception:
        pass

    return gen_map


def _build_gen_history(conn, tbls):
    """
    24h generation mix. Prefer live CSD rows because they contain the actual
    fuel stack and AIL together; fall back to features rows when CSD is absent.
    Filters CSD data to last 48h so stale csd_hist rows do not bleed into the
    chart alongside current data.
    """
    if "features" not in tbls:
        return []

    cutoff  = (datetime.now(MT) - timedelta(hours=48)).strftime("%Y-%m-%d %H:%M:%S")
    raw_map = _get_csd_gen_dict(conn, hours_back=48)
    gen_map = {k: v for k, v in raw_map.items() if k >= cutoff}

    if gen_map:
        out = []
        for ts, g in sorted(gen_map.items())[-24:]:
            out.append({
                "ts":       ts,
                "windGen":  g.get("wind"),
                "solarGen": g.get("solar"),
                "gasGen":   g.get("gas"),
                "hydroGen": g.get("hydro"),
                "ail":      g.get("ail"),
            })
        return out

    try:
        available = {r[1] for r in conn.execute("PRAGMA table_info(features)").fetchall()}
        want = ["interval_ts", "ail", "wind_gen", "solar_gen", "gas_gen", "hydro_gen"]
        sel = ", ".join(c for c in want if c in available)
        feat_rows = conn.execute(
            f"SELECT {sel} FROM features ORDER BY interval_ts DESC LIMIT 24"
        ).fetchall()
        cols = [c for c in want if c in available]
    except Exception:
        return []

    out = []
    for row in reversed(feat_rows):
        d = dict(zip(cols, row))
        hr = str(d.get("interval_ts"))[:13] + ":00:00"
        out.append({
            "ts":       hr,
            "windGen":  _float(d.get("wind_gen")),
            "solarGen": _float(d.get("solar_gen")),
            "gasGen":   _float(d.get("gas_gen")),
            "hydroGen": _float(d.get("hydro_gen")),
            "ail":      _float(d.get("ail")),
        })
    return out


def _build_supply_demand(conn, tbls):
    """7-day supply stack + demand from features (ail/price) joined with CSD gen."""
    if "features" not in tbls:
        return []

    rows = conn.execute(
        "SELECT interval_ts, pool_price, ail FROM features "
        "ORDER BY interval_ts DESC LIMIT 168"
    ).fetchall()

    gen_map = _get_csd_gen_dict(conn, hours_back=192)

    out = []
    for ts_str, price, ail_raw in reversed(rows):
        hr    = str(ts_str)[:13] + ":00:00"
        g     = gen_map.get(hr, {})
        ail   = _float(ail_raw)
        wind  = g.get("wind") or 0
        solar = g.get("solar") or 0
        out.append({
            "ts":      ts_str,
            "ail":     ail,
            "netLoad": round(ail - wind - solar, 1) if ail is not None else None,
            "wind":    g.get("wind"),
            "solar":   g.get("solar"),
            "gas":     g.get("gas"),
            "hydro":   g.get("hydro"),
            "price":   _float(price),
        })
    return out


_itc_cache: dict = {"rows": [], "fetched_at": 0.0}


def _fetch_itc_history(days_back: int = 7) -> list:
    """
    Fetch hourly TTC import/export for BC, MATL, SK from the AESO public ITC API.
    Cached in memory for 1 hour.  Returns [] on any error.
    """
    if not _REQUESTS_OK:
        return []

    now = time.time()
    if now - _itc_cache["fetched_at"] < 3600 and _itc_cache["rows"]:
        return _itc_cache["rows"]

    try:
        today     = datetime.now(MT).date()
        start     = today - timedelta(days=days_back)
        url = (
            "https://apimgw.aeso.ca/public/itc/v1/interchange"
            f"?startDate={start.strftime('%Y%m%d')}"
            f"&endDate={today.strftime('%Y%m%d')}"
            "&startHE=1&endHE=24&version=false"
        )
        r    = _requests.get(url, timeout=15)
        r.raise_for_status()
        data = r.json()

        PATH_MAP = {
            "BcIntertie":   "bc",
            "MatlIntertie": "matl",
            "SkIntertie":   "sk",
        }
        ret = data.get("return", data)  # API wraps in "return" key
        # Build per-hour dict
        hourly: dict = {}
        for key, short in PATH_MAP.items():
            for alloc in ret.get(key, {}).get("Allocations", []):
                date_str  = str(alloc.get("date", ""))
                date_clean = date_str.replace("-", "")  # handles both "20260508" and "2026-05-08"
                he        = int(alloc.get("he", 0) or 0)
                if len(date_clean) == 8 and he:
                    ts = f"{date_clean[:4]}-{date_clean[4:6]}-{date_clean[6:8]} {he - 1:02d}:00:00"
                    if ts not in hourly:
                        hourly[ts] = {}
                    imp = alloc.get("import", {})
                    exp = alloc.get("export", {})
                    hourly[ts][f"{short}_ttc_import"] = _float(imp.get("ttc"))
                    hourly[ts][f"{short}_ttc_export"] = _float(exp.get("ttc"))
                    hourly[ts][f"{short}_atc_import"] = _float(imp.get("atc"))
                    hourly[ts][f"{short}_atc_export"] = _float(exp.get("atc"))

        rows = [{"ts": ts, **vals} for ts, vals in sorted(hourly.items())]
        _itc_cache["rows"]       = rows
        _itc_cache["fetched_at"] = now
        return rows

    except Exception:
        return _itc_cache.get("rows", [])  # return stale on error


def _build_intertie(conn, tbls):
    """Current actual interchange flows from CSD API (per path: BC, MATL, SK)."""
    current = {"bc": None, "matl": None, "sk": None, "net": None, "ts": None}
    try:
        row = conn.execute(
            "SELECT payload FROM raw_api WHERE source='csd' "
            "ORDER BY interval_ts DESC LIMIT 1"
        ).fetchone()
        if row:
            d = json.loads(row[0])
            flows = {i["path"]: _float(i.get("actual_flow"))
                     for i in d.get("interchange_list", [])}
            bc   = flows.get("British Columbia")
            matl = flows.get("Montana")
            sk   = flows.get("Saskatchewan")
            net  = round(sum(v or 0 for v in (bc, matl, sk)), 1)
            current = {
                "bc": bc, "matl": matl, "sk": sk, "net": net,
                "ts": d.get("effective_datetime_mpt"),
            }
    except Exception:
        pass

    return {"current": current, "history": []}


def _scrape_ets_smp() -> int:
    """
    Scrape real-time 10-min SMP from AESO ETS public page (no API key, zero lag).
    Page covers the last ~4 hours of dispatch intervals.
    Called every refresh cycle so smp_live accumulates a continuous time series.
    """
    if not _REQUESTS_OK or not DB_PATH.exists():
        return 0
    try:
        r    = _requests.get(
            "http://ets.aeso.ca/ets_web/ip/Market/Reports/CSMPriceReportServlet",
            timeout=10,
        )
        html = r.text
        rows = re.findall(
            r'<TD><FONT[^>]*>\s*([^<]+?)\s*</FONT></TD>\s*'
            r'<TD><FONT[^>]*>\s*([^<]+?)\s*</FONT></TD>\s*'
            r'<TD><FONT[^>]*>\s*([\d.]+)\s*</FONT></TD>\s*'
            r'<TD><FONT[^>]*>\s*([^<]*?)\s*</FONT></TD>',
            html, re.IGNORECASE,
        )
        if not rows:
            return 0

        conn    = sqlite3.connect(str(DB_PATH))
        written = 0
        try:
            for date_he, time_str, price_str, vol_str in rows:
                try:
                    date_part = date_he.strip().split()[0]   # "05/08/2026"
                    ts  = datetime.strptime(
                        f"{date_part} {time_str.strip()}", "%m/%d/%Y %H:%M"
                    )
                    ts_fmt = ts.strftime("%Y-%m-%dT%H:%M:%S")
                    conn.execute(
                        "INSERT OR REPLACE INTO smp_live "
                        "(interval_ts, smp_cad_mwh, volume, source, fetched_at) "
                        "VALUES (?,?,?,?,?)",
                        (ts_fmt, float(price_str), vol_str.strip(),
                         "ets_scrape", time.time()),
                    )
                    written += 1
                except Exception:
                    pass
            if written:
                conn.commit()
                print(f"  [smp_scrape] {written} rows upserted", flush=True)
        finally:
            conn.close()
        return written
    except Exception as e:
        print(f"  [smp_scrape] failed: {e}", flush=True)
        return 0


def _build_smp_live(conn, tbls):
    """Last ~12 hours of 10-min SMP dispatch prices (72 rows)."""
    if "smp_live" not in tbls:
        return []
    rows = conn.execute(
        "SELECT interval_ts, smp_cad_mwh FROM smp_live ORDER BY interval_ts DESC LIMIT 288"
    ).fetchall()
    return [{"ts": r[0], "smp": _float(r[1])} for r in reversed(rows)]


def _build_signals(conn, tbls):
    out = {}
    regime_map = {0: "Base", 1: "Pre-Spike", 2: "Spike"}

    for tbl in ("classifier_output", "classifier_output_oos"):
        if tbl in tbls:
            try:
                cur = conn.execute(
                    f"SELECT * FROM {tbl} ORDER BY interval_ts DESC LIMIT 1"
                )
                row = cur.fetchone()
                if row:
                    d = dict(zip([c[0] for c in cur.description], row))
                    for key in ("prob_spike", "prob_2", "spike_prob"):
                        if d.get(key) is not None:
                            out["spikeProbability"] = _float(d[key])
                            break
                    out["classifierTs"] = d.get("interval_ts")
                    break
            except Exception:
                pass

    for tbl in ("regime_output", "regime_output_backup"):
        if tbl in tbls:
            try:
                row = conn.execute(
                    f"SELECT interval_ts, current_regime FROM {tbl} "
                    "ORDER BY interval_ts DESC LIMIT 1"
                ).fetchone()
                if row and row[1] is not None:
                    out["regime"]   = regime_map.get(round(float(row[1])), str(row[1]))
                    out["regimeTs"] = row[0]
                    break
            except Exception:
                pass

    return out


app = Flask(__name__)


@app.after_request
def _cors(resp):
    resp.headers["Access-Control-Allow-Origin"] = "*"
    return resp


@app.get("/api/all")
def get_all():
    if not DB_PATH.exists():
        return jsonify({
            "status": [{"id": "db", "ok": False, "label": "Database",
                        "detail": f"Not found: {DB_PATH}", "command": None}],
            "history": [], "forecast": [], "weather": None, "signals": {},
            "lastRefresh": None,
        })

    conn = sqlite3.connect(str(DB_PATH))
    try:
        tbls = {r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()}
        return jsonify({
            "status":         _build_status(conn, tbls),
            "history":        _build_history(conn, tbls),
            "aesoForecast":   _build_aeso_forecast(conn, tbls),
            "forecast":       _build_forecast(conn, tbls),
            "weather":        _build_weather(conn, tbls),
            "weatherSignals": _build_weather_signals(conn, tbls),
            "signals":        _build_signals(conn, tbls),
            "genHistory":     _build_gen_history(conn, tbls),
            "supplyDemand":   _build_supply_demand(conn, tbls),
            "intertie":       _build_intertie(conn, tbls),
            "lastRefresh":    _last_refresh.isoformat() if _last_refresh else None,
        })
    finally:
        conn.close()


@app.post("/api/refresh")
def trigger_refresh():
    """Kick off a forced catch-up cycle (manual Refresh button in the UI)."""
    threading.Thread(target=lambda: _run_cycle(force=True), daemon=True).start()
    return jsonify({"ok": True, "message": "Refresh started"})


@app.get("/api/smp")
def get_smp():
    """Recent 10-min SMP dispatch prices (polled every 5 min by the UI)."""
    if not DB_PATH.exists():
        return jsonify([])
    conn = sqlite3.connect(str(DB_PATH))
    try:
        tbls = {r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()}
        return jsonify(_build_smp_live(conn, tbls))
    finally:
        conn.close()


if __name__ == "__main__":
    print("=" * 52, flush=True)
    print("  AESO Live API  ->  http://localhost:3001", flush=True)
    print(f"  DB:      {DB_PATH}", flush=True)
    print(f"  Pickle:  {MODEL_PKL}", flush=True)
    print(f"  Refresh: every {HOURLY_INTERVAL // 60} min  (daily retrain after MT midnight)", flush=True)
    print("=" * 52, flush=True)

    threading.Thread(target=_background_loop, daemon=True).start()
    app.run(host="0.0.0.0", port=3001, debug=False, use_reloader=False)
