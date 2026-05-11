"""
AESO/dashboard/query.py — dashboard data query
Called by server.js; writes JSON to stdout.

Returns a single object:
  { status, history, forecast, weather, signals }
"""
import json
import math
import os
import sqlite3
import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

HERE      = Path(__file__).parent
AESO      = HERE.parent
DB_PATH   = AESO / "data" / "sqlite" / "cache.db"
MODEL_PKL = AESO / "ST_Forecast" / "models" / "saved" / "st_forecast_models.pkl"
MT        = ZoneInfo("America/Edmonton")

CMDS = {
    "ingest":        r"cd AESO && ..\venv\Scripts\python pipeline/ingest.py --config config/aeso_current.yaml",
    "buildFeatures": r"cd AESO && ..\venv\Scripts\python pipeline/build_features.py --config config/aeso_current.yaml",
    "backfillWx":    r"cd AESO\ST_Forecast && ..\..\venv\Scripts\python -m pipeline.backfill_weather --config config/st_forecast.yaml",
    "ingestWx":      r"cd AESO\ST_Forecast && ..\..\venv\Scripts\python -m pipeline.ingest_weather --config config/st_forecast.yaml",
    "buildST":       r"cd AESO\ST_Forecast && ..\..\venv\Scripts\python -m pipeline.build_features_rt --config config/st_forecast.yaml",
    "train":         r"cd AESO\ST_Forecast && ..\..\venv\Scripts\python -m models.forecast_st --config config/st_forecast.yaml --train",
    "predict":       r"cd AESO\ST_Forecast && ..\..\venv\Scripts\python -m models.forecast_st --config config/st_forecast.yaml --predict",
}


def _float(v):
    """Return float or None, converting NaN/Inf to None."""
    if v is None:
        return None
    try:
        f = float(v)
        return None if (math.isnan(f) or math.isinf(f)) else f
    except (TypeError, ValueError):
        return None


def _age_hours(ts_str):
    """Hours since ts_str (ISO 8601 or SQLite text), relative to UTC now."""
    if not ts_str:
        return float("inf")
    try:
        ts = datetime.fromisoformat(str(ts_str).replace("Z", "+00:00"))
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        return (datetime.now(timezone.utc) - ts).total_seconds() / 3600
    except Exception:
        return float("inf")


def build_status(conn, tbls):
    checks = []

    # 1. features table
    if "features" not in tbls:
        checks.append({
            "id": "features", "ok": False,
            "label": "Features table", "detail": "Table missing",
            "command": f"{CMDS['ingest']}\n{CMDS['buildFeatures']}",
        })
    else:
        row  = conn.execute("SELECT COUNT(*) n, MAX(interval_ts) ts FROM features").fetchone()
        n, ts = row
        age  = _age_hours(ts)
        if not n:
            checks.append({"id": "features", "ok": False, "label": "Features table",
                           "detail": "Empty", "command": f"{CMDS['ingest']}\n{CMDS['buildFeatures']}"})
        elif age > 25:
            checks.append({"id": "features", "ok": False, "label": "Features table",
                           "detail": f"Stale — latest {str(ts)[:16]} ({age:.1f}h ago)",
                           "command": f"{CMDS['ingest']}\n{CMDS['buildFeatures']}"})
        else:
            checks.append({"id": "features", "ok": True, "label": "Features table",
                           "detail": f"{n:,} rows, latest {str(ts)[:16]}", "command": None})

    # 2. weather_gfs
    if "weather_gfs" not in tbls:
        checks.append({"id": "weather", "ok": False, "label": "Weather (GFS)",
                       "detail": "Table missing — weather panel will be blank",
                       "command": CMDS["backfillWx"]})
    else:
        row = conn.execute("SELECT MAX(interval_ts) FROM weather_gfs").fetchone()
        ts  = row[0] if row else None
        age = _age_hours(ts)
        if age > 12:
            checks.append({"id": "weather", "ok": False, "label": "Weather (GFS)",
                           "detail": f"Stale — latest {str(ts)[:16]} ({age:.1f}h ago)",
                           "command": CMDS["ingestWx"]})
        else:
            checks.append({"id": "weather", "ok": True, "label": "Weather (GFS)",
                           "detail": f"Latest {str(ts)[:16]}", "command": None})

    # 3. ST model pickle
    if not MODEL_PKL.exists():
        checks.append({"id": "model", "ok": False, "label": "ST Model",
                       "detail": "Not trained — pickle not found",
                       "command": f"{CMDS['buildST']}\n{CMDS['train']}"})
    else:
        mtime = datetime.fromtimestamp(MODEL_PKL.stat().st_mtime)
        checks.append({"id": "model", "ok": True, "label": "ST Model",
                       "detail": f"Trained {mtime.strftime('%Y-%m-%d %H:%M')}", "command": None})

    # 4. forecast_st_output freshness
    if "forecast_st_output" not in tbls:
        checks.append({"id": "forecast", "ok": False, "label": "ST Forecast output",
                       "detail": "Table missing — run predict", "command": CMDS["predict"]})
    else:
        row = conn.execute("SELECT MAX(predicted_at) FROM forecast_st_output").fetchone()
        ts  = row[0] if row else None
        age = _age_hours(ts)
        if not ts:
            checks.append({"id": "forecast", "ok": False, "label": "ST Forecast output",
                           "detail": "No predictions yet", "command": CMDS["predict"]})
        elif age > 8:
            checks.append({"id": "forecast", "ok": False, "label": "ST Forecast output",
                           "detail": f"Stale — predicted {str(ts)[:16]} ({age:.1f}h ago)",
                           "command": CMDS["predict"]})
        else:
            checks.append({"id": "forecast", "ok": True, "label": "ST Forecast output",
                           "detail": f"Predicted {str(ts)[:16]}", "command": None})

    # 5. classifier_output
    has_clf = "classifier_output" in tbls or "classifier_output_oos" in tbls
    checks.append({"id": "classifier", "ok": has_clf, "label": "Spike Classifier",
                   "detail": "Available" if has_clf else "No output table — spike probability unavailable",
                   "command": None})

    # 6. regime_output
    has_reg = "regime_output" in tbls or "regime_output_backup" in tbls
    checks.append({"id": "regime", "ok": has_reg, "label": "Regime Model",
                   "detail": "Available" if has_reg else "No output table — regime label unavailable",
                   "command": None})

    return checks


def build_history(conn, tbls):
    if "features" not in tbls:
        return []
    cols_info  = conn.execute("PRAGMA table_info(features)").fetchall()
    available  = {r[1] for r in cols_info}
    want = ["interval_ts", "pool_price", "ail", "supply_cushion",
            "wind_gen", "solar_gen", "gas_gen", "hydro_gen",
            "wind_penetration", "gas_share", "ramp_deficit", "load_ramp",
            "forecast_pool_price"]
    sel = ", ".join(c for c in want if c in available)
    rows = conn.execute(
        f"SELECT {sel} FROM features ORDER BY interval_ts DESC LIMIT 168"
    ).fetchall()
    cols = [c for c in want if c in available]

    out = []
    for r in reversed(rows):
        d = dict(zip(cols, r))
        out.append({
            "ts":           d.get("interval_ts"),
            "price":        _float(d.get("pool_price")),
            "forecastPrice":_float(d.get("forecast_pool_price")),
            "ail":          _float(d.get("ail")),
            "supplyC":      _float(d.get("supply_cushion")),
            "windGen":      _float(d.get("wind_gen")),
            "solarGen":     _float(d.get("solar_gen")),
            "gasGen":       _float(d.get("gas_gen")),
            "hydroGen":     _float(d.get("hydro_gen")),
            "windPct":      _float(d.get("wind_penetration")),
            "gasPct":       _float(d.get("gas_share")),
            "rampDef":      _float(d.get("ramp_deficit")),
            "loadRamp":     _float(d.get("load_ramp")),
        })
    return out


def build_aeso_forecast(conn, tbls):
    if "raw_api" not in tbls:
        return []

    try:
        rows = conn.execute(
            "SELECT interval_ts, payload FROM raw_api "
            "WHERE source='pool_price_hist' ORDER BY interval_ts DESC LIMIT 168"
        ).fetchall()
    except Exception:
        return []

    out = {}
    for interval_ts, payload in rows:
        try:
            d = json.loads(payload)
            ts = d.get("begin_datetime_mpt") or interval_ts
            val = _float(d.get("forecast_pool_price"))
            if ts and val is not None:
                key = str(ts)[:13] + ":00:00"
                out[key] = {"ts": key, "forecastPrice": val}
        except Exception:
            pass

    return sorted(out.values(), key=lambda x: x["ts"])


def build_forecast(conn, tbls):
    if "forecast_st_output" not in tbls:
        return []
    # interval_ts is the observation base row; the actual predicted hour is
    # interval_ts + horizon_h.  Group by (interval_ts, horizon_h) to avoid
    # collapsing both horizons onto the same chart point.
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
        LIMIT 240
    """).fetchall()

    out = []
    for interval_ts, horizon_h, p10, p50, p90, predicted_at in rows:
        try:
            base       = datetime.fromisoformat(str(interval_ts))
            actual_ts  = (base + timedelta(hours=int(horizon_h))).strftime("%Y-%m-%d %H:%M:%S")
        except Exception:
            actual_ts = interval_ts
        out.append({
            "ts":          actual_ts,
            "horizonH":    int(horizon_h),
            "p10":         _float(p10),
            "p50":         _float(p50),
            "p90":         _float(p90),
            "predictedAt": predicted_at,
        })
    return sorted(out, key=lambda x: x["ts"])


def build_weather(conn, tbls):
    if "weather_gfs" not in tbls:
        return None
    cur = conn.execute("SELECT * FROM weather_gfs ORDER BY interval_ts DESC LIMIT 1")
    row = cur.fetchone()
    if not row:
        return None
    desc = [d[0] for d in cur.description]
    d = dict(zip(desc, row))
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


def build_signals(conn, tbls):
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
                    desc = [d[0] for d in cur.description]
                    d = dict(zip(desc, row))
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
                    f"SELECT interval_ts, current_regime FROM {tbl} ORDER BY interval_ts DESC LIMIT 1"
                ).fetchone()
                if row:
                    r = row[1]
                    if r is not None:
                        out["regime"]   = regime_map.get(round(float(r)), str(r))
                    out["regimeTs"] = row[0]
                    break
            except Exception:
                pass

    return out


def _parse_mpt_ts(s: str) -> str | None:
    """Normalize an MPT timestamp to 'YYYY-MM-DD HH:00:00' hourly bucket."""
    s = str(s).strip()
    if len(s) >= 16 and s[4] == "-":
        try:
            return datetime.strptime(s[:16], "%Y-%m-%d %H:%M").strftime("%Y-%m-%d %H:00:00")
        except Exception:
            pass
    try:
        return datetime.strptime(s, "%m/%d/%Y %H:%M").strftime("%Y-%m-%d %H:00:00")
    except Exception:
        pass
    return None


def _get_csd_gen_dict(conn, hours_back: int = 200) -> dict:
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
                    "ail":   None,
                }
            except Exception:
                pass
    except Exception:
        pass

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


def build_gen_history(conn, tbls):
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
        rows = conn.execute(f"SELECT {sel} FROM features ORDER BY interval_ts DESC LIMIT 24").fetchall()
        cols = [c for c in want if c in available]
    except Exception:
        return []

    out = []
    for row in reversed(rows):
        d = dict(zip(cols, row))
        out.append({
            "ts":       str(d.get("interval_ts"))[:13] + ":00:00",
            "windGen":  _float(d.get("wind_gen")),
            "solarGen": _float(d.get("solar_gen")),
            "gasGen":   _float(d.get("gas_gen")),
            "hydroGen": _float(d.get("hydro_gen")),
            "ail":      _float(d.get("ail")),
        })
    return out


def main():
    if not DB_PATH.exists():
        print(json.dumps({
            "status": [{"id": "db", "ok": False, "label": "Database",
                        "detail": f"Not found: {DB_PATH}", "command": CMDS["ingest"]}],
            "history": [], "forecast": [], "weather": None, "signals": {},
        }))
        return

    conn = sqlite3.connect(str(DB_PATH))
    try:
        tbls = {r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()}

        result = {
            "status":   build_status(conn, tbls),
            "history":  build_history(conn, tbls),
            "aesoForecast": build_aeso_forecast(conn, tbls),
            "forecast": build_forecast(conn, tbls),
            "weather":  build_weather(conn, tbls),
            "signals":  build_signals(conn, tbls),
            "genHistory": build_gen_history(conn, tbls),
        }
        print(json.dumps(result, default=str))
    finally:
        conn.close()


if __name__ == "__main__":
    main()
