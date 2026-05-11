"""
.claude/src/health_check.py — AESO system health check

Checks all critical tables and reports what needs attention.
Run from power_trading root:
    venv\Scripts\python .claude/src/health_check.py
"""

import sqlite3
from datetime import datetime, timezone, timedelta
from pathlib import Path

DB = Path("AESO/data/sqlite/cache.db")
PKL = Path("AESO/ST_Forecast/models/saved/st_forecast_models.pkl")

GREEN = "\033[92m"
YELLOW = "\033[93m"
RED = "\033[91m"
RESET = "\033[0m"


def age_hours(ts_str):
    if not ts_str:
        return float("inf")
    try:
        ts = datetime.fromisoformat(str(ts_str).replace(" ", "T"))
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        return (datetime.now(timezone.utc) - ts).total_seconds() / 3600
    except Exception:
        return float("inf")


def check(label, ok, detail, fix=None):
    icon = f"{GREEN}OK{RESET}" if ok else f"{RED}FAIL{RESET}"
    print(f"  [{icon}] {label}: {detail}")
    if not ok and fix:
        print(f"         Fix: {fix}")


def main():
    print(f"\nAESO Health Check — {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)

    if not DB.exists():
        print(f"{RED}  FATAL: cache.db not found at {DB}{RESET}")
        print("  Run: cd AESO && ..\\venv\\Scripts\\python pipeline/backfill_aeso.py --config config/aeso_current.yaml")
        return

    conn = sqlite3.connect(str(DB))
    tbls = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}

    # features table
    if "features" in tbls:
        r = conn.execute("SELECT COUNT(*), MAX(interval_ts) FROM features").fetchone()
        age = age_hours(r[1])
        check("features", age < 25, f"{r[0]:,} rows, latest {r[1]} ({age:.1f}h ago)",
              "cd AESO && ..\\venv\\Scripts\\python pipeline/build_features.py --config config/aeso_current.yaml")
    else:
        check("features", False, "table missing",
              "cd AESO && ..\\venv\\Scripts\\python pipeline/build_features.py --config config/aeso_current.yaml")

    # features_st
    if "features_st" in tbls:
        r = conn.execute("SELECT COUNT(*), MAX(interval_ts) FROM features_st").fetchone()
        age = age_hours(r[1])
        check("features_st", age < 25, f"{r[0]:,} rows, latest {r[1]} ({age:.1f}h ago)",
              "cd AESO\\ST_Forecast && ..\\..\\venv\\Scripts\\python -m pipeline.build_features_rt --config config/st_forecast.yaml")
    else:
        check("features_st", False, "table missing — run build_features_rt")

    # weather_gfs
    if "weather_gfs" in tbls:
        r = conn.execute("SELECT MAX(interval_ts) FROM weather_gfs").fetchone()
        age = age_hours(r[0])
        check("weather_gfs", age < 12, f"latest {r[0]} ({age:.1f}h ago)",
              "cd AESO\\ST_Forecast && ..\\..\\venv\\Scripts\\python -m pipeline.ingest_weather --config config/st_forecast.yaml")
    else:
        check("weather_gfs", False, "table missing",
              "cd AESO\\ST_Forecast && ..\\..\\venv\\Scripts\\python -m pipeline.backfill_weather --config config/st_forecast.yaml")

    # ST model pickle
    if PKL.exists():
        mtime = datetime.fromtimestamp(PKL.stat().st_mtime)
        age_days = (datetime.now() - mtime).days
        check("ST model pickle", age_days < 7, f"trained {mtime.strftime('%Y-%m-%d %H:%M')} ({age_days}d ago)",
              "cd AESO\\ST_Forecast && ..\\..\\venv\\Scripts\\python -m models.forecast_st --config config/st_forecast.yaml --train")
    else:
        check("ST model pickle", False, "not found — needs training",
              "cd AESO\\ST_Forecast && ..\\..\\venv\\Scripts\\python -m models.forecast_st --config config/st_forecast.yaml --train")

    # forecast_st_output
    if "forecast_st_output" in tbls:
        r = conn.execute("SELECT COUNT(*), MAX(predicted_at) FROM forecast_st_output").fetchone()
        age = age_hours(r[1])
        check("forecast", age < 8, f"{r[0]} rows, last predicted {r[1]} ({age:.1f}h ago)",
              "cd AESO\\ST_Forecast && ..\\..\\venv\\Scripts\\python -m models.forecast_st --config config/st_forecast.yaml --predict")
    else:
        check("forecast", False, "no output table yet — run predict")

    # raw_api coverage
    if "raw_api" in tbls:
        r = conn.execute("SELECT source, COUNT(*), MAX(interval_ts) FROM raw_api GROUP BY source").fetchall()
        print(f"\n  raw_api sources:")
        for row in r:
            print(f"    {row[0]:25s}  {row[1]:7,} rows  latest: {row[2]}")

    conn.close()
    print()


if __name__ == "__main__":
    main()
