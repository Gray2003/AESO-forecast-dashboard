"""
AESO/refresh_live.py — Tiered live refresh scheduler.

Daily cycle  (runs once after midnight each day):
  1. build_features     — full 50k-row rebuild of features table
  2. build_features_st  — full 50k-row rebuild of features_st
  3. train              — retrain XGBoost models, save to pickle

Hourly cycle (runs every hour):
  1. backfill           — pull latest pool prices + AIL from AESO API
  2. features_st        — fast incremental upsert of last 3 rows into features_st
  3. weather            — fetch latest GFS forecast
  4. predict            — load pickle + generate P10/P50/P90

Usage:
    ..\venv\Scripts\python refresh_live.py            # loop forever (1h interval)
    ..\venv\Scripts\python refresh_live.py --once     # one cycle and exit
    ..\venv\Scripts\python refresh_live.py --interval 1800   # every 30 min
"""

import argparse
import subprocess
import time
from datetime import datetime, date
from pathlib import Path
from zoneinfo import ZoneInfo

MT = ZoneInfo("America/Edmonton")

HERE   = Path(__file__).resolve().parent        # …/AESO
ROOT   = HERE.parent                            # …/power_trading
ST     = HERE / "ST_Forecast"
PYTHON = str(ROOT / "venv" / "Scripts" / "python.exe")

DAILY_FLAG = HERE / ".last_daily"


DAILY_STEPS = [
    ("build_features",    [PYTHON, "pipeline/build_features.py",        "--config", "config/aeso_current.yaml"],           HERE),
    ("build_features_st", [PYTHON, "-m", "pipeline.build_features_rt",  "--config", "config/st_forecast.yaml"],            ST),
    ("train",             [PYTHON, "-m", "models.forecast_st",          "--config", "config/st_forecast.yaml", "--train"], ST),
]

HOURLY_STEPS = [
    ("backfill",    [PYTHON, "pipeline/backfill_aeso.py",               "--config", "config/aeso_current.yaml"],                                   HERE),
    ("features_st", [PYTHON, "-m", "pipeline.build_features_rt",        "--config", "config/st_forecast.yaml", "--incremental"],                   ST),
    ("weather",     [PYTHON, "-m", "pipeline.ingest_weather",           "--config", "config/st_forecast.yaml"],                                    ST),
    ("predict",     [PYTHON, "-m", "models.forecast_st",                "--config", "config/st_forecast.yaml", "--predict"],                       ST),
]


def run_step(label, cmd, cwd):
    start = datetime.now(MT).strftime("%H:%M:%S")
    print(f"  [{start}] {label} ...", flush=True)
    r = subprocess.run(cmd, cwd=str(cwd))
    status = "OK" if r.returncode == 0 else f"FAILED (exit {r.returncode})"
    print(f"  [{label}] {status}", flush=True)
    return r.returncode == 0


def needs_daily() -> bool:
    today = datetime.now(MT).date()
    if not DAILY_FLAG.exists():
        return True
    try:
        last = date.fromisoformat(DAILY_FLAG.read_text().strip())
        return last < today
    except Exception:
        return True


def mark_daily():
    DAILY_FLAG.write_text(datetime.now(MT).date().isoformat())


def cycle():
    t0 = datetime.now(MT)
    print(f"\n{'='*56}", flush=True)
    print(f"  Refresh started: {t0.strftime('%Y-%m-%d %H:%M:%S')} MT", flush=True)
    print(f"{'='*56}", flush=True)

    results = []

    if needs_daily():
        print("  [daily] Running full rebuild + train...", flush=True)
        for label, cmd, cwd in DAILY_STEPS:
            ok = run_step(label, cmd, cwd)
            results.append((label, ok))
        if all(ok for _, ok in results):
            mark_daily()

    for label, cmd, cwd in HOURLY_STEPS:
        ok = run_step(label, cmd, cwd)
        results.append((label, ok))

    elapsed = int((datetime.now(MT) - t0).total_seconds())
    failed  = [l for l, ok in results if not ok]
    if failed:
        print(f"\n  WARNING: failed steps: {', '.join(failed)}", flush=True)
    else:
        print(f"\n  All steps OK ({elapsed}s)", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--once",     action="store_true", help="Run one cycle and exit")
    parser.add_argument("--interval", type=int, default=3600, help="Seconds between runs (default: 3600)")
    args = parser.parse_args()

    print(f"AESO live refresh — interval {args.interval // 60} min  (Ctrl+C to stop)", flush=True)

    cycle()
    if args.once:
        return

    while True:
        print(f"\n  Sleeping {args.interval // 60} min ...", flush=True)
        time.sleep(args.interval)
        cycle()


if __name__ == "__main__":
    main()
