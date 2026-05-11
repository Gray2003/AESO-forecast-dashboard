"""
AESO/ST_Forecast/pipeline/ingest_weather.py

Live hourly fetch of GFS weather forecast into the weather_gfs table.
Run this each hour after AESO data is ingested, before build_features_rt.

DATA SOURCE & LOOK-AHEAD SAFETY
================================
Source : Open-Meteo Live Forecast API (GFS Seamless)
URL    : api.open-meteo.com/v1/forecast

Uses the SAME model (gfs_seamless) as backfill_weather.py so training and
live prediction see consistent feature values. No API key required.

GFS publication schedule (Alberta MST = UTC-7):
  00Z run -> available ~03:30Z = 20:30 MST previous day
  06Z run -> available ~09:30Z = 02:30 MST
  12Z run -> available ~15:30Z = 08:30 MST
  18Z run -> available ~21:30Z = 14:30 MST

Worst-case age of GFS data at any Alberta hour: ~9h.
Weather at row HE(T) was published before HE(T) started.
Safe to use as feature predicting HE(T+1) or HE(T+2). No look-ahead.

Fetches forecast_days=1 (current day + partial next day) so that HE(T+1)
and HE(T+2) weather is also available for the model if desired in future.
Only rows matching already-settled hours are used as training features.

Usage:
    python pipeline/ingest_weather.py --config config/st_forecast.yaml
"""

import json
import sqlite3
import time
import urllib.parse
import urllib.request
import argparse
from pathlib import Path

import pandas as pd
import yaml
from loguru import logger

from pipeline.backfill_weather import WEATHER_VARS, LAT, LON, ensure_table

LIVE_URL   = "https://api.open-meteo.com/v1/forecast"
SOURCE_TAG = "gfs_live"


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def get_db_path(cfg: dict, config_path: str) -> Path:
    raw  = cfg.get("db_path", "../data/sqlite/cache.db")
    base = Path(config_path).parent.parent
    return (base / raw).resolve()


def fetch_live() -> pd.DataFrame:
    """
    Fetch current + next 2 days of GFS forecast.
    Returns DataFrame indexed by local Alberta time (naive, hourly).
    """
    params = {
        "latitude":      LAT,
        "longitude":     LON,
        "hourly":        ",".join(WEATHER_VARS),
        "forecast_days": 2,
        "timezone":      "America/Edmonton",
        "models":        "gfs_seamless",
    }
    url = LIVE_URL + "?" + urllib.parse.urlencode(params)
    with urllib.request.urlopen(url, timeout=30) as r:
        data = json.loads(r.read())

    hourly = data["hourly"]
    df = pd.DataFrame(hourly)
    df["time"] = pd.to_datetime(df["time"])
    df = df.set_index("time")
    return df


def write_rows(conn: sqlite3.Connection, df: pd.DataFrame) -> int:
    cols         = ["interval_ts"] + WEATHER_VARS + ["source", "fetched_at"]
    placeholders = ",".join("?" for _ in cols)
    sql = f"INSERT OR REPLACE INTO weather_gfs ({','.join(cols)}) VALUES ({placeholders})"

    now  = time.time()
    rows = 0
    for ts, row in df.iterrows():
        vals = [str(ts)] + [row.get(v) for v in WEATHER_VARS] + [SOURCE_TAG, now]
        conn.execute(sql, vals)
        rows += 1
    conn.commit()
    return rows


def ingest(conn: sqlite3.Connection) -> int:
    ensure_table(conn)
    logger.info("Fetching GFS live weather forecast...")

    try:
        df   = fetch_live()
        rows = write_rows(conn, df)
        logger.info(f"  weather_gfs updated: {rows} rows (source={SOURCE_TAG})")
        return rows
    except Exception as ex:
        logger.error(f"  Live weather fetch failed: {ex}")
        return 0


def main():
    script_dir  = Path(__file__).resolve().parent
    default_cfg = script_dir.parent / "config" / "st_forecast.yaml"

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(default_cfg))
    args = parser.parse_args()

    cfg     = load_config(args.config)
    db_path = get_db_path(cfg, args.config)
    conn    = sqlite3.connect(db_path)

    ingest(conn)
    conn.close()


if __name__ == "__main__":
    main()
