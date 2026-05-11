"""
AESO/ST_Forecast/pipeline/backfill_weather.py

One-time backfill of GFS historical weather data into the weather_gfs table.

DATA SOURCE & LOOK-AHEAD SAFETY
================================
Source : Open-Meteo Historical Forecast API (GFS Seamless)
URL    : historical-forecast-api.open-meteo.com/v1/forecast
Model  : gfs_seamless

This is NOT ERA5 reanalysis. ERA5 blends observations made after the fact and
is NOT what was available at prediction time. GFS Seamless historical stitches
successive GFS runs so each hourly row represents the forecast that GFS actually
published before that hour — identical in provenance to the live forecast API
used in production. This guarantees train/live consistency and prevents
look-ahead bias in backtesting.

Availability : 2018-01-01 to ~yesterday (1-day lag)
Resolution   : hourly

Usage:
    python pipeline/backfill_weather.py --config config/st_forecast.yaml
    python pipeline/backfill_weather.py --config config/st_forecast.yaml --start 2022-01-01
    python pipeline/backfill_weather.py --config config/st_forecast.yaml --verify
"""

import argparse
import json
import sqlite3
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd
import yaml
from loguru import logger

# All variables confirmed non-null for Alberta in GFS historical API
# (wind_speed_180m and precipitation_probability excluded — all-null in GFS historical)
WEATHER_VARS = [
    "temperature_2m",
    "relative_humidity_2m",
    "dew_point_2m",
    "apparent_temperature",
    "precipitation",
    "rain",
    "snowfall",
    "snow_depth",
    "weather_code",
    "pressure_msl",
    "surface_pressure",
    "cloud_cover",
    "cloud_cover_low",
    "cloud_cover_mid",
    "cloud_cover_high",
    "visibility",
    "vapour_pressure_deficit",
    "wind_speed_10m",
    "wind_speed_80m",
    "wind_speed_100m",
    "wind_speed_120m",
    "wind_direction_10m",
    "wind_direction_80m",
    "wind_direction_120m",
    "wind_gusts_10m",
    "shortwave_radiation",
    "direct_radiation",
    "diffuse_radiation",
    "direct_normal_irradiance",
    "cape",
    "freezing_level_height",
    "sunshine_duration",
    "is_day",
]

LAT, LON      = 51.0, -113.5
GFS_MIN_DATE  = "2018-01-01"
FORECAST_URL  = "https://historical-forecast-api.open-meteo.com/v1/forecast"
CHUNK_DAYS    = 90
SOURCE_TAG    = "gfs_hist"


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def get_db_path(cfg: dict, config_path: str) -> Path:
    raw  = cfg.get("db_path", "../data/sqlite/cache.db")
    base = Path(config_path).parent.parent
    return (base / raw).resolve()


def ensure_table(conn: sqlite3.Connection) -> None:
    cols_sql = ",\n    ".join(f"{v}  REAL" for v in WEATHER_VARS)
    conn.execute(f"""
        CREATE TABLE IF NOT EXISTS weather_gfs (
            interval_ts  TEXT PRIMARY KEY,
            {cols_sql},
            source       TEXT,
            fetched_at   REAL
        )
    """)
    conn.commit()


def fetch_chunk(start: str, end: str) -> pd.DataFrame:
    """
    Fetch one chunk from GFS Historical Forecast API.
    Returns DataFrame indexed by local Alberta time (naive, hourly).
    """
    params = {
        "latitude":   LAT,
        "longitude":  LON,
        "start_date": start,
        "end_date":   end,
        "hourly":     ",".join(WEATHER_VARS),
        "timezone":   "America/Edmonton",
        "models":     "gfs_seamless",
    }
    url = FORECAST_URL + "?" + urllib.parse.urlencode(params)
    with urllib.request.urlopen(url, timeout=30) as r:
        data = json.loads(r.read())

    hourly = data["hourly"]
    df = pd.DataFrame(hourly)
    df["time"] = pd.to_datetime(df["time"])
    df = df.set_index("time")
    return df


def get_existing_range(conn: sqlite3.Connection):
    """Return (min_ts, max_ts) already in weather_gfs, or (None, None)."""
    row = conn.execute(
        "SELECT MIN(interval_ts), MAX(interval_ts) FROM weather_gfs WHERE source=?",
        (SOURCE_TAG,)
    ).fetchone()
    return row[0], row[1]


def write_chunk(conn: sqlite3.Connection, df: pd.DataFrame) -> int:
    cols   = ["interval_ts"] + WEATHER_VARS + ["source", "fetched_at"]
    placeholders = ",".join("?" for _ in cols)
    sql = f"INSERT OR REPLACE INTO weather_gfs ({','.join(cols)}) VALUES ({placeholders})"

    now = time.time()
    rows = 0
    for ts, row in df.iterrows():
        vals = [str(ts)] + [row.get(v) for v in WEATHER_VARS] + [SOURCE_TAG, now]
        conn.execute(sql, vals)
        rows += 1
    conn.commit()
    return rows


def backfill(conn: sqlite3.Connection, start_date: str, end_date: str) -> int:
    ensure_table(conn)

    # Enforce GFS availability floor
    if start_date < GFS_MIN_DATE:
        logger.warning(f"GFS historical not available before {GFS_MIN_DATE} — clipping start")
        start_date = GFS_MIN_DATE

    # Skip ranges already in DB
    existing_min, existing_max = get_existing_range(conn)
    if existing_max and existing_max >= end_date:
        logger.info(f"weather_gfs already covers up to {existing_max} — nothing to do")
        return 0

    fetch_start = existing_max[:10] if existing_max else start_date
    logger.info(f"Backfilling weather_gfs: {fetch_start} to {end_date}")

    dates      = pd.date_range(fetch_start, end_date, freq=f"{CHUNK_DAYS}D")
    total_rows = 0

    for i, chunk_start in enumerate(dates):
        chunk_end = min(
            chunk_start + pd.Timedelta(days=CHUNK_DAYS - 1),
            pd.Timestamp(end_date)
        )
        s = chunk_start.strftime("%Y-%m-%d")
        e = chunk_end.strftime("%Y-%m-%d")
        logger.info(f"  Chunk {i+1}/{len(dates)}: {s} to {e}")

        try:
            df   = fetch_chunk(s, e)
            rows = write_chunk(conn, df)
            total_rows += rows
            logger.info(f"    -> {rows} rows written")
            time.sleep(0.3)
        except Exception as ex:
            logger.error(f"    -> FAILED: {ex}")

    logger.info(f"Backfill complete: {total_rows:,} total rows")
    return total_rows


def verify(conn: sqlite3.Connection) -> None:
    ensure_table(conn)
    row = conn.execute(
        "SELECT COUNT(*), MIN(interval_ts), MAX(interval_ts) FROM weather_gfs WHERE source=?",
        (SOURCE_TAG,)
    ).fetchone()
    count, min_ts, max_ts = row
    print(f"\nweather_gfs summary (source={SOURCE_TAG}):")
    print(f"  Rows      : {count:,}")
    print(f"  Date range: {min_ts}  ->  {max_ts}")

    print("\nSample (last 5 rows):")
    sample = pd.read_sql(
        """SELECT interval_ts, temperature_2m, wind_speed_80m, wind_speed_100m,
                  shortwave_radiation, snow_depth, surface_pressure
           FROM weather_gfs WHERE source='gfs_hist'
           ORDER BY interval_ts DESC LIMIT 5""",
        conn,
    )
    print(sample.to_string(index=False))


def main():
    script_dir  = Path(__file__).resolve().parent
    default_cfg = script_dir.parent / "config" / "st_forecast.yaml"

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(default_cfg))
    parser.add_argument("--start",  default=None,
                        help=f"Start date (min {GFS_MIN_DATE}). Defaults to training start in config.")
    parser.add_argument("--verify", action="store_true", help="Print summary only, no fetch")
    args = parser.parse_args()

    cfg      = load_config(args.config)
    db_path  = get_db_path(cfg, args.config)
    conn     = sqlite3.connect(db_path)

    if args.verify:
        verify(conn)
        conn.close()
        return

    start_date = args.start or cfg["training"]["start_date"]
    end_date   = pd.Timestamp.now().strftime("%Y-%m-%d")

    logger.info(f"DB      : {db_path}")
    logger.info(f"Source  : GFS Seamless Historical Forecast (Open-Meteo)")
    logger.info(f"Period  : {start_date} to {end_date}")
    logger.info(f"Vars    : {len(WEATHER_VARS)}")

    backfill(conn, start_date, end_date)
    verify(conn)
    conn.close()


if __name__ == "__main__":
    main()
