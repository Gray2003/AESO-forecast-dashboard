"""
short term forecast/pipeline/ingest_load_outage.py

Backfills load outage forecast data from AESO Load Outage Forecast API v1.

Endpoint: GET /loadoutageforecast-api/v1/loadOutageReport
          ?startDate={yyyy-mm-dd}&endDate={yyyy-mm-dd}

History available from 2013-09-22.
Data represents hourly aggregated load outages in MW, submitted by participants.

Output: aeso_load_outage table
    interval_ts     TEXT  — MPT timestamp, hourly, ISO format
    load_outage_mw  REAL  — aggregated forecasted load outage for the hour

Usage:
    # Full backfill from 2013-09-22 to today
    python pipeline/ingest_load_outage.py --config config/st_forecast.yaml

    # Partial backfill
    python pipeline/ingest_load_outage.py --config config/st_forecast.yaml --start 2021-01-01

    # Incremental update (last 7 days)
    python pipeline/ingest_load_outage.py --config config/st_forecast.yaml --start 2025-01-01

    # Verify table without fetching
    python pipeline/ingest_load_outage.py --config config/st_forecast.yaml --verify
"""

import argparse
import os
import sqlite3
import time
from datetime import date as date_type
from pathlib import Path

import pandas as pd
import requests
import yaml
from dotenv import load_dotenv
from loguru import logger

load_dotenv()

BASE_URL      = os.environ.get("AESO_BASE_URL", "https://apimgw.aeso.ca/public")
API_KEY       = os.environ.get("AESO_API_KEY", "")
ENDPOINT      = "/loadoutageforecast-api/v1/loadOutageReport"
HISTORY_START = "2013-09-22"


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def get_db_path(cfg: dict, config_path: str) -> Path:
    raw = cfg.get("db_path", "../data/sqlite/cache.db")
    base = Path(config_path).parent.parent
    return (base / raw).resolve()


def _ensure_table(conn: sqlite3.Connection) -> None:
    conn.execute("""
        CREATE TABLE IF NOT EXISTS aeso_load_outage (
            interval_ts     TEXT NOT NULL PRIMARY KEY,
            load_outage_mw  REAL
        )
    """)
    conn.commit()


def backfill_load_outage(conn: sqlite3.Connection,
                         start_date: str = HISTORY_START,
                         end_date: str = None,
                         days_per_chunk: int = 30) -> int:
    """
    Fetch hourly load outage forecast data and store in aeso_load_outage.
    Processes in monthly chunks to avoid large API responses.

    Returns total rows written.
    """
    if not API_KEY:
        raise RuntimeError("AESO_API_KEY not set in .env")

    _ensure_table(conn)

    start   = date_type.fromisoformat(start_date)
    end     = date_type.fromisoformat(end_date) if end_date else date_type.today()
    headers = {"API-KEY": API_KEY}
    url     = BASE_URL + ENDPOINT

    total_rows = 0
    cs = start

    while cs <= end:
        ce = min(date_type.fromordinal(cs.toordinal() + days_per_chunk - 1), end)
        logger.info(f"  Fetching {cs} → {ce} ...")

        try:
            r = requests.get(url, headers=headers,
                             params={"startDate": str(cs), "endDate": str(ce)},
                             timeout=60)
            r.raise_for_status()
            data = r.json()

            records = data.get("loadOutagePerHourVO", [])
            if not records:
                logger.warning(f"    No records for {cs} → {ce}")
                cs = date_type.fromordinal(ce.toordinal() + 1)
                time.sleep(1)
                continue

            chunk_rows = 0
            for rec in records:
                ts_raw = rec.get("begin_datetime_mpt", "")
                # Field name includes spaces and units per API spec
                mw = rec.get("load_outage_forecast (in MW)")
                if not ts_raw or mw is None:
                    continue

                try:
                    ts = pd.Timestamp(ts_raw).isoformat()
                except Exception:
                    logger.warning(f"    Unparseable timestamp: {ts_raw!r}")
                    continue

                conn.execute(
                    "INSERT OR REPLACE INTO aeso_load_outage "
                    "(interval_ts, load_outage_mw) VALUES (?,?)",
                    (ts, float(mw))
                )
                chunk_rows += 1

            conn.commit()
            total_rows += chunk_rows
            logger.info(f"    -> {chunk_rows} rows written")

        except Exception as e:
            logger.error(f"    -> FAILED {cs} → {ce}: {e}")

        cs = date_type.fromordinal(ce.toordinal() + 1)
        time.sleep(1)

    logger.info(f"Load Outage backfill complete: {total_rows} total rows")
    return total_rows


def verify(conn: sqlite3.Connection) -> None:
    """Print summary of aeso_load_outage table."""
    tables = {r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'"
    ).fetchall()}
    if "aeso_load_outage" not in tables:
        print("aeso_load_outage table does not exist — run backfill first")
        return

    row_count  = conn.execute("SELECT COUNT(*) FROM aeso_load_outage").fetchone()[0]
    date_range = conn.execute(
        "SELECT MIN(interval_ts), MAX(interval_ts) FROM aeso_load_outage"
    ).fetchone()
    nulls  = conn.execute(
        "SELECT COUNT(*) FROM aeso_load_outage WHERE load_outage_mw IS NULL"
    ).fetchone()[0]
    avg_mw = conn.execute(
        "SELECT AVG(load_outage_mw) FROM aeso_load_outage"
    ).fetchone()[0]

    print(f"\naeso_load_outage summary:")
    print(f"  Rows:       {row_count:,}")
    print(f"  Date range: {date_range[0]}  →  {date_range[1]}")
    print(f"  NULL MW:    {nulls}")
    print(f"  Avg MW:     {avg_mw:.1f}" if avg_mw else "  Avg MW:  —")

    sample = pd.read_sql(
        "SELECT * FROM aeso_load_outage ORDER BY interval_ts DESC LIMIT 5",
        conn,
    )
    print("\nSample (last 5 rows):")
    print(sample.to_string(index=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/st_forecast.yaml")
    parser.add_argument("--start",  default=HISTORY_START,
                        help=f"Start date for backfill (default: {HISTORY_START})")
    parser.add_argument("--end",    default=None,
                        help="End date for backfill (default: today)")
    parser.add_argument("--verify", action="store_true",
                        help="Print table summary only, no API calls")
    args = parser.parse_args()

    cfg     = load_config(args.config)
    db_path = get_db_path(cfg, args.config)
    conn    = sqlite3.connect(db_path)

    try:
        if args.verify:
            verify(conn)
        else:
            n = backfill_load_outage(conn, start_date=args.start, end_date=args.end)
            logger.info(f"Done — {n:,} rows in aeso_load_outage")
            verify(conn)
    finally:
        conn.close()


if __name__ == "__main__":
    main()
