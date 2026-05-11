"""
pipeline/backfill_aeso.py — Historical Data Backfill via AESO API

Pulls hourly pool prices and Alberta Internal Load (AIL) from the AESO API
going back to 2018-01-01. Stores in the same SQLite cache used by ingest.py.

The Pool Price API returns max 1 year per request, so we chunk by year.
The Actual Forecast API has the same 1-year limit.

Usage:
    python pipeline/backfill_aeso.py --config config/aeso_current.yaml
    python pipeline/backfill_aeso.py --config config/aeso_current.yaml --start 2020-01-01
    python pipeline/backfill_aeso.py --config config/aeso_current.yaml --source pool_price
    python pipeline/backfill_aeso.py --config config/aeso_current.yaml --source ail
"""

import argparse
import json
import os
import sqlite3
import time
from datetime import datetime, timezone, timedelta, date
from pathlib import Path

import requests
import yaml
from dotenv import load_dotenv
from loguru import logger


load_dotenv()

DB_PATH = Path("data/sqlite/cache.db")
MAX_RETRIES = 3
RETRY_DELAY = 5        # seconds between retries
CHUNK_DELAY = 2         # seconds between year-chunks (be polite to API)
MAX_DAYS_PER_REQUEST = 365  # API limit: 1 year max per request


def init_db(db_path: Path = DB_PATH) -> sqlite3.Connection:
    """Initialize SQLite cache (same schema as ingest.py)."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=5000")

    conn.execute("""
        CREATE TABLE IF NOT EXISTS raw_api (
            source      TEXT    NOT NULL,
            interval_ts TEXT    NOT NULL,
            fetched_at  REAL    NOT NULL,
            payload     TEXT    NOT NULL,
            PRIMARY KEY (source, interval_ts)
        )
    """)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS ingest_log (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            source      TEXT    NOT NULL,
            fetched_at  REAL    NOT NULL,
            status      TEXT    NOT NULL,
            rows_count  INTEGER DEFAULT 0,
            error_msg   TEXT    DEFAULT NULL
        )
    """)

    conn.commit()
    return conn


def fetch_json(url: str, headers: dict, timeout: int = 120) -> dict:
    """Fetch JSON with retry logic."""
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            r = requests.get(url, headers=headers, timeout=timeout)
            r.raise_for_status()
            return r.json()
        except Exception as e:
            if attempt < MAX_RETRIES:
                logger.warning(f"  Attempt {attempt} failed: {e}. Retrying in {RETRY_DELAY}s...")
                time.sleep(RETRY_DELAY)
            else:
                raise


def generate_date_chunks(start_date: date, end_date: date) -> list:
    """
    Split a date range into chunks of MAX_DAYS_PER_REQUEST days.
    Returns list of (chunk_start, chunk_end) tuples.
    """
    chunks = []
    current = start_date
    while current < end_date:
        chunk_end = min(current + timedelta(days=MAX_DAYS_PER_REQUEST - 1), end_date)
        chunks.append((current, chunk_end))
        current = chunk_end + timedelta(days=1)
    return chunks


def backfill_pool_price(conn: sqlite3.Connection, base_url: str, api_key: str,
                        start_date: date, end_date: date) -> int:
    """
    Backfill hourly pool prices from AESO API.

    Response structure:
    {
        "return": {
            "Pool Price Report": [
                {
                    "begin_datetime_utc": "2018-01-01 07:00",
                    "begin_datetime_mpt": "2018-01-01 00:00",
                    "pool_price": "22.21",
                    "forecast_pool_price": "24.66",
                    "rolling_30day_avg": "22.31"
                }, ...
            ]
        }
    }

    Each hourly record is stored as a separate row keyed by MPT timestamp.
    """
    endpoint = "/poolprice-api/v1.1/price/poolPrice"
    headers = {"API-KEY": api_key}
    chunks = generate_date_chunks(start_date, end_date)
    total_rows = 0

    logger.info(f"Pool Price backfill: {start_date} to {end_date} ({len(chunks)} chunks)")

    for i, (chunk_start, chunk_end) in enumerate(chunks, 1):
        url = f"{base_url}{endpoint}?startDate={chunk_start}&endDate={chunk_end}"
        logger.info(f"  Chunk {i}/{len(chunks)}: {chunk_start} to {chunk_end}")

        try:
            data = fetch_json(url, headers)
            payload = data.get("return", data)
            records = payload.get("Pool Price Report", [])

            chunk_rows = 0
            for record in records:
                ts_mpt = record.get("begin_datetime_mpt", "")
                price = record.get("pool_price", "")

                # Skip records with no settled price yet
                if not ts_mpt or price == "":
                    continue

                # Store each hour individually, keyed by MPT timestamp
                conn.execute(
                    "INSERT OR REPLACE INTO raw_api (source, interval_ts, fetched_at, payload) "
                    "VALUES (?, ?, ?, ?)",
                    ("pool_price_hist", ts_mpt, time.time(), json.dumps(record))
                )
                chunk_rows += 1

            conn.commit()
            total_rows += chunk_rows
            logger.info(f"    -> {chunk_rows} hourly records stored")

            # Log this chunk
            conn.execute(
                "INSERT INTO ingest_log (source, fetched_at, status, rows_count) "
                "VALUES (?, ?, ?, ?)",
                (f"backfill_pool_price:{chunk_start}", time.time(), "OK", chunk_rows)
            )
            conn.commit()

        except Exception as e:
            logger.error(f"    -> FAILED: {e}")
            conn.execute(
                "INSERT INTO ingest_log (source, fetched_at, status, error_msg) "
                "VALUES (?, ?, ?, ?)",
                (f"backfill_pool_price:{chunk_start}", time.time(), "ERROR", str(e))
            )
            conn.commit()

        # Be polite between chunks
        if i < len(chunks):
            time.sleep(CHUNK_DELAY)

    logger.info(f"Pool Price backfill complete: {total_rows} total records")
    return total_rows


def backfill_ail(conn: sqlite3.Connection, base_url: str, api_key: str,
                 start_date: date, end_date: date) -> int:
    """
    Backfill hourly Alberta Internal Load from AESO Actual Forecast API.

    Response structure:
    {
        "return": {
            "Actual Forecast Report": [
                {
                    "begin_datetime_utc": "2018-01-01 07:00",
                    "begin_datetime_mpt": "2018-01-01 00:00",
                    "alberta_internal_load": "9500",
                    "forecast_alberta_internal_load": "9450"
                }, ...
            ]
        }
    }
    """
    endpoint = "/actualforecast-api/v1/load/albertaInternalLoad"
    headers = {"API-KEY": api_key}
    chunks = generate_date_chunks(start_date, end_date)
    total_rows = 0

    logger.info(f"AIL backfill: {start_date} to {end_date} ({len(chunks)} chunks)")

    for i, (chunk_start, chunk_end) in enumerate(chunks, 1):
        url = f"{base_url}{endpoint}?startDate={chunk_start}&endDate={chunk_end}"
        logger.info(f"  Chunk {i}/{len(chunks)}: {chunk_start} to {chunk_end}")

        try:
            data = fetch_json(url, headers)
            payload = data.get("return", data)
            records = payload.get("Actual Forecast Report", [])

            chunk_rows = 0
            for record in records:
                ts_mpt = record.get("begin_datetime_mpt", "")
                load_val = record.get("alberta_internal_load", "")

                if not ts_mpt or load_val == "":
                    continue

                conn.execute(
                    "INSERT OR REPLACE INTO raw_api (source, interval_ts, fetched_at, payload) "
                    "VALUES (?, ?, ?, ?)",
                    ("ail_hist", ts_mpt, time.time(), json.dumps(record))
                )
                chunk_rows += 1

            conn.commit()
            total_rows += chunk_rows
            logger.info(f"    -> {chunk_rows} hourly records stored")

            conn.execute(
                "INSERT INTO ingest_log (source, fetched_at, status, rows_count) "
                "VALUES (?, ?, ?, ?)",
                (f"backfill_ail:{chunk_start}", time.time(), "OK", chunk_rows)
            )
            conn.commit()

        except Exception as e:
            logger.error(f"    -> FAILED: {e}")
            conn.execute(
                "INSERT INTO ingest_log (source, fetched_at, status, error_msg) "
                "VALUES (?, ?, ?, ?)",
                (f"backfill_ail:{chunk_start}", time.time(), "ERROR", str(e))
            )
            conn.commit()

        if i < len(chunks):
            time.sleep(CHUNK_DELAY)

    logger.info(f"AIL backfill complete: {total_rows} total records")
    return total_rows


def verify_backfill(conn: sqlite3.Connection) -> None:
    """Print summary statistics of backfilled data."""
    logger.info("=" * 60)
    logger.info("BACKFILL VERIFICATION")
    logger.info("=" * 60)

    for source in ["pool_price_hist", "ail_hist"]:
        row = conn.execute(
            "SELECT COUNT(*), MIN(interval_ts), MAX(interval_ts) FROM raw_api WHERE source=?",
            (source,)
        ).fetchone()
        count, min_ts, max_ts = row
        logger.info(f"  {source}: {count:,} rows | {min_ts} to {max_ts}")

    # Check for gaps in pool price (should have ~8,760 rows per year)
    row = conn.execute(
        "SELECT COUNT(*) FROM raw_api WHERE source='pool_price_hist'"
    ).fetchone()
    total = row[0]
    if total > 0:
        years = total / 8760
        logger.info(f"  Pool price coverage: ~{years:.1f} years ({total:,} hours)")

    # Check spike count (pool_price > 100 CAD/MWh)
    spike_row = conn.execute("""
        SELECT COUNT(*) FROM raw_api
        WHERE source='pool_price_hist'
        AND CAST(json_extract(payload, '$.pool_price') AS REAL) > 100
    """).fetchone()
    if spike_row:
        logger.info(f"  Spike hours (>$100/MWh): {spike_row[0]:,}")

    logger.info("=" * 60)


def main():
    parser = argparse.ArgumentParser(description="AESO Historical Data Backfill")
    parser.add_argument("--config", required=True, help="Path to market config YAML")
    _default_start = (date.today() - timedelta(days=3 * 365)).isoformat()
    parser.add_argument("--start", type=str, default=_default_start,
                        help="Backfill start date (YYYY-MM-DD). Default: 3 years ago")
    parser.add_argument("--end", type=str, default=None,
                        help="Backfill end date (YYYY-MM-DD). Default: yesterday")
    parser.add_argument("--source", type=str, default="all",
                        choices=["all", "pool_price", "ail"],
                        help="Which data to backfill. Default: all")
    parser.add_argument("--verify-only", action="store_true",
                        help="Only run verification on existing data")

    args = parser.parse_args()

    # Load config (just to confirm market name)
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    logger.info(f"Config: {cfg['market_name']}")

    # API credentials
    api_key = os.environ.get("AESO_API_KEY", "")
    base_url = os.environ.get("AESO_BASE_URL", "https://apimgw.aeso.ca/public")
    if not api_key:
        logger.error("AESO_API_KEY not set in .env — cannot backfill")
        return

    conn = init_db()

    if args.verify_only:
        verify_backfill(conn)
        conn.close()
        return

    # Parse dates
    start_date = date.fromisoformat(args.start)
    if args.end:
        end_date = date.fromisoformat(args.end)
    else:
        end_date = date.today()

    logger.info(f"Backfill range: {start_date} to {end_date}")
    logger.info(f"API base: {base_url}")

    # Run backfill
    if args.source in ("all", "pool_price"):
        backfill_pool_price(conn, base_url, api_key, start_date, end_date)

    if args.source in ("all", "ail"):
        backfill_ail(conn, base_url, api_key, start_date, end_date)

    # Verify
    verify_backfill(conn)
    conn.close()
    logger.info("Done.")


if __name__ == "__main__":
    main()
