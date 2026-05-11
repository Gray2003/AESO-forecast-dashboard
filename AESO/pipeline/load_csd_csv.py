"""
pipeline/load_csd_csv.py — Manual CSV Data Loader

Loads all data that cannot be fetched via API and must be downloaded manually:

  1. CSD Generation (Hourly) CSVs — plant-level hourly generation from AESO Box
  2. Pool Price bulk CSVs        — historical hourly pool prices (pre-2015 or supplemental)
  3. AESO Annual Market Stats    — general AESO historical market stats CSVs
  4. PJM bulk CSVs               — PJM historical data from dataminer2.pjm.com
  5. Cutplane CSV                — Fort McMurray 500kV flow (AESO data request required)

All data is written to the same SQLite cache as ingest.py.
For API-fetchable data (pool prices 2015+, SMP, EIA, gen capacity), use ingest.py.

Where to get each file:
  CSD Generation:  AESO Box (internal access) or AESO data requests
  Pool Price bulk: AESO ETS bulk download or data requests (pre-2015 only;
                   post-2015 use: python pipeline/backfill_aeso.py)
  Cutplane:        aeso.ca/market/data-requests/ — request "Fort McMurray 500kV Cutplane Flow"
  PJM:             dataminer2.pjm.com

Usage:
    # Load CSD generation history
    python pipeline/load_csd_csv.py --config config/aeso_current.yaml --load-csd --raw-dir data/raw/

    # Load pool price bulk CSVs (pre-2015 history)
    python pipeline/load_csd_csv.py --config config/aeso_current.yaml --load-pool-bulk --bulk-dir data/raw/

    # Load Fort McMurray cutplane CSV (after manual download from AESO)
    python pipeline/load_csd_csv.py --config config/aeso_current.yaml --load-cutplane --cutplane-file data/raw/cutplane_2014_2025.csv

    # Load AESO annual market stats CSVs
    python pipeline/load_csd_csv.py --config config/aeso_current.yaml --load-aeso-hist --bulk-dir data/raw/

    # Load PJM bulk CSVs
    python pipeline/load_csd_csv.py --config config/pjm.yaml --load-pjm-bulk --bulk-dir data/raw/

    # Verify all loaded data
    python pipeline/load_csd_csv.py --config config/aeso_current.yaml --verify-only
"""

import argparse
import json
import os
import re
import sqlite3
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import pandas as pd
import yaml
from dotenv import load_dotenv
from loguru import logger

load_dotenv()

DB_PATH = Path("data/sqlite/cache.db")
RAW_DIR = Path("data/raw")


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


def find_csd_csvs(raw_dir: Path, start_year: int = 2015) -> list:
    """Find all CSD hourly CSVs from start_year onward, sorted by name."""
    all_csvs = sorted(raw_dir.glob("CSD Generation (Hourly)*.csv"))
    filtered = []
    for f in all_csvs:
        # Extract year from filename patterns like:
        #   "CSD Generation (Hourly) - 2024-01 to 2024-06.csv"
        #   "CSD Generation (Hourly) - 2025-07.csv"
        name = f.name
        # Find the first 4-digit year in the filename
        years = re.findall(r'(\d{4})', name)
        if years and int(years[0]) >= start_year:
            filtered.append(f)
    return filtered


def process_csv(csv_path: Path, conn: sqlite3.Connection) -> int:
    """
    Read one CSD CSV, aggregate by hour + fuel type, write to SQLite.

    Each hour gets a single row in raw_api with a payload like:
    {
        "timestamp_mpt": "2024-01-01 00:00:00",
        "fuel_types": {
            "GAS": {"volume": 7500, "max_capability": 10000, "sys_capability": 9500,
                     "subtypes": {"SIMPLE CYCLE": 1200, "COGENERATION": 4500, ...}},
            "WIND": {"volume": 2100, "max_capability": 4500, "sys_capability": 4500},
            ...
        },
        "total_generation": 10500,
        "total_max_capability": 16000,
        "total_sys_capability": 15200,
        "asset_count": 350
    }
    """
    logger.info(f"Processing: {csv_path.name} ({csv_path.stat().st_size / 1e6:.1f} MB)")

    # Read in chunks to handle large files (~100MB each)
    chunk_size = 100_000
    hourly_data = defaultdict(lambda: {
        "fuel_types": defaultdict(lambda: {
            "volume": 0.0,
            "max_capability": 0.0,
            "sys_capability": 0.0,
            "subtypes": defaultdict(float),
            "asset_count": 0
        }),
        "total_generation": 0.0,
        "total_max_capability": 0.0,
        "total_sys_capability": 0.0,
        "asset_count": 0
    })

    rows_read = 0
    for chunk in pd.read_csv(csv_path, chunksize=chunk_size, low_memory=False):
        for _, row in chunk.iterrows():
            ts = str(row.get("Date (MPT)", "")).strip()
            if not ts:
                continue

            vol = float(row.get("Volume", 0) or 0)
            max_cap = float(row.get("Maximum Capability", 0) or 0)
            sys_cap = float(row.get("System Capability", 0) or 0)
            fuel = str(row.get("Fuel Type", "UNKNOWN")).strip()
            sub_fuel = str(row.get("Sub Fuel Type", "")).strip()

            h = hourly_data[ts]
            ft = h["fuel_types"][fuel]
            ft["volume"] += vol
            ft["max_capability"] += max_cap
            ft["sys_capability"] += sys_cap
            ft["asset_count"] += 1
            if sub_fuel:
                ft["subtypes"][sub_fuel] += vol

            h["total_generation"] += vol
            h["total_max_capability"] += max_cap
            h["total_sys_capability"] += sys_cap
            h["asset_count"] += 1
            rows_read += 1

    # Write aggregated hourly records to SQLite
    hours_written = 0
    for ts in sorted(hourly_data.keys()):
        h = hourly_data[ts]

        # Convert defaultdicts to regular dicts for JSON serialization
        fuel_dict = {}
        for fuel, data in h["fuel_types"].items():
            fuel_dict[fuel] = {
                "volume": round(data["volume"], 2),
                "max_capability": round(data["max_capability"], 2),
                "sys_capability": round(data["sys_capability"], 2),
                "asset_count": data["asset_count"],
            }
            if data["subtypes"]:
                fuel_dict[fuel]["subtypes"] = {
                    k: round(v, 2) for k, v in data["subtypes"].items()
                }

        payload = {
            "timestamp_mpt": ts,
            "fuel_types": fuel_dict,
            "total_generation": round(h["total_generation"], 2),
            "total_max_capability": round(h["total_max_capability"], 2),
            "total_sys_capability": round(h["total_sys_capability"], 2),
            "asset_count": h["asset_count"],
        }

        conn.execute(
            "INSERT OR REPLACE INTO raw_api (source, interval_ts, fetched_at, payload) "
            "VALUES (?, ?, ?, ?)",
            ("csd_hist", ts, time.time(), json.dumps(payload))
        )
        hours_written += 1

    conn.commit()

    conn.execute(
        "INSERT INTO ingest_log (source, fetched_at, status, rows_count) "
        "VALUES (?, ?, ?, ?)",
        (f"csd_csv:{csv_path.name}", time.time(), "OK", hours_written)
    )
    conn.commit()

    logger.info(f"  -> {rows_read:,} plant-rows -> {hours_written:,} hourly records")
    return hours_written


def verify(conn: sqlite3.Connection) -> None:
    """Print summary of loaded CSD data."""
    logger.info("=" * 60)
    logger.info("CSD HISTORICAL DATA VERIFICATION")
    logger.info("=" * 60)

    row = conn.execute(
        "SELECT COUNT(*), MIN(interval_ts), MAX(interval_ts) "
        "FROM raw_api WHERE source='csd_hist'"
    ).fetchone()
    count, min_ts, max_ts = row
    logger.info(f"  Total hourly records: {count:,}")
    logger.info(f"  Date range: {min_ts} to {max_ts}")
    if count > 0:
        years = count / 8760
        logger.info(f"  Coverage: ~{years:.1f} years")

    # Sample one hour to show fuel type breakdown
    sample = conn.execute(
        "SELECT payload FROM raw_api WHERE source='csd_hist' "
        "ORDER BY interval_ts DESC LIMIT 1"
    ).fetchone()
    if sample:
        payload = json.loads(sample[0])
        logger.info(f"  Sample hour ({payload.get('timestamp_mpt', 'N/A')}):")
        logger.info(f"    Total generation: {payload.get('total_generation', 0):,.0f} MW")
        for fuel, data in sorted(payload.get("fuel_types", {}).items()):
            logger.info(f"    {fuel}: {data.get('volume', 0):,.0f} MW")

    logger.info("=" * 60)


def load_aeso_bulk_csv(conn: sqlite3.Connection, bulk_dir: str) -> int:
    """
    Load AESO bulk pool price + AIL CSVs into pool_price_hist table.

    Use this ONLY for pre-2015 history or supplemental files.
    For 2015-present, use: python pipeline/backfill_aeso.py (API is faster and cleaner).

    Expected filenames: pool_price_YYYY.csv or aeso_pool_YYYY.csv
    Expected columns:   Date, Hour Ending, Pool Price, Forecast Pool Price, AIL
    Download from:      AESO ETS bulk export or AESO data requests
    """
    bulk_path = Path(bulk_dir)
    csv_files = sorted(
        list(bulk_path.glob("pool_price_*.csv")) +
        list(bulk_path.glob("aeso_pool_*.csv"))  +
        list(bulk_path.glob("pool_price*.csv"))
    )
    csv_files = list(dict.fromkeys(csv_files))

    if not csv_files:
        logger.warning(f"No pool price bulk CSVs found in {bulk_dir}. "
                       f"Expected: pool_price_YYYY.csv or aeso_pool_YYYY.csv")
        return 0

    conn.execute("""
        CREATE TABLE IF NOT EXISTS pool_price_hist (
            interval_ts    TEXT NOT NULL PRIMARY KEY,
            pool_price     REAL,
            forecast_price REAL,
            ail            REAL,
            source_file    TEXT
        )
    """)
    conn.commit()

    total_rows = 0
    for csv_file in csv_files:
        logger.info(f"Loading pool price bulk: {csv_file.name} ...")
        try:
            df = pd.read_csv(csv_file)
            df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")
            col_map = {
                "date": "date", "hour_ending": "he",
                "pool_price": "pool_price", "forecast_pool_price": "forecast_price",
                "alberta_internal_load": "ail", "ail": "ail",
                "forecast_price": "forecast_price", "he": "he",
            }
            df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})

            if "date" in df.columns and "he" in df.columns:
                df["interval_ts"] = pd.to_datetime(
                    df["date"].astype(str) + " " +
                    (df["he"].astype(int) - 1).astype(str).str.zfill(2) + ":00:00"
                ).dt.strftime("%Y-%m-%dT%H:%M:%S")
            elif "interval_ts" in df.columns:
                df["interval_ts"] = pd.to_datetime(df["interval_ts"]).dt.strftime("%Y-%m-%dT%H:%M:%S")
            else:
                logger.warning(f"  Cannot parse timestamp from {csv_file.name} — skipping")
                continue

            rows_written = 0
            for _, row in df.iterrows():
                ts = row.get("interval_ts", "")
                if not ts or ts == "NaT":
                    continue
                pp  = row.get("pool_price")
                fp  = row.get("forecast_price")
                ail = row.get("ail")
                payload = {
                    "pool_price":            float(pp)  if pd.notna(pp)  else None,
                    "forecast_pool_price":   float(fp)  if pd.notna(fp)  else None,
                    "alberta_internal_load": float(ail) if pd.notna(ail) else None,
                }
                conn.execute(
                    "INSERT OR REPLACE INTO raw_api (source, interval_ts, fetched_at, payload) "
                    "VALUES (?,?,?,?)",
                    ("pool_price_hist", ts, time.time(), json.dumps(payload))
                )
                conn.execute(
                    "INSERT OR REPLACE INTO pool_price_hist "
                    "(interval_ts, pool_price, forecast_price, ail, source_file) VALUES (?,?,?,?,?)",
                    (ts, payload["pool_price"], payload["forecast_pool_price"],
                     payload["alberta_internal_load"], csv_file.name)
                )
                rows_written += 1

            conn.commit()
            total_rows += rows_written
            conn.execute(
                "INSERT INTO ingest_log (source, fetched_at, status, rows_count) VALUES (?,?,?,?)",
                (f"pool_price_bulk:{csv_file.name}", time.time(), "OK", rows_written)
            )
            conn.commit()
            logger.info(f"  {csv_file.name}: {rows_written} rows written")

        except Exception as e:
            conn.execute(
                "INSERT INTO ingest_log (source, fetched_at, status, error_msg) VALUES (?,?,?,?)",
                (f"pool_price_bulk:{csv_file.name}", time.time(), "ERROR", str(e))
            )
            conn.commit()
            logger.error(f"  Failed: {e}")

    logger.info(f"Pool price bulk load complete: {total_rows} rows")
    return total_rows


def load_cutplane_csv(conn: sqlite3.Connection, filepath: str) -> int:
    """
    Load Fort McMurray 500kV cutplane flow CSV into cutplane table.

    NOT available via AESO API — must be requested manually:
        aeso.ca/market/data-requests/ → "Fort McMurray 500kV Cutplane Flow"
    Coverage: January 2014 to present. Expect 1-5 business day turnaround.

    Expected columns: Date, Hour Ending, Fort_McMurray_500kV_Inflow_MW, Outflow_MW, Thermal_Limit_MW
    """
    fp = Path(filepath)
    if not fp.exists():
        logger.error(f"Cutplane CSV not found: {filepath}")
        return 0

    conn.execute("""
        CREATE TABLE IF NOT EXISTS cutplane (
            interval_ts TEXT NOT NULL PRIMARY KEY,
            inflow_mw   REAL,
            outflow_mw  REAL,
            limit_mw    REAL,
            source_file TEXT
        )
    """)
    conn.commit()

    try:
        df = pd.read_csv(fp)
        df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")
        col_map = {
            "date": "date", "hour_ending": "he",
            "fort_mcmurray_500kv_inflow_mw": "inflow_mw", "inflow_mw": "inflow_mw",
            "outflow_mw": "outflow_mw", "thermal_limit_mw": "limit_mw", "limit_mw": "limit_mw",
        }
        df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})

        if "date" in df.columns and "he" in df.columns:
            df["interval_ts"] = pd.to_datetime(
                df["date"].astype(str) + " " +
                (df["he"].astype(int) - 1).astype(str).str.zfill(2) + ":00:00"
            ).dt.strftime("%Y-%m-%dT%H:%M:%S")
        elif "interval_ts" in df.columns:
            df["interval_ts"] = pd.to_datetime(df["interval_ts"]).dt.strftime("%Y-%m-%dT%H:%M:%S")
        else:
            logger.error("Cannot parse timestamp from cutplane CSV")
            return 0

        rows_written = 0
        for _, row in df.iterrows():
            ts = row.get("interval_ts", "")
            if not ts or ts == "NaT":
                continue
            conn.execute(
                "INSERT OR REPLACE INTO cutplane "
                "(interval_ts, inflow_mw, outflow_mw, limit_mw, source_file) VALUES (?,?,?,?,?)",
                (ts,
                 float(row["inflow_mw"])  if "inflow_mw"  in row and pd.notna(row["inflow_mw"])  else None,
                 float(row["outflow_mw"]) if "outflow_mw" in row and pd.notna(row["outflow_mw"]) else None,
                 float(row["limit_mw"])   if "limit_mw"   in row and pd.notna(row["limit_mw"])   else None,
                 fp.name)
            )
            rows_written += 1

        conn.commit()
        conn.execute(
            "INSERT INTO ingest_log (source, fetched_at, status, rows_count) VALUES (?,?,?,?)",
            ("cutplane_bulk", time.time(), "OK", rows_written)
        )
        conn.commit()
        logger.info(f"Cutplane load complete: {rows_written} rows from {fp.name}")
        return rows_written

    except Exception as e:
        conn.execute(
            "INSERT INTO ingest_log (source, fetched_at, status, error_msg) VALUES (?,?,?,?)",
            ("cutplane_bulk", time.time(), "ERROR", str(e))
        )
        conn.commit()
        logger.error(f"Cutplane CSV load failed: {e}")
        return 0


def load_aeso_historical_csv(conn: sqlite3.Connection, bulk_dir: str) -> int:
    """Load AESO Annual Market Statistics CSVs (aeso_*.csv) into raw_api."""
    bulk_path = Path(bulk_dir)
    csv_files = sorted(bulk_path.glob("aeso_*.csv"))
    if not csv_files:
        logger.warning(f"No aeso_*.csv files found in {bulk_dir}")
        return 0
    total_rows = 0
    for csv_file in csv_files:
        logger.info(f"Loading {csv_file.name}...")
        try:
            df = pd.read_csv(csv_file)
            for _, row in df.iterrows():
                interval_ts = str(row.get("date", row.get("Date", "")))
                conn.execute(
                    "INSERT OR REPLACE INTO raw_api (source, interval_ts, fetched_at, payload) "
                    "VALUES (?,?,?,?)",
                    ("aeso_historical", interval_ts, time.time(), json.dumps(row.to_dict()))
                )
                total_rows += 1
            conn.commit()
            conn.execute(
                "INSERT INTO ingest_log (source, fetched_at, status, rows_count) VALUES (?,?,?,?)",
                (f"aeso_historical:{csv_file.name}", time.time(), "OK", len(df))
            )
            conn.commit()
        except Exception as e:
            logger.error(f"Failed loading {csv_file.name}: {e}")
    logger.info(f"AESO historical load complete: {total_rows} rows")
    return total_rows


def load_pjm_bulk_csv(conn: sqlite3.Connection, bulk_dir: str) -> int:
    """Load PJM bulk historical CSVs (pjm_*.csv) from dataminer2.pjm.com."""
    bulk_path = Path(bulk_dir)
    csv_files = sorted(bulk_path.glob("pjm_*.csv"))
    if not csv_files:
        logger.warning(f"No pjm_*.csv files found in {bulk_dir}")
        return 0
    total_rows = 0
    for csv_file in csv_files:
        logger.info(f"Loading {csv_file.name}...")
        try:
            df = pd.read_csv(csv_file)
            for _, row in df.iterrows():
                interval_ts = str(row.get("datetime_beginning_ept", row.get("datetime", "")))
                conn.execute(
                    "INSERT OR REPLACE INTO raw_api (source, interval_ts, fetched_at, payload) "
                    "VALUES (?,?,?,?)",
                    ("pjm_bulk", interval_ts, time.time(), json.dumps(row.to_dict()))
                )
                total_rows += 1
            conn.commit()
            conn.execute(
                "INSERT INTO ingest_log (source, fetched_at, status, rows_count) VALUES (?,?,?,?)",
                (f"pjm_bulk:{csv_file.name}", time.time(), "OK", len(df))
            )
            conn.commit()
        except Exception as e:
            logger.error(f"Failed loading {csv_file.name}: {e}")
    logger.info(f"PJM bulk load complete: {total_rows} rows")
    return total_rows


def verify_all(conn: sqlite3.Connection) -> None:
    """Print summary of all manually loaded CSV data."""
    logger.info("=" * 60)
    logger.info("MANUAL CSV LOAD VERIFICATION")
    logger.info("=" * 60)

    checks = [
        ("CSD generation history",   "SELECT COUNT(*), MIN(interval_ts), MAX(interval_ts) FROM raw_api WHERE source='csd_hist'"),
        ("Pool price bulk",          "SELECT COUNT(*), MIN(interval_ts), MAX(interval_ts) FROM raw_api WHERE source='pool_price_hist'"),
        ("Cutplane flow",            "SELECT COUNT(*), MIN(interval_ts), MAX(interval_ts) FROM cutplane"),
        ("AESO historical stats",    "SELECT COUNT(*), MIN(interval_ts), MAX(interval_ts) FROM raw_api WHERE source='aeso_historical'"),
        ("PJM bulk",                 "SELECT COUNT(*), MIN(interval_ts), MAX(interval_ts) FROM raw_api WHERE source='pjm_bulk'"),
    ]
    for label, sql in checks:
        try:
            row = conn.execute(sql).fetchone()
            if row and row[0] > 0:
                logger.info(f"  {label}: {row[0]:,} rows | {row[1]} to {row[2]}")
            else:
                logger.info(f"  {label}: EMPTY")
        except Exception:
            logger.info(f"  {label}: table not found")

    logger.info("=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description="Manual CSV Data Loader — for data not fetchable via API.\n"
                    "For API-fetchable data (pool prices 2015+, SMP, EIA, gen capacity), use ingest.py."
    )
    parser.add_argument("--config",         required=True, help="Path to market config YAML")

    # Actions
    parser.add_argument("--load-csd",       action="store_true",
                        help="Load CSD Generation (Hourly) CSVs from --raw-dir")
    parser.add_argument("--load-pool-bulk", action="store_true",
                        help="Load pool price bulk CSVs from --bulk-dir (pre-2015 only)")
    parser.add_argument("--load-cutplane",  action="store_true",
                        help="Load Fort McMurray cutplane CSV — requires --cutplane-file")
    parser.add_argument("--load-aeso-hist", action="store_true",
                        help="Load AESO annual market stats CSVs from --bulk-dir")
    parser.add_argument("--load-pjm-bulk",  action="store_true",
                        help="Load PJM bulk CSVs from --bulk-dir")
    parser.add_argument("--verify-only",    action="store_true",
                        help="Print summary of all loaded data and exit")

    # Paths
    parser.add_argument("--raw-dir",        type=str, default="data/raw/",
                        help="Directory containing CSD CSVs (default: data/raw/)")
    parser.add_argument("--bulk-dir",       type=str, default="data/raw/",
                        help="Directory containing bulk CSVs (default: data/raw/)")
    parser.add_argument("--cutplane-file",  type=str, default=None,
                        help="Path to cutplane CSV file (required with --load-cutplane)")
    parser.add_argument("--start",          type=int, default=2015,
                        help="Start year for CSD CSV filter (default: 2015)")

    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    logger.info(f"Config: {cfg['market_name']}")

    conn = init_db()

    if args.verify_only:
        verify(conn)           # existing CSD verify
        verify_all(conn)       # all sources
        conn.close()
        return

    if args.load_csd:
        raw_dir = Path(args.raw_dir)
        csvs = find_csd_csvs(raw_dir, args.start)
        if not csvs:
            logger.error(f"No CSD CSVs found in {raw_dir} for year >= {args.start}")
        else:
            logger.info(f"Found {len(csvs)} CSD CSVs from {args.start} onward")
            total = 0
            for csv_path in csvs:
                try:
                    total += process_csv(csv_path, conn)
                except Exception as e:
                    logger.error(f"  FAILED on {csv_path.name}: {e}")
            logger.info(f"CSD load complete: {total:,} hourly records")
            verify(conn)

    if args.load_pool_bulk:
        n = load_aeso_bulk_csv(conn, args.bulk_dir)
        logger.info(f"Pool price bulk complete: {n} rows")

    if args.load_cutplane:
        if not args.cutplane_file:
            logger.error("--load-cutplane requires --cutplane-file <path>")
            conn.close()
            raise SystemExit(1)
        n = load_cutplane_csv(conn, args.cutplane_file)
        logger.info(f"Cutplane load complete: {n} rows")

    if args.load_aeso_hist:
        n = load_aeso_historical_csv(conn, args.bulk_dir)
        logger.info(f"AESO historical load complete: {n} rows")

    if args.load_pjm_bulk:
        n = load_pjm_bulk_csv(conn, args.bulk_dir)
        logger.info(f"PJM bulk load complete: {n} rows")

    conn.close()
if __name__ == '__main__':
    main()
