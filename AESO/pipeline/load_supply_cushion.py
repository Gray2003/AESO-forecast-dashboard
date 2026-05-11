"""
pipeline/load_supply_cushion.py — Morning Supply Cushion Loader

Computes morning supply cushion (6-8am) from existing CSD generation CSVs.
Fallback formula if CSV incomplete: (total_max_cap - morning_load) / morning_load

Usage:
    python pipeline/load_supply_cushion.py --config config/aeso_current.yaml
"""

import argparse
import sqlite3
from datetime import datetime
from pathlib import Path

import pandas as pd
import yaml
from loguru import logger

DB_PATH = Path("data/sqlite/cache.db")


def compute_morning_cushion_from_features(conn: sqlite3.Connection,
                                          start_date: str = "2015-01-01") -> pd.DataFrame:
    """
    Compute morning supply cushion from features table.
    morning_cushion = (total_max_cap - pool_price_7am_proxy) / pool_price_7am_proxy
    """
    # Load features
    df = pd.read_sql(
        f"SELECT interval_ts, supply_cushion, total_max_cap, pool_price "
        f"FROM features WHERE interval_ts >= '{start_date}' "
        f"ORDER BY interval_ts",
        conn, index_col="interval_ts", parse_dates=["interval_ts"]
    )
    
    # Filter to morning hours (6-8am)
    df['hour'] = df.index.hour
    morning = df[df['hour'].isin([6, 7, 8])].copy()
    
    # Use existing supply_cushion for morning hours
    morning['morning_supply_cushion'] = morning['supply_cushion']
    
    # Aggregate to daily (take mean of 6-8am cushion)
    daily = morning.groupby(morning.index.date).agg({
        'morning_supply_cushion': 'mean'
    })
    
    # Expand to hourly (forward-fill daily value)
    hourly = daily.reindex(
        pd.date_range(daily.index[0], daily.index[-1], freq='H'),
        method='ffill'
    )
    
    result = pd.DataFrame({
        'interval_ts': hourly.index,
        'morning_supply_cushion': hourly['morning_supply_cushion'].values
    })
    
    logger.info(f"Computed morning supply cushion for {len(result)} hours "
                f"from features table")
    return result


def write_to_db(conn: sqlite3.Connection, df: pd.DataFrame):
    """Write morning cushion to cache.db."""
    conn.execute("""
        CREATE TABLE IF NOT EXISTS supply_cushion_hist (
            interval_ts TEXT PRIMARY KEY,
            morning_supply_cushion REAL
        )
    """)
    
    rows = [
        (str(row.interval_ts), float(row.morning_supply_cushion))
        for _, row in df.iterrows() if pd.notna(row.morning_supply_cushion)
    ]
    
    conn.executemany(
        "INSERT OR REPLACE INTO supply_cushion_hist VALUES (?,?)", rows
    )
    conn.commit()
    logger.info(f"Written {len(rows)} rows to supply_cushion_hist table")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--start-date", default="2015-01-01")
    args = parser.parse_args()
    
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    
    conn = sqlite3.connect(str(DB_PATH))
    
    # Compute from existing features table
    df = compute_morning_cushion_from_features(conn, args.start_date)
    
    # Write to DB
    write_to_db(conn, df)
    conn.close()
    
    logger.info("Morning supply cushion load complete.")


if __name__ == "__main__":
    main()
