"""
pipeline/load_cutplane.py — Fort McMurray 500kV Cutplane Flow Loader

Loads cutplane flow data from Excel files into cache.db.
Files: FMM-Cutplane-Flow-History-2014-2020.xlsx + 
       Fort-McMurry-Cutplane-Flows-January-2020-to-February-2025.xlsx

Usage:
    python pipeline/load_cutplane.py --config config/aeso_current.yaml
"""

import argparse
import sqlite3
from datetime import datetime
from pathlib import Path

import pandas as pd
import yaml
from loguru import logger

DB_PATH = Path("data/sqlite/cache.db")


def load_cutplane_excel(file_path: Path) -> pd.DataFrame:
    """Load cutplane flow data from Excel file."""
    logger.info(f"Loading cutplane data from {file_path.name}")
    
    sheet = 1 if "Fort-McMurry" in file_path.name else 0
    df = pd.read_excel(file_path, sheet_name=sheet)
    
    # Expected columns: timestamp, actual_flow_mw, limit_flow_mw
    # Normalize column names (handle non-string headers like dates/numbers)
    df.columns = [str(c).lower().replace(' ', '_') for c in df.columns]
    
    # Parse timestamp
    time_col = [c for c in df.columns if 'time' in c or 'date' in c or 'hour' in c]
    if not time_col:
        # Fallback: use first column
        time_col = [df.columns[0]]
    time_col = time_col[0]
    
    df['interval_ts'] = pd.to_datetime(df[time_col])
    
    # Get flow columns
    flow_cols = [c for c in df.columns if 'flow' in c or 'mw' in c]
    actual_col = [c for c in flow_cols if 'actual' in c or 'act' in c]
    limit_col = [c for c in flow_cols if 'limit' in c or 'capacity' in c or 'cap' in c]
    
    # Handle different column naming conventions
    if not actual_col:
        # Fallback: use first flow column or second column
        actual_col = flow_cols[0] if flow_cols else df.columns[1]
    else:
        actual_col = actual_col[0]
    
    if not limit_col:
        # Fallback: estimate limit as 95th percentile of absolute flow
        limit_value = df[actual_col].abs().quantile(0.95)
        df['limit_flow_mw'] = limit_value
        limit_col = 'limit_flow_mw'
    else:
        limit_col = limit_col[0]
    
    result = pd.DataFrame({
        'interval_ts': df['interval_ts'],
        'actual_flow_mw': df[actual_col],
        'limit_flow_mw': df[limit_col] if limit_col in df.columns else limit_value,
    })
    
    # Compute utilization ratio
    result['cutplane_flow_mw'] = result['actual_flow_mw'] / result['limit_flow_mw'].replace(0, 1)
    
    logger.info(f"  Loaded {len(result)} rows from {file_path.name}")
    return result


def write_to_db(conn: sqlite3.Connection, df: pd.DataFrame):
    """Write cutplane data to cache.db."""
    conn.execute("""
        CREATE TABLE IF NOT EXISTS cutplane_hist (
            interval_ts TEXT PRIMARY KEY,
            actual_flow_mw REAL,
            limit_flow_mw REAL,
            cutplane_flow_mw REAL
        )
    """)
    
    # Write rows
    rows = [
        (str(row.interval_ts), float(row.actual_flow_mw), 
         float(row.limit_flow_mw), float(row.cutplane_flow_mw))
        for _, row in df.iterrows()
    ]
    
    conn.executemany(
        "INSERT OR REPLACE INTO cutplane_hist VALUES (?,?,?,?)", rows
    )
    conn.commit()
    logger.info(f"Written {len(rows)} rows to cutplane_hist table")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--data-dir", default="data/",
                        help="Directory containing Excel files")
    args = parser.parse_args()
    
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    
    data_dir = Path(args.data_dir)
    
    # Find cutplane files
    files = [
        data_dir / "FMM-Cutplane-Flow-History-2014-2020.xlsx",
        data_dir / "Fort-McMurry-Cutplane-Flows-January-2020-to-February-2025.xlsx",
    ]
    
    all_data = []
    for file_path in files:
        if file_path.exists():
            try:
                df = load_cutplane_excel(file_path)
                all_data.append(df)
            except Exception as e:
                logger.error(f"Failed to load {file_path.name}: {e}")
        else:
            logger.warning(f"File not found: {file_path}")
    
    if not all_data:
        logger.error("No cutplane files found — check data directory")
        return
    
    # Combine and deduplicate
    combined = pd.concat(all_data, ignore_index=True)
    combined = combined.sort_values('interval_ts').drop_duplicates(
        subset='interval_ts', keep='last'
    )
    
    logger.info(f"Total unique rows: {len(combined)} "
                f"({combined.interval_ts.min()} to {combined.interval_ts.max()})")
    
    # Write to DB
    conn = sqlite3.connect(str(DB_PATH))
    write_to_db(conn, combined)
    conn.close()
    
    logger.info("Cutplane load complete.")


if __name__ == "__main__":
    main()