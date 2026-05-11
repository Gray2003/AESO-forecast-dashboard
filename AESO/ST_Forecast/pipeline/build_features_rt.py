"""
short term forecast/pipeline/build_features_rt.py

Builds the features_st table for short-term (1h, 2h ahead) price forecasting.

Source: existing `features` table (hourly resolution, 2015–present)
Output: `features_st` table with lagged price columns + forward targets

Target columns:
    price_1h_ahead  — pool_price shifted 1 row back (next hour's price)
    price_2h_ahead  — pool_price shifted 2 rows back (price in 2 hours)

These are NaN for the last 1–2 rows (no future data yet) — used for training
only where both feature and target are known.

Usage:
    python pipeline/build_features_rt.py --config config/st_forecast.yaml
    python pipeline/build_features_rt.py --config config/st_forecast.yaml --verify
"""

import argparse
import json
import os
import sqlite3
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import yaml
from loguru import logger

DB_PATH = Path(os.environ.get("POWER_TRADING_DB", "../data/sqlite/cache.db"))


def load_config(config_path: str) -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


def get_db_path(cfg: dict, config_path: str) -> Path:
    raw = cfg.get("db_path", "../data/sqlite/cache.db")
    base = Path(config_path).parent.parent
    return (base / raw).resolve()


def _apply_features(df: pd.DataFrame, conn: sqlite3.Connection) -> pd.DataFrame:
    """
    Given a DataFrame indexed by interval_ts from the features table,
    add all lag, weather, seasonality, and target columns.
    Called by both full rebuild and incremental upsert.
    """

    tables = {r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'"
    ).fetchall()}
    if "aeso_load_outage" in tables:
        lo = pd.read_sql(
            "SELECT interval_ts, load_outage_mw FROM aeso_load_outage",
            conn,
            index_col="interval_ts",
            parse_dates=["interval_ts"],
        )
        df = df.join(lo, how="left")
        n_matched = df["load_outage_mw"].notna().sum()
        logger.info(f"  load_outage_mw joined: {n_matched:,} non-null rows")
    else:
        logger.warning(
            "aeso_load_outage table not found — "
            "run pipeline/ingest_load_outage.py to backfill"
        )
        df["load_outage_mw"] = np.nan

    df["pool_price_lag1"]   = df["pool_price"].shift(1)
    df["pool_price_lag2"]   = df["pool_price"].shift(2)
    df["pool_price_lag3"]   = df["pool_price"].shift(3)
    df["pool_price_lag6"]   = df["pool_price"].shift(6)    # captures intraday cycle
    df["pool_price_lag12"]  = df["pool_price"].shift(12)   # half-day pattern
    df["pool_price_lag24"]  = df["pool_price"].shift(24)   # same hour yesterday
    df["pool_price_lag168"] = df["pool_price"].shift(168)  # same hour last week

    df["price_vol_6h"] = (
        df["pool_price"].shift(1).rolling(6, min_periods=3).std()
    )

    if "wind_ramp_forecast" not in df.columns:
        # Approximate from wind_gen changes if dedicated column missing
        df["wind_ramp_forecast"] = df["wind_gen"].diff(1)

    month = df.index.month
    df["month_sin"] = np.sin(2 * np.pi * month / 12)
    df["month_cos"] = np.cos(2 * np.pi * month / 12)
    df["is_heating_season"] = month.isin([10, 11, 12, 1, 2, 3, 4, 5]).astype(float)
    # Weekly cycle: sin/cos encoding + explicit weekend flag
    df["dow_sin"]    = np.sin(2 * np.pi * df.index.dayofweek / 7)
    df["dow_cos"]    = np.cos(2 * np.pi * df.index.dayofweek / 7)
    df["is_weekend"] = (df.index.dayofweek >= 5).astype(float)

    # Fresh CSD data overrides features table gen columns for the 2025-06 to present gap.
    _gen_by_hr: dict = {}
    if "raw_api" in tables:
        try:
            for _src, _ts_field in (("csd_hist", "timestamp_mpt"),
                                     ("csd",      "effective_datetime_mpt")):
                for (_ps,) in conn.execute(
                    "SELECT payload FROM raw_api WHERE source=? "
                    "ORDER BY interval_ts DESC LIMIT 300", (_src,)
                ).fetchall():
                    try:
                        _d  = json.loads(_ps)
                        _ts = str(_d.get(_ts_field, "")).strip()
                        if len(_ts) >= 16 and _ts[4] == "-":
                            _hr = datetime.strptime(_ts[:16], "%Y-%m-%d %H:%M").strftime("%Y-%m-%d %H:00:00")
                        else:
                            _hr = datetime.strptime(_ts, "%m/%d/%Y %H:%M").strftime("%Y-%m-%d %H:00:00")
                        if _hr in _gen_by_hr:
                            continue
                        _ft  = _d.get("fuel_types", {})
                        _gdl = _d.get("generation_data_list", [])
                        if _ft:
                            _w = float(_ft.get("WIND",  {}).get("volume") or 0)
                            _s = float(_ft.get("SOLAR", {}).get("volume") or 0)
                        elif _gdl:
                            _fm = {f["fuel_type"]: float(f.get("aggregated_net_generation") or 0) for f in _gdl}
                            _w  = _fm.get("WIND", 0)
                            _s  = _fm.get("SOLAR", 0)
                        else:
                            continue
                        _gen_by_hr[_hr] = (_w, _s)
                    except Exception:
                        pass
        except Exception:
            pass
    _nl = df["ail"] - df["wind_gen"].fillna(0) - df["solar_gen"].fillna(0)
    for _idx in df.index:
        _hr = str(_idx)[:13] + ":00:00"
        if _hr in _gen_by_hr:
            _w, _s = _gen_by_hr[_hr]
            _nl.at[_idx] = float(df.at[_idx, "ail"]) - _w - _s
    df["net_load"] = _nl

    # Pool price = hourly average of 10-min SMP intervals.
    # smp_last_lag1 : last SMP before the prior hour closed (more current than pool avg)
    # smp_intra_vol : within-hour SMP std dev (dispatch-interval price spread / spike risk)
    if "smp_live" in tables:
        try:
            _smp_rows = conn.execute(
                "SELECT interval_ts, smp_cad_mwh FROM smp_live "
                "ORDER BY interval_ts DESC LIMIT 720"
            ).fetchall()
            if _smp_rows:
                _smp_df = pd.DataFrame(_smp_rows, columns=["ts", "smp"])
                _smp_df["ts"] = pd.to_datetime(_smp_df["ts"]).dt.floor("h")
                _smp_last = _smp_df.groupby("ts")["smp"].last()
                _smp_vol  = _smp_df.groupby("ts")["smp"].std()
                df["smp_last_lag1"] = _smp_last.shift(1).reindex(df.index).ffill(limit=3)
                df["smp_intra_vol"] = _smp_vol.shift(1).reindex(df.index).ffill(limit=3)
            else:
                df["smp_last_lag1"] = np.nan
                df["smp_intra_vol"] = np.nan
        except Exception:
            df["smp_last_lag1"] = np.nan
            df["smp_intra_vol"] = np.nan
    else:
        df["smp_last_lag1"] = np.nan
        df["smp_intra_vol"] = np.nan

    df["price_1h_ahead"] = df["pool_price"].shift(-1)
    df["price_2h_ahead"] = df["pool_price"].shift(-2)

    return df


def build_features_st(conn: sqlite3.Connection, cfg: dict) -> int:
    """Full rebuild of features_st from all history. Used for daily refresh and training."""
    start_date = cfg["training"]["start_date"]
    logger.info(f"Full rebuild: loading features from {start_date}...")

    df = pd.read_sql(
        "SELECT * FROM features WHERE interval_ts >= ? ORDER BY interval_ts",
        conn, params=(start_date,),
        index_col="interval_ts", parse_dates=["interval_ts"],
    )
    logger.info(f"  Loaded {len(df):,} rows")

    df = _apply_features(df, conn)

    conn.execute("DROP TABLE IF EXISTS features_st")
    df.reset_index().to_sql("features_st", conn, if_exists="replace", index=False)
    conn.commit()

    logger.info(f"features_st written: {len(df):,} rows")
    logger.info(f"  Rows with valid 1h target: {df['price_1h_ahead'].notna().sum():,}")
    return len(df)


def _extend_df_from_raw(df: pd.DataFrame, conn: sqlite3.Connection) -> tuple[pd.DataFrame, int]:
    """
    Extend df with hours from pool_price_hist that are newer than features table max.
    Pulls the latest AIL and generation mix from live CSD and ail_hist so the
    model rolls forward with all newly-released information, not just pool price.
    Returns (extended_df, n_new_rows).
    """
    if df.empty:
        return df, 0

    features_max = df.index.max()

    # Fetch pool_price_hist rows beyond features table
    raw_rows = conn.execute(
        "SELECT interval_ts, payload FROM raw_api "
        "WHERE source='pool_price_hist' AND interval_ts > ? "
        "ORDER BY interval_ts",
        (str(features_max)[:16],)
    ).fetchall()
    if not raw_rows:
        return df, 0

    # --- Latest AIL: prefer ail_hist over forward-fill ---
    latest_ail = None
    ail_row = conn.execute(
        "SELECT payload FROM raw_api WHERE source='ail_hist' ORDER BY interval_ts DESC LIMIT 1"
    ).fetchone()
    if ail_row:
        try:
            latest_ail = float(json.loads(ail_row[0]).get("alberta_internal_load") or 0) or None
        except Exception:
            pass

    # --- Latest generation mix + AIL from live CSD (more current than ail_hist) ---
    csd_updates: dict = {}
    csd_row = conn.execute(
        "SELECT payload FROM raw_api WHERE source='csd' ORDER BY interval_ts DESC LIMIT 1"
    ).fetchone()
    if csd_row:
        try:
            csd = json.loads(csd_row[0])
            # Live CSD v2: generation_data_list, field = aggregated_net_generation
            # Gas = sum of all thermal types; others match directly.
            GAS_TYPES = {"COGENERATION", "COMBINED CYCLE", "GAS FIRED STEAM", "SIMPLE CYCLE"}
            gen_map: dict = {}
            for g in csd.get("generation_data_list", []):
                ft = str(g.get("fuel_type", "")).upper()
                mw = float(g.get("aggregated_net_generation", 0) or 0)
                gen_map[ft] = mw
            gas_total = sum(gen_map.get(t, 0) for t in GAS_TYPES)
            if gas_total > 0:
                csd_updates["gas_gen"] = gas_total
            for col, key in [("wind_gen",  "WIND"),
                              ("solar_gen", "SOLAR"),
                              ("hydro_gen", "HYDRO")]:
                if key in gen_map:
                    csd_updates[col] = gen_map[key]
            total = float(csd.get("total_net_generation", 0) or 0)
            if total > 0:
                csd_updates["total_gen"] = total
            csd_ail = float(csd.get("alberta_internal_load", 0) or 0)
            if csd_ail > 0:
                latest_ail = csd_ail   # CSD live is more current than ail_hist
        except Exception:
            pass

    last = df.iloc[-1]
    added = []
    for ts_str, ps in raw_rows:
        try:
            d     = json.loads(ps)
            price = float(d.get("pool_price") or 0)
            if price <= 0:
                continue
            ts = pd.Timestamp(str(ts_str)[:16])
            if ts in df.index:
                continue
            row = last.copy()
            row["pool_price"]          = price
            row["forecast_pool_price"] = float(d.get("forecast_pool_price") or price)
            if latest_ail is not None:
                row["ail"] = latest_ail
            for col, val in csd_updates.items():
                if col in row.index:
                    row[col] = val
            added.append((ts, row))
        except Exception:
            pass

    if not added:
        return df, 0

    extra_df = pd.DataFrame(
        [r for _, r in added],
        index=pd.DatetimeIndex([t for t, _ in added], name="interval_ts"),
    )
    # Drop stale target columns so _apply_features recomputes them cleanly
    extra_df.drop(columns=[c for c in extra_df.columns if "ahead" in c], inplace=True, errors="ignore")
    df = pd.concat([df, extra_df]).sort_index()
    logger.info(f"  Extended df with {len(added)} raw rows (pool_price + CSD gen/AIL)")
    return df, len(added)


def build_features_st_incremental(conn: sqlite3.Connection, cfg: dict, n_update: int = 3) -> int:
    """
    Fast incremental upsert: recomputes features for only the last n_update hours.
    Also extends beyond the features table using pool_price_hist so the model
    rolls forward automatically as new pool prices are published.
    Falls back to full rebuild if features_st doesn't exist yet.
    """
    # Fall back to full rebuild if table is missing
    tbl_exists = conn.execute(
        "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='features_st'"
    ).fetchone()[0]
    if not tbl_exists:
        logger.info("features_st missing — running full rebuild")
        return build_features_st(conn, cfg)

    CONTEXT = 175  # lag-168 needs 168 + buffer
    needed   = n_update + CONTEXT

    df = pd.read_sql(
        "SELECT * FROM features ORDER BY interval_ts DESC LIMIT ?",
        conn, params=(needed,),
        index_col="interval_ts", parse_dates=["interval_ts"],
    ).sort_index()

    if df.empty:
        logger.warning("features table empty — nothing to update")
        return 0

    # Extend with raw pool_price_hist rows newer than features table
    df, n_new = _extend_df_from_raw(df, conn)
    actual_update = max(n_update, n_new + 1)  # always cover at least the new rows

    logger.info(f"Incremental update: {len(df)} context rows, upserting last {actual_update}")

    df = _apply_features(df, conn)

    new_rows = df.tail(actual_update).reset_index()
    new_rows["interval_ts"] = new_rows["interval_ts"].astype(str)

    ts_list      = new_rows["interval_ts"].tolist()
    placeholders = ",".join("?" * len(ts_list))
    conn.execute(f"DELETE FROM features_st WHERE interval_ts IN ({placeholders})", ts_list)
    new_rows.to_sql("features_st", conn, if_exists="append", index=False)
    conn.commit()

    logger.info(f"  Upserted {len(new_rows)} rows into features_st")
    return len(new_rows)


def verify(conn: sqlite3.Connection) -> None:
    """Print a quick sanity check on features_st."""
    row_count = conn.execute("SELECT COUNT(*) FROM features_st").fetchone()[0]
    date_range = conn.execute(
        "SELECT MIN(interval_ts), MAX(interval_ts) FROM features_st"
    ).fetchone()
    null_1h = conn.execute(
        "SELECT COUNT(*) FROM features_st WHERE price_1h_ahead IS NULL"
    ).fetchone()[0]
    null_lag = conn.execute(
        "SELECT COUNT(*) FROM features_st WHERE pool_price_lag1 IS NULL"
    ).fetchone()[0]

    print(f"\nfeatures_st summary:")
    print(f"  Rows:          {row_count:,}")
    print(f"  Date range:    {date_range[0]}  ->  {date_range[1]}")
    print(f"  NULL 1h target:{null_1h}  (expected: last 1 row)")
    print(f"  NULL lag1:     {null_lag}  (expected: first 1 row)")

    print("\nSample (last 5 rows):")
    sample = pd.read_sql(
        """SELECT interval_ts, pool_price, pool_price_lag1,
                  price_1h_ahead, price_2h_ahead
           FROM features_st
           ORDER BY interval_ts DESC LIMIT 5""",
        conn,
    )
    print(sample.to_string(index=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",      default="config/st_forecast.yaml")
    parser.add_argument("--incremental", action="store_true",
                        help="Fast upsert of last 3 hours only (for hourly refresh)")
    parser.add_argument("--verify",      action="store_true", help="Print summary only")
    args = parser.parse_args()

    cfg     = load_config(args.config)
    db_path = get_db_path(cfg, args.config)
    conn    = sqlite3.connect(db_path)

    if args.verify:
        verify(conn)
    elif args.incremental:
        n = build_features_st_incremental(conn, cfg)
        logger.info(f"Done — upserted {n} rows")
    else:
        n = build_features_st(conn, cfg)
        logger.info(f"Done — {n:,} rows in features_st")
        verify(conn)

    conn.close()


if __name__ == "__main__":
    main()
