"""
pipeline/build_features.py — Create features table from raw_api

Materialises the feature matrix into a proper SQLite table that both
Python and Julia models can read directly. This avoids JSON parsing
in Julia and ensures all models work from identical features.

FIX-27: total_max_cap and gas_max_cap are now pulled from an `assets`
        table that is populated from AESO's CSD max_capability fields.
        This replaces the rolling-max proxy used previously, which
        systematically underestimates capacity for generators that never
        run at full output.

FIX-A3: total_max_cap and gas_max_cap are written into the features table
        so that walk_forward_retail_v2.load_data() can SELECT them and
        activate the grid-size-agnostic supply normalisation in
        compute_dynamic_thresholds().

FIX-5:  aeco_hh_basis (EIA Henry Hub proxy) is written into features so
        the AECO gas price gate (G7) in _signal_fundamental_gated() fires.

REFRAME: Three new columns added for NGX fair value engine:
    - forecast_pool_price: AESO's 2h-ahead published forecast
    - next_day_flat_price: TARGET LABEL — tomorrow's actual mean pool price
    - aeco_monthly_ref:    Alberta monthly gas reference price (CAD/GJ)

Usage:
    python pipeline/build_features.py --config config/aeso_current.yaml
    python pipeline/build_features.py --config config/aeso_current.yaml --start-date 2021-01-01
    python pipeline/build_features.py --config config/aeso_current.yaml --refresh-assets
    python pipeline/build_features.py --config config/aeso_current.yaml --init-aeco-monthly
"""

import argparse
import json
import sqlite3
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import yaml
from loguru import logger

DB_PATH = Path("data/sqlite/cache.db")
MT = ZoneInfo("America/Edmonton")


def init_assets_table(conn: sqlite3.Connection) -> None:
    """
    FIX-27: Create assets table to store authoritative installed capacity.
    Populated monthly from AESO CSD max_capability fields (or AESO Asset List API).
    Replaces the rolling-max proxy which underestimates capacity for generators
    that rarely run at full output.
    """
    conn.execute("""
        CREATE TABLE IF NOT EXISTS assets (
            as_of_date    TEXT    NOT NULL PRIMARY KEY,
            total_max_cap REAL,
            gas_max_cap   REAL,
            wind_max_cap  REAL,
            hydro_max_cap REAL,
            solar_max_cap REAL,
            updated_at    TEXT    NOT NULL
        )
    """)
    conn.commit()
    logger.info("Assets table initialised")


def refresh_assets_from_csd(conn: sqlite3.Connection, cfg: dict) -> int:
    """
    FIX-27: Populate assets table from CSD historical data already in raw_api.

    Extracts max_capability from fuel_types dict in CSD payloads.
    Aggregates to monthly max (capacity = maximum observed in month).
    Writes one row per month (capacity changes slowly).

    For live use: call monthly after fetching AESO Asset List API.
    Returns number of rows written.
    """
    rows = conn.execute(
        "SELECT interval_ts, payload FROM raw_api "
        "WHERE source='csd_hist' ORDER BY interval_ts"
    ).fetchall()

    if not rows:
        logger.warning("No csd_hist data found — assets table will remain empty")
        return 0

    records = []
    for ts_str, payload_str in rows:
        try:
            p  = json.loads(payload_str)
            ts = pd.to_datetime(p.get("timestamp_mpt", ts_str))
            date_str = ts.strftime("%Y-%m-%d")

            # Extract from fuel_types dict (new CSD API format)
            fuel_types = p.get("fuel_types", {})
            total_max = float(p.get("total_max_capability", 0) or 0)
            
            gas_max   = float(fuel_types.get("GAS", {}).get("max_capability", 0) or 0)
            wind_max  = float(fuel_types.get("WIND", {}).get("max_capability", 0) or 0)
            hydro_max = float(fuel_types.get("HYDRO", {}).get("max_capability", 0) or 0)
            solar_max = float(fuel_types.get("SOLAR", {}).get("max_capability", 0) or 0)

            records.append({
                "date":      date_str,
                "total_max": total_max,
                "gas_max":   gas_max,
                "wind_max":  wind_max,
                "hydro_max": hydro_max,
                "solar_max": solar_max,
            })
        except (json.JSONDecodeError, ValueError, KeyError):
            continue

    if not records:
        return 0

    cap_df = pd.DataFrame(records)
    cap_df["date"] = pd.to_datetime(cap_df["date"])
    # Aggregate to monthly maximum (capacity = peak installed in month)
    cap_df["month"] = cap_df["date"].dt.to_period("M")
    monthly = cap_df.groupby("month").agg({
        "total_max": "max",
        "gas_max":   "max",
        "wind_max":  "max",
        "hydro_max": "max",
        "solar_max": "max",
    }).reset_index()

    now_str = datetime.now(MT).isoformat()
    written = 0
    for _, row in monthly.iterrows():
        as_of = str(row["month"]) + "-01"
        conn.execute(
            """INSERT OR REPLACE INTO assets
               (as_of_date, total_max_cap, gas_max_cap, wind_max_cap,
                hydro_max_cap, solar_max_cap, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (as_of,
             float(row["total_max"]) or None,
             float(row["gas_max"])   or None,
             float(row["wind_max"])  or None,
             float(row["hydro_max"]) or None,
             float(row["solar_max"]) or None,
             now_str)
        )
        written += 1
    conn.commit()
    logger.info(f"FIX-27: Assets table refreshed — {written} monthly rows written")
    return written


def get_capacity_for_date(conn: sqlite3.Connection,
                           date_str: str) -> dict:
    """
    Return the most recent asset capacity row on or before date_str.
    Falls back to None for each column if assets table is empty.
    """
    row = conn.execute(
        "SELECT total_max_cap, gas_max_cap, wind_max_cap, hydro_max_cap, solar_max_cap "
        "FROM assets WHERE as_of_date <= ? ORDER BY as_of_date DESC LIMIT 1",
        (date_str,)
    ).fetchone()
    if row:
        return {
            "total_max_cap": row[0],
            "gas_max_cap":   row[1],
            "wind_max_cap":  row[2],
            "hydro_max_cap": row[3],
            "solar_max_cap": row[4],
        }
    return {"total_max_cap": None, "gas_max_cap": None, "wind_max_cap": None,
            "hydro_max_cap": None, "solar_max_cap": None}


def load_aeco_series(conn: sqlite3.Connection) -> pd.Series:
    """
    FIX-5: Load EIA Henry Hub daily prices from raw_api.
    Returns a daily Series indexed by date with price in USD/MMBtu.
    Used only for the henry_hub_usd column; aeco_hh_basis now comes from
    load_real_aeco_series() instead of this proxy.
    """
    rows = conn.execute(
        "SELECT interval_ts, payload FROM raw_api "
        "WHERE source='eia_henry_hub' ORDER BY interval_ts"
    ).fetchall()

    if not rows:
        logger.warning("No EIA Henry Hub data found — henry_hub_usd will be NaN")
        return pd.Series(dtype=float)

    records = {}
    for ts_str, payload_str in rows:
        try:
            p = json.loads(payload_str)
            # EIA v2 response structure
            data_list = p.get("response", {}).get("data", p.get("data", []))
            for item in data_list:
                period = item.get("period", "")
                value  = item.get("value")
                if period and value is not None:
                    records[pd.to_datetime(period).date()] = float(value)
        except (json.JSONDecodeError, ValueError, KeyError):
            continue

    if not records:
        return pd.Series(dtype=float)

    s = pd.Series(records, name="henry_hub_usd")
    s.index = pd.to_datetime(s.index)
    return s.sort_index()


def load_real_aeco_series(csv_path: str = "data/raw/aeco_daily.csv") -> pd.Series:
    """
    Load real AECO-C hub spot prices (CAD/GJ, trade date) from Bloomberg CSV.
    Returns a daily Series indexed by date.
    Falls back to empty Series if file is missing.
    """
    import os
    if not os.path.exists(csv_path):
        logger.warning(f"Real AECO CSV not found at {csv_path} — aeco_hh_basis will use Henry Hub proxy")
        return pd.Series(dtype=float)
    df = pd.read_csv(csv_path, parse_dates=["date"])
    df = df.dropna(subset=["date", "aeco_cad_gj"])
    s = pd.Series(df["aeco_cad_gj"].values, index=pd.to_datetime(df["date"]), name="aeco_cad_gj")
    s = s.sort_index()
    logger.info(f"Loaded real AECO: {len(s)} days ({s.index.min().date()} -> {s.index.max().date()})")
    return s


def build_features(conn: sqlite3.Connection,
                   start_date: str = "2021-01-01",
                   cfg: dict = None) -> pd.DataFrame:
    """
    Build feature matrix from raw_api tables and write to SQLite.
    FIX-27: joins assets table for authoritative total_max_cap / gas_max_cap.
    FIX-A3: total_max_cap and gas_max_cap written to features table.
    FIX-5:  aeco_hh_basis written to features table.
    Issue 18: expanding-window fallback for early rows (no global look-ahead).
    Issue 23: spike_pct_threshold and spike_rolling_window_days read from YAML.
    """
    # Issue 23: read thresholds from config instead of hardcoding
    if cfg is None:
        cfg = {}
    spike_pct = cfg.get("spike_pct_threshold", 98) / 100.0
    neg_pct = cfg.get("negative_pct_threshold", 2) / 100.0
    window_days = cfg.get("spike_rolling_window_days", 90)
    logger.info(f"Building features from {start_date}...")

    rows = conn.execute(
        "SELECT interval_ts, payload FROM raw_api "
        "WHERE source='pool_price_hist' AND interval_ts >= ? ORDER BY interval_ts",
        (start_date,)
    ).fetchall()
    price_data = {}
    for ts, payload_str in rows:
        try:
            p = json.loads(payload_str)
            price_data[pd.to_datetime(ts)] = float(p.get("pool_price", np.nan))
        except (json.JSONDecodeError, ValueError):
            continue

    rows = conn.execute(
        "SELECT interval_ts, payload FROM raw_api "
        "WHERE source='ail_hist' AND interval_ts >= ? ORDER BY interval_ts",
        (start_date,)
    ).fetchall()
    ail_data = {}
    for ts, payload_str in rows:
        try:
            p = json.loads(payload_str)
            ail_data[pd.to_datetime(ts)] = float(p.get("alberta_internal_load", np.nan))
        except (json.JSONDecodeError, ValueError):
            continue

    csd_data = {}
    for src in ("csd_hist", "csd"):
        rows = conn.execute(
            "SELECT interval_ts, payload FROM raw_api "
            "WHERE source=? ORDER BY interval_ts",
            (src,)
        ).fetchall()
        for ts, payload_str in rows:
            try:
                p = json.loads(payload_str)
                ts_parsed = pd.to_datetime(p.get("timestamp_mpt", ts))
                if getattr(ts_parsed, "tzinfo", None) is not None:
                    ts_parsed = ts_parsed.replace(tzinfo=None)
                ts_parsed = ts_parsed.floor("H")
                if ts_parsed < pd.to_datetime(start_date):
                    continue
                ft = p.get("fuel_types", {})
                csd_data[ts_parsed] = {
                    "gas_gen":   ft.get("GAS",   {}).get("volume", 0.0),
                    "wind_gen":  ft.get("WIND",  {}).get("volume", 0.0),
                    "solar_gen": ft.get("SOLAR", {}).get("volume", 0.0),
                    "hydro_gen": ft.get("HYDRO", {}).get("volume", 0.0),
                    "total_gen": float(p.get("total_generation", 0.0)),
                    "csd_total_max_cap": float(p.get("total_max_capability", 0.0)),
                    "csd_gas_max_cap":   ft.get("GAS", {}).get("max_capability", 0.0),
                }
            except (json.JSONDecodeError, ValueError):
                continue

    aeco_series      = load_aeco_series(conn)       # EIA Henry Hub → henry_hub_usd
    real_aeco_series = load_real_aeco_series()      # Bloomberg AECO-C → aeco_hh_basis

    price_s = pd.Series(price_data, name="pool_price")
    ail_s   = pd.Series(ail_data,   name="ail")
    csd_df  = pd.DataFrame.from_dict(csd_data, orient="index")

    df = pd.DataFrame({"pool_price": price_s, "ail": ail_s})
    # Left join: keep all price/ail rows even where CSD data is missing (post-Jan 2026 gap).
    # Forward-fill generation columns so the gap period uses the last known generation mix.
    df = df.join(csd_df, how="left").sort_index()
    gen_cols = ["gas_gen", "wind_gen", "solar_gen", "hydro_gen", "total_gen",
                "csd_total_max_cap", "csd_gas_max_cap"]
    for col in gen_cols:
        if col in df.columns:
            df[col] = df[col].ffill(limit=24 * 95)  # max ~95-day forward fill
    df = df.dropna(subset=["pool_price", "ail"])

    # Get all unique dates in the hourly data
    df["_date_str"] = df.index.strftime("%Y-%m-%d")
    unique_dates = df["_date_str"].unique()

    cap_lookup: dict[str, dict] = {}
    for d in unique_dates:
        cap_lookup[d] = get_capacity_for_date(conn, d)

    cap_df = pd.DataFrame.from_dict(cap_lookup, orient="index")
    cap_df.index.name = "_date_str"
    cap_df = cap_df.reset_index()

    df.index.name = "interval_ts"
    df = df.reset_index().merge(cap_df, on="_date_str", how="left").set_index("interval_ts")
    df = df.drop(columns=["_date_str"], errors="ignore")

    # FIX-A3: prefer assets-table capacity; fall back to CSD direct field
    df["total_max_cap"] = df["total_max_cap"].fillna(df.get("csd_total_max_cap", np.nan))
    df["gas_max_cap"]   = df["gas_max_cap"].fillna(df.get("csd_gas_max_cap",   np.nan))
    
    # Renewable capacity columns (wind_max_cap, hydro_max_cap, solar_max_cap) 
    # are already present from assets table merge above
    
    # Drop temporary CSD fields
    df = df.drop(columns=["csd_total_max_cap", "csd_gas_max_cap"], errors="ignore")

    # Every November, AESO publishes its annual asset registry which includes
    # planned/future capacity alongside installed capacity, inflating all max_cap
    # columns by ~2x for the entire month (Oct 31 → Nov 1: exact doubling,
    # Dec 1: resets to normal).  This creates a fictitious supply cushion of
    # ~35,000 MW in November vs the real ~7,000 MW, badly distorting the regime
    # classifier and price forecast models.
    # Fix: causal October carry-forward.  If a capacity column jumps > 40% on
    # November 1, replace all of November with the last October value.  No
    # future data is used — we only look back at the October anchor.
    _cap_cols = ["total_max_cap", "gas_max_cap", "wind_max_cap",
                 "hydro_max_cap", "solar_max_cap"]
    for _col in _cap_cols:
        if _col not in df.columns:
            continue
        for _yr in sorted(df.index.year.unique()):
            _oct = (df.index.month == 10) & (df.index.year == _yr)
            _nov = (df.index.month == 11) & (df.index.year == _yr)
            if not _oct.any() or not _nov.any():
                continue
            _oct_vals = df.loc[_oct, _col].dropna()
            _nov_vals = df.loc[_nov, _col].dropna()
            if _oct_vals.empty or _nov_vals.empty:
                continue
            _anchor   = _oct_vals.iloc[-1]   # last October hour — causal anchor
            _nov_first = _nov_vals.iloc[0]
            if _nov_first > _anchor * 1.4:
                df.loc[_nov, _col] = _anchor
                logger.info(
                    f"  Nov {_yr} {_col}: registry artifact corrected "
                    f"{_nov_first:.0f} → {_anchor:.0f} MW"
                )

    df["supply_cushion"]  = df["total_max_cap"] - df["ail"]
    df["wind_penetration"]      = np.where(df["total_gen"] > 0, df["wind_gen"] / df["total_gen"], 0.0)
    df["gas_share"]             = np.where(df["total_gen"] > 0, df["gas_gen"] / df["total_gen"], 0.0)
    # Combined renewables share — key signal for 2024+ near-zero price hours
    _re_gen = df.get("wind_gen", 0.0).fillna(0.0) + df.get("solar_gen", 0.0).fillna(0.0)
    df["wind_solar_penetration"] = np.where(df["total_gen"] > 0, _re_gen / df["total_gen"], 0.0)
    # Net load: residual demand after renewables — strongest single signal for near-zero prices.
    # When net_load is low, wind/solar is marginal and pool price approaches $0.
    df["net_load"] = df["ail"] - df["wind_gen"].fillna(0) - df["solar_gen"].fillna(0)

    # Removed: net_gen_imbalance (redundant with supply_cushion)
    df["ramp_deficit"]    = df["ail"].diff() - df["total_gen"].diff()
    df["price_vol_24h"]   = df["pool_price"].rolling(24, min_periods=12).std()
    df["load_ramp"]       = df["ail"].diff()
    df["hour_sin"]        = np.sin(2 * np.pi * df.index.hour / 24)
    df["hour_cos"]        = np.cos(2 * np.pi * df.index.hour / 24)
    # Weekly cycle: day-of-week sin/cos (Mon=0 … Sun=6) + binary weekend flag.
    # Alberta weekend demand is 800–1200 MW below weekday peak — material price effect.
    df["dow_sin"]    = np.sin(2 * np.pi * df.index.dayofweek / 7)
    df["dow_cos"]    = np.cos(2 * np.pi * df.index.dayofweek / 7)
    df["is_weekend"] = (df.index.dayofweek >= 5).astype(float)

    # FIX-5: join gas prices (daily → broadcast to all hours of that day)
    df["_date"] = df.index.normalize().date

    # henry_hub_usd: EIA Henry Hub (USD/MMBtu) — kept as US gas price signal
    if not aeco_series.empty:
        hh_daily = aeco_series.copy()
        hh_daily.index = hh_daily.index.date
        df["henry_hub_usd"] = df["_date"].map(hh_daily)
    else:
        df["henry_hub_usd"] = np.nan

    # aeco_hh_basis: real AECO-C hub spot price (CAD/GJ) from Bloomberg
    # Falls back to Henry Hub proxy if CSV unavailable
    if not real_aeco_series.empty:
        aeco_daily = real_aeco_series.copy()
        aeco_daily.index = aeco_daily.index.date
        df["aeco_hh_basis"] = df["_date"].map(aeco_daily)
        logger.info(f"aeco_hh_basis: real AECO-C populated for "
                    f"{df['aeco_hh_basis'].notna().sum()} hours")
    elif not aeco_series.empty:
        df["aeco_hh_basis"] = df["henry_hub_usd"] * 1.055
        logger.warning("aeco_hh_basis: falling back to Henry Hub proxy (real AECO CSV missing)")
    else:
        df["aeco_hh_basis"] = np.nan

    df = df.drop(columns=["_date"], errors="ignore")

    # Pool price = hourly AVERAGE of 10-min SMP intervals.
    # smp_last_lag1  : last SMP before the prior hour closed  (more current than pool avg)
    # smp_intra_vol  : within-hour SMP std dev (measures dispatch-interval price spread)
    # Both lagged by 1h so they're available at prediction time for T+1/T+2.
    try:
        smp_rows = conn.execute(
            "SELECT interval_ts, smp_cad_mwh FROM smp_live "
            "WHERE interval_ts >= ? ORDER BY interval_ts",
            (start_date,)
        ).fetchall()
        if smp_rows:
            smp_s = pd.Series(
                {pd.to_datetime(r[0]): float(r[1]) for r in smp_rows},
                name="smp",
            ).sort_index()
            smp_last_hr = smp_s.resample("h").last()
            smp_vol_hr  = smp_s.resample("h").std()
            df["smp_last_lag1"] = smp_last_hr.shift(1).reindex(df.index).ffill(limit=3)
            df["smp_intra_vol"] = smp_vol_hr.shift(1).reindex(df.index).ffill(limit=3)
            logger.info(
                f"SMP features: smp_last_lag1={df['smp_last_lag1'].notna().sum():,}, "
                f"smp_intra_vol={df['smp_intra_vol'].notna().sum():,}"
            )
        else:
            df["smp_last_lag1"] = np.nan
            df["smp_intra_vol"] = np.nan
            logger.warning("smp_live empty — SMP features will be NaN")
    except Exception as e:
        df["smp_last_lag1"] = np.nan
        df["smp_intra_vol"] = np.nan
        logger.warning(f"SMP features failed ({e}) — NaN filled")

    # Issue 23: Rolling spike threshold from config (not hardcoded)
    window = window_days * 24
    df["spike_threshold"] = df["pool_price"].rolling(window, min_periods=window // 2).quantile(spike_pct)
    # Issue 18: expanding-window fallback for early rows (no global look-ahead)
    expanding_spike = df["pool_price"].expanding(min_periods=30 * 24).quantile(spike_pct)
    df["spike_threshold"] = df["spike_threshold"].fillna(expanding_spike)

    # Binary spike label
    df["is_spike"] = (df["pool_price"] > df["spike_threshold"]).astype(int)

    # 3-class label (Issue 23: negative threshold from config)
    neg_threshold = df["pool_price"].rolling(window, min_periods=window // 2).quantile(neg_pct)
    # Issue 18: expanding-window fallback for negative threshold too
    expanding_neg = df["pool_price"].expanding(min_periods=30 * 24).quantile(neg_pct)
    neg_threshold = neg_threshold.fillna(expanding_neg)
    df["price_class"] = 1
    df.loc[df["pool_price"] > df["spike_threshold"], "price_class"] = 2
    df.loc[df["pool_price"] < neg_threshold,         "price_class"] = 0

    df = df.dropna(subset=["pool_price", "ail"])
    df.index.name = "interval_ts"

    # AESO's ex-ante forecast for each settled hour, published before that
    # hour starts. Stored alongside the actual in pool_price_hist payloads.
    # Blank ("" / " ") means AESO did not publish a forecast for that hour.
    # "0" is a valid forecast value ($0/MWh), not a sentinel for missing.
    forecast_rows = conn.execute(
        "SELECT interval_ts, payload FROM raw_api "
        "WHERE source='pool_price_hist' AND interval_ts >= ? ORDER BY interval_ts",
        (start_date,)
    ).fetchall()
    fcast_data = {}
    for ts, payload_str in forecast_rows:
        try:
            p = json.loads(payload_str)
            fv = p.get("forecast_pool_price")
            if fv is not None and str(fv).strip() != "":
                fcast_data[pd.to_datetime(ts)] = float(fv)
        except (json.JSONDecodeError, ValueError):
            continue
    if fcast_data:
        df["forecast_pool_price"] = pd.Series(fcast_data)
        logger.info(f"forecast_pool_price populated for {df['forecast_pool_price'].notna().sum()} hours")
    else:
        df["forecast_pool_price"] = np.nan

    # 24h lag — available at D-1 9AM bid time (raw column kept for intraday use)
    df["forecast_pool_price_lag24"] = df["forecast_pool_price"].shift(24)

    # Tomorrow's ACTUAL mean pool price — what the model is trained to forecast.
    # Computed as a 24h forward shift of the daily mean, broadcast back to hours.
    # CRITICAL: this column MUST be excluded from any feature set used for
    # training or prediction — it is purely the regression target.
    # Shift of -24 means "the average pool price across tomorrow's 24 hours".
    daily_mean = df["pool_price"].resample("D").mean()
    # Align to hourly index: each hour gets tomorrow's daily mean
    daily_mean_shifted = daily_mean.shift(-1)  # shift -1 day
    df["next_day_flat_price"] = daily_mean_shifted.reindex(
        df.index.normalize(), method="ffill"
    ).values
    n_label = df["next_day_flat_price"].notna().sum()
    logger.info(f"next_day_flat_price label: {n_label} non-null hours "
                f"({n_label / max(len(df), 1) * 100:.1f}% coverage)")

    # Forced outage MW from AIES Gen Capacity API (backfill_gen_capacity).
    # Joined hourly from aeso_outage table. Forward-fills gaps up to 4 hours.
    
    # NOTE: aeco_monthly_ref removed (never used in any model, always 0% coverage)
    try:
        outage_rows = conn.execute(
            "SELECT interval_ts, total_forced_outage_mw FROM aeso_outage "
            "WHERE interval_ts >= ? ORDER BY interval_ts",
            (start_date,)
        ).fetchall()
        if outage_rows:
            outage_s = pd.Series(
                {pd.to_datetime(r[0]): float(r[1]) for r in outage_rows},
                name="outage_count_mw"
            )
            df["outage_count_mw"] = outage_s.reindex(df.index).ffill(limit=4)
            logger.info(f"outage_count_mw populated for "
                        f"{df['outage_count_mw'].notna().sum()} hours")
        else:
            df["outage_count_mw"] = np.nan
            logger.warning("outage_count_mw: aeso_outage table empty — NaN filled")
    except Exception as e:
        df["outage_count_mw"] = np.nan
        logger.warning(f"outage_count_mw: failed ({e}) — NaN filled")

    # Fort McMurray 500kV cutplane flow vs thermal limit (Joskow & Tirole 2000)
    # Transmission constraints create locational price differences → spike predictor
    try:
        cutplane_rows = conn.execute(
            "SELECT interval_ts, cutplane_flow_mw FROM cutplane_hist "
            "WHERE interval_ts >= ? ORDER BY interval_ts",
            (start_date,)
        ).fetchall()
        if cutplane_rows:
            cutplane_dict = {pd.to_datetime(r[0]): float(r[1]) for r in cutplane_rows}
            cutplane_s = pd.Series(cutplane_dict, name="cutplane_flow_mw")
            df["cutplane_flow_mw"] = cutplane_s.reindex(df.index)
            logger.info(f"cutplane_flow_mw populated for "
                       f"{df['cutplane_flow_mw'].notna().sum()} hours "
                       f"({df['cutplane_flow_mw'].notna().mean()*100:.1f}% coverage)")
        else:
            df["cutplane_flow_mw"] = np.nan
            logger.warning("cutplane_flow_mw: cutplane_hist table empty — NaN filled")
    except Exception as e:
        df["cutplane_flow_mw"] = np.nan
        logger.warning(f"cutplane_flow_mw: failed ({e}) — NaN filled")

    # Morning (6-8am) supply cushion as same-day peak stress predictor.
    # Derived directly from the already-merged df["supply_cushion"] (total_max_cap - AIL),
    # taking the mean across HE01–HE07 per day and broadcasting to all 24 hours.
    # This avoids querying raw_api JSON payloads (which mix csd_hist + ail_hist fields
    # across different sources and timestamp formats) and works for any date range
    # covered by the main CSD + AIL join above.
    if "supply_cushion" in df.columns and df["supply_cushion"].notna().any():
        morning_mask = df.index.hour < 7
        morning_sc = (
            df.loc[morning_mask, "supply_cushion"]
            .resample("D").mean()
        )
        df["morning_supply_cushion"] = (
            morning_sc
            .reindex(df.index.normalize(), method="ffill")
            .values
        )
        n = df["morning_supply_cushion"].notna().sum()
        logger.info(
            f"morning_supply_cushion populated for {n} hours "
            f"({n / max(len(df), 1) * 100:.1f}% coverage)"
        )
    else:
        df["morning_supply_cushion"] = np.nan
        logger.warning("morning_supply_cushion: supply_cushion unavailable — NaN filled")

    df.index.name = "interval_ts"

    # Issue 15: Add columns from features.py spec for schema unification
    # available_at: when this row's data was available for trading decisions
    # For historical backfill: publication_lag_min after the interval
    pub_lag_min = cfg.get("publication_lag_min", 2)
    df["available_at"] = (pd.to_datetime(df.index) +
                          pd.Timedelta(minutes=pub_lag_min)).astype(str)

    # merit_order_slope: from EMO data (only available for live/recent data)
    # For historical backfill: NaN (EMO has 65-day delay, not in csd_hist)
    if "merit_order_slope" not in df.columns:
        df["merit_order_slope"] = np.nan

    # lolp_indicator: surplus capacity proxy (supply_cushion serves this role)
    if "lolp_indicator" not in df.columns:
        df["lolp_indicator"] = np.nan

    logger.info(f"Features: {len(df)} rows × {len(df.columns)} cols "
                f"({df.index.min().date()} to {df.index.max().date()})")
    logger.info(f"  Spikes:   {(df['price_class']==2).sum()} ({(df['price_class']==2).mean()*100:.1f}%)")
    logger.info(f"  Negative: {(df['price_class']==0).sum()} ({(df['price_class']==0).mean()*100:.1f}%)")

    # Log capacity coverage
    cap_coverage = df["total_max_cap"].notna().mean() * 100
    logger.info(f"  FIX-27 total_max_cap coverage: {cap_coverage:.1f}% of rows")

    df.to_sql("features", conn, if_exists="replace", index=True)
    conn.commit()
    logger.info("Written to 'features' table in SQLite")
    return df


def init_aeco_monthly_table(conn: sqlite3.Connection) -> None:
    """
    Create aeco_monthly table for Alberta natural gas reference prices.
    Populated manually from Alberta.ca monthly reference price bulletins.
    Source: https://www.alberta.ca/natural-gas-reference-price.aspx
    Format: year_month='2024-01-01', reference_price_gjm=3.45 (CAD/GJ)
    """
    conn.execute("""
        CREATE TABLE IF NOT EXISTS aeco_monthly (
            year_month            TEXT NOT NULL PRIMARY KEY,
            reference_price_gjm   REAL,
            updated_at            TEXT NOT NULL
        )
    """)
    conn.commit()
    logger.info("aeco_monthly table initialised (populate from Alberta.ca bulletins)")


def main():
    parser = argparse.ArgumentParser(
        description="Build features table from raw_api (FIX-27, FIX-A3, FIX-5)"
    )
    parser.add_argument("--config",          required=True)
    parser.add_argument("--start-date",      default="2021-01-01")
    parser.add_argument("--refresh-assets",  action="store_true",
                        help="FIX-27: Rebuild assets table from CSD history before building features")
    parser.add_argument("--init-aeco-monthly", action="store_true",
                        help="Create aeco_monthly table (populate manually from Alberta.ca bulletins)")
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    conn = sqlite3.connect(str(DB_PATH))
    init_assets_table(conn)
    init_aeco_monthly_table(conn)

    if args.init_aeco_monthly:
        logger.info("aeco_monthly table created. Populate from Alberta.ca reference price bulletins.")
        conn.close()
        return

    if args.refresh_assets:
        n = refresh_assets_from_csd(conn, cfg)
        logger.info(f"Assets refresh complete: {n} monthly records")

    build_features(conn, start_date=args.start_date, cfg=cfg)
    conn.close()


if __name__ == "__main__":
    main()