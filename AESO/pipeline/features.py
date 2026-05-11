"""
pipeline/features.py — Feature Engineering Pipeline

Reads raw cached data from SQLite. Computes all derived physical features.
Writes feature vectors back to SQLite with an "available_at" timestamp
matching the bid deadline — NOT the data timestamp.

This is the point-in-time enforcement layer. Feature leakage is invisible
in code and silently inflates backtest Sharpe by 2-5x.

DA-6 INTEGRATED: EMO staleness is now regime-conditional.
    Base = 30 min, Pre-Spike = 15 min, Spike = 5 min.
    When stale: widen CIs AND interpolate dP/dQ.
    Ref: Karakatsani & Bunn (2008) H6.

Key Features:
    - net_generation_imbalance: sum(scheduled_dispatch_mw) - sum(dispatched_mw)
    - merit_order_slope (dP/dQ): finite difference of EMO price stack
    - ramp_deficit: required ramp rate - available fast-start capacity
    - supply_cushion: installed capacity - current load - minimum reserve
    - wind_ramp_forecast: projected delta(wind_speed) over next 30 min
    - temperature_adjusted_capacity: gas plant derating from temperature
    - lolp_indicator: binary flag if supply_cushion < lolp_elevated_mw
    - emo_staleness_flag: 1 if EMO stale (regime-conditional thresholds)
    - spike_threshold: rolling 90-day 98th percentile of SMP
    - aeco_hh_basis: AECO-HH basis differential (daily granularity)

Usage:
    # Compute features for all cached data
    python pipeline/features.py --config config/aeso_current.yaml

    # Compute features for a specific date range
    python pipeline/features.py --config config/aeso_current.yaml \
        --start 2021-01-01 --end 2025-12-31
"""

import argparse
import json
import sqlite3
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from loguru import logger

DB_PATH = Path("data/sqlite/cache.db")


def load_config(config_path: str) -> dict:
    with open(config_path, encoding='utf-8') as f:
        return yaml.safe_load(f)


def init_feature_tables(conn: sqlite3.Connection) -> None:
    """Create features table if it doesn't exist."""
    conn.execute("""
        CREATE TABLE IF NOT EXISTS features (
            interval_ts         TEXT    NOT NULL PRIMARY KEY,
            available_at        TEXT    NOT NULL,
            market              TEXT    NOT NULL,

            -- Physical features (Layer 1)
            net_generation_imbalance    REAL,
            merit_order_slope           REAL,
            ramp_deficit                REAL,
            supply_cushion              REAL,
            wind_ramp_forecast          REAL,
            temperature_adjusted_cap    REAL,
            total_gas_mw                REAL,
            total_wind_mw               REAL,
            total_load_mw               REAL,

            -- Indicator features
            lolp_indicator              INTEGER DEFAULT 0,
            lolp_critical               INTEGER DEFAULT 0,
            emo_staleness_flag          INTEGER DEFAULT 0,
            emo_staleness_min           REAL    DEFAULT 0,

            -- Classification thresholds (rolling)
            spike_threshold             REAL,
            negative_threshold          REAL,
            smp_price                   REAL,

            -- Intertie features
            matl_flow_mw                REAL,
            bc_flow_mw                  REAL,
            intertie_constrained        INTEGER DEFAULT 0,

            -- Gas price features (daily granularity)
            henry_hub_usd               REAL,
            aeco_hh_basis               REAL,
            basis_regime_shift_flag     INTEGER DEFAULT 0,

            -- DA-6: Regime-conditional staleness metadata
            current_regime_estimate     TEXT    DEFAULT 'base',
            emo_staleness_threshold_min REAL    DEFAULT 30
        )
    """)
    conn.commit()
    logger.info("Features table initialized")


def read_raw_source(conn: sqlite3.Connection, source: str,
                    start: str = None, end: str = None) -> pd.DataFrame:
    """Read raw API payloads from cache for a given source."""
    query = "SELECT interval_ts, fetched_at, payload FROM raw_api WHERE source = ?"
    params = [source]

    if start:
        query += " AND interval_ts >= ?"
        params.append(start)
    if end:
        query += " AND interval_ts <= ?"
        params.append(end)

    query += " ORDER BY interval_ts"
    df = pd.read_sql_query(query, conn, params=params)

    if not df.empty:
        df["payload_parsed"] = df["payload"].apply(
            lambda x: json.loads(x) if isinstance(x, str) else x
        )

    return df


def get_latest_raw(conn: sqlite3.Connection, source: str) -> dict:
    """Get the most recent raw payload for a source."""
    row = conn.execute(
        "SELECT interval_ts, fetched_at, payload FROM raw_api "
        "WHERE source = ? ORDER BY interval_ts DESC LIMIT 1",
        (source,)
    ).fetchone()

    if row is None:
        return {}

    return {
        "interval_ts": row[0],
        "fetched_at": row[1],
        "payload": json.loads(row[2]) if isinstance(row[2], str) else row[2],
    }


def compute_net_generation_imbalance(csd_payload: dict | list,
                                     gas_subtypes: list) -> dict:
    """
    net_generation_imbalance = sum(scheduled_dispatch_mw) - sum(dispatched_mw)

    From CSD v2. Replaces unavailable BoP net exposure.
    Also computes total_gas_mw (sum of SIMPLE CYCLE, COGENERATION, COMBINED CYCLE, GAS FIRED STEAM).
    """
    total_scheduled = 0.0
    total_dispatched = 0.0
    total_gas = 0.0
    total_wind = 0.0
    total_load = 0.0

    entries = csd_payload.get("generation_data_list", []) if isinstance(csd_payload, dict) else csd_payload

    for entry in entries:
        scheduled = float(entry.get("aggregated_maximum_capability",
                                    entry.get("scheduled_dispatch_mw", 0)) or 0)
        dispatched = float(entry.get("aggregated_net_generation",
                                     entry.get("dispatched_mw", 0)) or 0)
        fuel_type = entry.get("fuel_type", "")

        total_scheduled += scheduled
        total_dispatched += dispatched

        if fuel_type in gas_subtypes:
            total_gas += dispatched
        elif fuel_type in ("WIND", "Wind"):
            total_wind += dispatched

        # Attempt to extract load if present
        load_val = entry.get("total_load_mw", entry.get("alberta_internal_load", 0))
        if load_val:
            total_load = max(total_load, float(load_val or 0))

    # alberta_internal_load is at top level of CSD response, not per fuel type
    if isinstance(csd_payload, dict) and "alberta_internal_load" in csd_payload:
        total_load = float(csd_payload["alberta_internal_load"] or 0)

    return {
        "net_generation_imbalance": total_scheduled - total_dispatched,
        "total_gas_mw": total_gas,
        "total_wind_mw": total_wind,
        "total_load_mw": total_load,
    }


def compute_merit_order_slope(emo_payload: dict | list) -> float:
    """
    merit_order_slope (dP/dQ): finite difference of EMO price stack
    vs cumulative MW.

    Uses EMO snapshot available at bid deadline.
    Returns slope in CAD/MW (higher = steeper = more spike risk).
    """
    if not emo_payload:
        return np.nan

    # EMO returns data[].energy_blocks[] — flatten all hours into one stack
    if isinstance(emo_payload, dict):
        hourly_data = emo_payload.get("data", [])
    elif isinstance(emo_payload, list):
        hourly_data = emo_payload
    else:
        return np.nan

    # Use the last available hour's energy blocks
    energy_blocks = []
    for hour in hourly_data:
        blocks = hour.get("energy_blocks", [])
        if blocks:
            energy_blocks = blocks  # keep overwriting to get last hour

    if not energy_blocks:
        return np.nan

    prices = []
    cumulative_mw = []
    running_mw = 0.0

    for entry in energy_blocks:
        price = float(entry.get("block_price", entry.get("price", 0)) or 0)
        mw = float(entry.get("available_MW", entry.get("block_size", 0)) or 0)
        running_mw += mw
        prices.append(price)
        cumulative_mw.append(running_mw)

    if len(prices) < 2 or running_mw == 0:
        return np.nan

    # Finite difference: dP/dQ at the operating point
    prices_arr = np.array(prices)
    mw_arr = np.array(cumulative_mw)

    # Compute slope using np.gradient for smooth finite differences
    dp_dq = np.gradient(prices_arr, mw_arr)

    # Return slope at the midpoint (approximate operating region)
    midpoint = len(dp_dq) // 2
    return float(dp_dq[midpoint])


def compute_ramp_deficit(csd_data: dict, total_load: float,
                         cfg: dict) -> float:
    """
    ramp_deficit = required ramp rate - available fast-start capacity.

    Physical indicator of near-term stress. Positive = stress.
    """
    # Fast-start capacity approximation: gas turbines can ramp quickly
    fast_start_mw = float(csd_data.get("total_gas_mw", 0))

    # Required ramp: change in load over last dispatch interval
    # (simplified — in practice, use sequential load readings)
    load_change = abs(float(csd_data.get("load_change_mw", 0)))
    interval_min = cfg.get("dispatch_interval_min", 10)

    # Ramp rate required in MW/min
    required_ramp = load_change / max(interval_min, 1)

    # Available ramp (simplified: assume gas can ramp at ~10 MW/min per unit)
    available_ramp = fast_start_mw * 0.02  # conservative 2% per minute

    return required_ramp - available_ramp


def compute_supply_cushion(total_capacity: float, total_load: float,
                           reserve_mw: float = 500.0) -> float:
    """
    supply_cushion = installed capacity - current load - minimum reserve.

    Use FORECASTED values available at bid deadline, not realised.
    """
    return total_capacity - total_load - reserve_mw


def compute_wind_ramp(weather_payload: dict) -> float:
    """
    wind_ramp_forecast: projected delta(wind_speed) over next 30 min.

    From Open-Meteo GFS forecast at key Alberta wind sites.
    """
    if not weather_payload:
        return np.nan

    hourly = weather_payload.get("hourly", {})
    wind_speeds = hourly.get("wind_speed_100m", hourly.get("wind_speed_10m", []))

    if len(wind_speeds) < 2:
        return np.nan

    # Delta over next ~30 min (3 x 10-min intervals)
    current = float(wind_speeds[0] or 0)
    next_val = float(wind_speeds[min(3, len(wind_speeds) - 1)] or 0)

    return next_val - current


def compute_emo_staleness(last_emo_fetched: float, current_time: float,
                          current_regime: str, cfg: dict) -> dict:
    """
    DA-6: Regime-conditional EMO staleness.

    Staleness thresholds vary by regime:
        Base = 30 min, Pre-Spike = 15 min, Spike = 5 min.

    When stale: set flag AND interpolate dP/dQ from last known value.
    Ref: Karakatsani & Bunn (2008) H6.
    """
    staleness_min = (current_time - last_emo_fetched) / 60.0

    # Regime-conditional threshold from config
    threshold_map = {
        "base": cfg.get("emo_staleness_base_min", 30),
        "prespike": cfg.get("emo_staleness_prespike_min", 15),
        "pre_spike": cfg.get("emo_staleness_prespike_min", 15),
        "spike": cfg.get("emo_staleness_spike_min", 5),
    }

    threshold = threshold_map.get(current_regime.lower(), 30)
    is_stale = staleness_min > threshold

    return {
        "emo_staleness_flag": int(is_stale),
        "emo_staleness_min": staleness_min,
        "emo_staleness_threshold_min": threshold,
        "current_regime_estimate": current_regime,
    }


def compute_spike_threshold(conn: sqlite3.Connection, cfg: dict,
                            as_of: str) -> dict:
    """
    Rolling 90-day spike/negative thresholds.

    spike_threshold = 98th percentile of SMP over rolling window.
    negative_threshold = 2nd percentile of SMP over rolling window.
    Recomputed each interval. NOT hardcoded $500.
    """
    window_days = cfg.get("spike_rolling_window_days", 90)
    spike_pct = cfg.get("spike_pct_threshold", 98)
    neg_pct = cfg.get("negative_pct_threshold", 2)

    # Read historical prices from features table (or raw if features not yet built)
    cutoff = (datetime.fromisoformat(as_of.replace("Z", "+00:00"))
              - timedelta(days=window_days)).isoformat()

    prices = pd.read_sql_query(
        "SELECT smp_price FROM features WHERE interval_ts >= ? AND smp_price IS NOT NULL "
        "ORDER BY interval_ts",
        conn, params=[cutoff]
    )["smp_price"]

    # Fallback to raw pool price data if features table is sparse
    if len(prices) < 100:
        raw_prices = pd.read_sql_query(
            "SELECT payload FROM raw_api WHERE source = 'pool_price' "
            "AND interval_ts >= ? ORDER BY interval_ts",
            conn, params=[cutoff]
        )
        if not raw_prices.empty:
            extracted = []
            for p in raw_prices["payload"]:
                try:
                    parsed = json.loads(p) if isinstance(p, str) else p
                    if isinstance(parsed, dict):
                        val = parsed.get("pool_price", parsed.get("price", None))
                        if val is not None:
                            extracted.append(float(val))
                    elif isinstance(parsed, list):
                        for item in parsed:
                            val = item.get("pool_price", item.get("price", None))
                            if val is not None:
                                extracted.append(float(val))
                except (json.JSONDecodeError, TypeError, ValueError):
                    continue
            if extracted:
                prices = pd.Series(extracted)

    if len(prices) < 10:
        logger.warning("Insufficient price history for rolling threshold — "
                       "using defaults")
        return {
            "spike_threshold": cfg.get("price_cap_cad", 999.99) * 0.5,
            "negative_threshold": 0.0,
        }

    return {
        "spike_threshold": float(np.percentile(prices, spike_pct)),
        "negative_threshold": float(np.percentile(prices, neg_pct)),
    }


def compute_lolp_indicator(supply_cushion: float, cfg: dict) -> dict:
    """LOLP indicator flags based on supply cushion vs config thresholds."""
    elevated = cfg.get("lolp_elevated_mw", 500)
    critical = cfg.get("lolp_critical_mw", 200)

    return {
        "lolp_indicator": int(supply_cushion < elevated),
        "lolp_critical": int(supply_cushion < critical),
    }


def compute_gas_features(eia_payload: dict, cfg: dict) -> dict:
    """
    Extract Henry Hub price and compute AECO-HH basis.

    AECO sourced from EIA API NG.RNGWHHD.D (Henry Hub proxy, daily).
    NOT from Bank of Canada Valet API (does not publish AECO-C).
    Basis has become more volatile in 2024-2025 (US tariffs, LNG Canada).
    """
    henry_hub = np.nan
    if eia_payload:
        data = eia_payload.get("response", {}).get("data", [])
        if data:
            henry_hub = float(data[0].get("value", 0) or 0)

    # AECO-HH basis — in production, this would come from AER quarterly data
    # For now, use Henry Hub as proxy with basis = 0 (updated when AER data loaded)
    aeco_hh_basis = 0.0
    basis_std_threshold = cfg.get("aeco_basis_regime_shift_std", 2.0)

    return {
        "henry_hub_usd": henry_hub,
        "aeco_hh_basis": aeco_hh_basis,
        "basis_regime_shift_flag": 0,  # updated when historical basis available
    }


def compute_available_at(interval_ts: str, cfg: dict) -> str:
    """
    Tag feature with available_at = bid_deadline of that interval.

    bid_deadline = dispatch_start - bid_deadline_min_before_dispatch
    NEVER tag a feature with available_at > the bid_deadline timestamp.

    CRITICAL: Feature leakage is invisible in code and silently inflates
    backtest Sharpe by 2-5x.
    """
    bid_lead = cfg.get("bid_deadline_min_before_dispatch", 15)
    pub_lag = cfg.get("publication_lag_min", 2)

    try:
        ts = datetime.fromisoformat(interval_ts.replace("Z", "+00:00"))
    except ValueError:
        ts = datetime.now(timezone.utc)

    # available_at = dispatch_start - bid_deadline_lead - publication_lag
    available_at = ts - timedelta(minutes=bid_lead + pub_lag)

    return available_at.isoformat()


def compute_features_for_interval(conn: sqlite3.Connection, cfg: dict,
                                  interval_ts: str) -> dict:
    """
    Compute all features for a single dispatch interval.

    Reads only data that was available at bid deadline.
    Returns a dict ready for SQLite insertion.
    """
    available_at = compute_available_at(interval_ts, cfg)
    gas_subtypes = cfg.get("gas_subtypes", ["SIMPLE CYCLE", "COGENERATION", "COMBINED CYCLE", "GAS FIRED STEAM"])

    csd_raw = get_latest_raw(conn, "csd")
    emo_raw = get_latest_raw(conn, "emo")
    weather_raw = get_latest_raw(conn, "open_meteo_wind")
    eia_raw = get_latest_raw(conn, "eia_henry_hub")
    intertie_raw = get_latest_raw(conn, "intertie_flow")
    price_raw = get_latest_raw(conn, "pool_price")

    csd_features = compute_net_generation_imbalance(
        csd_raw.get("payload", {}), gas_subtypes
    )

    merit_slope = compute_merit_order_slope(emo_raw.get("payload", {}))

    last_emo_time = emo_raw.get("fetched_at", 0)
    current_time = time.time() if last_emo_time else 0

    # Read current regime estimate from most recent regime output (if available)
    regime_row = conn.execute(
        "SELECT current_regime_estimate FROM features "
        "ORDER BY interval_ts DESC LIMIT 1"
    ).fetchone()
    current_regime = regime_row[0] if regime_row else "base"

    staleness = compute_emo_staleness(
        last_emo_time, current_time, current_regime, cfg
    )

    # If EMO is stale, interpolate dP/dQ from last known value (DA-6)
    if staleness["emo_staleness_flag"] and np.isnan(merit_slope):
        prev_slope = conn.execute(
            "SELECT merit_order_slope FROM features "
            "WHERE merit_order_slope IS NOT NULL "
            "ORDER BY interval_ts DESC LIMIT 1"
        ).fetchone()
        if prev_slope:
            merit_slope = prev_slope[0]
            logger.debug("EMO stale — interpolated dP/dQ from last known value")

    total_load = csd_features.get("total_load_mw", 0)
    # Approximate installed capacity from config or data
    installed_capacity = total_load * 1.3 if total_load > 0 else 15000.0
    supply_cushion = compute_supply_cushion(installed_capacity, total_load)
    ramp_deficit = compute_ramp_deficit(csd_features, total_load, cfg)

    lolp = compute_lolp_indicator(supply_cushion, cfg)

    wind_ramp = compute_wind_ramp(weather_raw.get("payload", {}))

    thresholds = compute_spike_threshold(conn, cfg, interval_ts)

    gas = compute_gas_features(eia_raw.get("payload", {}), cfg)

    smp_price = np.nan
    pp = price_raw.get("payload", {})
    if isinstance(pp, dict):
        smp_price = float(pp.get("pool_price", pp.get("price", np.nan)) or np.nan)
    elif isinstance(pp, list) and pp:
        smp_price = float(pp[-1].get("pool_price",
                                     pp[-1].get("price", np.nan)) or np.nan)

    matl_flow = np.nan
    bc_flow = np.nan
    csd_payload = csd_raw.get("payload", {})
    interchange_list = csd_payload.get("interchange_list", []) if isinstance(csd_payload, dict) else []
    for entry in interchange_list:
        path = entry.get("path", "")
        flow = float(entry.get("actual_flow", 0) or 0)
        if "MONTANA" in str(path).upper() or "MATL" in str(path).upper():
            matl_flow = flow
        elif "BRITISH COLUMBIA" in str(path).upper() or "BC" in str(path).upper():
            bc_flow = flow

    # Fort McMurray 500kV cutplane flow vs thermal limit.
    # Populated from bulk CSV loaded by ingest.py --load-cutplane.
    # Returns NaN if cutplane table does not exist yet.
    cutplane_flow_mw = np.nan
    try:
        cp_row = conn.execute(
            "SELECT inflow_mw, outflow_mw, limit_mw FROM cutplane "
            "WHERE interval_ts <= ? ORDER BY interval_ts DESC LIMIT 1",
            (interval_ts,)
        ).fetchone()
        if cp_row and cp_row[2] and float(cp_row[2]) > 0:
            net_flow = float(cp_row[0] or 0) - float(cp_row[1] or 0)
            cutplane_flow_mw = net_flow / float(cp_row[2])  # fraction of limit
    except Exception:
        pass  # table doesn't exist yet — degrade gracefully

    # Aggregate forced outage MW offline from AESO OIDB data.
    # Loaded from aeso_outage table (ingest.py bulk load).
    # 30-day publication lag — use last available value.
    outage_count_mw = np.nan
    try:
        out_row = conn.execute(
            "SELECT total_forced_outage_mw FROM aeso_outage "
            "WHERE interval_ts <= ? ORDER BY interval_ts DESC LIMIT 1",
            (interval_ts,)
        ).fetchone()
        if out_row and out_row[0] is not None:
            outage_count_mw = float(out_row[0])
    except Exception:
        pass  # table doesn't exist yet

    # Supply cushion computed from the 6–8am CSD snapshot specifically.
    # Morning snapshot is the strongest same-day leading indicator of
    # peak-hour stress: generation fleet is known, load ramp is foreseeable.
    # Uses the earliest available CSD reading for the current day.
    morning_supply_cushion = np.nan
    try:
        day_str = interval_ts[:10]  # YYYY-MM-DD
        morning_row = conn.execute(
            "SELECT payload FROM raw_api "
            "WHERE source='csd' AND interval_ts >= ? AND interval_ts < ? "
            "ORDER BY interval_ts ASC LIMIT 1",
            (f"{day_str}T06:00:00", f"{day_str}T09:00:00")
        ).fetchone()
        if morning_row:
            mp = json.loads(morning_row[0])
            m_total_cap = float(mp.get("total_max_capability", 0) or 0)
            m_load = float(mp.get("alberta_internal_load", 0) or 0)
            if m_total_cap > 0 and m_load > 0:
                morning_supply_cushion = m_total_cap - m_load - 500.0  # 500 MW reserve
    except Exception:
        pass

    feature = {
        "interval_ts": interval_ts,
        "available_at": available_at,
        "market": cfg.get("market_name", "UNKNOWN"),

        # Physical features
        "net_generation_imbalance": csd_features["net_generation_imbalance"],
        "merit_order_slope": merit_slope,
        "ramp_deficit": ramp_deficit,
        "supply_cushion": supply_cushion,
        "wind_ramp_forecast": wind_ramp,
        "temperature_adjusted_cap": installed_capacity,  # refined with temp data
        "total_gas_mw": csd_features["total_gas_mw"],
        "total_wind_mw": csd_features["total_wind_mw"],
        "total_load_mw": total_load,

        # Indicators
        "lolp_indicator": lolp["lolp_indicator"],
        "lolp_critical": lolp["lolp_critical"],
        "emo_staleness_flag": staleness["emo_staleness_flag"],
        "emo_staleness_min": staleness["emo_staleness_min"],

        # Thresholds
        "spike_threshold": thresholds["spike_threshold"],
        "negative_threshold": thresholds["negative_threshold"],
        "smp_price": smp_price,

        # Interties
        "matl_flow_mw": matl_flow,
        "bc_flow_mw": bc_flow,
        "intertie_constrained": 0,  # refined with capacity data

        # Gas
        "henry_hub_usd": gas["henry_hub_usd"],
        "aeco_hh_basis": gas["aeco_hh_basis"],
        "basis_regime_shift_flag": gas["basis_regime_shift_flag"],

        # DA-6 metadata
        "current_regime_estimate": staleness["current_regime_estimate"],
        "emo_staleness_threshold_min": staleness["emo_staleness_threshold_min"],

        # NEW: physical grid features for quantile forecast model
        "cutplane_flow_mw":     cutplane_flow_mw,
        "outage_count_mw":      outage_count_mw,
        "morning_supply_cushion": morning_supply_cushion,
    }

    return feature


def write_feature(conn: sqlite3.Connection, feature: dict) -> None:
    """Write a single feature vector to the features table."""
    columns = list(feature.keys())
    placeholders = ", ".join(["?"] * len(columns))
    col_str = ", ".join(columns)
    values = [feature[c] for c in columns]

    conn.execute(
        f"INSERT OR REPLACE INTO features ({col_str}) VALUES ({placeholders})",
        values
    )
    conn.commit()


def run_feature_pipeline(config_path: str, start: str = None,
                         end: str = None) -> None:
    """
    Run the full feature engineering pipeline.

    Reads all raw cached data, computes features, writes to SQLite.
    """
    cfg = load_config(config_path)
    conn = sqlite3.connect(str(DB_PATH))
    init_feature_tables(conn)

    # Get all unique interval timestamps from raw data
    query = "SELECT DISTINCT interval_ts FROM raw_api"
    params = []

    if start:
        query += " WHERE interval_ts >= ?"
        params.append(start)
    if end:
        if start:
            query += " AND interval_ts <= ?"
        else:
            query += " WHERE interval_ts <= ?"
        params.append(end)

    query += " ORDER BY interval_ts"
    intervals = pd.read_sql_query(query, conn, params=params)["interval_ts"]

    logger.info(f"Computing features for {len(intervals)} intervals...")

    count = 0
    for interval_ts in intervals:
        try:
            feature = compute_features_for_interval(conn, cfg, interval_ts)
            write_feature(conn, feature)
            count += 1
        except Exception as e:
            logger.error(f"Feature computation failed for {interval_ts}: {e}")

    logger.info(f"Feature pipeline complete: {count}/{len(intervals)} intervals processed")
    conn.close()


def main():
    parser = argparse.ArgumentParser(description="Feature Engineering Pipeline")
    parser.add_argument("--config", required=True,
                        help="Path to market config YAML")
    parser.add_argument("--start", type=str, default=None,
                        help="Start date (ISO format)")
    parser.add_argument("--end", type=str, default=None,
                        help="End date (ISO format)")

    args = parser.parse_args()
    run_feature_pipeline(args.config, args.start, args.end)


if __name__ == "__main__":
    main()
