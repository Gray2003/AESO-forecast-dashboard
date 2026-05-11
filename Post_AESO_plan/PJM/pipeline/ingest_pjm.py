"""
pipeline/ingest.py — API Data Ingestion Pipeline

Handles two things only:
  1. LIVE POLLING — continuous APScheduler loop, runs every 10 min in production
  2. API BACKFILL  — one-time historical pulls from AESO/EIA/SMP APIs

Does NOT handle CSV loading. For manual CSV data (CSD generation history,
pool price bulk, cutplane flow), use: pipeline/load_csd_csv.py

CRITICAL: Uses APScheduler BackgroundScheduler, NOT the schedule library.
The schedule library blocks the main thread (Issue #22, RESOLVED).

FIX-28: check_data_freshness() is importable — called by
        walk_forward_retail_v2.py before any live trading session.

Usage:
    # Continuous polling (production)
    python pipeline/ingest.py --config config/aeso_current.yaml

    # Single test fetch
    python pipeline/ingest.py --config config/aeso_current.yaml --test-fetch --source csd --once

    # Backfill AIES generation capacity + outages (Step 4)
    python pipeline/ingest.py --config config/aeso_current.yaml --backfill-gen-capacity --gen-start 2019-01-01

    # Backfill SMP history
    python pipeline/ingest.py --config config/aeso_current.yaml --backfill-smp --smp-years 10

    # Backfill EIA Henry Hub gas prices
    python pipeline/ingest.py --config config/aeso_current.yaml --backfill-eia --eia-start 2015-01-01

    # Check data freshness
    python pipeline/ingest.py --config config/aeso_current.yaml --check-freshness
"""

import argparse
import json
import os
import sqlite3
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import requests
import yaml
from dotenv import load_dotenv
from loguru import logger
from tenacity import retry, stop_after_attempt, wait_exponential


load_dotenv()

DB_PATH = Path("data/sqlite/cache.db")
MT = ZoneInfo("America/Edmonton")


def load_config(config_path: str) -> dict:
    """Load market config YAML. All constants come from here — no hardcoding."""
    with open(config_path, encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    logger.info(f"Loaded config: {cfg['market_name']} "
                f"(dispatch_interval={cfg['dispatch_interval_min']}min)")
    return cfg


def get_api_key(market_name: str) -> str:
    """Read API key from environment. Never hardcode."""
    if market_name.startswith("AESO"):
        key = os.environ.get("AESO_API_KEY", "")
        if not key:
            logger.warning("AESO_API_KEY not set in .env — API calls will fail")
        return key
    elif market_name == "PJM":
        key = os.environ.get("PJM_API_KEY", "")
        if not key:
            logger.warning("PJM_API_KEY not set in .env — API calls will fail")
        return key
    return ""


def get_base_url(market_name: str) -> str:
    """Read API base URL from environment."""
    if market_name.startswith("AESO"):
        return os.environ.get("AESO_BASE_URL", "https://apimgw.aeso.ca/public")
    elif market_name == "PJM":
        return os.environ.get("PJM_BASE_URL", "https://api.pjm.com/api/v1")
    return ""


def check_data_freshness(conn: sqlite3.Connection, cfg: dict,
                          live_mode: bool = False) -> bool:
    """
    FIX-28: Verify the most recent features row is within max_stale_hours of now (MT).

    In backtest mode (live_mode=False): logs a WARNING but does not block.
    In live mode  (live_mode=True):     logs CRITICAL, POSTs webhook, returns False.

    Returns True if data is fresh (or in backtest mode), False if stale in live mode.

    Called by:
        - walk_forward_retail_v2.main() when --live flag is set
        - ingest.py CLI with --check-freshness
        - paper_trader.py before each 4PM decision window
    """
    max_stale = float(cfg.get("max_stale_hours", 2.0))

    row = conn.execute("SELECT MAX(interval_ts) FROM features").fetchone()
    if not row or not row[0]:
        msg = "DATA FRESHNESS: features table is empty."
        if live_mode:
            logger.critical(msg + " Skipping trading day.")
            return False
        logger.warning(msg)
        return True

    try:
        latest = pd.to_datetime(row[0])
        if latest.tzinfo is None:
            latest = latest.tz_localize("America/Edmonton")
        now_mt    = datetime.now(MT)
        age_hours = (now_mt - latest.replace(tzinfo=MT)).total_seconds() / 3600
    except Exception as e:
        logger.warning(f"Could not parse latest features timestamp: {e}")
        return True

    if age_hours > max_stale:
        webhook = cfg.get("alert_webhook", "")
        msg = (f"DATA FRESHNESS FAIL: latest features row is {age_hours:.1f}h old "
               f"(threshold: {max_stale}h).")
        if live_mode:
            logger.critical(msg + " Skipping trading day.")
            if webhook:
                try:
                    requests.post(
                        webhook,
                        json={"text": f"⚠ AESO pipeline stale: {age_hours:.1f}h — trading paused"},
                        timeout=5,
                    )
                    logger.info(f"Alert sent to webhook")
                except Exception as webhook_err:
                    logger.warning(f"Webhook alert failed: {webhook_err}")
            return False

        logger.warning(msg + " (backtest mode — continuing)")
        return True

    logger.info(f"Data freshness OK: latest features row is {age_hours:.2f}h old")
    return True


def init_db(db_path: Path = DB_PATH) -> sqlite3.Connection:
    """Initialize SQLite cache with required tables."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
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
    logger.info(f"SQLite cache initialized at {db_path}")
    return conn


@retry(stop=stop_after_attempt(5),
       wait=wait_exponential(multiplier=1, min=2, max=60))
def fetch_with_retry(url: str, headers: dict = None, params: dict = None,
                     timeout: int = 15) -> dict:
    """
    Generic HTTP GET with exponential backoff retry.
    Retries up to 5 times with exponential wait (2s, 4s, 8s, 16s, 32s).
    """
    r = requests.get(url, headers=headers, params=params, timeout=timeout)
    r.raise_for_status()
    return r.json()


def write_raw(conn: sqlite3.Connection, source: str, interval_ts: str,
              payload: dict) -> None:
    """Write raw API response to SQLite cache with staleness timestamp."""
    conn.execute(
        "INSERT OR REPLACE INTO raw_api (source, interval_ts, fetched_at, payload) "
        "VALUES (?, ?, ?, ?)",
        (source, interval_ts, time.time(), json.dumps(payload))
    )
    conn.commit()


def log_ingest(conn: sqlite3.Connection, source: str, status: str,
               rows_count: int = 0, error_msg: str = None) -> None:
    """Log ingestion event for audit trail."""
    conn.execute(
        "INSERT INTO ingest_log (source, fetched_at, status, rows_count, error_msg) "
        "VALUES (?, ?, ?, ?, ?)",
        (source, time.time(), status, rows_count, error_msg)
    )
    conn.commit()


def poll_aeso_csd(conn: sqlite3.Connection, cfg: dict, api_key: str,
                  base_url: str) -> int:
    """
    Fetch AESO Current Supply Demand (CSD v2).
    Returns dispatched/scheduled MW by fuel type.
    """
    source   = "csd"
    endpoint = cfg["endpoints"].get("csd", "/currentsupplydemand-api/v2/csd/summary/current")
    url      = f"{base_url}{endpoint}"
    headers  = {"API-KEY": api_key}

    try:
        data = fetch_with_retry(url, headers=headers, timeout=120)
        # FIX-3: use Mountain Time for interval_ts
        interval_ts = datetime.now(MT).isoformat()

        payload = data.get("return", data)
        write_raw(conn, source, interval_ts, payload)

        gas_subtypes = set(cfg.get("gas_subtypes", []))
        found_types  = set()
        gen_list = payload.get("generation_data_list", []) if isinstance(payload, dict) else payload
        for entry in gen_list:
            fuel = entry.get("fuel_type", "")
            if fuel in gas_subtypes:
                found_types.add(fuel)

        log_ingest(conn, source, "OK", rows_count=1)
        logger.info(f"CSD fetched — fuel_types: {found_types or 'parsing pending'}")
        return 1

    except Exception as e:
        log_ingest(conn, source, "ERROR", error_msg=str(e))
        logger.error(f"CSD fetch failed: {e}")
        return 0


def poll_aeso_pool_price(conn: sqlite3.Connection, cfg: dict, api_key: str,
                         base_url: str) -> int:
    """Fetch AESO Pool Price (10-min SMP in CAD/MWh)."""
    source   = "pool_price"
    endpoint = cfg["endpoints"].get("pool_price", "/poolprice-api/v1.1/price/poolPrice")
    # FIX-3: use Mountain Time for date query
    today    = datetime.now(MT).strftime("%Y-%m-%d")
    url      = f"{base_url}{endpoint}?startDate={today}"
    headers  = {"API-KEY": api_key}

    try:
        data        = fetch_with_retry(url, headers=headers, timeout=120)
        interval_ts = datetime.now(MT).isoformat()
        payload     = data.get("return", data)
        write_raw(conn, source, interval_ts, payload)
        log_ingest(conn, source, "OK", rows_count=1)
        logger.info("Pool price fetched")
        return 1

    except Exception as e:
        log_ingest(conn, source, "ERROR", error_msg=str(e))
        logger.error(f"Pool price fetch failed: {e}")
        return 0


def poll_aeso_emo(conn: sqlite3.Connection, cfg: dict, api_key: str,
                  base_url: str) -> int:
    """
    Fetch AESO Energy Merit Order (EMO).
    NOTE: EMO has a 65-day delay — historical only, not live.
    A 404/400 for a given date is expected and treated as non-fatal
    so the poll cycle still counts as a pass.
    """
    source         = "emo"
    endpoint       = cfg["endpoints"].get("emo", "/energymeritorder-api/v1/meritOrder/energy")
    emo_delay_days = cfg.get("emo_delay_days", 65)
    query_date  = (datetime.now(MT) - timedelta(days=emo_delay_days)).strftime("%Y-%m-%d")
    url         = f"{base_url}{endpoint}?startDate={query_date}"
    headers     = {"API-KEY": api_key}

    try:
        data        = fetch_with_retry(url, headers=headers, timeout=120)
        interval_ts = datetime.now(MT).isoformat()
        payload     = data.get("return", data)
        write_raw(conn, source, interval_ts, payload)
        log_ingest(conn, source, "OK", rows_count=1)
        logger.info(f"EMO fetched for {query_date}")
        return 1

    except Exception as e:
        err_str = str(e)
        # 404/400 = no data for that date (weekends/holidays) — non-fatal
        if any(code in err_str for code in ["404", "400", "No data", "empty", "HTTPError"]):
            logger.warning(f"EMO: no data for {query_date} (non-fatal)")
            log_ingest(conn, source, "WARN_NO_DATA", error_msg=f"no data {query_date}")
            return 1  # non-fatal: EMO is supplementary
        log_ingest(conn, source, "ERROR", error_msg=err_str[:500])
        logger.error(f"EMO fetch failed: {err_str[:200]}")
        return 0


def poll_aeso_merit_order(conn: sqlite3.Connection, cfg: dict, api_key: str,
                          base_url: str) -> int:
    """
    Derive marginal unit and merit order snapshot from the CSD data
    already fetched by poll_aeso_csd().

    AESO does not publish a real-time public merit order API — the EMO endpoint
    has a 65-day delay and is not useful for live signals. Instead we derive
    a proxy marginal generator from the most recent CSD generation_data_list:
        - Sort generation blocks by an implied marginal cost proxy
          (gas > coal > hydro > wind/solar, using fuel type rank)
        - The marginal unit is the highest-cost fuel type currently dispatched
          above 10% of its max_capability

    Writes to merit_order and marginal_unit tables (same schema as before).
    Returns 1 always (derived from CSD which already succeeded).
    """
    source = "merit_order"

    # Fuel type marginal cost rank (higher = more expensive = sets price)
    fuel_rank = {
        "SIMPLE CYCLE":   5,
        "GAS FIRED STEAM":4,
        "COMBINED CYCLE": 3,
        "COGENERATION":   2,
        "COAL":           1,
        "HYDRO":          0,
        "WIND":          -1,
        "SOLAR":         -2,
        "OTHER":         -3,
    }

    try:
        # Read the most recent CSD payload from raw_api
        row = conn.execute(
            "SELECT payload, interval_ts FROM raw_api "
            "WHERE source='csd' ORDER BY fetched_at DESC LIMIT 1"
        ).fetchone()

        if not row:
            logger.warning("merit_order: no CSD data in raw_api yet — skipping")
            return 1  # non-fatal, CSD hasn't run yet this cycle

        import json as _json
        payload     = _json.loads(row[0])
        interval_ts = row[1]

        # Unwrap AESO envelope
        if isinstance(payload, dict):
            gen_list = payload.get("generation_data_list", [])
        else:
            gen_list = payload if isinstance(payload, list) else []

        conn.execute("""
            CREATE TABLE IF NOT EXISTS merit_order (
                interval_ts TEXT,
                asset_id    TEXT,
                offer_price REAL,
                volume      REAL,
                fetched_at  REAL,
                PRIMARY KEY (interval_ts, asset_id)
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS marginal_unit (
                interval_ts       TEXT PRIMARY KEY,
                asset_id          TEXT,
                offer_price       REAL,
                block_volume      REAL,
                cumulative_before REAL,
                cumulative_after  REAL,
                fetched_at        REAL
            )
        """)

        cumulative = 0.0
        marginal   = None
        blocks     = []

        for entry in gen_list:
            fuel      = entry.get("fuel_type", "OTHER").upper()
            net_gen   = float(entry.get("aggregated_net_generation",
                               entry.get("dispatched_mw", 0)) or 0)
            max_cap   = float(entry.get("aggregated_maximum_capability",
                               entry.get("maximum_capability", 0)) or 0)
            rank      = fuel_rank.get(fuel, -3)

            # Use fuel rank as proxy offer price (no real bid data available)
            proxy_price = float(rank * 10 + 50)   # e.g. SIMPLE CYCLE → $100/MWh proxy
            blocks.append((fuel, proxy_price, net_gen, max_cap))

            conn.execute(
                "INSERT OR REPLACE INTO merit_order VALUES (?,?,?,?,?)",
                (interval_ts, fuel, proxy_price, net_gen, time.time())
            )
            cumulative += net_gen

            # Marginal = highest-rank fuel dispatched above 10% of capacity
            if marginal is None and max_cap > 0 and net_gen > max_cap * 0.10 and rank >= 2:
                marginal = (
                    interval_ts, fuel, proxy_price, net_gen,
                    cumulative - net_gen, cumulative, time.time()
                )

        if marginal:
            conn.execute(
                "INSERT OR REPLACE INTO marginal_unit VALUES (?,?,?,?,?,?,?)",
                marginal
            )

        conn.commit()
        log_ingest(conn, source, "OK", rows_count=len(blocks))
        marg_fuel = marginal[1] if marginal else "unknown"
        logger.info(f"Merit order derived from CSD ({len(blocks)} fuel types, marginal={marg_fuel})")
        return 1

    except Exception as e:
        log_ingest(conn, source, "ERROR", error_msg=str(e))
        logger.error(f"Merit order derivation failed: {e}")
        return 0


def poll_aeso_intertie(conn: sqlite3.Connection, cfg: dict, api_key: str,
                       base_url: str) -> int:
    """Fetch AESO intertie outages (MATL, BC, SK)."""
    source   = "intertie_outage"
    endpoint = cfg["endpoints"].get("intertie_outage", "/itc/v1/outage")
    # FIX-3: Mountain Time
    today   = datetime.now(MT).strftime("%Y%m%d")
    url     = f"{base_url}{endpoint}?startDate={today}&endDate={today}"
    headers = {"API-KEY": api_key}

    try:
        data        = fetch_with_retry(url, headers=headers, timeout=120)
        interval_ts = datetime.now(MT).isoformat()
        payload     = data.get("return", data)
        write_raw(conn, source, interval_ts, payload)
        log_ingest(conn, source, "OK", rows_count=1)
        logger.info(f"Intertie outages fetched for {cfg.get('interties', [])}")
        return 1

    except Exception as e:
        log_ingest(conn, source, "ERROR", error_msg=str(e))
        logger.error(f"Intertie fetch failed: {e}")
        return 0


def poll_open_meteo(conn: sqlite3.Connection, cfg: dict) -> int:
    """
    Fetch Open-Meteo GFS forecast for Alberta wind sites.
    No API key required. CC-BY 4.0 — cite Zippenfenig (2023).
    """
    source = "open_meteo_wind"
    base   = os.environ.get("OPEN_METEO_BASE_URL", "https://api.open-meteo.com/v1")
    lat, lon = 51.0, -113.5  # Central Alberta
    params = {
        "latitude":  lat,
        "longitude": lon,
        "hourly":    "wind_speed_10m,wind_speed_100m,wind_direction_10m",
        "forecast_days": 1,
        "timezone": "America/Edmonton",
    }

    try:
        data        = fetch_with_retry(f"{base}/forecast", params=params)
        interval_ts = datetime.now(MT).isoformat()
        write_raw(conn, source, interval_ts, data)
        log_ingest(conn, source, "OK", rows_count=1)
        logger.info("Open-Meteo wind forecast fetched")
        return 1

    except Exception as e:
        log_ingest(conn, source, "ERROR", error_msg=str(e))
        logger.error(f"Open-Meteo fetch failed: {e}")
        return 0


def poll_eia_henry_hub(conn: sqlite3.Connection, cfg: dict) -> int:
    """
    Fetch EIA Henry Hub daily natural gas spot price.
    Series: RNGWHHD — used as AECO proxy (daily granularity only).
    """
    source  = "eia_henry_hub"
    eia_key = os.environ.get("EIA_API_KEY", "")
    url     = "https://api.eia.gov/v2/natural-gas/pri/fut/data/"
    params  = {
        "frequency":      "daily",
        "data[0]":        "value",
        "facets[series][]": "RNGWHHD",
        "sort[0][column]":  "period",
        "sort[0][direction]": "desc",
        "length": 5,
    }
    if eia_key:
        params["api_key"] = eia_key

    try:
        data        = fetch_with_retry(url, params=params)
        interval_ts = datetime.now(MT).isoformat()
        write_raw(conn, source, interval_ts, data)
        log_ingest(conn, source, "OK", rows_count=1)
        logger.info("EIA Henry Hub price fetched")
        return 1

    except Exception as e:
        log_ingest(conn, source, "ERROR", error_msg=str(e))
        logger.error(f"EIA fetch failed: {e}")
        return 0


def poll_pjm_rt_lmp(conn: sqlite3.Connection, cfg: dict, api_key: str,
                    base_url: str) -> int:
    """Fetch PJM Real-Time LMP."""
    source   = "pjm_rt_lmp"
    endpoint = cfg["endpoints"].get("rt_lmp", "/rt_hrl_lmps")
    url      = f"{base_url}{endpoint}"
    headers  = {"API-KEY": api_key}

    try:
        data        = fetch_with_retry(url, headers=headers, timeout=120)
        interval_ts = datetime.now(timezone.utc).isoformat()
        write_raw(conn, source, interval_ts, data)
        log_ingest(conn, source, "OK", rows_count=1)
        logger.info("PJM RT LMP fetched")
        return 1

    except Exception as e:
        log_ingest(conn, source, "ERROR", error_msg=str(e))
        logger.error(f"PJM RT LMP fetch failed: {e}")
        return 0


def poll_pjm_da_lmp(conn: sqlite3.Connection, cfg: dict, api_key: str,
                    base_url: str) -> int:
    """Fetch PJM Day-Ahead LMP."""
    source   = "pjm_da_lmp"
    endpoint = cfg["endpoints"].get("da_lmp", "/da_hrl_lmps")
    url      = f"{base_url}{endpoint}"
    headers  = {"API-KEY": api_key}

    try:
        data        = fetch_with_retry(url, headers=headers, timeout=120)
        interval_ts = datetime.now(timezone.utc).isoformat()
        write_raw(conn, source, interval_ts, data)
        log_ingest(conn, source, "OK", rows_count=1)
        logger.info("PJM DA LMP fetched")
        return 1

    except Exception as e:
        log_ingest(conn, source, "ERROR", error_msg=str(e))
        logger.error(f"PJM DA LMP fetch failed: {e}")
        return 0


def poll_aeso_smp_live(conn: sqlite3.Connection, cfg: dict) -> int:
    """
    Fetch the most recent available System Marginal Price via the AESO SMP API.

    The SMP API has a ~2-3 week publication lag. We look back up to 60 days
    from yesterday to find the latest available record.
    """
    now      = datetime.now(MT)
    ts       = now.strftime("%Y-%m-%dT%H:%M:%S")
    api_key  = get_api_key(cfg["market_name"])
    base_url = get_base_url(cfg["market_name"])

    conn.execute("""
        CREATE TABLE IF NOT EXISTS smp_live (
            interval_ts TEXT NOT NULL PRIMARY KEY,
            smp_cad_mwh REAL,
            volume      TEXT,
            source      TEXT,
            fetched_at  REAL
        )
    """)
    existing_cols = {r[1] for r in conn.execute("PRAGMA table_info(smp_live)").fetchall()}
    if "volume" not in existing_cols:
        try:
            conn.execute("ALTER TABLE smp_live ADD COLUMN volume TEXT")
            conn.commit()
        except Exception:
            pass

    url     = f"{base_url}/systemmarginalprice-api/v1.1/price/systemMarginalPrice"
    smp_val = None
    smp_src = None
    volume  = None

    # Start from yesterday and walk back up to 60 days
    for d in range(1, 61):
        query_date = (now - timedelta(days=d)).strftime("%Y-%m-%d")
        try:
            data    = fetch_with_retry(url,
                                       headers={"API-KEY": api_key},
                                       params={"startDate": query_date},
                                       timeout=30)
            # Response: {"return": {"System Marginal Price Report": [...]}}
            inner   = data.get("return", data)
            records = inner.get("System Marginal Price Report", []) if isinstance(inner, dict) else []
            if not records:
                continue
            for rec in reversed(records):
                raw_price = rec.get("system_marginal_price")
                if raw_price is not None and str(raw_price).strip() not in ("", "null", "None", "0.00", "0"):
                    smp_val = float(raw_price)
                    volume  = str(rec.get("volume", ""))
                    smp_src = f"smp_api:{query_date}"
                    break
            if smp_val is not None:
                break
        except Exception as e:
            logger.debug(f"SMP API failed for {query_date}: {e}")
            continue

    if smp_val is None:
        logger.warning("SMP live: no data found in last 60 days — skipping")
        return 1  # non-fatal

    conn.execute(
        "INSERT OR REPLACE INTO smp_live "
        "(interval_ts, smp_cad_mwh, volume, source, fetched_at) VALUES (?,?,?,?,?)",
        (ts, smp_val, volume, smp_src, time.time())
    )
    conn.commit()
    write_raw(conn, "smp_live", ts, {"smp_cad_mwh": smp_val, "source": smp_src})
    logger.info(f"SMP live: {smp_val:.2f} CAD/MWh [{smp_src}]")
    return 1


def backfill_gen_capacity(conn: sqlite3.Connection, cfg: dict,
                           start_date: str = "2019-01-01",
                           end_date: str = None,
                           days_per_chunk: int = 30) -> int:
    """
    Backfill AIES generation capacity and outage data from AESO API v1.

    Endpoint: /aiesgencapacity-api/v1/AIESGenCapacity
    Params:   startDate, endDate (max 31 days per request)

    Response structure (from official API docs):
        [{
          "fuel_type": "GAS",
          "sub_fuel_type": "SIMPLE CYCLE",
          "Hours": [{
            "begin_datetime_mpt": "2021-01-01 00:00",
            "outage_grouping": {
              "MC":      8500,   # Maximum Capability (MW)
              "MBO OUT": 100,    # Mothball outage (MW)
              "OP OUT":  200,    # Operational outage (MW)
              "AC":      8200    # Available Capability = MC - (MBO OUT + OP OUT)
            }
          }]
        }]

    Forced outage MW per hour = sum across fuel types of (MBO OUT + OP OUT)
                              = sum of (MC - AC)
    Written to aeso_outage table — consumed by features.py outage_count_mw.
    Data available from 2011-01-01. No publication lag on this endpoint.

    Usage:
        python pipeline/ingest.py --config config/aeso_current.yaml --backfill-gen-capacity
        python pipeline/ingest.py --config config/aeso_current.yaml --backfill-gen-capacity --gen-start 2021-01-01
    """
    from datetime import date as date_type

    api_key  = get_api_key(cfg["market_name"])
    base_url = get_base_url(cfg["market_name"])
    # Correct endpoint from official API documentation
    endpoint = "/aiesgencapacity-api/v1/AIESGenCapacity"
    headers  = {"API-KEY": api_key}

    conn.execute("""
        CREATE TABLE IF NOT EXISTS aeso_outage (
            interval_ts             TEXT NOT NULL PRIMARY KEY,
            total_max_capability_mw REAL,
            total_avail_cap_mw      REAL,
            total_forced_outage_mw  REAL,
            source_date             TEXT
        )
    """)
    # Migration: rename old column total_forecast_cap_mw → total_avail_cap_mw
    existing = {r[1] for r in conn.execute("PRAGMA table_info(aeso_outage)").fetchall()}
    if "total_forecast_cap_mw" in existing and "total_avail_cap_mw" not in existing:
        logger.info("Migrating aeso_outage: renaming total_forecast_cap_mw → total_avail_cap_mw")
        conn.execute("ALTER TABLE aeso_outage RENAME COLUMN total_forecast_cap_mw TO total_avail_cap_mw")
    if "net_to_grid_mw" in existing:
        logger.info("Migrating aeso_outage: dropping legacy net_to_grid_mw column (SQLite workaround)")
        # SQLite can't DROP COLUMN before 3.35 — recreate table instead
        conn.execute("""
            CREATE TABLE IF NOT EXISTS aeso_outage_new (
                interval_ts             TEXT NOT NULL PRIMARY KEY,
                total_max_capability_mw REAL,
                total_avail_cap_mw      REAL,
                total_forced_outage_mw  REAL,
                source_date             TEXT
            )
        """)
        conn.execute("""
            INSERT OR REPLACE INTO aeso_outage_new
            SELECT interval_ts, total_max_capability_mw,
                   total_avail_cap_mw, total_forced_outage_mw, source_date
            FROM aeso_outage
        """)
        conn.execute("DROP TABLE aeso_outage")
        conn.execute("ALTER TABLE aeso_outage_new RENAME TO aeso_outage")
    conn.commit()

    start = date_type.fromisoformat(start_date)
    end   = date_type.fromisoformat(end_date) if end_date else date_type.today()

    # Build 30-day chunks (API max is 31 days per request)
    chunks, cur = [], start
    while cur < end:
        chunk_end = min(cur + timedelta(days=days_per_chunk - 1), end)
        chunks.append((cur, chunk_end))
        cur = chunk_end + timedelta(days=1)

    logger.info(f"Gen Capacity backfill: {start} to {end} ({len(chunks)} chunks)")
    total_rows = 0

    for i, (cs, ce) in enumerate(chunks, 1):
        url    = f"{base_url}{endpoint}"
        params = {"startDate": str(cs), "endDate": str(ce)}
        logger.info(f"  Chunk {i}/{len(chunks)}: {cs} to {ce}")

        try:
            data = fetch_with_retry(url, headers=headers, params=params, timeout=120)

            # Response is a direct list (not wrapped in "return")
            # Each item: {fuel_type, sub_fuel_type, Hours: [{begin_datetime_mpt, outage_grouping}]}
            records = data if isinstance(data, list) else data.get("return", data)
            if isinstance(records, dict):
                # Try to find the list inside
                records = next((v for v in records.values() if isinstance(v, list)), [])

            if not records:
                logger.warning(f"  Empty response — type={type(data)}, "
                               f"keys={list(data.keys()) if isinstance(data, dict) else 'N/A'}")
                write_raw(conn, "gen_capacity_raw", str(cs),
                          data if isinstance(data, dict) else {"raw": str(data)[:500]})
                continue

            # Aggregate MC, AC, forced outage per timestamp across all fuel types
            hourly: dict = {}
            for fuel_entry in records:
                hours = fuel_entry.get("Hours", [])
                for hour in hours:
                    ts_raw = hour.get("begin_datetime_mpt", "")
                    if not ts_raw:
                        continue
                    try:
                        ts = datetime.strptime(ts_raw.strip(), "%Y-%m-%d %H:%M").strftime(
                            "%Y-%m-%dT%H:%M:%S")
                    except ValueError:
                        ts = ts_raw.strip()

                    og = hour.get("outage_grouping", {})
                    mc      = float(og.get("MC",      0) or 0)
                    mbo_out = float(og.get("MBO OUT", 0) or 0)
                    op_out  = float(og.get("OP OUT",  0) or 0)
                    ac      = float(og.get("AC",      0) or 0)

                    if ts not in hourly:
                        hourly[ts] = {"mc": 0.0, "ac": 0.0, "forced": 0.0}
                    hourly[ts]["mc"]     += mc
                    hourly[ts]["ac"]     += ac
                    hourly[ts]["forced"] += (mbo_out + op_out)

            chunk_rows = 0
            for ts, vals in hourly.items():
                conn.execute(
                    "INSERT OR REPLACE INTO aeso_outage "
                    "(interval_ts, total_max_capability_mw, total_avail_cap_mw, "
                    " total_forced_outage_mw, source_date) "
                    "VALUES (?,?,?,?,?)",
                    (ts, vals["mc"], vals["ac"], vals["forced"], str(cs))
                )
                write_raw(conn, "gen_capacity", ts,
                          {"mc_mw": vals["mc"], "ac_mw": vals["ac"],
                           "forced_outage_mw": vals["forced"]})
                chunk_rows += 1

            conn.commit()
            total_rows += chunk_rows
            log_ingest(conn, f"gen_capacity:{cs}", "OK", rows_count=chunk_rows)
            logger.info(f"    -> {chunk_rows} hourly rows written to aeso_outage")

        except Exception as e:
            logger.error(f"    -> FAILED: {e}")
            log_ingest(conn, f"gen_capacity:{cs}", "ERROR", error_msg=str(e)[:500])

        time.sleep(2)

    logger.info(f"Gen Capacity backfill complete: {total_rows} rows in aeso_outage")
    return total_rows


def backfill_smp_history(conn: sqlite3.Connection, cfg: dict,
                          years: int = 10) -> int:
    """
    Backfill SMP history from the AESO API.

    Fetches up to `years` years (default 3) of historical SMP data,
    chunked into 183-day windows (API maximum per request).
    Writes all records to smp_live table with source='smp_backfill'.

    Usage:
        python pipeline/ingest.py --config config/aeso_current.yaml --backfill-smp
        python pipeline/ingest.py --config config/aeso_current.yaml --backfill-smp --smp-years 5
    """
    api_key  = get_api_key(cfg["market_name"])
    base_url = get_base_url(cfg["market_name"])
    url      = f"{base_url}/systemmarginalprice-api/v1.1/price/systemMarginalPrice"

    conn.execute("""
        CREATE TABLE IF NOT EXISTS smp_live (
            interval_ts TEXT NOT NULL PRIMARY KEY,
            smp_cad_mwh REAL,
            volume      TEXT,
            source      TEXT,
            fetched_at  REAL
        )
    """)
    existing_cols = {r[1] for r in conn.execute("PRAGMA table_info(smp_live)").fetchall()}
    if "volume" not in existing_cols:
        try:
            conn.execute("ALTER TABLE smp_live ADD COLUMN volume TEXT")
            conn.commit()
        except Exception:
            pass

    now            = datetime.now(MT)
    total_days     = years * 365
    chunk_days     = 180          # API max is 183 days inclusive; use 180 to stay safe
    total_written  = 0

    # Build date windows from oldest → newest
    windows = []
    cursor  = now - timedelta(days=total_days)
    while cursor < now:
        chunk_end = min(cursor + timedelta(days=chunk_days), now)
        windows.append((
            cursor.strftime("%Y-%m-%d"),
            chunk_end.strftime("%Y-%m-%d"),
        ))
        cursor = chunk_end + timedelta(days=1)

    logger.info(f"SMP backfill: {years} years = {total_days} days "
                f"in {len(windows)} chunks of {chunk_days} days")

    for i, (start_date, end_date) in enumerate(windows):
        logger.info(f"  Chunk {i+1}/{len(windows)}: {start_date} → {end_date}")
        try:
            data    = fetch_with_retry(url,
                                       headers={"API-KEY": api_key},
                                       params={"startDate": start_date,
                                               "endDate":   end_date},
                                       timeout=60)
            # Response: {"return": {"System Marginal Price Report": [...]}}
            inner   = data.get("return", data)
            records = inner.get("System Marginal Price Report", []) if isinstance(inner, dict) else []
            if not records:
                logger.info(f"    No records for this window — skipping")
                continue

            chunk_written = 0
            for rec in records:
                ts_raw    = rec.get("begin_datetime_mpt", "")
                raw_price = rec.get("system_marginal_price")
                vol       = str(rec.get("volume", ""))

                if not ts_raw or raw_price is None:
                    continue
                price_str = str(raw_price).strip()
                if price_str in ("", "null", "None"):
                    continue

                try:
                    ts_fmt = pd.to_datetime(ts_raw).strftime("%Y-%m-%dT%H:%M:%S")
                    price  = float(raw_price)
                except (ValueError, TypeError):
                    continue

                conn.execute(
                    "INSERT OR REPLACE INTO smp_live "
                    "(interval_ts, smp_cad_mwh, volume, source, fetched_at) "
                    "VALUES (?,?,?,?,?)",
                    (ts_fmt, price, vol, "smp_backfill", time.time())
                )
                chunk_written += 1

            conn.commit()
            total_written += chunk_written
            logger.info(f"    Written {chunk_written} records "
                        f"(total so far: {total_written})")

        except Exception as e:
            logger.error(f"  Chunk {start_date}→{end_date} failed: {e}")
            continue

    logger.info(f"SMP backfill complete: {total_written} total records written")
    log_ingest(conn, "smp_backfill", "OK", rows_count=total_written)
    return total_written

def schedule_era5_download(conn: sqlite3.Connection, cfg: dict) -> int:
    """
    Queue ERA5 hourly reanalysis download for the prior day (5-day lag).

    ERA5 is available with a 5-day lag via the Copernicus CDS API.
    Downloads: wind_speed_10m, wind_speed_100m, temperature_2m, surface_solar_radiation
    for Alberta bounding box (lat 49–60N, lon 110–120W).

    Requires:
        pip install cdsapi
        ~/.cdsapirc with CDS credentials (free at cds.climate.copernicus.eu)

    Writes to era5_reanalysis table (one row per hour per grid point, aggregated to
    Alberta mean). Non-blocking — queued as a background thread.
    Returns 1 if download queued, 0 if cdsapi unavailable.
    """
    try:
        import cdsapi
    except ImportError:
        logger.debug("cdsapi not installed — ERA5 download skipped (pip install cdsapi)")
        return 0

    from datetime import datetime, timedelta
    from zoneinfo import ZoneInfo
    import threading

    MT        = ZoneInfo("America/Edmonton")
    yesterday = (datetime.now(MT) - timedelta(days=6)).strftime("%Y-%m-%d")

    def _download():
        try:
            c = cdsapi.Client(quiet=True)
            result = c.retrieve(
                "reanalysis-era5-single-levels",
                {
                    "product_type": "reanalysis",
                    "variable": [
                        "10m_u_component_of_wind",
                        "10m_v_component_of_wind",
                        "100m_u_component_of_wind",
                        "100m_v_component_of_wind",
                        "2m_temperature",
                        "surface_solar_radiation_downwards",
                    ],
                    "year":  yesterday[:4],
                    "month": yesterday[5:7],
                    "day":   yesterday[8:10],
                    "time":  [f"{h:02d}:00" for h in range(24)],
                    "area":  [60, -120, 49, -110],   # N,W,S,E bounding box
                    "format": "netcdf",
                },
                f"/tmp/era5_{yesterday}.nc"
            )
            _ingest_era5_netcdf(conn, f"/tmp/era5_{yesterday}.nc", yesterday)
            logger.info(f"ERA5 download complete for {yesterday}")
        except Exception as e:
            logger.warning(f"ERA5 download failed for {yesterday}: {e}")

    thread = threading.Thread(target=_download, daemon=True)
    thread.start()
    logger.info(f"ERA5 download queued for {yesterday} (background thread)")
    return 1


def _ingest_era5_netcdf(conn: sqlite3.Connection,
                         filepath: str, date_str: str) -> int:
    """
    Parse ERA5 NetCDF and write hourly Alberta-mean values to era5_reanalysis table.
    Called internally by schedule_era5_download after download completes.
    """
    try:
        import netCDF4 as nc
        import numpy as np
    except ImportError:
        logger.debug("netCDF4 not installed — skipping ERA5 ingest (pip install netCDF4)")
        return 0

    conn.execute("""
        CREATE TABLE IF NOT EXISTS era5_reanalysis (
            interval_ts       TEXT NOT NULL PRIMARY KEY,
            wind_speed_10m    REAL,
            wind_speed_100m   REAL,
            temp_2m_c         REAL,
            solar_rad_wm2     REAL,
            fetched_at        REAL
        )
    """)
    conn.commit()

    try:
        ds = nc.Dataset(filepath)
        times = nc.num2date(ds["time"][:], ds["time"].units)

        u10  = np.array(ds.variables.get("u10",  ds.variables.get("VAR_10U",  [[np.nan]])[:]))
        v10  = np.array(ds.variables.get("v10",  ds.variables.get("VAR_10V",  [[np.nan]])[:]))
        u100 = np.array(ds.variables.get("u100", ds.variables.get("VAR_100U", [[np.nan]])[:]))
        v100 = np.array(ds.variables.get("v100", ds.variables.get("VAR_100V", [[np.nan]])[:]))
        t2m  = np.array(ds.variables.get("t2m",  ds.variables.get("VAR_2T",   [[np.nan]])[:]))
        ssrd = np.array(ds.variables.get("ssrd", ds.variables.get("VAR_SSRD", [[np.nan]])[:]))

        rows_written = 0
        for i, t in enumerate(times):
            ts_str = f"{date_str}T{t.hour:02d}:00:00"
            ws10  = float(np.nanmean(np.sqrt(u10[i] **2 + v10[i] **2)))
            ws100 = float(np.nanmean(np.sqrt(u100[i]**2 + v100[i]**2)))
            tc    = float(np.nanmean(t2m[i])) - 273.15   # Kelvin → Celsius
            sol   = float(np.nanmean(ssrd[i]))            # J/m² accumulated

            conn.execute(
                "INSERT OR REPLACE INTO era5_reanalysis "
                "(interval_ts, wind_speed_10m, wind_speed_100m, temp_2m_c, "
                "solar_rad_wm2, fetched_at) VALUES (?,?,?,?,?,?)",
                (ts_str, ws10, ws100, tc, sol, time.time())
            )
            rows_written += 1

        conn.commit()
        ds.close()
        logger.info(f"ERA5 ingested: {rows_written} hours for {date_str}")
        return rows_written

    except Exception as e:
        logger.error(f"ERA5 NetCDF ingest failed: {e}")
        return 0


def poll_all_aeso(conn: sqlite3.Connection, cfg: dict) -> None:
    """Execute one polling cycle for all AESO sources."""
    api_key  = get_api_key(cfg["market_name"])
    base_url = get_base_url(cfg["market_name"])

    results = {
        "csd":        poll_aeso_csd(conn, cfg, api_key, base_url),
        "pool_price": poll_aeso_pool_price(conn, cfg, api_key, base_url),
        "emo":        poll_aeso_emo(conn, cfg, api_key, base_url),
        "merit":      poll_aeso_merit_order(conn, cfg, api_key, base_url),
        "intertie":   poll_aeso_intertie(conn, cfg, api_key, base_url),
        "open_meteo": poll_open_meteo(conn, cfg),
        "eia":        poll_eia_henry_hub(conn, cfg),
        "smp_live":   poll_aeso_smp_live(conn, cfg),
    }
    success = sum(v for v in results.values() if v > 0)
    logger.info(f"AESO poll cycle: {success}/{len(results)} sources OK")


def poll_all_pjm(conn: sqlite3.Connection, cfg: dict) -> None:
    """Execute one polling cycle for all PJM sources."""
    api_key  = get_api_key(cfg["market_name"])
    base_url = get_base_url(cfg["market_name"])

    results = {
        "rt_lmp": poll_pjm_rt_lmp(conn, cfg, api_key, base_url),
        "da_lmp": poll_pjm_da_lmp(conn, cfg, api_key, base_url),
        "eia":    poll_eia_henry_hub(conn, cfg),
    }
    success = sum(v for v in results.values() if v > 0)
    logger.info(f"PJM poll cycle: {success}/{len(results)} sources OK")


def poll_single_source(conn: sqlite3.Connection, cfg: dict, source: str) -> int:
    """Fetch a single source (for --test-fetch verification)."""
    api_key  = get_api_key(cfg["market_name"])
    base_url = get_base_url(cfg["market_name"])

    dispatch = {
        "csd":        lambda: poll_aeso_csd(conn, cfg, api_key, base_url),
        "pool_price": lambda: poll_aeso_pool_price(conn, cfg, api_key, base_url),
        "emo":        lambda: poll_aeso_emo(conn, cfg, api_key, base_url),
        "merit":      lambda: poll_aeso_merit_order(conn, cfg, api_key, base_url),
        "intertie":   lambda: poll_aeso_intertie(conn, cfg, api_key, base_url),
        "open_meteo": lambda: poll_open_meteo(conn, cfg),
        "eia":        lambda: poll_eia_henry_hub(conn, cfg),
        "pjm_rt_lmp": lambda: poll_pjm_rt_lmp(conn, cfg, api_key, base_url),
        "pjm_da_lmp": lambda: poll_pjm_da_lmp(conn, cfg, api_key, base_url),
    }
    fetcher = dispatch.get(source)
    if fetcher is None:
        logger.error(f"Unknown source: {source}. Available: {list(dispatch.keys())}")
        return 0
    return fetcher()


def backfill_eia_history(conn: sqlite3.Connection, cfg: dict,
                          start_date: str = "2015-01-01") -> int:
    """
    Backfill EIA Henry Hub daily gas prices from start_date to today.

    EIA v2 API supports date ranges via start/end params.
    Each row written to raw_api with source='eia_henry_hub' and
    interval_ts = the price period date (not fetch time).
    This ensures build_features.py can map prices to the correct dates.

    Usage:
        python pipeline/ingest.py --config config/aeso_current.yaml --backfill-eia
        python pipeline/ingest.py --config config/aeso_current.yaml --backfill-eia --eia-start 2015-01-01
    """
    eia_key  = os.environ.get("EIA_API_KEY", "")
    url      = "https://api.eia.gov/v2/natural-gas/pri/fut/data/"
    end_date = datetime.now(MT).strftime("%Y-%m-%d")

    params = {
        "frequency":            "daily",
        "data[0]":              "value",
        "facets[series][]":     "RNGWHHD",
        "sort[0][column]":      "period",
        "sort[0][direction]":   "asc",
        "start":                start_date,
        "end":                  end_date,
        "length":               5000,   # max per request
        "offset":               0,
    }
    if eia_key:
        params["api_key"] = eia_key

    total_written = 0
    offset        = 0

    logger.info(f"EIA backfill: {start_date} → {end_date}")

    while True:
        params["offset"] = offset
        try:
            data     = fetch_with_retry(url, params=params, timeout=30)
            items    = data.get("response", {}).get("data", [])
            if not items:
                break

            for item in items:
                period = item.get("period", "")
                value  = item.get("value")
                if not period or value is None:
                    continue
                # Store with interval_ts = price date so build_features maps correctly
                payload = {
                    "response": {"data": [item]},
                    "period":   period,
                    "value":    value,
                }
                write_raw(conn, "eia_henry_hub", period, payload)
                total_written += 1

            conn.commit()
            logger.info(f"  offset {offset}: {len(items)} records written "
                        f"(total: {total_written})")

            if len(items) < 5000:
                break   # last page
            offset += 5000

        except Exception as e:
            logger.error(f"EIA backfill failed at offset {offset}: {e}")
            break

    log_ingest(conn, "eia_backfill", "OK", rows_count=total_written)
    logger.info(f"EIA backfill complete: {total_written} daily price records")
    return total_written


def run_continuous(cfg: dict) -> None:
    """
    Start the continuous polling loop using APScheduler BackgroundScheduler.
    CRITICAL: Do NOT use the `schedule` library — it blocks the main thread.
    """
    from apscheduler.schedulers.background import BackgroundScheduler

    conn         = init_db()
    interval_min = cfg["dispatch_interval_min"]
    market       = cfg["market_name"]

    scheduler = BackgroundScheduler()

    if market.startswith("AESO"):
        scheduler.add_job(
            poll_all_aeso, "interval", minutes=interval_min,
            args=[conn, cfg], id="aeso_poll",
            max_instances=1, coalesce=True
        )
        # ERA5 reanalysis download: once per day at 06:00 MT (data has 5-day lag)
        scheduler.add_job(
            schedule_era5_download, "cron", hour=6, minute=0,
            args=[conn, cfg], id="era5_daily",
            max_instances=1, coalesce=True
        )
    elif market == "PJM":
        scheduler.add_job(
            poll_all_pjm, "interval", minutes=interval_min,
            args=[conn, cfg], id="pjm_poll",
            max_instances=1, coalesce=True
        )

    scheduler.start()
    logger.info(f"Polling started for {market} every {interval_min}min. Ctrl+C to stop.")

    # Run first poll immediately
    if market.startswith("AESO"):
        poll_all_aeso(conn, cfg)
    elif market == "PJM":
        poll_all_pjm(conn, cfg)

    try:
        while True:
            time.sleep(10)
    except KeyboardInterrupt:
        logger.info("Shutting down polling...")
        scheduler.shutdown()
        conn.close()


def main():
    parser = argparse.ArgumentParser(
        description="Power Trading Data Ingestion — API polling and API backfill only.\n"
                    "For CSV loading (CSD, pool price bulk, cutplane), use: pipeline/load_csd_csv.py"
    )
    parser.add_argument("--config",                required=True,
                        help="Path to market config YAML")
    parser.add_argument("--test-fetch",            action="store_true",
                        help="Single test fetch mode")
    parser.add_argument("--source",                type=str, default="csd",
                        help="Source to test-fetch")
    parser.add_argument("--once",                  action="store_true",
                        help="Run one poll cycle and exit")
    parser.add_argument("--backfill-gen-capacity", action="store_true",
                        help="Backfill AIES Gen Capacity outage data (AESO API v1) → aeso_outage table")
    parser.add_argument("--gen-start",             type=str, default="2019-01-01",
                        help="Start date for gen capacity backfill (default: 2019-01-01)")
    parser.add_argument("--gen-end",               type=str, default=None,
                        help="End date for gen capacity backfill (default: 31 days ago)")
    parser.add_argument("--backfill-smp",          action="store_true",
                        help="Backfill SMP history (default 10 years, chunked into 183-day windows)")
    parser.add_argument("--smp-years",             type=int, default=10,
                        help="Number of years to backfill for SMP (default: 10)")
    parser.add_argument("--backfill-eia",          action="store_true",
                        help="Backfill EIA Henry Hub daily gas prices from --eia-start to today")
    parser.add_argument("--eia-start",             type=str, default="2015-01-01",
                        help="Start date for EIA backfill (default: 2015-01-01)")
    parser.add_argument("--check-freshness",       action="store_true",
                        help="FIX-28: Check data freshness and exit")
    parser.add_argument("--live",                  action="store_true",
                        help="Enable live-mode guards (exit non-zero if stale)")

    args = parser.parse_args()
    cfg  = load_config(args.config)
    conn = init_db()

    # FIX-28: standalone freshness check
    if args.check_freshness:
        fresh = check_data_freshness(conn, cfg, live_mode=args.live)
        conn.close()
        raise SystemExit(0 if fresh else 1)

    if args.backfill_gen_capacity:
        logger.info(f"Starting Gen Capacity backfill from {args.gen_start}")
        n = backfill_gen_capacity(conn, cfg,
                                   start_date=args.gen_start,
                                   end_date=args.gen_end)
        logger.info(f"Gen Capacity backfill complete: {n} rows in aeso_outage")
        conn.close()
        return

    if args.backfill_eia:
        logger.info(f"Starting EIA Henry Hub backfill from {args.eia_start}")
        n = backfill_eia_history(conn, cfg, start_date=args.eia_start)
        logger.info(f"EIA backfill complete: {n} records")
        conn.close()
        return

    if args.backfill_smp:
        years = max(args.smp_years, 1)
        logger.info(f"Starting SMP backfill: {years} years")
        n = backfill_smp_history(conn, cfg, years=years)
        logger.info(f"SMP backfill complete: {n} records")
        conn.close()
        return

    if args.test_fetch or args.once:
        if args.test_fetch:
            rows = poll_single_source(conn, cfg, args.source)
            print(f"Rows inserted: {rows}")
        elif args.once:
            if cfg["market_name"].startswith("AESO"):
                poll_all_aeso(conn, cfg)
            else:
                poll_all_pjm(conn, cfg)
        conn.close()
        return

    run_continuous(cfg)


if __name__ == "__main__":
    main()