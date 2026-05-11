"""
pipeline/build_contract_prices.py
==================================
Synthesise ICE NGX Alberta daily fixed-price contract entry and settlement prices
and store them in a `contract_prices` lookup table.

Entry  (Dataset 1) — P50 model forecast averaged over contract hours.
    Represents the trader's price view at the D-1 Morning Run (7–9 AM MT).
    The P50 stored in forecast_output was generated from training data that
    excludes delivery day D, so there is no lookahead bias.

Settlement (Dataset 2) — Realized AESO pool_price averaged over the same
    contract hours, with correct NERC-holiday / Sunday day-type treatment.

Contract definitions (ICE NGX Alberta — confirmed from ice.com):
    XDT Flat       HE01–24        every day
    XDV Peak       HE08–23        Mon–Sat non-NERC-holiday only  (16 h)
    XDU Off-Peak   HE01–07 + HE24 Mon–Sat non-holiday  (8 h)
                   HE01–24        Sunday or NERC holiday (24 h)
    XDW Super Peak HE17–22        every day  (6 h)

NERC Holidays (US-observed, per ICE WhenTech Holiday Schedule):
    New Year's Day     Jan 1
    MLK Day            Third Monday of January
    Presidents' Day    Third Monday of February
    Good Friday        Friday before Easter Sunday
    Memorial Day       Last Monday of May
    Independence Day   Jul 4
    Labor Day          First Monday of September
    Thanksgiving       Fourth Thursday of November
    Christmas Day      Dec 25
    Sunday rule: if a holiday falls on Sunday, the following Monday is observed.

Usage:
    python pipeline/build_contract_prices.py [--db PATH] [--start 2021-01-01]
"""

import argparse
import logging
import sqlite3
from datetime import date, timedelta

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

FLAT_HOURS       = list(range(0, 24))          # HE01–24
PEAK_HOURS       = list(range(7, 23))          # HE08–23
OFFPEAK_HOURS_WD = list(range(0, 7)) + [23]   # HE01–07 + HE24  (weekday)
SUPERPEAK_HOURS  = list(range(16, 22))         # HE17–22


def _observed(d: date) -> date:
    """If holiday falls on Sunday, observe Monday instead."""
    return d + timedelta(days=1) if d.weekday() == 6 else d


def _last_weekday_of_month(year: int, month: int, weekday: int) -> date:
    """Return the last occurrence of `weekday` (0=Mon) in the given month."""
    last = date(year, month + 1, 1) - timedelta(days=1) if month < 12 else date(year, 12, 31)
    offset = (last.weekday() - weekday) % 7
    return last - timedelta(days=offset)


def _nth_weekday_of_month(year: int, month: int, weekday: int, n: int) -> date:
    """Return the n-th (1-based) occurrence of `weekday` in the given month."""
    first = date(year, month, 1)
    offset = (weekday - first.weekday()) % 7
    return first + timedelta(days=offset + (n - 1) * 7)


def _easter(year: int) -> date:
    """Return Easter Sunday for the given year (Gregorian computus)."""
    a = year % 19
    b, c = divmod(year, 100)
    d, e = divmod(b, 4)
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31
    day = ((h + l - 7 * m + 114) % 31) + 1
    return date(year, month, day)


def nerc_holidays(year: int) -> set:
    """Return set of NERC holiday dates for `year`.

    Per ICE WhenTech Holiday Schedule (ice.com/publicdocs/technology/WhenTech_Holiday_Schedule.pdf):
    9 US-observed NERC holidays govern peak/off-peak classification on ICE NGX Alberta contracts.
    """
    return {
        _observed(date(year, 1,  1)),                           # New Year's Day
        _nth_weekday_of_month(year, 1, 0, 3),                   # MLK Day (3rd Mon Jan)
        _nth_weekday_of_month(year, 2, 0, 3),                   # Presidents' Day (3rd Mon Feb)
        _easter(year) - timedelta(days=2),                      # Good Friday
        _last_weekday_of_month(year, 5, 0),                     # Memorial Day (last Mon May)
        _observed(date(year, 7,  4)),                           # Independence Day
        _nth_weekday_of_month(year, 9, 0, 1),                   # Labor Day (1st Mon Sep)
        _nth_weekday_of_month(year, 11, 3, 4),                  # Thanksgiving (4th Thu Nov)
        _observed(date(year, 12, 25)),                          # Christmas
    }


def build_holiday_set(start_year: int, end_year: int) -> set:
    holidays = set()
    for y in range(start_year, end_year + 1):
        holidays.update(nerc_holidays(y))
    return holidays


def build_contract_prices(conn: sqlite3.Connection,
                          start_date: str = "2021-01-01") -> pd.DataFrame:
    """
    Build the contract_prices DataFrame from features + forecast_output tables.

    Parameters
    ----------
    conn        : open SQLite connection (cache.db or fold db)
    start_date  : earliest delivery date to include

    Returns
    -------
    DataFrame indexed by date with columns:
        is_peak_day,
        flat_entry, peak_entry, offpeak_entry, superpeak_entry,
        flat_settle, peak_settle, offpeak_settle, superpeak_settle
    """
    pool = pd.read_sql(
        "SELECT interval_ts, pool_price FROM features "
        "WHERE interval_ts >= ? ORDER BY interval_ts",
        conn,
        params=(start_date,),
        parse_dates=["interval_ts"],
    ).set_index("interval_ts")

    fc_available = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='forecast_output'"
    ).fetchone() is not None

    if fc_available:
        fc = pd.read_sql(
            "SELECT interval_ts, p50 FROM forecast_output "
            "WHERE interval_ts >= ? ORDER BY interval_ts",
            conn,
            params=(start_date,),
            parse_dates=["interval_ts"],
        ).set_index("interval_ts")
    else:
        logger.warning("forecast_output not found — entry prices will be NaN")
        fc = pd.DataFrame(columns=["p50"])

    # Localise / normalise to naive Mountain Time
    for df_ in (pool, fc):
        if df_.index.tzinfo is not None:
            df_.index = df_.index.tz_convert("America/Edmonton").tz_localize(None)

    pool["date"] = pool.index.date
    pool["hour"] = pool.index.hour
    fc["date"]   = fc.index.date
    fc["hour"]   = fc.index.hour

    start_year = pd.to_datetime(start_date).year
    end_year   = max(pool["date"].max().year if len(pool) > 0 else start_year,
                     fc["date"].max().year   if len(fc)   > 0 else start_year)
    holidays   = build_holiday_set(start_year, end_year + 1)

    all_dates = sorted(set(pool["date"].unique()))
    records   = []

    for d in all_dates:
        dow        = d.weekday()          # 0=Mon … 6=Sun
        is_holiday = d in holidays
        is_peak_day = (dow != 6) and not is_holiday   # Mon–Sat non-holiday

        p_day = pool[pool["date"] == d]
        f_day = fc[fc["date"] == d] if len(fc) > 0 else pd.DataFrame(columns=["hour", "p50"])

        def _avg(df_, hours, col):
            sub = df_[df_["hour"].isin(hours)]
            return float(sub[col].mean()) if len(sub) > 0 else np.nan

        flat_settle     = _avg(p_day, FLAT_HOURS,       "pool_price")
        superpeak_settle = _avg(p_day, SUPERPEAK_HOURS, "pool_price")
        flat_entry      = _avg(f_day, FLAT_HOURS,       "p50")
        superpeak_entry  = _avg(f_day, SUPERPEAK_HOURS, "p50")

        if is_peak_day:
            peak_settle    = _avg(p_day, PEAK_HOURS,       "pool_price")
            offpeak_settle = _avg(p_day, OFFPEAK_HOURS_WD, "pool_price")
            peak_entry     = _avg(f_day, PEAK_HOURS,       "p50")
            offpeak_entry  = _avg(f_day, OFFPEAK_HOURS_WD, "p50")
        else:
            # Sunday / NERC holiday: no Peak contract; Off-Peak = all 24 h
            peak_settle    = np.nan
            peak_entry     = np.nan
            offpeak_settle = flat_settle
            offpeak_entry  = flat_entry

        records.append({
            "date":            d.isoformat(),
            "is_peak_day":     int(is_peak_day),
            "flat_entry":      flat_entry,
            "peak_entry":      peak_entry,
            "offpeak_entry":   offpeak_entry,
            "superpeak_entry": superpeak_entry,
            "flat_settle":     flat_settle,
            "peak_settle":     peak_settle,
            "offpeak_settle":  offpeak_settle,
            "superpeak_settle": superpeak_settle,
        })

    df = pd.DataFrame(records).set_index("date")
    df.index = pd.to_datetime(df.index).date
    logger.info(f"Built contract_prices: {len(df)} dates "
                f"({df.index.min()} → {df.index.max()}), "
                f"peak days={df['is_peak_day'].sum()}")
    return df


def write_to_db(conn: sqlite3.Connection, df: pd.DataFrame) -> None:
    """Write (or replace) the contract_prices table."""
    conn.execute("DROP TABLE IF EXISTS contract_prices")
    conn.execute("""
        CREATE TABLE contract_prices (
            date            TEXT PRIMARY KEY,
            is_peak_day     INTEGER,
            flat_entry      REAL,
            peak_entry      REAL,
            offpeak_entry   REAL,
            superpeak_entry REAL,
            flat_settle     REAL,
            peak_settle     REAL,
            offpeak_settle  REAL,
            superpeak_settle REAL
        )
    """)
    rows = [
        (str(idx),
         int(row["is_peak_day"]),
         row["flat_entry"],      row["peak_entry"],
         row["offpeak_entry"],   row["superpeak_entry"],
         row["flat_settle"],     row["peak_settle"],
         row["offpeak_settle"],  row["superpeak_settle"])
        for idx, row in df.iterrows()
    ]
    conn.executemany(
        "INSERT INTO contract_prices VALUES (?,?,?,?,?,?,?,?,?,?)", rows
    )
    conn.commit()
    logger.info(f"Wrote {len(rows)} rows to contract_prices table")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build contract_prices lookup table")
    parser.add_argument("--db",    default="data/sqlite/cache.db",
                        help="Path to SQLite database (default: data/sqlite/cache.db)")
    parser.add_argument("--start", default="2021-01-01",
                        help="Start date YYYY-MM-DD (default: 2021-01-01)")
    args = parser.parse_args()

    conn = sqlite3.connect(args.db)
    try:
        df = build_contract_prices(conn, start_date=args.start)
        write_to_db(conn, df)
        print(df.head(10).to_string())
        print(f"\nTotal rows: {len(df)}")
    finally:
        conn.close()
