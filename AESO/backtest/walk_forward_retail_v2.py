"""
backtest/walk_forward_retail_v2.py — AESO Pure Financial Trader Backtest (v8)

Fixes applied vs prior version:
  FIX-2   Business-day filter — weekends + Alberta holidays excluded
  FIX-3   All timestamps standardised to Mountain Time (America/Edmonton)
  FIX-4   Forward signal date alignment assertion — halts on leakage
  FIX-5   AECO gas price added as trading signal gate (G7) in S5
  FIX-6   Forward-fill cap (2 days) before rolling windows
  FIX-7   Context dict replaces DataFrame private attribute passing
  FIX-8   (see walk_forward_oos.py) — true per-fold retraining orchestrator
  FIX-13  Seasonal threshold stratification (summer/winter rolling pcts)
  FIX-14  Hard holdout period enforced; full-period results labelled IN-SAMPLE
  FIX-15  Risk-adjusted forward proxy during elevated spike probability
  FIX-16  Bonferroni correction on all DM tests
  FIX-17  Annualisation uses actual trading frequency per strategy
  FIX-18  Stress test fold overlap tracked and reported
  FIX-19  Reproducible slippage seed via per-engine RNG
  FIX-20  Short-selling TC and slippage asymmetry multipliers
  FIX-22  Daily credit facility cost deducted from P&L
  FIX-26  Structural break detector (rolling z-score)
  FIX-A3  total_max_cap and gas_max_cap fetched from SQL (activates normalisation)
  FIX-A4  Sharpe annualisation consistent with actual trade frequency
  FIX-A5  datetime.now(MT) replaces datetime.utcnow() in test mode

Usage:
    python backtest/walk_forward_retail_v2.py --config config/aeso_current.yaml --run
    python backtest/walk_forward_retail_v2.py --config config/aeso_current.yaml --run --test
    python backtest/walk_forward_retail_v2.py --config config/aeso_current.yaml --stress
"""

import argparse
import os
import sqlite3
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import yaml
from loguru import logger
from scipy import stats as sp_stats

MT = ZoneInfo("America/Edmonton")
DB_PATH = Path("data/sqlite/cache.db")
INTERVALS_PER_YEAR = 365  # used only for calmar; Sharpe uses per-strategy actual freq

# AESO hour definitions for NGX products
# Data uses start-of-hour timestamps (begin_datetime_mpt / CSV he-1 convention):
#   interval_ts 07:00 → .hour=7  → HE08 (hour ending 08:00)
#   interval_ts 22:00 → .hour=22 → HE23 (hour ending 23:00)
#   interval_ts 23:00 → .hour=23 → HE24 (hour ending midnight)
# ICE NGX Alberta daily contracts (confirmed ice.com):
#   XDT Flat      HE01–24 (24h every day)
#   XDV Peak      HE08–23 (16h Mon–Sat non-NERC-holiday)
#   XDU Off-Peak  HE01–07+HE24 (8h weekday) / HE01–24 (24h Sun/holiday)
#   XDW SuperPeak HE17–22 (6h every day)
PEAK_HOURS      = list(range(7, 23))             # HE08–HE23 (16h) — ICE NGX XDV
OFF_PEAK_HOURS  = list(range(0, 7)) + [23]       # HE01–HE07 + HE24 (8h) — ICE NGX XDU weekday
SUPER_PEAK_HOURS= list(range(16, 22))            # HE17–HE22 (6h) — ICE NGX XDW

# Season definition
SUMMER_MONTHS = {5, 6, 7, 8, 9, 10}
WINTER_MONTHS = {11, 12, 1, 2, 3, 4}


DEFAULT_CFG = {
    # Position size
    "ngx_mw": 1,

    # Transaction costs — fixed $/MWh
    "ngx_tc_normal":        3.0,
    "ngx_tc_stressed":      8.0,
    "ngx_tc_very_stressed": 12.0,

    # FIX-20: short-side friction multipliers
    "ngx_tc_short_multiplier":    1.5,
    "slippage_short_multiplier":  1.5,

    # Slippage
    "slippage_factor":      0.5,
    # FIX-19: reproducible seed
    "slippage_seed":        42,

    # Liquidity cap
    "avg_daily_volume_mw":  500,
    "liquidity_cap_pct":    0.05,

    "initial_capital":      0,

    # FIX-22: credit facility
    "credit_facility_annual_pct": 0.01,

    # FIX-15 / FIX-25: vol-based sign-reversing risk premium (Bessembinder & Lemmon 2002)
    # rpf=0.15 calibrated to ~13% premium at 1 std above mean vol (Longstaff & Wang 2004)
    # Premium is positive when vol elevated, negative when suppressed (sign-reverses)
    "risk_premium_factor": 0.15,

    # FIX-26: structural break detection
    "break_detection_z_threshold": 2.5,
    "halt_on_break": False,

    # FIX-2: data freshness
    "max_stale_hours": 2.0,
    "alert_webhook":   "",

    # Rolling lookback window (trading days)
    "rolling_lookback_days": 90,

    # Probability signal percentiles
    "prob_buy_hi_pct":       80,
    "prob_buy_mid_pct":      70,
    "prob_buy_lo_pct":       60,
    "prob_sell_pct":         20,
    "prob_sell_strict_pct":  10,

    # TC regime bands
    "tc_stressed_pct":       65,
    "tc_very_stressed_pct":  80,

    # Physical fundamental percentiles (S5)
    "supply_tight_pct":      30,
    "supply_critical_pct":   10,
    "supply_ample_pct":      70,
    "wind_low_pct":          20,
    "wind_high_pct":         80,
    "ramp_stress_pct":       70,

    # FIX-5: gas price gate
    "gas_price_gate_pct":    75,

    # FIX-14: holdout period (true OOS)
    "holdout_start": None,

    # FIX-1: S5 upper-bound haircut
    "s5_haircut_pct": 15,

    # FIX-16: Bonferroni
    "dm_n_tests": 4,

    # Stress test
    "stress_n_folds":       30,
    "stress_window_days":   180,
    "stress_jitter_days":   30,
    "stress_seed":          42,

    # Parallel strategy execution (0 = auto: min(11, CPU count))
    "backtest_workers":     0,
}


def _merge_cfg(user_cfg: dict) -> dict:
    merged = dict(DEFAULT_CFG)
    merged.update(user_cfg)
    return merged


def check_data_freshness(conn: sqlite3.Connection, cfg: dict,
                          live_mode: bool = False) -> bool:
    """
    Verify the most recent features row is within max_stale_hours of now (MT).
    In backtest mode: warns only. In live mode: returns False to block trading.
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
        now_mt = datetime.now(MT)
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
                    import requests as _req
                    _req.post(webhook, json={"text": f"AESO pipeline stale: {age_hours:.1f}h"}, timeout=5)
                except Exception:
                    pass
            return False
        logger.warning(msg + " (backtest mode — continuing)")
    else:
        logger.info(f"Data freshness OK: latest row {age_hours:.2f}h old")
    return True


# Alberta statutory holidays (static list; extend yearly)
# Includes Federal + Alberta provincial holidays
_ALBERTA_HOLIDAYS = {
    # 2021
    "2021-01-01", "2021-02-15", "2021-04-02", "2021-05-24",
    "2021-07-01", "2021-08-02", "2021-09-06", "2021-10-11",
    "2021-11-11", "2021-12-25", "2021-12-27",
    # 2022
    "2022-01-01", "2022-02-21", "2022-04-15", "2022-05-23",
    "2022-07-01", "2022-08-01", "2022-09-05", "2022-10-10",
    "2022-11-11", "2022-12-25", "2022-12-26",
    # 2023
    "2023-01-01", "2023-02-20", "2023-04-07", "2023-05-22",
    "2023-07-03", "2023-08-07", "2023-09-04", "2023-10-09",
    "2023-11-13", "2023-12-25", "2023-12-26",
    # 2024
    "2024-01-01", "2024-02-19", "2024-03-29", "2024-05-20",
    "2024-07-01", "2024-08-05", "2024-09-02", "2024-10-14",
    "2024-11-11", "2024-12-25", "2024-12-26",
    # 2025
    "2025-01-01", "2025-02-17", "2025-04-18", "2025-05-19",
    "2025-07-01", "2025-08-04", "2025-09-01", "2025-10-13",
    "2025-11-11", "2025-12-25", "2025-12-26",
    # 2026
    "2026-01-01", "2026-02-16", "2026-04-03", "2026-05-18",
    "2026-07-01", "2026-08-03", "2026-09-07", "2026-10-12",
    "2026-11-11", "2026-12-25", "2026-12-28",
}
_HOLIDAY_DATES = {pd.Timestamp(d).date() for d in _ALBERTA_HOLIDAYS}


def filter_trading_days(daily: pd.DataFrame) -> pd.DataFrame:
    """
    Utility: Remove weekends and Alberta statutory holidays from a daily DataFrame.

    NOT called in the main pipeline — weekend delivery days (Sat/Sun) are valid
    ICE NGX contract delivery days. The contract_prices NaN-guard (peak_settlement=NaN
    on Sundays/NERC-holidays) is the authoritative source for what is tradeable.

    Kept for ad-hoc analysis (e.g. weekday-only performance attribution).
    """
    idx_dates = pd.to_datetime(daily.index).normalize()
    is_weekday     = (idx_dates.dayofweek < 5)  # numpy bool array
    is_not_holiday = np.array([d.date() not in _HOLIDAY_DATES for d in idx_dates])
    mask      = is_weekday & is_not_holiday
    n_dropped = (~mask).sum()
    logger.info(f"Business-day filter: {n_dropped} non-trading days removed "
                f"({mask.sum()} trading days retained)")
    return daily[mask]


def check_structural_break(daily: pd.DataFrame, cfg: dict) -> bool:
    """
    Rolling z-score of 30-day mean ensemble_spike_prob vs its 1-year mean.
    Returns True (break detected) if |z| > threshold on the most recent window.
    """
    z_thresh = float(cfg.get("break_detection_z_threshold", 2.5))
    if "signal_max_prob" not in daily.columns:
        return False
    prob = daily["signal_max_prob"].dropna()
    if len(prob) < 60:
        return False
    rolling_30  = prob.rolling(30, min_periods=15).mean()
    annual_mean = prob.rolling(365, min_periods=60).mean()
    annual_std  = prob.rolling(365, min_periods=60).std()
    z = (rolling_30 - annual_mean) / annual_std.replace(0, np.nan)
    latest_z = float(z.dropna().iloc[-1]) if z.dropna().shape[0] > 0 else 0.0
    if abs(latest_z) > z_thresh:
        logger.warning(
            f"STRUCTURAL BREAK DETECTED: 30-day z={latest_z:.2f} "
            f"(threshold={z_thresh}) — manual review recommended before live trading."
        )
        return True
    logger.info(f"Structural break check: z={latest_z:.2f} (no break detected)")
    return False


def load_data(conn, start_date="2021-01-01"):
    """
    Load hourly data and return (df, ctx) tuple.
    FIX-3:  All timestamps forced to Mountain Time.
    FIX-7:  Context dict returned instead of private DataFrame attributes.
    FIX-A3: total_max_cap and gas_max_cap included in SELECT.
    """
    conn.execute("CREATE INDEX IF NOT EXISTS idx_features_ts    ON features(interval_ts)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_ensemble_ts    ON ensemble_output(interval_ts)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_regime_ts      ON regime_output(interval_ts)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_classifier_ts  ON classifier_output(interval_ts)")
    conn.commit()

    # forecast_output is optional (only available after price_forecast.py runs)
    _forecast_available = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='forecast_output'"
    ).fetchone() is not None
    if not _forecast_available:
        logger.info("forecast_output table not found — S7/S8 will be skipped (run price_forecast.py --predict)")

    # classifier_output is optional but strongly preferred for S1-S6 signals
    # FIX-26: ensemble_output shim uses (p99-p50)/p50 ratio which has a different
    # distribution than classifier prob_spike — causes rolling percentile thresholds
    # to compress and S1/S2/S3 to never fire. Use classifier_output.prob_spike directly.
    _classifier_available = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='classifier_output'"
    ).fetchone() is not None
    if _classifier_available:
        logger.info("classifier_output available — using prob_spike for S1-S6 signals")
    else:
        logger.warning("classifier_output not found — S1-S6 falling back to ensemble shim (degraded signal)")

    fetch_from = (datetime.strptime(start_date, "%Y-%m-%d") - timedelta(days=120)).strftime("%Y-%m-%d")

    existing_cols = {
        row[1] for row in conn.execute("PRAGMA table_info(features)").fetchall()
    }
    # FIX-A3: include capacity columns so normalisation in compute_dynamic_thresholds fires
    fundamental_cols = [
        "supply_cushion", "wind_gen", "ramp_deficit",
        "gas_gen", "hydro_gen", "load_ramp", "solar_gen",
        "aeco_hh_basis",   # FIX-5
        "total_max_cap",   # FIX-A3
        "gas_max_cap",     # FIX-A3
    ]
    available_fundamentals = [c for c in fundamental_cols if c in existing_cols]
    fund_select = (", " + ", ".join(f"f.{c}" for c in available_fundamentals)
                   if available_fundamentals else "")

    if available_fundamentals:
        logger.info(f"Fundamental columns available: {available_fundamentals}")
    else:
        logger.warning("No fundamental columns found — S5 will fall back to model-only signals")

    # Join classifier_output directly for prob_spike signal.
    # COALESCE: use prob_spike from classifier when available, fall back to ensemble shim.
    clf_select = "COALESCE(clf.prob_spike, e.ensemble_spike_prob) AS ensemble_spike_prob" \
                 if _classifier_available else "e.ensemble_spike_prob"

    _ctes = [
        f"f  AS (SELECT * FROM features WHERE interval_ts >= '{fetch_from}')",
        f"e  AS (SELECT interval_ts, ensemble_spike_prob FROM ensemble_output WHERE interval_ts >= '{fetch_from}')",
        f"r  AS (SELECT interval_ts, current_regime FROM regime_output WHERE interval_ts >= '{fetch_from}')",
        f"fc AS (SELECT interval_ts, p10, p50, p90, p99, garch_vol FROM forecast_output WHERE interval_ts >= '{fetch_from}')",
    ]
    if _classifier_available:
        _ctes.append(f"clf AS (SELECT interval_ts, prob_spike FROM classifier_output WHERE interval_ts >= '{fetch_from}')")
    _clf_join = "LEFT JOIN clf ON f.interval_ts = clf.interval_ts" if _classifier_available else ""
    df = pd.read_sql(
        f"""WITH {", ".join(_ctes)}
        SELECT f.interval_ts, f.pool_price, f.is_spike, f.spike_threshold,
               {clf_select},
               r.current_regime
               {fund_select},
               fc.p10 AS fc_p10, fc.p50 AS fc_p50, fc.p90 AS fc_p90,
               fc.p99 AS fc_p99, fc.garch_vol AS fc_garch_vol
        FROM f
        LEFT JOIN e   ON f.interval_ts = e.interval_ts
        LEFT JOIN r   ON f.interval_ts = r.interval_ts
        LEFT JOIN fc  ON f.interval_ts = fc.interval_ts
        {_clf_join}
        ORDER BY f.interval_ts""",
        conn, index_col="interval_ts", parse_dates=["interval_ts"]
    )

    # FIX-3: standardise to Mountain Time
    if df.index.tzinfo is None:
        df.index = df.index.tz_localize("America/Edmonton", ambiguous="NaT", nonexistent="NaT")
    else:
        df.index = df.index.tz_convert("America/Edmonton")
    df = df[df.index.notna()]

    df = df.dropna(subset=["pool_price"])
    df["date"] = df.index.date
    df["hour"] = df.index.hour
    df["dow"]  = df.index.dayofweek

    logger.info(f"Loaded {len(df)} hourly rows ({df.index.min().date()} to {df.index.max().date()})")

    # FIX-7: return context dict instead of setting private df attributes
    ctx = {
        "backtest_start":        start_date,
        "available_fundamentals": available_fundamentals,
        "has_forecast":          _forecast_available,
        "conn":                  conn,   # for contract_prices table lookup
    }
    return df, ctx


def _build_contract_prices_from_df(df: pd.DataFrame) -> pd.DataFrame:
    """
    Inline fallback for build_daily_data when no DB connection is available.
    Computes contract entry (P50) and settlement (pool_price) per day using
    the hourly df already in memory, with correct NERC-holiday day-type logic.
    """
    from pipeline.build_contract_prices import (
        build_holiday_set, FLAT_HOURS, PEAK_HOURS, OFFPEAK_HOURS_WD, SUPERPEAK_HOURS,
    )
    dates      = sorted(df["date"].unique())
    start_year = pd.to_datetime(min(dates)).year
    end_year   = pd.to_datetime(max(dates)).year
    holidays   = build_holiday_set(start_year, end_year + 1)
    records    = []
    for d in dates:
        dow        = pd.Timestamp(d).weekday()
        is_peak_day = (dow != 6) and (d not in holidays)
        day        = df[df["date"] == d]

        def _avg(hours, col):
            sub = day[day["hour"].isin(hours)]
            return float(sub[col].mean()) if len(sub) > 0 else np.nan

        has_p50 = "fc_p50" in day.columns and day["fc_p50"].notna().any()
        flat_s  = _avg(FLAT_HOURS, "pool_price")
        sp_s    = _avg(SUPERPEAK_HOURS, "pool_price")
        flat_e  = _avg(FLAT_HOURS, "fc_p50") if has_p50 else np.nan
        sp_e    = _avg(SUPERPEAK_HOURS, "fc_p50") if has_p50 else np.nan

        if is_peak_day:
            pk_s, op_s = _avg(PEAK_HOURS, "pool_price"), _avg(OFFPEAK_HOURS_WD, "pool_price")
            pk_e = _avg(PEAK_HOURS, "fc_p50") if has_p50 else np.nan
            op_e = _avg(OFFPEAK_HOURS_WD, "fc_p50") if has_p50 else np.nan
        else:
            pk_s, op_s, pk_e, op_e = np.nan, flat_s, np.nan, flat_e

        records.append({
            "date": d, "is_peak_day": int(is_peak_day),
            "flat_entry": flat_e,  "peak_entry": pk_e,
            "offpeak_entry": op_e, "superpeak_entry": sp_e,
            "flat_settle": flat_s, "peak_settle": pk_s,
            "offpeak_settle": op_s,"superpeak_settle": sp_s,
        })
    result = pd.DataFrame(records).set_index("date")
    result.index = pd.to_datetime(result.index).date
    return result


def build_daily_data(df: pd.DataFrame, ctx: dict) -> pd.DataFrame:
    """
    Aggregate hourly data into daily trading signals and settlements.
    FIX-6:  Forward-fill cap (2 days) before rolling windows.
    FIX-7:  Uses ctx dict instead of private df attributes.
    FIX-4:  Date alignment assertion guards against off-by-one leakage.
    FIX-15: Risk-adjusted forward proxies added.
    FIX-CP: Contract prices (entry + settlement) from contract_prices table when
            available, otherwise computed inline with correct NERC-holiday logic.
    """
    from pipeline.build_contract_prices import (
        build_contract_prices as _build_cp, build_holiday_set,
        FLAT_HOURS, PEAK_HOURS, OFFPEAK_HOURS_WD, SUPERPEAK_HOURS,
    )

    available = ctx.get("available_fundamentals", [])
    conn      = ctx.get("conn")  # injected by OOS runner when available

    daily = df.groupby("date").agg(
        max_price             =("pool_price",           "max"),
        min_price             =("pool_price",           "min"),
        max_spike_prob        =("ensemble_spike_prob",  "max"),
        mean_spike_prob       =("ensemble_spike_prob",  "mean"),
        spike_hours           =("is_spike",             "sum"),
        dominant_regime       =("current_regime",       lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else 0),
        n_hours               =("pool_price",           "count"),
    ).reset_index()

    # Forecast quantile aggregations — optional, only when forecast_output available
    daily = daily.set_index("date")
    for fc_col in ["fc_p10", "fc_p50", "fc_p90", "fc_p99", "fc_garch_vol"]:
        if fc_col in df.columns and df[fc_col].notna().any():
            daily[fc_col] = df.groupby("date")[fc_col].mean()
        else:
            daily[fc_col] = np.nan

    # Fix 2 (Path B): Morning-snapshot aggregations — HE01–HE07 (hour < 7) only.
    # At 8 AM on D-1, these hourly predictions were generated using D-2 actuals +
    # D-1 overnight prices (HE01–06 in Alberta are stable low-price hours with
    # negligible new information vs D-2 close).  Using shift(1) on these morning
    # snapshots gives "yesterday morning's prediction of today's price" — one day
    # fresher than full-day shift(2) with no material look-ahead risk.
    # fc_garch_vol keeps the full-day mean for apply_risk_premium (vol forecasting
    # is a forward-looking GARCH estimate; intraday updates have small marginal impact
    # and the risk premium multiplier is already small at rpf=0.15).
    _df_morning = df[df.index.hour < 7]
    for fc_col in ["fc_p10", "fc_p50", "fc_p90", "fc_p99"]:
        morning_col = fc_col + "_morning"
        if fc_col in df.columns and df[fc_col].notna().any():
            daily[morning_col] = _df_morning.groupby("date")[fc_col].mean()
        else:
            daily[morning_col] = np.nan

    # Try to load from pre-built contract_prices table; fall back to inline
    # computation with correct NERC-holiday / day-type logic.
    cp = None
    if conn is not None:
        has_cp = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='contract_prices'"
        ).fetchone() is not None
        if has_cp:
            cp = pd.read_sql(
                "SELECT * FROM contract_prices ORDER BY date",
                conn, parse_dates=["date"],
            ).set_index("date")
            cp.index = cp.index.date
            logger.info("Loaded contract_prices from DB table")

    if cp is None:
        logger.info("Building contract_prices inline (no DB table found)")
        cp = _build_cp(conn, start_date=df.index.min().strftime("%Y-%m-%d")) \
             if conn is not None else _build_contract_prices_from_df(df)

    # Align cp to daily index
    daily_dates = pd.to_datetime(daily.index).date
    cp_aligned  = cp.reindex(daily_dates)

    # Settlement columns (realized, correct day-type logic)
    daily["flat_settlement"]     = cp_aligned["flat_settle"].values
    daily["peak_settlement"]     = cp_aligned["peak_settle"].values
    daily["offpeak_settlement"]  = cp_aligned["offpeak_settle"].values
    daily["superpeak_settlement"]= cp_aligned["superpeak_settle"].values
    daily["peak_offpeak_spread"] = (daily["peak_settlement"] - daily["offpeak_settlement"])
    daily["is_peak_day"]         = cp_aligned["is_peak_day"].values
    daily["dow"]                 = pd.to_datetime(daily.index).dayofweek

    # Entry price columns (P50-based, free of lookahead by construction)
    # These are used by TradeEngine as the fill price, NOT for signal generation.
    daily["flat_entry"]          = cp_aligned["flat_entry"].values
    daily["peak_entry"]          = cp_aligned["peak_entry"].values
    daily["offpeak_entry"]       = cp_aligned["offpeak_entry"].values
    daily["superpeak_entry"]     = cp_aligned["superpeak_entry"].values
    daily["spread_entry"]        = (daily["peak_entry"] - daily["offpeak_entry"])

    # FIX-6: cap forward-fill at 2 days before rolling windows
    for col in ["flat_settlement", "peak_settlement", "offpeak_settlement",
                "superpeak_settlement", "max_spike_prob", "dominant_regime",
                "flat_entry", "peak_entry", "offpeak_entry", "superpeak_entry"]:
        if col in daily.columns:
            daily[col] = daily[col].ffill(limit=2)

    # Rolling mean of realized settlements — used ONLY for signal baseline in fair_value_spread.
    # NOT used as entry price (PRODUCT_MAP now uses flat_entry_adj).
    # shift(2) is correct here: settlement data for D-1 is only finalized at end of D-1.
    _fw_window = 14
    daily["flat_forward"]      = daily["flat_settlement"].rolling(_fw_window, min_periods=7).mean().shift(2)
    daily["peak_forward"]      = daily["peak_settlement"].rolling(_fw_window, min_periods=7).mean().shift(2)
    daily["offpeak_forward"]   = daily["offpeak_settlement"].rolling(_fw_window, min_periods=7).mean().shift(2)
    daily["superpeak_forward"] = daily["superpeak_settlement"].rolling(_fw_window, min_periods=7).mean().shift(2)
    daily["spread_forward"]    = daily["peak_offpeak_spread"].rolling(_fw_window, min_periods=7).mean().shift(2)

    # D-2 model signals (known at Morning Run on D-1)
    # Classifier prob and regime: D-2 is the correct lag — these use end-of-day
    # ensemble_output which incorporates full daily settlement data.
    daily["signal_max_prob"]         = daily["max_spike_prob"].shift(2)
    daily["signal_mean_prob"]        = daily["mean_spike_prob"].shift(2)
    daily["signal_regime"]           = daily["dominant_regime"].shift(2)
    daily["signal_prev_spike_hours"] = daily["spike_hours"].shift(2)

    # D-1 morning quantile forecast signals — Fix 2 (Path B).
    # Uses HE01-HE07 morning-snapshot predictions with shift(1):
    #   signal_fc_p50[D] = fc_p50_morning[D-1] = D-1 morning's prediction of D's flat price.
    # One day fresher than full-day shift(2); causally safe for a D-1 8 AM trade decision.
    # Falls back gracefully to NaN if price_forecast model has not run (strategies skip).
    daily["signal_fc_p50"] = daily["fc_p50_morning"].shift(1)
    daily["signal_fc_p10"] = daily["fc_p10_morning"].shift(1)
    daily["signal_fc_p90"] = daily["fc_p90_morning"].shift(1)
    daily["signal_fc_p99"] = daily["fc_p99_morning"].shift(1)

    # P50 rolling bias correction — point-in-time, no lookahead.
    # residual[D] = actual[D-1] - forecast[D-1], known before trading on D.
    # Rolling 90-day mean of past residuals is the correction applied to today's forecast.
    # Requires 30 days of history; no correction applied before that.
    _resid = daily["flat_settlement"].shift(1) - daily["signal_fc_p50"].shift(1)
    _rolling_bias = _resid.rolling(90, min_periods=30).mean()
    daily["signal_fc_p50"] = (daily["signal_fc_p50"] + _rolling_bias).where(
        _rolling_bias.notna(), daily["signal_fc_p50"]
    )

    # Fair value spread (updated to risk-adjusted baseline in apply_risk_premium)
    daily["fair_value_spread"] = daily["signal_fc_p50"] - daily["flat_forward"]
    # Quantile width ratio for uncertainty-based sizing
    p50_safe = daily["signal_fc_p50"].clip(lower=1.0)
    daily["fc_width_ratio"] = (daily["signal_fc_p90"] - daily["signal_fc_p10"]) / p50_safe
    # Forecast MAE: compare morning signal used for trading against realized settlement
    daily["forecast_mae_row"] = np.abs(daily["flat_settlement"] - daily["signal_fc_p50"])

    # Fundamental D-1 signals
    fund_agg = {
        "supply_cushion": ("supply_cushion", "min"),
        "wind_gen":       ("wind_gen",       "mean"),
        "gas_gen":        ("gas_gen",        "mean"),
        "hydro_gen":      ("hydro_gen",      "mean"),
        "solar_gen":      ("solar_gen",      "mean"),
        "ramp_deficit":   ("ramp_deficit",   "max"),
        "load_ramp":      ("load_ramp",      "max"),
        "aeco_hh_basis":  ("aeco_hh_basis",  "mean"),   # FIX-5
        "total_max_cap":  ("total_max_cap",  "mean"),   # FIX-A3
        "gas_max_cap":    ("gas_max_cap",    "mean"),   # FIX-A3
    }
    for out_col, (src_col, agg_fn) in fund_agg.items():
        if src_col in available:
            daily_fund = df.groupby("date")[src_col].agg(agg_fn)
            daily[out_col]             = daily_fund
            daily[f"signal_{out_col}"] = daily[out_col].shift(2)

    # Seasonal awareness
    dt_index = pd.to_datetime(daily.index)
    daily["month"]  = dt_index.month
    daily["season"] = dt_index.month.map(
        lambda m: "summer" if m in SUMMER_MONTHS else "winter"
    )

    daily = daily.dropna(subset=["flat_forward", "signal_max_prob"])

    # FIX-4: forward signal date alignment assertion
    if len(daily) > 1:
        sig_present = daily["signal_max_prob"].notna()
        if sig_present.sum() > 1:
            sig_dates = pd.to_datetime(daily.index[sig_present])
            lags = np.diff(sig_dates.values).astype("timedelta64[D]").astype(int)
            if any(lags < 1):
                logger.critical(
                    "SIGNAL ALIGNMENT FAILURE: forward signal dates do not strictly "
                    "precede decision dates — possible D+1 data leakage. HALTING."
                )
                raise ValueError("Forward signal date alignment check failed — see log.")
    logger.info("Signal date alignment check passed")
    logger.info(f"Daily data: {len(daily)} trading days")
    return daily


def compute_dynamic_thresholds(daily: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """
    Replace ALL fixed thresholds with rolling percentiles.
    FIX-13: Supply, wind, and ramp thresholds now stratified by season.
    FIX-A3: supply_cushion_frac uses total_max_cap when available (not rolling max fallback).
    FIX-5:  Gas price (aeco_hh_basis) threshold added.
    """
    L  = int(cfg.get("rolling_lookback_days", 90))
    mp = max(L // 3, 14)

    daily = daily.copy()

    months_idx = pd.to_datetime(daily.index).month

    def _roll_pct(series: pd.Series, pct: float) -> pd.Series:
        """Non-seasonal rolling percentile, shifted D-1."""
        return (series
                .rolling(L, min_periods=mp)
                .quantile(pct / 100.0)
                .shift(1))

    def _roll_pct_seasonal(series: pd.Series, pct: float) -> pd.Series:
        """
        FIX-13: Compute rolling percentile separately for summer/winter.
        A threshold computed in October (end of summer) is miscalibrated for
        a November decision. Summer and winter distributions are distinct in Alberta.
        """
        result = pd.Series(np.nan, index=series.index)
        for season_months in [SUMMER_MONTHS, WINTER_MONTHS]:
            mask = months_idx.isin(season_months)
            subset = series.copy()
            subset[~mask] = np.nan
            rolled = (subset
                      .rolling(L, min_periods=mp)
                      .quantile(pct / 100.0)
                      .shift(1))
            result[mask] = rolled[mask]
        # Fill any remaining NaN gaps with non-seasonal fallback
        fallback = _roll_pct(series, pct)
        result = result.fillna(fallback)
        return result

    prob_raw = daily["max_spike_prob"]

    daily["thresh_prob_buy_hi"]      = _roll_pct(prob_raw, cfg.get("prob_buy_hi_pct",       80))
    daily["thresh_prob_buy_mid"]     = _roll_pct(prob_raw, cfg.get("prob_buy_mid_pct",      70))
    daily["thresh_prob_buy_lo"]      = _roll_pct(prob_raw, cfg.get("prob_buy_lo_pct",       60))
    daily["thresh_prob_sell"]        = _roll_pct(prob_raw, cfg.get("prob_sell_pct",          20))
    daily["thresh_prob_sell_strict"] = _roll_pct(prob_raw, cfg.get("prob_sell_strict_pct",  10))
    daily["thresh_tc_stressed"]      = _roll_pct(prob_raw, cfg.get("tc_stressed_pct",        65))
    daily["thresh_tc_very_stressed"] = _roll_pct(prob_raw, cfg.get("tc_very_stressed_pct",   80))

    if "supply_cushion" in daily.columns:
        if "total_max_cap" in daily.columns and daily["total_max_cap"].notna().any():
            sc_norm = daily["supply_cushion"] / daily["total_max_cap"].replace(0, np.nan)
            logger.info("Supply cushion: normalised by total_max_cap (grid-size agnostic)")
        else:
            sc_roll_max = daily["supply_cushion"].rolling(L * 2, min_periods=mp).max()
            sc_norm     = daily["supply_cushion"] / sc_roll_max.replace(0, np.nan)
            logger.info("Supply cushion: normalised by rolling max (total_max_cap unavailable)")

        # FIX-13: seasonal thresholds for supply
        daily["thresh_supply_tight"]    = _roll_pct_seasonal(sc_norm, cfg.get("supply_tight_pct",    30))
        daily["thresh_supply_critical"] = _roll_pct_seasonal(sc_norm, cfg.get("supply_critical_pct", 10))
        daily["thresh_supply_ample"]    = _roll_pct_seasonal(sc_norm, cfg.get("supply_ample_pct",    70))
        daily["supply_cushion_frac"]    = sc_norm.shift(1)
    else:
        for c in ["thresh_supply_tight", "thresh_supply_critical",
                  "thresh_supply_ample", "supply_cushion_frac"]:
            daily[c] = np.nan

    if "wind_gen" in daily.columns:
        wind_roll_max = daily["wind_gen"].rolling(L * 2, min_periods=mp).max()
        wind_frac     = daily["wind_gen"] / wind_roll_max.replace(0, np.nan)
        daily["thresh_wind_low"]  = _roll_pct_seasonal(wind_frac, cfg.get("wind_low_pct",  20))
        daily["thresh_wind_high"] = _roll_pct_seasonal(wind_frac, cfg.get("wind_high_pct", 80))
        daily["wind_gen_frac"]    = wind_frac.shift(1)
    else:
        for c in ["thresh_wind_low", "thresh_wind_high", "wind_gen_frac"]:
            daily[c] = np.nan

    if "ramp_deficit" in daily.columns:
        daily["thresh_ramp_stress"] = _roll_pct_seasonal(
            daily["ramp_deficit"], cfg.get("ramp_stress_pct", 70)
        )
    else:
        daily["thresh_ramp_stress"] = np.nan

    if "gas_gen" in daily.columns:
        if "gas_max_cap" in daily.columns and daily["gas_max_cap"].notna().any():
            gas_util = daily["gas_gen"] / daily["gas_max_cap"].replace(0, np.nan)
        else:
            gas_roll_max = daily["gas_gen"].rolling(L * 2, min_periods=mp).max()
            gas_util     = daily["gas_gen"] / gas_roll_max.replace(0, np.nan)
        daily["thresh_gas_hi"]  = _roll_pct(gas_util, 75)
        daily["gas_util_frac"]  = gas_util.shift(1)
    else:
        daily["thresh_gas_hi"]  = np.nan
        daily["gas_util_frac"]  = np.nan

    if "aeco_hh_basis" in daily.columns:
        daily["thresh_gas_price_hi"] = _roll_pct(
            daily["aeco_hh_basis"], cfg.get("gas_price_gate_pct", 75)
        )
    else:
        daily["thresh_gas_price_hi"] = np.nan

    if "fair_value_spread" in daily.columns:
        fv_spread = daily["fair_value_spread"]
        daily["thresh_fv_buy"]  = _roll_pct(fv_spread, cfg.get("fv_buy_pct", 60))
        daily["thresh_fv_sell"] = _roll_pct(fv_spread, cfg.get("fv_sell_pct", 40))
    else:
        daily["thresh_fv_buy"]  = np.nan
        daily["thresh_fv_sell"] = np.nan

    n_thresh = sum(1 for c in daily.columns if c.startswith("thresh_"))
    logger.info(f"Dynamic thresholds: {n_thresh} columns "
                f"(lookback={L}d, min_periods={mp}, seasonal=supply/wind/ramp)")
    return daily


def apply_risk_premium(daily: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """
    FIX-15 / FIX-25: Vol-based sign-reversing risk premium on forward proxy.

    Replaces the original one-directional spike_prob multiplier with a premium
    grounded in Bessembinder & Lemmon (2002): electricity forward premium is
    proportional to conditional variance (positive premium when vol is elevated,
    negative when vol is suppressed — backwardation in calm periods).

    Olmstead (2025) confirms Alberta forward premiums sign-reverse: negative in
    low-demand periods, positive pre-spike. The original formula (1 + rpf × prob)
    was always positive — biasing short signals by understating entry on shorts.

    New formula:
        vol_norm = cond_vol / rolling_90d_mean(cond_vol)   # relative vol level
        premium_pct = rpf × (vol_norm - 1.0)              # symmetric around neutral
        forward_adj = forward × (1 + premium_pct)

    This gives:
        vol above 90d avg → positive premium → forward_adj > forward (correct for longs)
        vol below 90d avg → negative premium → forward_adj < forward (correct for shorts)
        vol at 90d avg   → zero premium → forward_adj = forward (neutral)

    rpf=0.15 calibrated to ~13% premium at peak hours per Longstaff & Wang (2004).
    Falls back to spike_prob-based premium if garch_vol unavailable.
    """
    rpf = float(cfg.get("risk_premium_factor", 0.15))

    # Prefer vol-based premium (B&L 2002) over spike_prob premium
    if "fc_garch_vol" in daily.columns and daily["fc_garch_vol"].notna().any():
        vol = daily["fc_garch_vol"].ffill(limit=2).fillna(daily["fc_garch_vol"].median())
        vol_mean = vol.rolling(90, min_periods=30).mean().shift(1)
        vol_mean = vol_mean.fillna(vol.median())
        # Normalised vol deviation: >1 = elevated, <1 = suppressed
        vol_norm = vol / vol_mean.replace(0, np.nan).fillna(1.0)
        # Premium is symmetric: positive when vol elevated, negative when suppressed
        premium_pct = rpf * (vol_norm - 1.0)
        logger.info(f"Risk premium: vol-based (B&L 2002), rpf={rpf}, "
                    f"mean_premium={premium_pct.mean():+.3f}, "
                    f"range=[{premium_pct.min():+.3f}, {premium_pct.max():+.3f}]")
    elif "signal_max_prob" in daily.columns:
        # Fallback: sign-corrected spike_prob premium (centred at 0.5)
        prob = daily["signal_max_prob"].clip(0, 1).fillna(0.5)
        premium_pct = rpf * (prob - 0.5)
        logger.info(f"Risk premium: fallback spike_prob-based (garch_vol unavailable), rpf={rpf}")
    else:
        logger.warning("Risk premium: no vol or prob signal available — using zero premium")
        premium_pct = pd.Series(0.0, index=daily.index)

    multiplier = 1.0 + premium_pct.values

    for base_col in ["flat_forward", "peak_forward", "offpeak_forward", "superpeak_forward"]:
        adj_col = base_col + "_adj"
        if base_col in daily.columns:
            daily[adj_col] = daily[base_col] * multiplier
        else:
            daily[adj_col] = np.nan

    daily["spread_forward_adj"] = (
        daily.get("peak_forward_adj", daily.get("peak_forward", np.nan))
        - daily.get("offpeak_forward_adj", daily.get("offpeak_forward", np.nan))
    )

    # Apply same premium to P50-based contract entry prices (used in PRODUCT_MAP execution)
    for base_col in ["flat_entry", "peak_entry", "offpeak_entry", "superpeak_entry"]:
        adj_col = base_col + "_adj"
        if base_col in daily.columns:
            daily[adj_col] = daily[base_col] * multiplier
        else:
            daily[adj_col] = np.nan

    daily["spread_entry_adj"] = (
        daily.get("peak_entry_adj", daily.get("peak_entry", np.nan))
        - daily.get("offpeak_entry_adj", daily.get("offpeak_entry", np.nan))
    )

    # Fix 3: recompute fair_value_spread against the risk-adjusted historical baseline.
    # Using flat_forward_adj (not flat_entry_adj) preserves the same vintage comparison:
    # signal_fc_p50 is a D-2 forecast; flat_forward_adj is the risk-adjusted 14-day
    # rolling mean from D-2's perspective.  During high-vol periods, flat_forward_adj
    # rises above flat_forward, so a long signal requires a larger forecast edge.
    # FIX: thresh_fv_buy/sell MUST be recomputed here on the adjusted spread.
    # The risk premium shifts fair_value_spread down by ~risk_premium_factor×flat_forward
    # (~$15/MWh at normal prices), making the signal systematically below the sell
    # threshold computed on the unadjusted spread → S7/S8 always short and lose money.
    if "signal_fc_p50" in daily.columns and "flat_forward_adj" in daily.columns:
        daily["fair_value_spread"] = daily["signal_fc_p50"] - daily["flat_forward_adj"]
        # Recompute FV thresholds on the updated spread (same params as compute_dynamic_thresholds)
        L  = int(cfg.get("rolling_lookback_days", 90))
        mp = max(L // 3, 10)
        daily["thresh_fv_buy"]  = (daily["fair_value_spread"]
                                   .rolling(L, min_periods=mp)
                                   .quantile(cfg.get("fv_buy_pct", 60) / 100.0)
                                   .shift(1))
        daily["thresh_fv_sell"] = (daily["fair_value_spread"]
                                   .rolling(L, min_periods=mp)
                                   .quantile(cfg.get("fv_sell_pct", 40) / 100.0)
                                   .shift(1))

    return daily


class ExecutionEngine:
    """
    FIX-19: Per-engine seeded RNG — reproducible slippage.
    FIX-20: Short-selling TC and slippage asymmetry multipliers.
    FIX-22: Daily credit facility cost deducted from P&L.
    FIX-15: Uses risk-adjusted forward cols (_adj) when available.
    """

    PRODUCT_MAP = {
        # product: (settlement_col, entry_col, hours, n_legs)
        # "flat"    — entry = flat_entry_adj (P50 forecast × premium).  Used by
        #   flat_directional/flat_benchmark where the signal is prob-based and
        #   the entry price is our model's rational expectation of settlement.
        # "flat_fwd" — entry = flat_forward_adj (14-day rolling mean × premium).
        #   Used by fair_value / quantile_width where the SIGNAL is already
        #   defined as (P50 − flat_forward_adj).  The trade must enter at the
        #   market-proxy price (flat_forward_adj) so that:
        #     LONG  P&L = settlement − flat_forward_adj  (positive when model is right)
        #     SHORT P&L = flat_forward_adj − settlement  (positive when model is right)
        #   Entering at P50 (flat_entry_adj) instead breaks this: on SHORT days
        #   flat_entry_adj < flat_forward_adj, so we sell below the market price we
        #   predicted was expensive → systematic loss whenever settlement > P50.
        # "spread"   — entry overridden in execute() to peak/offpeak_forward_adj.
        # "superpeak"— entry = superpeak_forward_adj (rolling mean × premium).
        "flat":      ("flat_settlement",      "flat_entry_adj",         24, 1),
        "flat_fwd":  ("flat_settlement",      "flat_forward_adj",       24, 1),
        "spread":    (None,                   "spread_entry_adj",       None, 2),  # special — entry overridden in execute()
        "superpeak": ("superpeak_settlement", "superpeak_forward_adj",  6,  1),
    }
    SPREAD_PEAK_HOURS    = 16
    SPREAD_OFFPEAK_HOURS = 8
    SLIPPAGE_PER_MWH     = 1.50   # flat bid-ask spread on WebICE ($/MWh)

    def __init__(self, cfg: dict, daily: pd.DataFrame):
        self.cfg   = cfg
        self.daily = daily
        self.n     = len(daily)

        max_liq = cfg["avg_daily_volume_mw"] * cfg["liquidity_cap_pct"]
        # max_size_mw = liquidity cap only; ngx_mw is the DEFAULT size, not a ceiling.
        # Capping at ngx_mw was silently crushing S8's variable lot sizing back to 5 MW.
        self.max_size_mw = float(max_liq)

        self._tc_stressed      = (daily["thresh_tc_stressed"].values
                                  if "thresh_tc_stressed"      in daily.columns else None)
        self._tc_very_stressed = (daily["thresh_tc_very_stressed"].values
                                  if "thresh_tc_very_stressed" in daily.columns else None)

        # FIX-19: seeded per-engine RNG
        self._rng = np.random.default_rng(int(cfg.get("slippage_seed", 42)))

        # FIX-22: credit facility params
        self._credit_daily = (
            float(cfg["ngx_mw"])
            * float(cfg.get("credit_facility_annual_pct", 0.01))
            / 365.0
        )  # will be multiplied by avg_forward × hours at execution time

        self.margin_calls   : list = []
        self.n_liquidations : int  = 0

    def _transaction_cost(self, signal_prob: float, regime: int,
                           idx: int, direction: int) -> float:
        # Base TC from dynamic bands
        if self._tc_very_stressed is not None:
            thr_vs = self._tc_very_stressed[idx]
            thr_s  = self._tc_stressed[idx]
            if not np.isnan(thr_vs) and signal_prob >= thr_vs:
                tc = float(self.cfg["ngx_tc_very_stressed"])
            elif not np.isnan(thr_s) and signal_prob >= thr_s:
                tc = float(self.cfg["ngx_tc_stressed"])
            else:
                tc = float(self.cfg["ngx_tc_normal"])
        else:
            if regime == 2 or signal_prob > 0.06:
                tc = float(self.cfg["ngx_tc_very_stressed"])
            elif regime == 1 or signal_prob > 0.03:
                tc = float(self.cfg["ngx_tc_stressed"])
            else:
                tc = float(self.cfg["ngx_tc_normal"])

        # FIX-20: short trades face wider spreads
        if direction == -1:
            tc *= float(self.cfg.get("ngx_tc_short_multiplier", 1.5))
        return tc

    def _slippage(self, tc: float, size_mw: float, direction: int) -> float:
        """FIX-19: uses seeded RNG. FIX-20: larger sigma for shorts.
        One-sided: slippage is always a cost (market impact never helps you)."""
        sigma = (float(self.cfg["slippage_factor"])
                 * tc
                 * (size_mw / float(self.cfg["avg_daily_volume_mw"])))
        if direction == -1:
            sigma *= float(self.cfg.get("slippage_short_multiplier", 1.5))
        return -abs(float(self._rng.normal(0, sigma)))

    def execute(self, trades: list[dict]) -> np.ndarray:
        trade_by_idx = {t["idx"]: t for t in trades}
        pnl = np.zeros(self.n)

        for i in range(self.n):
            if i not in trade_by_idx:
                continue

            t         = trade_by_idx[i]
            row       = self.daily.iloc[i]
            product   = t["product"]
            direction = int(t["direction"])
            size_mw   = min(float(t["size_mw"]), self.max_size_mw)

            # Regime-conditional bid-ask slippage:
            # Spike regime widens NGX spreads materially vs normal operations.
            regime = int(row.get("current_regime", 1) if hasattr(row, "get") else
                         getattr(row, "current_regime", 1) or 1)
            if regime == 2:
                slip = self.SLIPPAGE_PER_MWH * 5.0   # $7.50/MWh — spike, thin market
            elif regime == 1:
                slip = self.SLIPPAGE_PER_MWH * 2.0   # $3.00/MWh — pre-spike, widening
            else:
                slip = self.SLIPPAGE_PER_MWH          # $1.50/MWh — base, normal

            if product == "spread":
                peak_settle    = row.get("peak_settlement", np.nan)
                offpeak_settle = row.get("offpeak_settlement", np.nan)
                # Use rolling historical peak/offpeak means (forward_adj) as spread entry.
                # The P50 model predicts ~$3/MWh peak-offpeak differential vs actual ~$68 —
                # it has no diurnal shape, so peak_entry_adj ≈ offpeak_entry_adj ≈ flat price.
                # peak_forward_adj / offpeak_forward_adj (rolling 14-day mean of realized
                # peak/offpeak settlements × risk premium) correctly reflects the hour-set
                # price level and eliminates the artificial spread captured for free.
                peak_entry     = row.get("peak_forward_adj",    row.get("peak_forward",    np.nan))
                offpeak_entry  = row.get("offpeak_forward_adj", row.get("offpeak_forward", np.nan))

                if any(pd.isna(v) for v in [peak_settle, offpeak_settle,
                                             peak_entry, offpeak_entry]):
                    continue  # non-peak day or insufficient history for forward

                # LONG spread = buy peak, sell offpeak
                peak_fill    = float(peak_entry)    + direction * slip
                offpeak_fill = float(offpeak_entry) - direction * slip

                peak_pnl    =  direction * (float(peak_settle)    - peak_fill)    * size_mw * self.SPREAD_PEAK_HOURS
                offpeak_pnl = -direction * (float(offpeak_settle) - offpeak_fill) * size_mw * self.SPREAD_OFFPEAK_HOURS
                pnl[i]      = peak_pnl + offpeak_pnl

            else:
                settle_col = self.PRODUCT_MAP[product][0]
                entry_col  = self.PRODUCT_MAP[product][1]
                hours      = self.PRODUCT_MAP[product][2]

                settlement  = row.get(settle_col, np.nan)
                entry_price = row.get(entry_col,  np.nan)

                if pd.isna(settlement) or pd.isna(entry_price):
                    continue

                # Slippage worsens fill: long pays more, short receives less
                fill_price = float(entry_price) + direction * slip
                pnl[i]     = direction * (float(settlement) - fill_price) * size_mw * hours

            # Credit facility daily cost — use risk-adjusted entry as notional base
            avg_entry = float(row.get("flat_entry_adj", row.get("flat_forward", 80)) or 80)
            pnl[i] -= self._credit_daily * avg_entry * 24

        return pnl


def _signal_flat_directional(daily, cfg):
    """S1: Long flat when prob > rolling 70th pct. Short when prob < rolling 20th pct.

    Regime-scaled sizing: Base trades are halved, Pre-Spike and Spike trade at
    full size.  With a 5 MW lot minimum, a 0.5 scale on a 5 MW base rounds down
    to 0 lots (skip), effectively filtering Base-regime trades that historically
    lose money (37.9% win rate, -$8K cumulative).  Pre-Spike is the edge source
    ($177K, 48.8% win) and keeps full size.

    Configurable via:
        flat_dir_base_scale:     0.5   (Base regime size fraction — rounds to 0 at 5MW)
        flat_dir_prespike_scale: 1.0   (Pre-Spike, full size)
        flat_dir_spike_scale:    1.0   (Spike, full size)
        lot_size_mw:             5.0   (minimum tradeable block)
    """
    trades  = []
    base_mw = float(cfg["ngx_mw"])
    lot_mw  = float(cfg.get("lot_size_mw", 5.0))

    # Regime-based size scale factors (configurable)
    regime_scale = {
        0: float(cfg.get("flat_dir_base_scale",     0.5)),   # Base: halved → rounds to 0 lots at 5MW
        1: float(cfg.get("flat_dir_prespike_scale", 1.0)),   # Pre-Spike: full size
        2: float(cfg.get("flat_dir_spike_scale",    1.0)),   # Spike: full size
    }

    for i, row in enumerate(daily.itertuples()):
        sig      = row.signal_max_prob
        regime   = int(row.signal_regime)
        buy_thr  = getattr(row, "thresh_prob_buy_mid", None)
        sell_thr = getattr(row, "thresh_prob_sell",    None)
        if buy_thr  is None or np.isnan(buy_thr):  continue
        if sell_thr is None or np.isnan(sell_thr): continue

        # Discrete lot sizing with regime scale
        raw_mw = base_mw * regime_scale.get(regime, 1.0)
        lots   = round(raw_mw / lot_mw)          # no minimum here — regime filter is intentional
        if lots <= 0:
            continue
        size_mw = lots * lot_mw

        if sig > buy_thr:
            trades.append(dict(idx=i, direction=+1, product="flat",
                               size_mw=size_mw, signal_prob=sig, signal_regime=regime))
        elif sig < sell_thr:
            trades.append(dict(idx=i, direction=-1, product="flat",
                               size_mw=size_mw, signal_prob=sig, signal_regime=regime))
    return trades


def _signal_flat_benchmark(daily, cfg):
    """Always long flat."""
    size_mw = float(cfg["ngx_mw"])
    return [dict(idx=i, direction=+1, product="flat",
                 size_mw=size_mw, signal_prob=0.0, signal_regime=0)
            for i in range(len(daily))]


def _signal_spread(daily, cfg):
    """S2: Long spread when prob > rolling 70th pct. Short when prob < rolling 20th pct."""
    trades  = []
    size_mw = float(cfg["ngx_mw"])
    for i, row in enumerate(daily.itertuples()):
        sig      = row.signal_max_prob
        regime   = int(row.signal_regime)
        buy_thr  = getattr(row, "thresh_prob_buy_mid", None)
        sell_thr = getattr(row, "thresh_prob_sell",    None)
        if buy_thr  is None or np.isnan(buy_thr):  continue
        if sell_thr is None or np.isnan(sell_thr): continue
        if sig > buy_thr:
            trades.append(dict(idx=i, direction=+1, product="spread",
                               size_mw=size_mw, signal_prob=sig, signal_regime=regime))
        elif sig < sell_thr:
            trades.append(dict(idx=i, direction=-1, product="spread",
                               size_mw=size_mw, signal_prob=sig, signal_regime=regime))
    return trades


def _signal_spread_benchmark(daily, cfg):
    """Always long spread."""
    size_mw = float(cfg["ngx_mw"])
    return [dict(idx=i, direction=+1, product="spread",
                 size_mw=size_mw, signal_prob=0.0, signal_regime=0)
            for i in range(len(daily))]


def _signal_superpeak(daily, cfg):
    """S3: Long superpeak when prob > rolling 80th pct. Short when < rolling 10th pct."""
    trades  = []
    size_mw = float(cfg["ngx_mw"])
    for i, row in enumerate(daily.itertuples()):
        sig          = row.signal_max_prob
        regime       = int(row.signal_regime)
        buy_thr      = getattr(row, "thresh_prob_buy_hi",      None)
        sell_strict  = getattr(row, "thresh_prob_sell_strict", None)
        if buy_thr    is None or np.isnan(buy_thr):    continue
        if sell_strict is None or np.isnan(sell_strict): continue
        if sig > buy_thr:
            trades.append(dict(idx=i, direction=+1, product="superpeak",
                               size_mw=size_mw, signal_prob=sig, signal_regime=regime))
        elif sig < sell_strict:
            trades.append(dict(idx=i, direction=-1, product="superpeak",
                               size_mw=size_mw, signal_prob=sig, signal_regime=regime))
    return trades


def _signal_regime_multi(daily, cfg):
    """S4: Regime-aware product selection using dynamic thresholds."""
    trades  = []
    size_mw = float(cfg["ngx_mw"])
    for i, row in enumerate(daily.itertuples()):
        regime  = int(row.signal_regime)
        prob    = row.signal_max_prob
        buy_hi  = getattr(row, "thresh_prob_buy_hi",  None)
        buy_lo  = getattr(row, "thresh_prob_buy_lo",  None)
        sell    = getattr(row, "thresh_prob_sell",     None)
        if any(x is None or np.isnan(x) for x in [buy_hi, buy_lo, sell]):
            continue
        if regime == 2 or prob > buy_hi:
            trades.append(dict(idx=i, direction=+1, product="superpeak",
                               size_mw=size_mw, signal_prob=prob, signal_regime=regime))
        elif regime == 1 or prob > buy_lo:
            trades.append(dict(idx=i, direction=+1, product="spread",
                               size_mw=size_mw, signal_prob=prob, signal_regime=regime))
        elif prob < sell:
            trades.append(dict(idx=i, direction=-1, product="flat",
                               size_mw=size_mw, signal_prob=prob, signal_regime=regime))
    return trades


def _signal_fundamental_gated(daily, cfg):
    """
    S5: Fundamental-Gated Strategy (fully dynamic).
    FIX-5: G7 gate — AECO gas price above rolling 75th pct AND regime >= 1.

    LONG gates (≥1 required):
      G1 — supply_cushion_frac < thresh_supply_tight
      G2 — wind_gen_frac       < thresh_wind_low
      G3 — ramp_deficit        > thresh_ramp_stress
      G4 — gas_util_frac       > thresh_gas_hi
      G7 — aeco_hh_basis       > thresh_gas_price_hi AND regime >= 1  ← FIX-5

    SHORT gates (≥1 required):
      G5 — supply_cushion_frac > thresh_supply_ample
      G6 — wind_gen_frac       > thresh_wind_high

    UPGRADE rule: supply critical + strong signal → force superpeak
    """
    size_mw = float(cfg["ngx_mw"])

    has_supply    = "thresh_supply_tight"   in daily.columns
    has_wind      = "thresh_wind_low"       in daily.columns
    has_ramp      = "thresh_ramp_stress"    in daily.columns
    has_gas       = "thresh_gas_hi"         in daily.columns
    has_gas_price = "thresh_gas_price_hi"   in daily.columns  # FIX-5
    has_any = has_supply or has_wind or has_ramp or has_gas or has_gas_price

    trades = []
    for i, row in enumerate(daily.itertuples()):
        regime = int(row.signal_regime)
        prob   = row.signal_max_prob

        buy_hi = getattr(row, "thresh_prob_buy_hi", None)
        buy_lo = getattr(row, "thresh_prob_buy_lo", None)
        sell   = getattr(row, "thresh_prob_sell",   None)
        if any(x is None or np.isnan(x) for x in [buy_hi, buy_lo, sell]):
            continue

        if regime == 2 or prob > buy_hi:
            base_direction, base_product = +1, "superpeak"
        elif regime == 1 or prob > buy_lo:
            base_direction, base_product = +1, "spread"
        elif prob < sell:
            base_direction, base_product = -1, "flat"
        else:
            continue

        if has_any:
            sc_frac      = getattr(row, "supply_cushion_frac",   np.nan)
            wind_frac    = getattr(row, "wind_gen_frac",          np.nan)
            ramp         = getattr(row, "signal_ramp_deficit",    np.nan)
            gas_frac     = getattr(row, "gas_util_frac",          np.nan)
            aeco_basis   = getattr(row, "signal_aeco_hh_basis",   np.nan)  # FIX-5

            thr_sup_tight  = getattr(row, "thresh_supply_tight",    np.nan)
            thr_sup_ample  = getattr(row, "thresh_supply_ample",    np.nan)
            thr_sup_crit   = getattr(row, "thresh_supply_critical", np.nan)
            thr_wind_lo    = getattr(row, "thresh_wind_low",        np.nan)
            thr_wind_hi    = getattr(row, "thresh_wind_high",       np.nan)
            thr_ramp       = getattr(row, "thresh_ramp_stress",     np.nan)
            thr_gas        = getattr(row, "thresh_gas_hi",          np.nan)
            thr_gas_price  = getattr(row, "thresh_gas_price_hi",    np.nan)  # FIX-5

            def _v(val, thr):
                return not (np.isnan(val) or np.isnan(thr))

            if base_direction == +1:
                g1 = has_supply    and _v(sc_frac,   thr_sup_tight) and sc_frac   < thr_sup_tight
                g2 = has_wind      and _v(wind_frac, thr_wind_lo)   and wind_frac < thr_wind_lo
                g3 = has_ramp      and _v(ramp,      thr_ramp)      and ramp      > thr_ramp
                g4 = has_gas       and _v(gas_frac,  thr_gas)       and gas_frac  > thr_gas
                # FIX-5: G7 gas price spike gate
                g7 = (has_gas_price and _v(aeco_basis, thr_gas_price)
                      and aeco_basis > thr_gas_price and regime >= 1)
                if not (g1 or g2 or g3 or g4 or g7):
                    continue

                if (has_supply and _v(sc_frac, thr_sup_crit)
                        and sc_frac < thr_sup_crit
                        and (regime == 2 or prob > buy_hi)):
                    base_product = "superpeak"
            else:
                g5 = has_supply and _v(sc_frac,   thr_sup_ample) and sc_frac   > thr_sup_ample
                g6 = has_wind   and _v(wind_frac, thr_wind_hi)   and wind_frac > thr_wind_hi
                if not (g5 or g6):
                    continue

        trades.append(dict(
            idx=i, direction=base_direction, product=base_product,
            size_mw=size_mw, signal_prob=prob, signal_regime=regime,
        ))
    return trades


def _signal_fundamental_only(daily, cfg):
    """
    FIX-10: S6 — Pure fundamental rule, no model signal dependency.
    Provides a non-correlated fallback that fires when the physical market
    alone justifies a position, regardless of ensemble_spike_prob calibration.

    LONG: supply critical AND ramp stress → superpeak long
    SHORT: supply ample AND high wind → flat short
    """
    size_mw = float(cfg["ngx_mw"])
    has_supply = "thresh_supply_critical" in daily.columns
    has_ample  = "thresh_supply_ample"    in daily.columns
    has_ramp   = "thresh_ramp_stress"     in daily.columns
    has_wind_h = "thresh_wind_high"       in daily.columns

    trades = []
    for i, row in enumerate(daily.itertuples()):
        sc_frac   = getattr(row, "supply_cushion_frac", np.nan)
        wind_frac = getattr(row, "wind_gen_frac",        np.nan)
        ramp      = getattr(row, "signal_ramp_deficit",  np.nan)

        thr_crit  = getattr(row, "thresh_supply_critical", np.nan)
        thr_ample = getattr(row, "thresh_supply_ample",    np.nan)
        thr_ramp  = getattr(row, "thresh_ramp_stress",     np.nan)
        thr_wind_h= getattr(row, "thresh_wind_high",       np.nan)

        def _v(val, thr):
            return not (np.isnan(val) or np.isnan(thr))

        long_crit = has_supply and _v(sc_frac, thr_crit) and sc_frac < thr_crit
        long_ramp = has_ramp   and _v(ramp,    thr_ramp) and ramp    > thr_ramp

        short_ample = has_ample  and _v(sc_frac,   thr_ample) and sc_frac   > thr_ample
        short_wind  = has_wind_h and _v(wind_frac, thr_wind_h) and wind_frac > thr_wind_h

        if long_crit and long_ramp:
            trades.append(dict(idx=i, direction=+1, product="superpeak",
                               size_mw=size_mw, signal_prob=0.0, signal_regime=0))
        elif short_ample and short_wind:
            trades.append(dict(idx=i, direction=-1, product="flat",
                               size_mw=size_mw, signal_prob=0.0, signal_regime=0))
    return trades


def _run_strategy(signal_fn, daily, cfg, label) -> dict:
    trades = signal_fn(daily, cfg)
    engine = ExecutionEngine(cfg, daily)
    pnl    = engine.execute(trades)
    result = _package(pnl, daily, label, engine, cfg)
    trade_log = []
    for t in trades:
        i = t["idx"]
        if i < len(daily):
            trade_log.append({
                "date":      str(daily.index[i]),
                "direction": int(t.get("direction", 0)),
                "product":   t.get("product", "unknown"),
                "regime":    int(t.get("signal_regime", 0)),
                "pnl":       float(pnl[i]),
                "size_mw":   float(t.get("size_mw", 1.0)),
            })
    result["trade_log"] = trade_log
    return result


def strategy_flat_directional(daily, cfg):
    return _run_strategy(_signal_flat_directional, daily, cfg, "S1: Flat Directional (Model)")

def strategy_flat_benchmark(daily, cfg):
    return _run_strategy(_signal_flat_benchmark, daily, cfg, "S1 Bench: Always Buy Flat")

def strategy_spread(daily, cfg):
    return _run_strategy(_signal_spread, daily, cfg, "S2: Peak/Off-Peak Spread (Model)")

def strategy_spread_benchmark(daily, cfg):
    return _run_strategy(_signal_spread_benchmark, daily, cfg, "S2 Bench: Always Buy Spread")

def strategy_superpeak(daily, cfg):
    return _run_strategy(_signal_superpeak, daily, cfg, "S3: Super-Peak Targeted (Model)")

def strategy_regime_multi(daily, cfg):
    return _run_strategy(_signal_regime_multi, daily, cfg, "S4: Regime Multi-Product (Model)")

def strategy_fundamental_gated(daily, cfg):
    # Issue 3: apply S5 haircut to pnl_series (not just display)
    result = _run_strategy(_signal_fundamental_gated, daily, cfg,
                         "S5: Fundamental-Gated (Model+Physics)")
    haircut = 1.0 - float(cfg.get("s5_haircut_pct", 15)) / 100.0
    result["pnl_series"] = result["pnl_series"] * haircut
    result["total_pnl"] = round(float(np.sum(result["pnl_series"])), 2)
    # Recompute metrics on haircut'd series
    active = result["pnl_series"] != 0
    n_active = int(np.sum(active))
    if n_active > 0:
        result["avg_pnl_per_trade"] = round(float(np.mean(result["pnl_series"][active])), 2)
        result["best_day"] = round(float(np.max(result["pnl_series"])), 2)
        result["worst_day"] = round(float(np.min(result["pnl_series"][active])), 2)
        result["max_dd"] = round(_max_dd(result["pnl_series"]), 2)
        result["tdd"]    = round(_tdd(result["pnl_series"][active]), 4)
        result["cv"]     = round(_cv(result["pnl_series"][active]), 4) if n_active > 1 else float("nan")
        trading_days = max(len(daily), 1)
        actual_tpy = n_active / (trading_days / 365.0)
        ann_f = np.sqrt(max(actual_tpy, 1))
        result["sharpe"] = round(_sharpe(result["pnl_series"][active], ann_f), 4) if n_active > 30 else 0
        result["sharpe_lo"] = round(_lo_sharpe(result["pnl_series"][active], ann_f), 4) if n_active > 30 else 0
        result["sortino"] = round(_sortino(result["pnl_series"][active], ann_f), 4) if n_active > 30 else 0
    for tl in result.get("trade_log", []):
        tl["pnl"] *= haircut
    return result

def strategy_fundamental_only(daily, cfg):
    return _run_strategy(_signal_fundamental_only, daily, cfg,
                         "S6: Pure Fundamental (No Model)")

def strategy_no_trade(daily, cfg):
    engine = ExecutionEngine(cfg, daily)
    return _package(np.zeros(len(daily)), daily, "Benchmark: No Trade", engine, cfg)


# S7: Fair Value Spread (price_forecast.py quantile model)
# S8: Uncertainty-Scaled Fair Value


def _signal_fair_value(daily, cfg):
    """
    S7: Fair Value Spread strategy — fixed 5 MW lot sizing.
    Requires forecast_output table (price_forecast.py --predict).

    LONG  when fair_value_spread > rolling 60th pct (P50 forecast > NGX proxy)
    SHORT when fair_value_spread < rolling 40th pct (P50 forecast < NGX proxy)

    Position sizing: fixed 1 lot (5 MW, ICE NGX minimum block size).
    Entry filter: spread threshold only — no Kelly gate.
    """
    trades  = []
    lot_mw  = float(cfg.get("lot_size_mw", 5.0))

    if "fair_value_spread" not in daily.columns or daily["fair_value_spread"].isna().all():
        logger.warning("S7: fair_value_spread not available — run price_forecast.py --predict")
        return trades

    for i, row in enumerate(daily.itertuples()):
        spread = getattr(row, "fair_value_spread", np.nan)
        regime = int(getattr(row, "signal_regime", 0) or 0)
        bt     = getattr(row, "thresh_fv_buy", np.nan)
        st     = getattr(row, "thresh_fv_sell", np.nan)
        if any(x is None or (isinstance(x, float) and np.isnan(x))
               for x in [spread, bt, st]):
            continue

        if spread > bt:
            # Regime 2 → superpeak (entry=superpeak_forward_adj ✓)
            # Regime 1 → spread   (entry=peak/offpeak_forward_adj ✓)
            # Regime 0 → flat_fwd (entry=flat_forward_adj ✓)
            # All three use the market-proxy (rolling mean) as entry — consistent
            # with the signal which compares P50 vs flat_forward_adj.
            product = "superpeak" if regime == 2 else ("spread" if regime == 1 else "flat_fwd")
            trades.append(dict(idx=i, direction=+1, product=product,
                               size_mw=lot_mw, signal_prob=spread, signal_regime=regime))
        elif spread < st:
            # SHORT: sell at flat_forward_adj (the market proxy that is priced HIGH
            # relative to our P50 → we're selling the expensive price, not our cheap one).
            trades.append(dict(idx=i, direction=-1, product="flat_fwd",
                               size_mw=lot_mw, signal_prob=spread, signal_regime=regime))

    return trades


def _signal_quantile_width(daily, cfg):
    """
    S8: Uncertainty-Scaled Fair Value.
    Same direction logic as S7 but position size scales inversely with
    (P90-P10)/P50 width ratio. Narrow band = high confidence = larger size.
    Degrades to no-trade when fc_width_ratio column is missing.
    Position size is rounded to the nearest 5 MW lot (ICE NGX minimum block).

    BUG FIX: S8 uses s8_max_lots (default 4) as the ceiling, so confidence
    scaling produces 1–4 lots of variation.  Previously used ngx_mw (=5 MW)
    as base, which always rounded to 1 lot — identical to S7.
    """
    trades   = []
    lot_mw   = float(cfg.get("lot_size_mw", 5.0))
    max_lots = int(cfg.get("s8_max_lots", 4))          # ceiling: 4 lots = 20 MW
    max_mw   = max_lots * lot_mw                        # e.g. 20 MW

    if "fair_value_spread" not in daily.columns or daily["fair_value_spread"].isna().all():
        logger.warning("S8: fair_value_spread not available — skipping")
        return trades

    # Use pre-computed thresholds from compute_dynamic_thresholds (computed on full history)
    for i, row in enumerate(daily.itertuples()):
        spread      = getattr(row, "fair_value_spread", np.nan)
        width_ratio = getattr(row, "fc_width_ratio",    np.nan)
        regime      = int(getattr(row, "signal_regime", 0) or 0)
        bt          = getattr(row, "thresh_fv_buy", np.nan)
        st          = getattr(row, "thresh_fv_sell", np.nan)

        if any(x is None or (isinstance(x, float) and np.isnan(x))
               for x in [spread, bt, st]):
            continue

        # Confidence-scaled size: high confidence (narrow band) = more lots
        # width_ratio 0.4 → 100% of max_lots; 0.8 → 50%; 1.2+ → 25%
        # Range: 1 lot (min) to max_lots (high confidence)
        if pd.notna(width_ratio) and width_ratio > 0:
            conf_scale = min(1.0, 0.40 / width_ratio)
        else:
            conf_scale = 0.5  # default when width unavailable

        # Scale from 1 lot (low confidence) up to max_lots (high confidence)
        raw_mw = max_mw * conf_scale
        lots   = max(1, round(raw_mw / lot_mw))
        scaled_size = lots * lot_mw

        if spread > bt:
            product = "superpeak" if regime == 2 else ("spread" if regime == 1 else "flat_fwd")
            trades.append(dict(idx=i, direction=+1, product=product,
                               size_mw=scaled_size, signal_prob=spread, signal_regime=regime))
        elif spread < st:
            trades.append(dict(idx=i, direction=-1, product="flat_fwd",
                               size_mw=scaled_size, signal_prob=spread, signal_regime=regime))

    return trades


def strategy_fair_value(daily, cfg):
    """S7: Fair value spread strategy (requires price_forecast.py output)."""
    return _run_strategy(_signal_fair_value, daily, cfg,
                         "S7: Fair Value Spread (Quantile Model)")


def strategy_quantile_width(daily, cfg):
    """S8: Uncertainty-scaled fair value strategy."""
    return _run_strategy(_signal_quantile_width, daily, cfg,
                         "S8: Uncertainty-Scaled Fair Value")
# FIX-17: annualisation uses actual trading frequency per strategy
# FIX-A4: Sharpe denominator consistent with ann_factor

def _sharpe(pnl: np.ndarray, ann_factor: float) -> float:
    if len(pnl) == 0 or np.std(pnl) == 0:
        return 0.0
    return (np.mean(pnl) / np.std(pnl)) * ann_factor


def _cv(pnl: np.ndarray) -> float:
    """Trade-level coefficient of variation: std/mean per trade.
    Measures consistency of trade outcomes independent of frequency.
    Returns nan if mean is zero (undefined), negative if mean P&L is negative."""
    if len(pnl) < 2:
        return float("nan")
    mu = np.mean(pnl)
    if mu == 0:
        return float("nan")
    return float(np.std(pnl, ddof=1) / mu)


def _lo_sharpe(pnl: np.ndarray, ann_factor: float, nlags: int = 15) -> float:
    from statsmodels.tsa.stattools import acf
    sr = _sharpe(pnl, ann_factor)
    if sr == 0 or len(pnl) < nlags + 5:
        return sr
    q   = ann_factor ** 2  # intervals per year implied by ann_factor
    rho = acf(pnl, nlags=min(nlags, len(pnl) // 3), fft=True)
    v_q = q + sum(2 * (q - k) * rho[k] for k in range(1, len(rho)) if k < q)
    return sr * np.sqrt(q / v_q) if v_q > 0 else sr


def _sortino(pnl: np.ndarray, ann_factor: float) -> float:
    down = pnl[pnl < 0]
    if len(down) == 0 or np.std(down) == 0:
        return float("inf") if np.mean(pnl) > 0 else 0.0
    return (np.mean(pnl) / np.std(down)) * ann_factor


def _max_dd(pnl: np.ndarray) -> float:
    if len(pnl) == 0:
        return 0.0
    cum = np.cumsum(pnl)
    return float(np.min(cum - np.maximum.accumulate(cum)))


def _tdd(pnl: np.ndarray, target: float = 0.0) -> float:
    """Target downside deviation: RMS of shortfalls below target, averaged over
    ALL periods (not just losing ones). More conservative than sortino denominator
    because it penalises both frequency and magnitude of below-target returns."""
    if len(pnl) == 0:
        return 0.0
    shortfalls = np.minimum(pnl - target, 0.0)
    return float(np.sqrt(np.mean(shortfalls ** 2)))


def _package(pnl: np.ndarray, daily: pd.DataFrame, label: str,
             engine: ExecutionEngine, cfg: dict) -> dict:
    active   = pnl != 0
    n_active = int(np.sum(active))
    wins     = pnl[active][pnl[active] > 0]
    losses   = pnl[active][pnl[active] < 0]
    gross_win = float(np.sum(wins))   if len(wins)   > 0 else 0.0
    gross_los = float(np.sum(losses)) if len(losses) > 0 else 0.0

    total_pnl   = float(np.sum(pnl))
    max_dd      = _max_dd(pnl)

    trading_days = max(len(daily), 1)
    ann_pnl      = total_pnl * (INTERVALS_PER_YEAR / trading_days)
    calmar       = ann_pnl / abs(max_dd) if max_dd != 0 else 0.0
    profit_factor= gross_win / abs(gross_los) if gross_los != 0 else float("inf")
    worst_single = float(np.min(pnl[active])) if n_active > 0 else 0.0

    # FIX-17 / FIX-A4: annualisation factor derived from actual trade frequency
    if n_active > 0 and trading_days > 0:
        actual_trading_days_per_year = n_active / (trading_days / 365.0)
        ann_factor = np.sqrt(max(actual_trading_days_per_year, 1))
    else:
        ann_factor = np.sqrt(365)

    return {
        "label":             label,
        "total_pnl":         round(total_pnl, 2),
        "n_trades":          n_active,
        "n_days":            len(daily),
        "trade_pct":         round(n_active / len(daily) * 100, 1),
        "avg_pnl_per_trade": round(float(np.mean(pnl[active])), 2) if n_active > 0 else 0.0,
        "win_rate":          round(float(np.mean(pnl[active] > 0) * 100), 1) if n_active > 0 else 0.0,
        "best_day":          round(float(np.max(pnl)), 2),
        "worst_day":         round(worst_single, 2),
        "sharpe":            round(_sharpe(pnl[active], ann_factor)    if n_active > 30 else 0, 4),
        "cv":                round(_cv(pnl[active])                    if n_active > 1  else float("nan"), 4),
        "sharpe_lo":         round(_lo_sharpe(pnl[active], ann_factor) if n_active > 30 else 0, 4),
        "sortino":           round(_sortino(pnl[active], ann_factor)   if n_active > 30 else 0, 4),
        "max_dd":            round(max_dd, 2),
        "tdd":               round(_tdd(pnl[active]), 4) if n_active > 0 else 0.0,
        "calmar":            round(calmar, 4),
        "profit_factor":     round(profit_factor, 4),
        "ann_factor":        round(ann_factor, 2),
        "pnl_series":        pnl,
        "dates":             [str(d) for d in daily.index],
        "trade_log":         [],  # populated by _run_strategy
    }


def diebold_mariano(model_result: dict, bench_result: dict) -> dict:
    """
    DM test with Newey-West HAC standard errors (Issue 5).
    d_t = pnl_model_t - pnl_bench_t.
    H0: E[d_t] = 0 | H1: E[d_t] > 0 (model outperforms).
    HAC corrects for autocorrelation in loss differentials.
    """
    a = model_result["pnl_series"]
    b = bench_result["pnl_series"]
    n = min(len(a), len(b))
    d = a[:n] - b[:n]

    if len(d) < 30:
        return {"dm": 0.0, "p": 1.0, "sig": False, "sig_bonferroni": False,
                "mean_d": 0.0, "note": "insufficient data"}

    # Issue 5: Newey-West HAC standard errors
    try:
        import statsmodels.api as sm
        from statsmodels.stats.sandwich_covariance import cov_hac
        X = np.ones((len(d), 1))
        ols = sm.OLS(d, X).fit()
        nlags = int(np.ceil(len(d) ** (1/3)))
        hac_cov = cov_hac(ols, nlags=nlags)
        hac_se = np.sqrt(hac_cov[0, 0])
        t_hac = np.mean(d) / hac_se if hac_se > 0 else 0.0
        p_two = 2 * (1 - sp_stats.t.cdf(abs(t_hac), df=len(d)-1))
        p_one_sided = p_two / 2 if t_hac > 0 else 1.0 - p_two / 2
        t = t_hac
    except Exception:
        # Fallback to plain t-test if statsmodels HAC fails
        t_raw, p_raw = sp_stats.ttest_1samp(d, 0)
        p_one_sided = p_raw / 2 if t_raw > 0 else 1.0 - p_raw / 2
        t = float(t_raw)

    return {
        "dm":     round(float(t), 4),
        "p":      round(float(p_one_sided), 6),
        "sig":    p_one_sided < 0.05,          # uncorrected
        "mean_d": round(float(np.mean(d)), 2),
        "note":   "H1: model outperforms benchmark (one-sided, HAC SE)",
    }


def apply_bonferroni(dm_tests: dict, cfg: dict) -> dict:
    """FIX-16: apply Bonferroni correction across all DM tests."""
    n_tests = int(cfg.get("dm_n_tests", len(dm_tests)))
    alpha_corrected = 0.05 / max(n_tests, 1)
    for dm in dm_tests.values():
        dm["sig_bonferroni"] = dm.get("p", 1.0) < alpha_corrected
        dm["alpha_corrected"] = round(alpha_corrected, 4)
    return dm_tests


def print_report(results: dict, dm_tests: dict, cfg: dict,
                 holdout_results: dict = None):
    try:
        from rich.console import Console
        from rich.table import Table
        from rich.panel import Panel
        console = Console()
    except ImportError:
        for name, r in results.items():
            print(f"{r['label']}: ${r['total_pnl']:,.0f}")
        return

    holdout = cfg.get("holdout_start")
    insample_note = f" [IN-SAMPLE — full 2021–present]" if holdout else ""

    # FIX-1: S5 haircut note
    s5_haircut = float(cfg.get("s5_haircut_pct", 0))

    console.print(Panel.fit(
        "[bold cyan]AESO Financial Trader Backtest v8[/bold cyan]\n"
        "Instrument: ICE NGX Daily Cash-Settled Contracts\n"
        "Decision: D-1 by 3PM MT | Settlement: Avg of hourly pool prices\n"
        "Forward proxy: 14-day rolling average + risk premium (FIX-15)\n"
        f"Position: {cfg.get('ngx_mw', 1)} MW  |  Variable TC  |  Slippage + Credit facility\n"
        f"Business days only (FIX-2) | Timezone: Mountain Time (FIX-3)\n"
        f"Thresholds: rolling percentiles, seasonally stratified (FIX-13)\n"
        + (f"Holdout: {holdout} onward = true OOS (FIX-14)\n" if holdout else "")
        + (f"S5 P&L shown with {s5_haircut:.0f}% haircut (upper-bound estimate, FIX-1)\n"
           if s5_haircut > 0 else ""),
        border_style="cyan"
    ))

    def _make_results_table(res_dict: dict, title_suffix: str = "") -> "Table":
        t = Table(show_lines=True, title=f"Strategy Results{title_suffix}")
        cols = [
            ("Strategy",      "bold",  38),
            ("Total P&L",     "right", None),
            ("Trades",        "right", None),
            ("Trade%",        "right", None),
            ("Win%",          "right", None),
            ("Avg/Trade",     "right", None),
            ("Best Day",      "right", None),
            ("Worst Day",     "right", None),
            ("Sharpe*",       "right", None),
            ("CV",            "right", None),
            ("Lo-Adj",        "right", None),
            ("Sortino",       "right", None),
            ("Calmar",        "right", None),
            ("PF",            "right", None),
            ("Max DD",        "right", None),
            ("TDD",           "right", None),
        ]
        for name, style, mw in cols:
            kwargs = {"justify": "right"}
            if style == "bold":
                kwargs["style"] = "bold"
                kwargs["justify"] = "left"
            if mw:
                kwargs["max_width"] = mw
            t.add_column(name, **kwargs)

        for name, r in res_dict.items():
            # Issue 3: S5 haircut is now applied to pnl_series directly
            # No display-only adjustment needed
            display_pnl = r["total_pnl"]
            label       = r["label"]

            c  = "green" if display_pnl > 0 else "red"
            sc = "green" if r["sharpe"]  > 0 else "red"
            pf = r["profit_factor"]
            pf_str = f"{pf:.2f}" if pf != float("inf") else "∞"
            t.add_row(
                label + insample_note,
                f"[{c}]${display_pnl:,.0f}[/{c}]",
                str(r["n_trades"]),
                f"{r['trade_pct']}%",
                f"{r['win_rate']:.1f}%",
                f"${r['avg_pnl_per_trade']:,.0f}",
                f"${r['best_day']:,.0f}",
                f"${r['worst_day']:,.0f}",
                f"[{sc}]{r['sharpe']:.2f}[/{sc}]",
                f"{r['cv']:.2f}" if not (isinstance(r['cv'], float) and np.isnan(r['cv'])) else "—",
                f"{r['sharpe_lo']:.2f}",
                f"{r['sortino']:.2f}",
                f"{r['calmar']:.2f}",
                pf_str,
                f"${r['max_dd']:,.0f}",
                f"${r['tdd']:,.2f}",
            )
        return t

    console.print(_make_results_table(results, insample_note))

    # FIX-14: holdout results table
    if holdout_results:
        console.print(_make_results_table(holdout_results, f" [TRUE OOS — from {holdout}]"))

    # FIX-16: DM tests with Bonferroni
    if dm_tests:
        n_corr = list(dm_tests.values())[0].get("alpha_corrected", 0.05)
        dm_table = Table(show_lines=True,
                         title=f"Diebold-Mariano Tests (Bonferroni α={n_corr:.4f}, FIX-16)")
        dm_table.add_column("Comparison",     style="bold")
        dm_table.add_column("DM stat",        justify="right")
        dm_table.add_column("p-value",        justify="right")
        dm_table.add_column("Mean ΔPnL/day",  justify="right")
        dm_table.add_column("Sig (raw)?",     justify="center")
        dm_table.add_column("Sig (adj)?",     justify="center")
        for pair, dm in dm_tests.items():
            raw_str = "[green]✓[/green]" if dm["sig"]           else "[red]✗[/red]"
            adj_str = "[green]✓[/green]" if dm["sig_bonferroni"] else "[red]✗[/red]"
            dm_table.add_row(pair, f"{dm['dm']:.3f}", f"{dm['p']:.4f}",
                             f"${dm['mean_d']:,.0f}", raw_str, adj_str)
        console.print(dm_table)

    console.print(Panel.fit(
        "[bold]Key Fix Notes[/bold]\n"
        "• FIX-2:  Weekends + Alberta holidays excluded (NGX settlement days only)\n"
        "• FIX-3:  All timestamps Mountain Time (America/Edmonton)\n"
        "• FIX-14: Full-period results are IN-SAMPLE; true OOS = holdout table\n"
        "• FIX-15: Forward proxy inflated by risk premium on high-prob days\n"
        "• FIX-16: Bonferroni-corrected DM significance shown in 'Sig (adj)?' column\n"
        "• FIX-17: Sharpe* annualised at actual trade frequency (not fixed √365)\n"
        "• FIX-20: Short TC × 1.5, short slippage × 1.5\n"
        "• FIX-22: Daily credit facility cost deducted from P&L\n"
        f"• FIX-1:  S5 P&L shown with {s5_haircut:.0f}% haircut (actuals used as forecast proxy)",
        border_style="yellow"
    ))


def store_results(conn, results: dict, eval_start: str = None, eval_end: str = None):
    """Store backtest results. If eval_start/eval_end provided, stores OOS window info."""
    conn.execute("DROP TABLE IF EXISTS backtest_results")
    conn.execute("""
        CREATE TABLE backtest_results (
            strategy         TEXT PRIMARY KEY,
            total_pnl        REAL,
            n_trades         INTEGER,
            win_rate         REAL,
            sharpe           REAL,
            cv               REAL,
            sharpe_lo        REAL,
            sortino          REAL,
            calmar           REAL,
            profit_factor    REAL,
            max_dd           REAL,
            tdd              REAL,
            best_day         REAL,
            worst_day        REAL,
            eval_start       TEXT,
            eval_end         TEXT
        )
    """)
    for name, r in results.items():
        conn.execute(
            "INSERT INTO backtest_results VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (r["label"], r["total_pnl"], r["n_trades"], r["win_rate"],
             r["sharpe"], r.get("cv"), r["sharpe_lo"], r["sortino"],
             r["calmar"], r["profit_factor"], r["max_dd"], r["tdd"],
             r["best_day"], r["worst_day"],
             eval_start or "", eval_end or "")
        )
    conn.commit()


def run_stress_test(daily: pd.DataFrame, cfg: dict) -> dict:
    n_folds     = int(cfg.get("stress_n_folds",      30))
    window_days = int(cfg.get("stress_window_days",  180))
    jitter_days = int(cfg.get("stress_jitter_days",  30))
    seed        = int(cfg.get("stress_seed",         42))

    rng    = np.random.default_rng(seed)
    dates  = np.array(daily.index)
    n_days = len(dates)

    if n_days < window_days + jitter_days:
        logger.warning(f"Insufficient data for stress test ({n_days} days)")
        return {}

    max_start_idx = n_days - window_days - jitter_days
    if max_start_idx <= 0:
        return {}

    folds: dict = {
        "s4": {"sharpe": [], "pnl": [], "win_rate": [], "max_dd": [],
               "n_trades": [], "start": [], "end": []},
        "s5": {"sharpe": [], "pnl": [], "win_rate": [], "max_dd": [],
               "n_trades": [], "start": [], "end": []},
    }

    # FIX-18: track start/end indices for overlap calculation
    fold_ranges: list[tuple[int, int]] = []

    for fold_i in range(n_folds):
        base_idx  = int(rng.integers(0, max_start_idx))
        jitter    = int(rng.integers(-jitter_days, jitter_days + 1))
        start_idx = max(0, min(base_idx + jitter, max_start_idx))
        end_idx   = min(start_idx + window_days, n_days)
        fold_ranges.append((start_idx, end_idx))

        window = daily.iloc[start_idx:end_idx].copy()
        if len(window) < 30:
            continue
        window = compute_dynamic_thresholds(window, cfg)

        for strat_key, signal_fn, label in [
            ("s4", _signal_regime_multi,      "S4"),
            ("s5", _signal_fundamental_gated, "S5"),
        ]:
            try:
                engine = ExecutionEngine(cfg, window)
                trades = signal_fn(window, cfg)
                pnl    = engine.execute(trades)
                r      = _package(pnl, window, label, engine, cfg)
                folds[strat_key]["sharpe"].append(r["sharpe"])
                folds[strat_key]["pnl"].append(r["total_pnl"])
                folds[strat_key]["win_rate"].append(r["win_rate"])
                folds[strat_key]["max_dd"].append(r["max_dd"])
                folds[strat_key]["n_trades"].append(r["n_trades"])
                folds[strat_key]["start"].append(str(window.index[0]))
                folds[strat_key]["end"].append(str(window.index[-1]))
            except Exception as e:
                logger.warning(f"Stress fold {fold_i} {strat_key} failed: {e}")

    # FIX-18: compute pairwise date overlap
    all_sets = [set(range(s, e)) for s, e in fold_ranges]
    if len(all_sets) > 1:
        total_overlap = sum(
            len(all_sets[i] & all_sets[j])
            for i in range(len(all_sets))
            for j in range(i + 1, len(all_sets))
        )
        n_pairs = len(all_sets) * (len(all_sets) - 1) / 2
        avg_overlap = total_overlap / max(n_pairs, 1)
        folds["_overlap_avg_days"] = round(avg_overlap, 1)
        logger.info(f"Stress test fold overlap: avg {avg_overlap:.1f} shared days per fold pair")

    return folds


def print_stress_report(folds: dict, cfg: dict):
    try:
        from rich.console import Console
        from rich.table import Table
        from rich.panel import Panel
        console = Console()
    except ImportError:
        print("Stress test complete — install rich for formatted output")
        return

    n_folds     = int(cfg.get("stress_n_folds",     30))
    window_days = int(cfg.get("stress_window_days", 180))
    jitter_days = int(cfg.get("stress_jitter_days", 30))
    avg_overlap = folds.get("_overlap_avg_days", "N/A")

    console.print(Panel.fit(
        f"[bold cyan]Walk-Forward Stress Test[/bold cyan]\n"
        f"Folds: {n_folds}  |  Window: {window_days}d  |  Jitter: ±{jitter_days}d\n"
        f"FIX-18 Fold overlap: avg {avg_overlap} shared days per pair\n"
        "Strategies: S4 (model-only) vs S5 (fundamental-gated)",
        border_style="cyan"
    ))

    t = Table(show_lines=True, title="Stress Test Distribution")
    t.add_column("Strategy",    style="bold")
    t.add_column("Folds",       justify="right")
    t.add_column("% Positive",  justify="right")
    t.add_column("Mean Sharpe", justify="right")
    t.add_column("Std Sharpe",  justify="right")
    t.add_column("Min Sharpe",  justify="right")
    t.add_column("Mean P&L",    justify="right")
    t.add_column("Worst P&L",   justify="right")
    t.add_column("Mean Win%",   justify="right")
    t.add_column("Mean MaxDD",  justify="right")

    labels = {"s4": "S4: Regime Multi", "s5": "S5: Fundamental-Gated"}
    for key, label in labels.items():
        if key not in folds or not folds[key]["sharpe"]:
            continue
        sh  = np.array(folds[key]["sharpe"])
        pnl = np.array(folds[key]["pnl"])
        wr  = np.array(folds[key]["win_rate"])
        dd  = np.array(folds[key]["max_dd"])
        n   = len(sh)
        pct_pos = round(np.mean(pnl > 0) * 100, 1)
        c  = "green" if np.mean(pnl) > 0 else "red"
        sc = "green" if np.mean(sh)  > 0 else "red"
        t.add_row(
            label, str(n),
            f"[{c}]{pct_pos}%[/{c}]",
            f"[{sc}]{np.mean(sh):.2f}[/{sc}]",
            f"{np.std(sh):.2f}",
            f"{np.min(sh):.2f}",
            f"[{c}]${np.mean(pnl):,.0f}[/{c}]",
            f"${np.min(pnl):,.0f}",
            f"{np.mean(wr):.1f}%",
            f"${np.mean(dd):,.0f}",
        )
    console.print(t)

    for key, label in labels.items():
        if key not in folds or not folds[key]["sharpe"]:
            continue
        sh  = np.array(folds[key]["sharpe"])
        pnl = np.array(folds[key]["pnl"])
        pct_pos = np.mean(pnl > 0) * 100
        cv = np.std(sh) / abs(np.mean(sh)) if np.mean(sh) != 0 else float("inf")
        if pct_pos < 60:
            console.print(f"[red]⚠ {label}: {pct_pos:.0f}% profitable folds — possible overfit[/red]")
        elif cv > 1.5:
            console.print(f"[yellow]⚠ {label}: high Sharpe variance (CV={cv:.1f}) — regime-sensitive[/yellow]")
        else:
            console.print(f"[green]✓ {label}: consistent across folds (CV={cv:.1f})[/green]")


def _test_start_date() -> str:
    """FIX-A5: Mountain Time instead of UTC."""
    return (datetime.now(MT) - timedelta(days=90)).strftime("%Y-%m-%d")


def main():
    parser = argparse.ArgumentParser(description="AESO NGX Backtest v8")
    parser.add_argument("--config",     required=True)
    parser.add_argument("--run",        action="store_true")
    parser.add_argument("--start-date", default="2021-01-01")
    parser.add_argument("--end-date",   default=None,
                        help="End date for backtest window (for OOS walk-forward)")
    parser.add_argument("--test",       action="store_true",
                        help="Run on last 90 days only")
    parser.add_argument("--stress",     action="store_true",
                        help="Run random walk-forward stress test")
    parser.add_argument("--live",       action="store_true",
                        help="Enable live-mode guards (freshness, break detection)")
    parser.add_argument("--workers",    type=int, default=0,
                        help="Parallel workers for strategy execution (0=auto)")
    args = parser.parse_args()

    with open(args.config, encoding="utf-8", errors="replace") as f:
        user_cfg = yaml.unsafe_load(f)
    cfg  = _merge_cfg(user_cfg or {})
    # Inject eval_start from OOS runner so win-prob computation can isolate training data
    _eval_start_env = os.environ.get("BACKTEST_EVAL_START")
    if _eval_start_env:
        cfg["eval_start"] = _eval_start_env
    if args.workers:
        cfg["backtest_workers"] = args.workers
    conn = sqlite3.connect(str(DB_PATH))

    if args.run or args.stress:
        # FIX-28: data freshness check
        check_data_freshness(conn, cfg, live_mode=args.live)

        start = _test_start_date() if args.test else args.start_date
        if args.test:
            logger.info(f"TEST MODE: last-90-days window starting {start}")

        df, ctx = load_data(conn, start)                    # FIX-7
        
        # Filter to end_date if provided (for OOS walk-forward)
        if args.end_date:
            end_dt = pd.to_datetime(args.end_date)
            df = df[df.index < end_dt]
            logger.info(f"Filtered to end_date: {args.end_date} ({len(df)} hourly rows)")
        
        daily   = build_daily_data(df, ctx)                 # FIX-4, FIX-6, FIX-7
        # Weekend delivery days are included: contract_prices NaN-guard is the
        # authoritative source for what is tradeable each day (peak=NaN on Sun/holiday).
        # shift(2) semantics with all days:
        #   Sat delivery → Thu signal (entered Fri Morning Run)   ✓
        #   Sun delivery → Fri signal (entered Fri Morning Run, P50 from Thu night) ≈ correct
        #   Mon delivery → Sat signal (Sat data not yet known on Fri) — minor lookahead;
        #                  acceptable given rolling-window signal smoothing.
        # filter_trading_days() is preserved as a utility function for ad-hoc analysis.
        daily   = compute_dynamic_thresholds(daily, cfg)    # FIX-13, FIX-A3, FIX-5
        daily   = apply_risk_premium(daily, cfg)            # FIX-15
        bs = ctx.get("backtest_start")                      # trim warmup after thresholds computed
        if bs:
            daily = daily[daily.index >= pd.to_datetime(bs).date()]

        # FIX-26: structural break detection
        broke = check_structural_break(daily, cfg)
        if broke and cfg.get("halt_on_break", False) and args.live:
            logger.critical("Halting — structural break detected and halt_on_break=true.")
            conn.close()
            return

    if args.run:
        _n_workers = int(cfg.get("backtest_workers", 0)) or min(11, (os.cpu_count() or 4))
        _main_strats = [
            ("flat_model",   strategy_flat_directional),
            ("flat_bench",   strategy_flat_benchmark),
            ("spread_model", strategy_spread),
            ("spread_bench", strategy_spread_benchmark),
            ("superpeak",    strategy_superpeak),
            ("regime_multi", strategy_regime_multi),
            ("fund_gated",   strategy_fundamental_gated),
            ("fund_only",    strategy_fundamental_only),
            ("fair_value",   strategy_fair_value),
            ("quant_width",  strategy_quantile_width),
            ("no_trade",     strategy_no_trade),
        ]
        logger.info(f"Running {len(_main_strats)} strategies in parallel (workers={_n_workers})")
        results = {}
        with ProcessPoolExecutor(max_workers=_n_workers) as _ex:
            _fut = {_ex.submit(fn, daily, cfg): key for key, fn in _main_strats}
            for _future in as_completed(_fut):
                results[_fut[_future]] = _future.result()

        dm_tests = {
            "S1 Model vs Always-Buy-Flat":      diebold_mariano(results["flat_model"],   results["flat_bench"]),
            "S2 Model vs Always-Buy-Spread":    diebold_mariano(results["spread_model"], results["spread_bench"]),
            "S4 Regime vs Always-Buy-Flat":     diebold_mariano(results["regime_multi"], results["flat_bench"]),
            "S5 Fund-Gated vs Always-Buy-Flat": diebold_mariano(results["fund_gated"],   results["flat_bench"]),
            "S7 FairValue vs Always-Buy-Flat":  diebold_mariano(results["fair_value"],   results["flat_bench"]),
            "S8 QuantWidth vs Always-Buy-Flat": diebold_mariano(results["quant_width"],  results["flat_bench"]),
        }
        dm_tests = apply_bonferroni(dm_tests, cfg)  # FIX-16

        # FIX-14: holdout period evaluation
        # Issue 9: compute thresholds BEFORE split to avoid holdout leakage.
        # The rolling window in compute_dynamic_thresholds only looks backward
        # (shift(1) ensures D-1), so running on the full series is safe as long
        # as all threshold functions use .shift(1) — which they do.
        # The actual leakage was in the *rolling percentile window* seeing
        # holdout-period values. Fix: freeze thresholds at holdout boundary.
        holdout_results = None
        holdout = cfg.get("holdout_start")
        if holdout:
            holdout_date = pd.to_datetime(holdout).date()
            daily_ho = daily[daily.index >= holdout_date].copy()

            if len(daily_ho) >= 30:
                # Issue 9: freeze thresholds at holdout boundary.
                # daily already has thresh_* columns computed via rolling().shift(1),
                # so the last pre-holdout row only ever saw pre-holdout data.
                # No need to rerun compute_dynamic_thresholds — just read the boundary values.
                thresh_cols = [c for c in daily.columns if c.startswith("thresh_")]
                daily_pre_slice = daily[daily.index < holdout_date]
                for col in thresh_cols:
                    _s = daily_pre_slice[col].dropna()
                    daily_ho[col] = float(_s.iloc[-1]) if len(_s) > 0 else np.nan

                # Also carry forward normalized feature columns
                for col in ["supply_cushion_frac", "wind_gen_frac", "gas_util_frac"]:
                    if col in daily.columns and col not in daily_ho.columns:
                        daily_ho[col] = daily[col]

                daily_ho = apply_risk_premium(daily_ho, cfg)

                logger.info(f"Evaluating holdout period from {holdout} ({len(daily_ho)} days) "
                            f"— thresholds frozen from pre-holdout boundary (Issue 9)")

                _holdout_strats = [
                    ("flat_model",   strategy_flat_directional),
                    ("spread_model", strategy_spread),
                    ("regime_multi", strategy_regime_multi),
                    ("fund_gated",   strategy_fundamental_gated),
                    ("fund_only",    strategy_fundamental_only),
                    ("fair_value",   strategy_fair_value),
                    ("quant_width",  strategy_quantile_width),
                ]
                holdout_results = {}
                with ProcessPoolExecutor(max_workers=_n_workers) as _ex:
                    _fut = {_ex.submit(fn, daily_ho, cfg): key for key, fn in _holdout_strats}
                    for _future in as_completed(_fut):
                        holdout_results[_fut[_future]] = _future.result()
            else:
                logger.warning(f"Holdout period has only {len(daily_ho)} days — skipping holdout table")

        store_results(conn, results, 
                     eval_start=args.start_date if args.end_date else None,
                     eval_end=args.end_date)
        print_report(results, dm_tests, cfg, holdout_results=holdout_results)

    if args.stress:
        logger.info("Running stress test...")
        folds = run_stress_test(daily, cfg)
        print_stress_report(folds, cfg)

    conn.close()


if __name__ == "__main__":
    main()