"""
AESO/ST_Forecast/analysis/weather_interaction_discovery.py

Weather → Fundamental Bias Discovery
=====================================

PURPOSE
-------
GFS weather forecasts publish 4×/day. Between publications, market participants bid
using stale weather data. The actual price-setting mechanism is grid fundamentals
(AIL, supply cushion, gas dispatch, wind output) — weather influences price only
THROUGH these fundamentals.

The actionable signal is the BIAS: where does a weather anomaly cause a grid
fundamental to deviate from what the market expected? That deviation is what
market participants missed when submitting bids.

This script discovers which (weather_anomaly × grid_fundamental_anomaly) products
predict price residuals — and quantifies how much of that prediction comes from
the pure mispricing signal (fundamental surprise given weather state).

Pipeline
========
1.  Load weather anomalies (GFS: monthly climatological mean removed per variable)
2.  Load grid fundamentals from features table:
      - Demand    : ail (Alberta Internal Load)
      - Tightness : supply_cushion, ramp_deficit
      - Supply mix: wind_penetration, gas_share
      - Capacity-normalised generation: wind_cf (wind_gen / wind_cap),
                                        solar_cf (solar_gen / solar_cap)
      - Capacity from assets table (monthly installed MW by fuel type)
    Monthly anomalies computed for all grid vars (removes seasonal level effects).
3.  Load pool_price + regime labels → price residual:
      - Regime-conditional mean removed, then year-within-regime mean removed
      Fallback: rolling 180-day median if regime_output absent.
4.  Generate CROSS-DOMAIN combinations only:
      Every combo contains ≥1 weather variable AND ≥1 grid variable.
      Pure weather×weather and pure grid×grid excluded.
      --max-weather-vars / --max-grid-vars control per-domain limits.
      Total combo size = n_weather + n_grid ≤ --max-combo-size.
5.  Test each product: Spearman r vs price_resid, stratified Oct-May / Jun-Sep.
      Metric: gain = |r(product, price_resid)| − max(|r_individual|) in season.
6.  Significance + gain filters (same as before, per season).
7.  Subset elimination + multicollinearity pruning (per season).
8.  Enrich survivors:
      Bias signal  : regress grid_anomaly_product on weather_anomaly_product (OLS),
                     correlate residual with price_resid → r_bias.
                     r_bias ≈ r_cross  : weather drives grid which drives price (indirect)
                     r_bias >> 0, r_cross moderate : grid surprised vs weather → mispricing
      Hit rate     : directional accuracy at tails (top/bottom 20%)
      Year stability: gain per calendar year (catches 2022 gas-crisis artifacts)
      Regime split : gain within Base vs Spike regime
9.  Write two ranked text reports: winter (Oct-May) and summer (Jun-Sep).

Usage
=====
    python analysis/weather_interaction_discovery.py --config config/st_forecast.yaml
    python analysis/weather_interaction_discovery.py --config config/st_forecast.yaml \\
        --max-combo-size 4 --max-weather-vars 2 --max-grid-vars 2

Output
======
    reports/weather/interaction_discovery_winter.txt
    reports/weather/interaction_discovery_summer.txt
"""

import argparse
import itertools
import json
import multiprocessing as mp
import os
import sqlite3
import time
import urllib.parse
import urllib.request
import warnings

# Suppress numpy RuntimeWarnings from sparsity checks (std of near-zero arrays,
# single-element slices). These are expected and handled explicitly in the code.
warnings.filterwarnings("ignore", category=RuntimeWarning)
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import spearmanr


HEATING_MONTHS = [10, 11, 12, 1, 2, 3, 4, 5]   # Oct–May (Alberta heating + late snow)
LAT, LON       = 51.0, -113.5                    # Central Alberta
GFS_MIN_DATE   = "2018-01-01"
FORECAST_URL   = "https://historical-forecast-api.open-meteo.com/v1/forecast"
CHUNK_DAYS     = 90

# All 33 GFS variables confirmed non-null for Alberta
WEATHER_VARS = [
    "temperature_2m", "relative_humidity_2m", "dew_point_2m",
    "apparent_temperature", "precipitation", "rain", "snowfall",
    "snow_depth", "weather_code", "pressure_msl", "surface_pressure",
    "cloud_cover", "cloud_cover_low", "cloud_cover_mid", "cloud_cover_high",
    "visibility", "vapour_pressure_deficit", "wind_speed_10m", "wind_speed_80m",
    "wind_speed_100m", "wind_speed_120m", "wind_direction_10m", "wind_direction_80m",
    "wind_direction_120m", "wind_gusts_10m", "shortwave_radiation",
    "direct_radiation", "diffuse_radiation", "direct_normal_irradiance",
    "cape", "freezing_level_height", "sunshine_duration", "is_day",
]

# Grid fundamental variables from the features table.
# These are the real-time price-setting signals that weather biases.
#   ail            — Alberta Internal Load: the demand side
#   supply_cushion — available capacity minus load: reserve margin tightness
#   ramp_deficit   — required ramp minus available fast-start: dispatch pressure
#   wind_penetration — wind share of generation: how wind-dependent the grid is
#   gas_share      — gas share of generation: how exposed to gas dispatch prices
#   wind_cf        — wind capacity factor (wind_gen / installed_wind_cap):
#                    capacity-normalised; removes 2021→2026 build-out trend
#   solar_cf       — solar capacity factor (solar_gen / installed_solar_cap):
#                    capacity-normalised; same reason
#   load_ramp      — rate of change of AIL: ramp stress signal
GRID_VARS = [
    "ail",
    "supply_cushion",
    "ramp_deficit",
    "wind_penetration",
    "gas_share",
    "wind_cf",
    "solar_cf",
    "load_ramp",
]

# Base variable names for GFS publication-cycle revision features.
# Revision vars are named {base}_rev6 and computed as df[base].diff(6).
# diff(6) ≈ change between consecutive GFS publications (one 6h cycle).
# These represent the weather SURPRISE that was not in market bids.
# Used only when --use-revisions is set in weather_interaction_discovery.py.
REVISION6_BASE_VARS = [
    "temperature_2m",
    "apparent_temperature",
    "dew_point_2m",
    "wind_speed_80m",
    "wind_speed_100m",
    "wind_gusts_10m",
    "shortwave_radiation",
    "direct_radiation",
    "diffuse_radiation",
    "direct_normal_irradiance",
    "cloud_cover",
    "surface_pressure",
]


# Data is sent once per worker via Pool initializer, not once per chunk.

_worker_data         = None   # dict: col -> np.ndarray
_worker_y            = None   # np.ndarray (price residual)
_worker_is_heating   = None   # np.ndarray (bool mask)
_worker_indiv_r      = None   # dict: col -> float  (heating-season |r|)
_worker_indiv_r_full = None   # dict: col -> float  (full-year |r|)
_worker_indiv_r_cool = None   # dict: col -> float  (cooling-season |r|)


def _worker_init(data, y, is_heating, indiv_r, indiv_r_full, indiv_r_cool):
    global _worker_data, _worker_y, _worker_is_heating
    global _worker_indiv_r, _worker_indiv_r_full, _worker_indiv_r_cool
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    _worker_data         = data
    _worker_y            = y
    _worker_is_heating   = is_heating
    _worker_indiv_r      = indiv_r
    _worker_indiv_r_full = indiv_r_full
    _worker_indiv_r_cool = indiv_r_cool


def _worker_test_chunk(combos_chunk: list) -> list:
    """Process a list of combos; returns result dicts for valid ones."""
    results = []
    n = len(_worker_y)
    for combo in combos_chunk:
        product = np.ones(n)
        for col in combo:
            product *= _worker_data[col]
        # Must be non-degenerate in at least one season to be worth testing
        heat_ok = np.std(product[_worker_is_heating]) > 1e-9
        cool_ok = np.std(product[~_worker_is_heating]) > 1e-9
        if not heat_ok and not cool_ok:
            continue
        baseline      = max(_worker_indiv_r.get(c, 0.0) for c in combo)
        baseline_full = max(_worker_indiv_r_full.get(c, 0.0) for c in combo)
        baseline_cool = max(_worker_indiv_r_cool.get(c, 0.0) for c in combo)
        row = _test_product_worker(product, _worker_y, _worker_is_heating,
                                   baseline, baseline_full, baseline_cool)
        if row is not None:
            row["order"]       = len(combo)
            row["combo"]       = combo
            row["combination"] = " × ".join(combo)
            results.append(row)
    return results


def _test_product_worker(product: np.ndarray, y: np.ndarray,
                         is_heating: np.ndarray, baseline_r: float,
                         baseline_r_full: float, baseline_r_cool: float) -> dict | None:
    """
    Standalone version of _test_product usable from worker processes.

    Tests three windows:
      full    — all 12 months  (catches year-round interactions)
      heating — Oct–May only   (winter-specific interactions)
      cooling — Jun–Sep only   (summer-specific interactions)

    Also computes:
      freq_heat_pct — % of heating-season hours the product is non-zero
      freq_cool_pct — % of cooling-season hours the product is non-zero
      r2_heating    — variance explained in heating season
      r2_cooling    — variance explained in cooling season
      gain_cooling  — |r_cool| improvement over best individual in cooling season
    """
    non_heat  = ~is_heating
    heat_prod = product[is_heating]
    cool_prod = product[non_heat]
    heat_y    = y[is_heating]
    cool_y    = y[non_heat]

    heat_ok = np.std(heat_prod) > 1e-9 and len(heat_prod) >= 30
    cool_ok = np.std(cool_prod) > 1e-9 and len(cool_prod) >= 30

    # At least one season must be non-degenerate
    if not heat_ok and not cool_ok:
        return None

    # Heating season
    if heat_ok:
        r_heat, p_heat = spearmanr(heat_prod, heat_y)
        r2_heat        = round(float(r_heat ** 2), 4)
        # freq = % of hours where product exceeds 1 std from its mean
        # (i.e. the signal is in an "extreme" state, not just non-zero)
        _std = np.std(heat_prod)
        _mu  = np.mean(heat_prod)
        freq_heat_pct = round(float((np.abs(heat_prod - _mu) > _std).mean() * 100), 1)
    else:
        r_heat = p_heat = r2_heat = np.nan
        freq_heat_pct = 0.0

    # Cooling season
    if cool_ok:
        r_cool, p_cool = spearmanr(cool_prod, cool_y)
        r2_cool        = round(float(r_cool ** 2), 4)
        _std = np.std(cool_prod)
        _mu  = np.mean(cool_prod)
        freq_cool_pct = round(float((np.abs(cool_prod - _mu) > _std).mean() * 100), 1)
    else:
        r_cool = p_cool = r2_cool = np.nan
        freq_cool_pct = 0.0

    # Full year
    if np.std(product) > 1e-9:
        r_full, p_full = spearmanr(product, y)
    else:
        r_full = p_full = np.nan

    def _f(v): return round(float(v), 4) if not (isinstance(v, float) and np.isnan(v)) else np.nan
    def _p(v): return round(float(v), 6) if not (isinstance(v, float) and np.isnan(v)) else np.nan

    return {
        "r_full":         _f(r_full),
        "p_full":         _p(p_full),
        "r_heating":      _f(r_heat),
        "p_heating":      _p(p_heat),
        "r2_heating":     _f(r2_heat),
        "freq_heat_pct":  freq_heat_pct,
        "r_non_heating":  _f(r_cool),
        "p_non_heating":  _p(p_cool),
        "r2_cooling":     _f(r2_cool),
        "freq_cool_pct":  freq_cool_pct,
        "baseline_r":     _f(baseline_r),
        "baseline_r_cool":_f(baseline_r_cool),
        "gain_heating":   _f(abs(r_heat) - baseline_r)        if heat_ok else np.nan,
        "gain_cooling":   _f(abs(r_cool) - baseline_r_cool)   if cool_ok else np.nan,
        "gain_full":      _f(abs(r_full) - baseline_r_full)   if not (isinstance(r_full, float) and np.isnan(r_full)) else np.nan,
    }


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def get_db_path(cfg: dict, config_path: str) -> Path:
    raw  = cfg.get("db_path", "../data/sqlite/cache.db")
    base = Path(config_path).parent.parent
    return (base / raw).resolve()


def get_report_dir(config_path: str) -> Path:
    base = Path(config_path).parent.parent
    d = base / "reports" / "weather"
    d.mkdir(parents=True, exist_ok=True)
    return d


def load_weather_from_db(conn: sqlite3.Connection, start_date: str) -> pd.DataFrame | None:
    """Use pre-populated weather_gfs table if available — avoids API re-fetch."""
    tables = {r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'"
    ).fetchall()}
    if "weather_gfs" not in tables:
        return None
    df = pd.read_sql(
        "SELECT * FROM weather_gfs WHERE interval_ts >= ? ORDER BY interval_ts",
        conn, params=(start_date,), index_col="interval_ts", parse_dates=["interval_ts"]
    )
    df.index = df.index.tz_localize(None)
    df = df.drop(columns=["source", "fetched_at"], errors="ignore")
    print(f"  Loaded {len(df):,} rows from weather_gfs table")
    return df


def _fetch_chunk(start: str, end: str) -> pd.DataFrame:
    params = {
        "latitude": LAT, "longitude": LON,
        "start_date": start, "end_date": end,
        "hourly": ",".join(WEATHER_VARS),
        "timezone": "America/Edmonton",
        "models": "gfs_seamless",
    }
    url = FORECAST_URL + "?" + urllib.parse.urlencode(params)
    with urllib.request.urlopen(url, timeout=30) as r:
        data = json.loads(r.read())
    df = pd.DataFrame(data["hourly"])
    df["time"] = pd.to_datetime(df["time"])
    return df.set_index("time")


def fetch_weather_api(start_date: str, end_date: str) -> pd.DataFrame:
    if start_date < GFS_MIN_DATE:
        print(f"  Clipping start to GFS minimum: {GFS_MIN_DATE}")
        start_date = GFS_MIN_DATE
    dates  = pd.date_range(start_date, end_date, freq=f"{CHUNK_DAYS}D")
    chunks = []
    for i, s in enumerate(dates):
        e = min(s + pd.Timedelta(days=CHUNK_DAYS - 1), pd.Timestamp(end_date))
        print(f"  Fetching {s.date()} → {e.date()}  ({i+1}/{len(dates)})")
        try:
            chunks.append(_fetch_chunk(s.strftime("%Y-%m-%d"), e.strftime("%Y-%m-%d")))
            time.sleep(0.3)
        except Exception as ex:
            print(f"    WARNING: chunk failed — {ex}")
    return pd.concat(chunks).sort_index() if chunks else pd.DataFrame()


def compute_weather_anomalies(weather: pd.DataFrame) -> pd.DataFrame:
    """Monthly climatological anomalies for weather variables. Delegates to compute_monthly_anomalies."""
    return compute_monthly_anomalies(weather)


def load_grid_vars(
    conn: sqlite3.Connection, start_date: str
) -> pd.DataFrame:
    """
    Load grid fundamental variables from the features table and capacity-normalise
    generation variables using the assets table.

    Capacity normalisation removes the 2021→2026 wind/solar build-out trend.
    Without it, wind_gen anomalies in 2021 (low capacity) and 2026 (high capacity)
    are not comparable — the same MW deviation means a much larger grid impact in 2021.
    Dividing by installed capacity converts to capacity factor deviations.

    Returns DataFrame indexed by interval_ts with columns matching GRID_VARS.
    Missing columns are silently omitted (caller checks what's available).
    """
    # Load raw grid fundamentals
    cols_needed = ["ail", "gas_gen", "wind_gen", "solar_gen",
                   "supply_cushion", "ramp_deficit",
                   "wind_penetration", "gas_share", "load_ramp"]
    # Only request columns that exist in the features table
    tables_info = conn.execute("PRAGMA table_info(features)").fetchall()
    available   = {row[1] for row in tables_info}
    select_cols = ["interval_ts"] + [c for c in cols_needed if c in available]

    df = pd.read_sql(
        f"SELECT {', '.join(select_cols)} FROM features "
        f"WHERE interval_ts >= ? ORDER BY interval_ts",
        conn, params=(start_date,), index_col="interval_ts",
        parse_dates=["interval_ts"],
    )
    df.index = df.index.tz_localize(None)
    print(f"  Grid vars loaded: {len(df):,} rows, "
          f"columns: {[c for c in select_cols if c != 'interval_ts']}")

    # Capacity-normalise wind and solar using assets table
    # assets table: monthly installed capacity by fuel type (from CSD max_capability)
    assets_info = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='assets'"
    ).fetchone()

    wind_cap  = None
    solar_cap = None

    if assets_info is not None:
        try:
            assets = pd.read_sql(
                "SELECT * FROM assets ORDER BY as_of_date",
                conn, index_col="as_of_date", parse_dates=["as_of_date"]
            )
            assets.index = assets.index.tz_localize(None)

            # Find wind and solar capacity columns (names vary by CSD version)
            wind_col  = next((c for c in assets.columns
                              if "wind" in c.lower() and "cap" in c.lower()), None)
            solar_col = next((c for c in assets.columns
                              if "solar" in c.lower() and "cap" in c.lower()), None)

            if wind_col:
                # Resample to hourly, forward-fill monthly values
                wind_cap = (assets[wind_col]
                            .resample("h").ffill()
                            .reindex(df.index, method="ffill"))
                print(f"  wind_cap from assets.{wind_col}: "
                      f"{wind_cap.min():.0f}–{wind_cap.max():.0f} MW")
            if solar_col:
                solar_cap = (assets[solar_col]
                             .resample("h").ffill()
                             .reindex(df.index, method="ffill"))
                print(f"  solar_cap from assets.{solar_col}: "
                      f"{solar_cap.min():.0f}–{solar_cap.max():.0f} MW")
        except Exception as ex:
            print(f"  WARNING: assets table load failed ({ex}) — "
                  f"using raw wind_gen/solar_gen without capacity normalisation")

    # Build capacity factors (capacity-normalised generation)
    if "wind_gen" in df.columns:
        if wind_cap is not None and (wind_cap > 10).all():
            df["wind_cf"] = df["wind_gen"] / wind_cap
        else:
            # Fallback: normalise by rolling max (approximate capacity proxy)
            roll_max = df["wind_gen"].rolling(365 * 24, min_periods=24 * 30).max()
            df["wind_cf"] = df["wind_gen"] / roll_max.clip(lower=50)
            print("  wind_cf: using rolling-max proxy (assets wind_cap not found)")

    if "solar_gen" in df.columns:
        if solar_cap is not None and (solar_cap > 1).all():
            df["solar_cf"] = df["solar_gen"] / solar_cap
        else:
            roll_max = df["solar_gen"].rolling(365 * 24, min_periods=24 * 30).max()
            df["solar_cf"] = df["solar_gen"] / roll_max.clip(lower=1)
            print("  solar_cf: using rolling-max proxy (assets solar_cap not found)")

    # Keep only GRID_VARS columns (drop intermediate gen columns if not in GRID_VARS)
    keep = [c for c in GRID_VARS if c in df.columns]
    missing = [c for c in GRID_VARS if c not in df.columns]
    if missing:
        print(f"  Grid vars not available (will skip): {missing}")
    return df[keep]


def compute_monthly_anomalies(df: pd.DataFrame) -> pd.DataFrame:
    """
    Subtract monthly climatological mean per variable.
    Works for both weather and grid variables — same stationarization logic.
    """
    months = df.index.month
    anom   = pd.DataFrame(index=df.index, dtype=float)
    for col in df.columns:
        if df[col].isna().all():
            anom[col] = np.nan
            continue
        monthly_mean = df.groupby(months)[col].transform("mean")
        anom[col]    = df[col] - monthly_mean
    return anom


def compute_weather_revisions(weather: pd.DataFrame) -> pd.DataFrame:
    """
    Compute GFS publication-cycle revision features: diff(6) of key weather vars.

    diff(6) at row T = weather[T] - weather[T-6].
    This approximates the change in GFS forecast between consecutive publications
    (one 6h publication cycle). It represents the weather surprise that market
    participants did not have when submitting bids at T-6.

    Safety: entirely causal — only uses values at T and T-6 (both past).

    Caveat: GFS Seamless hourly output is an interpolation of discrete 6-hourly
    model runs. diff(6) is therefore an APPROXIMATION of the true between-run
    revision. The actual per-run archive would be the ideal data source but is
    not readily available for the full history needed here.

    Monthly mean of diff(6) ≈ 0 for most weather variables (mean revision is
    zero over a month — what goes up comes down). We still apply
    compute_monthly_anomalies() afterward for consistency and to handle any
    small seasonal bias in revision magnitude.

    Returns a DataFrame with columns named {base}_rev6, indexed identically
    to the input. Only includes vars present in REVISION6_BASE_VARS.
    The first 6 rows will be NaN (insufficient history for diff).
    """
    revs = pd.DataFrame(index=weather.index, dtype=float)
    for base in REVISION6_BASE_VARS:
        if base in weather.columns:
            rev = weather[base].diff(6)
            # Flag: if a full 6h block is all-NaN (gaps in weather data),
            # diff(6) will be NaN — that's correct, propagate it.
            revs[f"{base}_rev6"] = rev
    return revs


def load_price_residual(
    conn: sqlite3.Connection, start_date: str
) -> tuple[pd.Series, pd.Series | None, str]:
    """
    Load pool_price and detrend in two passes.

      Pass 1 — Regime-conditional mean:
        Removes the systematic price level difference between Base / Pre-spike / Spike.

      Pass 2 — Year-within-regime mean:
        Removes slow structural drift within each regime across years
        (e.g., 2022 gas crisis inflated prices in all regimes vs 2024).

    Fallback: rolling 180-day median if regime_output is absent.

    Returns (residual_series, regime_series_or_None, description_string).
    regime_series is the raw current_regime label aligned to the same index,
    used by enrich_results() for regime-split gain computation.
    """
    price = pd.read_sql(
        "SELECT interval_ts, pool_price FROM features "
        "WHERE interval_ts >= ? ORDER BY interval_ts",
        conn, params=(start_date,), index_col="interval_ts",
        parse_dates=["interval_ts"]
    )["pool_price"]
    price.index = price.index.tz_localize(None)

    tables = {r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'"
    ).fetchall()}

    if "regime_output" in tables:
        try:
            regime = pd.read_sql(
                "SELECT interval_ts, current_regime FROM regime_output "
                "WHERE interval_ts >= ? ORDER BY interval_ts",
                conn, params=(start_date,), index_col="interval_ts",
                parse_dates=["interval_ts"]
            )["current_regime"]
            regime.index = regime.index.tz_localize(None)

            # LEFT join — keep ALL price rows, even those before regime_output starts.
            # Rows without a regime label get detrended via rolling median fallback below.
            df = pd.DataFrame({"price": price}).join(
                regime.rename("regime"), how="left"
            )
            df["year"] = df.index.year

            regime_coverage = df["regime"].notna().mean()
            n_pre_regime = df["regime"].isna().sum()
            print(f"  regime_output coverage: {regime_coverage:.0%}  "
                  f"({n_pre_regime:,} rows without regime label — "
                  f"fallback detrend applied)")

            # Rolling median fallback for rows without regime label
            rolling_med = price.rolling(180 * 24, min_periods=24 * 30).median()
            df["resid_fallback"] = price - rolling_med

            # Pass 1: regime-conditional mean for rows WITH regime label
            regime_means = df.dropna(subset=["regime"]).groupby("regime")["price"].mean()
            df["resid"] = np.where(
                df["regime"].notna(),
                df["price"] - df["regime"].map(regime_means),
                df["resid_fallback"],
            )

            # Pass 2: year-within-regime mean only for rows with regime label
            regime_year_means = (
                df.dropna(subset=["regime"])
                .groupby(["regime", "year"])["resid"]
                .transform("mean")
            )
            df.loc[df["regime"].notna(), "resid"] -= regime_year_means

            df = df.dropna(subset=["resid"])

            desc = (
                f"regime-conditional + year detrend  "
                f"(regime means CAD/MWh: {regime_means.round(1).to_dict()}, "
                f"{n_pre_regime:,} pre-regime rows via rolling median)"
            )
            print(f"  {desc}")
            return df["resid"], df["regime"], desc

        except Exception as ex:
            print(f"  WARNING: regime detrend failed ({ex}) — using rolling median fallback")

    # Fallback — no regime labels available
    resid = price - price.rolling(180 * 24, min_periods=24 * 30).median()
    resid = resid.dropna()
    desc  = "rolling 180-day median (regime_output not available)"
    print(f"  {desc}")
    return resid, None, desc


def _test_product(product: np.ndarray, y: np.ndarray,
                  is_heating: np.ndarray, baseline_r: float,
                  baseline_r_full: float, baseline_r_cool: float) -> dict | None:
    """Main-thread equivalent of _test_product_worker — keeps signatures in sync."""
    return _test_product_worker(product, y, is_heating,
                                baseline_r, baseline_r_full, baseline_r_cool)


def _generate_cross_domain_combos(
    weather_cols: list[str],
    grid_cols: list[str],
    max_combo_size: int,
    max_weather_vars: int,
    max_grid_vars: int,
) -> list[tuple]:
    """
    Generate all cross-domain combinations: every combo contains ≥1 weather
    variable AND ≥1 grid variable.

    Pure weather×weather and pure grid×grid are excluded — weather×weather has
    no direct price mechanism; grid×grid is already captured by the model directly.

    Returns list of tuples where each tuple is a mix of weather and grid var names.
    The tuple also carries domain tags implicitly — any col in GRID_VARS is grid.
    """
    combos = []
    for n_w in range(1, max_weather_vars + 1):
        for n_g in range(1, max_grid_vars + 1):
            if n_w + n_g > max_combo_size:
                continue
            for w in itertools.combinations(weather_cols, n_w):
                for g in itertools.combinations(grid_cols, n_g):
                    combos.append(w + g)
    return combos


def run_discovery(
    weather_anomalies: pd.DataFrame,
    grid_anomalies: pd.DataFrame,
    price_resid: pd.Series,
    max_combo_size: int,
    max_weather_vars: int,
    max_grid_vars: int,
    n_workers: int = 1,
) -> tuple[list, dict]:
    """
    Generate and test all cross-domain (weather × grid) products.

    Every combo has ≥1 weather var and ≥1 grid var — pure same-domain products
    are excluded. The product of all anomalies in the combo is correlated with
    the price residual.

    Data is merged into a single dict keyed by column name. Workers receive
    the full dict once via initializer — no per-chunk IPC cost.
    """
    # Align all three series on their common index
    joined = pd.concat(
        [weather_anomalies, grid_anomalies,
         price_resid.rename("__price_resid__")], axis=1
    ).dropna(subset=["__price_resid__"])

    y          = joined["__price_resid__"].values
    is_heating = np.isin(joined.index.month, HEATING_MONTHS)
    is_cooling = ~is_heating

    # Derive column lists dynamically from the joined frame.
    # w_cols = everything except grid vars and price — includes both anomaly
    # and revision (_rev6) columns when --use-revisions is active.
    _grid_set = set(GRID_VARS)
    w_cols   = [c for c in joined.columns
                if c != "__price_resid__" and c not in _grid_set]
    g_cols   = [c for c in GRID_VARS if c in joined.columns]
    all_cols = w_cols + g_cols
    data     = {col: joined[col].fillna(0).values for col in all_cols}

    print(f"  Weather vars: {len(w_cols)}  Grid vars: {len(g_cols)}  "
          f"Rows: {len(joined):,}")

    print("  Pre-computing individual baselines (weather + grid)...")
    indiv_r: dict[str, float]      = {}
    indiv_r_full: dict[str, float] = {}
    indiv_r_cool: dict[str, float] = {}
    for col in all_cols:
        x_heat = data[col][is_heating]
        indiv_r[col] = abs(float(spearmanr(x_heat, y[is_heating])[0])) \
            if np.std(x_heat) > 1e-9 else 0.0

        x_cool = data[col][is_cooling]
        indiv_r_cool[col] = abs(float(spearmanr(x_cool, y[is_cooling])[0])) \
            if np.std(x_cool) > 1e-9 else 0.0

        x_full = data[col]
        indiv_r_full[col] = abs(float(spearmanr(x_full, y)[0])) \
            if np.std(x_full) > 1e-9 else 0.0

    # Print individual baselines — useful for understanding what's already predictive
    print("  Top-5 individual baselines (heating):")
    top5 = sorted(indiv_r.items(), key=lambda x: x[1], reverse=True)[:5]
    for col, rv in top5:
        domain = "GRID" if col in GRID_VARS else "WTHR"
        print(f"    [{domain}] {col:<35} r={rv:.4f}")

    combos = _generate_cross_domain_combos(
        w_cols, g_cols, max_combo_size, max_weather_vars, max_grid_vars
    )
    print(f"  Cross-domain combos to test: {len(combos):,}  "
          f"(≥1 weather × ≥1 grid, max total size={max_combo_size})")

    results: list[dict] = []
    stats = {"generated": len(combos), "sparse_skipped": 0, "valid": 0}

    CHUNK = 2000
    pool_ctx = (
        mp.Pool(n_workers, initializer=_worker_init,
                initargs=(data, y, is_heating, indiv_r, indiv_r_full, indiv_r_cool))
        if n_workers > 1 else None
    )

    try:
        t0 = time.time()
        print(f"  Testing {len(combos):,} combos...", end="", flush=True)

        if pool_ctx is not None:
            chunks = [combos[i:i + CHUNK] for i in range(0, len(combos), CHUNK)]
            order_results = []
            for chunk_results in pool_ctx.imap_unordered(_worker_test_chunk, chunks,
                                                         chunksize=1):
                order_results.extend(chunk_results)
                done = len(order_results) + stats["sparse_skipped"]
                if done % 50000 < CHUNK:
                    print(f"\n    ~{done:>8,}/{len(combos):,}  "
                          f"({time.time()-t0:.0f}s)", end="", flush=True)
        else:
            order_results = []
            for idx, combo in enumerate(combos):
                product = np.ones(len(joined))
                for col in combo:
                    product *= data[col]
                heat_ok = np.std(product[is_heating]) > 1e-9
                cool_ok = np.std(product[is_cooling]) > 1e-9
                if not heat_ok and not cool_ok:
                    stats["sparse_skipped"] += 1
                    continue
                baseline      = max(indiv_r.get(c, 0.0) for c in combo)
                baseline_full = max(indiv_r_full.get(c, 0.0) for c in combo)
                baseline_cool = max(indiv_r_cool.get(c, 0.0) for c in combo)
                row = _test_product(product, y, is_heating,
                                    baseline, baseline_full, baseline_cool)
                if row is not None:
                    row["order"]       = len(combo)
                    row["n_weather"]   = sum(1 for c in combo if c in GRID_VARS.__class__ or c not in GRID_VARS)
                    row["n_grid"]      = sum(1 for c in combo if c in GRID_VARS)
                    row["combo"]       = combo
                    row["combination"] = " × ".join(combo)
                    order_results.append(row)
                else:
                    stats["sparse_skipped"] += 1
                if (idx + 1) % 20000 == 0:
                    print(f"\n    {idx+1:>8,}/{len(combos):,}  "
                          f"({time.time()-t0:.0f}s)", end="", flush=True)

        # Tag combos from parallel path too
        for row in order_results:
            if "n_grid" not in row:
                combo = row["combo"]
                row["n_weather"] = sum(1 for c in combo if c not in GRID_VARS)
                row["n_grid"]    = sum(1 for c in combo if c in GRID_VARS)

        stats["valid"] += len(order_results)
        stats["sparse_skipped"] += len(combos) - len(order_results)
        results.extend(order_results)
        elapsed = time.time() - t0
        print(f"\n  → valid: {len(order_results):,}  ({elapsed:.1f}s)")

    finally:
        if pool_ctx is not None:
            pool_ctx.close()
            pool_ctx.join()

    return results, stats


def _compute_bias_r(
    weather_product: np.ndarray,
    grid_product: np.ndarray,
    y: np.ndarray,
    mask: np.ndarray,
) -> tuple[float, float]:
    """
    Compute the bias signal for a (weather × grid) combination.

    The bias signal answers: after accounting for what the weather state predicted
    about the grid fundamental, what was the residual grid surprise — and does
    that surprise predict price?

    Method:
      1. OLS: grid_product[mask] ~ weather_product[mask]
         (what does this weather state "explain" about the grid fundamental?)
      2. bias_resid = grid_product[mask] - OLS_predicted
         (the part of the grid deviation NOT explained by weather → market mispricing)
      3. r_bias = Spearman(bias_resid, y[mask])

    High r_bias: the grid fundamental surprised vs what weather predicted,
                 and that surprise was mispriced → actionable trading signal.
    Low r_bias, high r_cross: weather→grid→price is indirect but transparent;
                               market already priced the weather correctly.

    Returns (r_bias, p_bias). Returns (nan, nan) if inputs are degenerate.
    """
    wp = weather_product[mask]
    gp = grid_product[mask]
    yp = y[mask]

    if len(wp) < 30 or np.std(wp) < 1e-9 or np.std(gp) < 1e-9:
        return np.nan, np.nan

    # OLS fit: grid_product = a + b * weather_product
    X = np.column_stack([np.ones(len(wp)), wp])
    try:
        beta  = np.linalg.lstsq(X, gp, rcond=None)[0]
        resid = gp - X @ beta
    except Exception:
        return np.nan, np.nan

    if np.std(resid) < 1e-9:
        return np.nan, np.nan

    r, p = spearmanr(resid, yp)
    return round(float(r), 4), round(float(p), 6)


def enrich_results(
    results: list[dict],
    weather_anomalies: pd.DataFrame,
    grid_anomalies: pd.DataFrame,
    price_resid: pd.Series,
    regime_labels: "pd.Series | None",
    hit_quantile: float = 0.20,
) -> list[dict]:
    """
    Enrich surviving combinations with three diagnostic metrics.
    Called AFTER all filters (small N) — no need to parallelise.

    1. Hit rate
       When the product-anomaly is in its top or bottom `hit_quantile` (default 20%),
       what fraction of hours does price move in the expected direction?
       Intuition: Spearman r measures global rank correlation; hit rate measures
       reliability at the tails — the cases where you'd actually trade on the signal.
       Reference: tail-conditional accuracy in quantile forecasting literature
       (Nowotarski & Weron 2018, Energy; Ziel & Steinert 2016).

    2. Year stability
       gain_heating (|r| vs individual baseline) computed separately for each
       calendar year. A combo that only worked in 2022 (gas crisis) is a spurious
       correlation — it picked up a shared macro driver, not a physical weather-price
       mechanism.  Min and max year gain are reported alongside the per-year dict.
       Reference: out-of-time validation (Timmermann 2008, IJF; Maciejowska et al. 2016).

    3. Regime split
       gain_heating computed separately within each regime label from regime_output.
       A feature that only correlates during Spike regime is a stress signal —
       valid but different from a general demand signal.
       Omitted if regime_labels is None (fallback stationarization was used).
       Reference: Markov-switching regression (Hamilton 1989); Weron 2014 (Energy).
    """
    # Build aligned joint frame (weather + grid + price)
    joined = pd.concat(
        [weather_anomalies, grid_anomalies, price_resid.rename("__y__")], axis=1
    ).dropna(subset=["__y__"])
    if regime_labels is not None:
        joined = joined.join(regime_labels.rename("__regime__"), how="left")

    is_heating = np.isin(joined.index.month, HEATING_MONTHS)
    years      = joined.index.year
    n          = len(joined)
    # Include all feature columns — weather anomalies, revision vars (_rev6),
    # and grid anomalies. Do not hardcode WEATHER_VARS so revision cols work.
    _skip = {"__y__", "__regime__"}
    data  = {col: joined[col].fillna(0).values
             for col in joined.columns if col not in _skip}
    y     = joined["__y__"].values

    # Staleness proxy: hours since last GFS publication within a 6h cycle.
    # 0 = GFS publication hour (freshest), 5 = most stale.
    # Used to test whether signal strengthens when market has stale weather data.
    # WARNING: hour % 6 is confounded with hour-of-day price patterns.
    # staleness_lift is a DIAGNOSTIC INDICATOR, not a causal proof.
    hours_mod6 = joined.index.hour % 6

    regimes = None
    if regime_labels is not None and "__regime__" in joined.columns:
        regimes = joined["__regime__"].values

    unique_years   = sorted(set(years))
    unique_regimes = sorted(set(regimes)) if regimes is not None else []

    # Warn if year coverage is thin (regime join may have truncated early years)
    year_heat_counts = {yr: int((is_heating & (years == yr)).sum()) for yr in unique_years}
    thin_years = [yr for yr, cnt in year_heat_counts.items() if cnt < 30]
    if thin_years:
        print(f"  WARNING: years {thin_years} have <30 heating-season rows — "
              f"likely truncated by regime_output join. Year stability will skip these.")
    print(f"  Year coverage (heating-season hours): "
          + "  ".join(f"{yr}={cnt}" for yr, cnt in sorted(year_heat_counts.items())))
    print(f"  {len(results):,} combinations — computing hit_rate, year_stability, regime_split...")

    for r in results:
        combo = r["combo"]

        # Separate weather and grid components of the combo
        w_cols_in_combo = [c for c in combo if c not in GRID_VARS]
        g_cols_in_combo = [c for c in combo if c in GRID_VARS]

        # Reconstruct full product
        product = np.ones(n, dtype=float)
        for col in combo:
            product *= data.get(col, np.zeros(n))

        # Reconstruct weather-only and grid-only sub-products for bias signal
        w_product = np.ones(n, dtype=float)
        for col in w_cols_in_combo:
            w_product *= data.get(col, np.zeros(n))

        g_product = np.ones(n, dtype=float)
        for col in g_cols_in_combo:
            g_product *= data.get(col, np.zeros(n))

        heat_mask = is_heating
        heat_prod = product[heat_mask]
        heat_y    = y[heat_mask]

        # r_bias_heat: does the grid fundamental surprise (given weather state)
        r_bias_h, p_bias_h = _compute_bias_r(w_product, g_product, y, heat_mask)
        r["r_bias_heat"] = r_bias_h
        r["p_bias_heat"] = p_bias_h

        # r_bias_cool: same for summer
        r_bias_c, p_bias_c = _compute_bias_r(w_product, g_product, y, ~heat_mask)
        r["r_bias_cool"] = r_bias_c

        # Positive = grid surprise has signal BEYOND what the joint product captures
        r_cross = r.get("r_heating", np.nan) or np.nan
        if not np.isnan(r_bias_h) and not np.isnan(r_cross):
            r["bias_lift_heat"] = round(abs(float(r_bias_h)) - abs(float(r_cross)), 4)
        else:
            r["bias_lift_heat"] = np.nan

        if np.std(heat_prod) > 1e-9 and len(heat_prod) >= 30:
            lo = np.quantile(heat_prod, hit_quantile)
            hi = np.quantile(heat_prod, 1.0 - hit_quantile)
            sign = np.sign(r.get("r_heating", 0) or 0)

            # Top tail: product is high → price should move in direction of sign
            top_mask = heat_prod >= hi
            top_hit  = (np.sign(heat_y[top_mask]) == sign).mean() if top_mask.sum() > 0 else np.nan
            # Bottom tail: product is low → price should move opposite
            bot_mask = heat_prod <= lo
            bot_hit  = (np.sign(heat_y[bot_mask]) == -sign).mean() if bot_mask.sum() > 0 else np.nan

            hit_rate = float(np.nanmean([top_hit, bot_hit]))
            r["hit_rate_heat"]   = round(hit_rate, 3)
            r["hit_rate_n_tail"] = int(top_mask.sum() + bot_mask.sum())
        else:
            r["hit_rate_heat"]   = np.nan
            r["hit_rate_n_tail"] = 0

        year_gains: dict[int, float] = {}
        for yr in unique_years:
            yr_heat = heat_mask & (years == yr)
            if yr_heat.sum() < 30:           # need at least ~30 hourly rows
                continue
            yp = product[yr_heat]
            yy = y[yr_heat]
            if np.std(yp) < 1e-9:
                continue
            rv, _ = spearmanr(yp, yy)
            baseline = r.get("baseline_r", 0.0) or 0.0
            year_gains[yr] = round(float(abs(rv) - baseline), 4)

        if year_gains:
            r["year_gains"]      = year_gains
            r["year_gain_min"]   = round(min(year_gains.values()), 4)
            r["year_gain_max"]   = round(max(year_gains.values()), 4)
            r["year_gain_range"] = round(r["year_gain_max"] - r["year_gain_min"], 4)
            # Stable = min positive (never negative across all years)
            r["year_stable"]     = all(v >= 0 for v in year_gains.values())
        else:
            r["year_gains"]      = {}
            r["year_gain_min"]   = np.nan
            r["year_gain_max"]   = np.nan
            r["year_gain_range"] = np.nan
            r["year_stable"]     = False

        if regimes is not None and len(unique_regimes) > 0:
            regime_gains: dict[str, float] = {}
            for reg in unique_regimes:
                reg_heat = heat_mask & (regimes == reg)
                if reg_heat.sum() < 30:
                    continue
                rp = product[reg_heat]
                ry = y[reg_heat]
                if np.std(rp) < 1e-9:
                    continue
                rv, _ = spearmanr(rp, ry)
                baseline = r.get("baseline_r", 0.0) or 0.0
                regime_gains[str(reg)] = round(float(abs(rv) - baseline), 4)
            r["regime_gains"] = regime_gains
        else:
            r["regime_gains"] = {}

        # Split heating-season rows into "fresh" (0-1h since GFS pub) and
        # "stale" (4-5h since GFS pub) using hour % 6 as a proxy.
        # If the feature is a genuine GFS publication-gap signal, it should be
        # stronger when the market is working from the most outdated forecast.
        # staleness_lift = |r_at_stale| − |r_at_fresh|
        #   > 0 : consistent with GFS publication gap hypothesis
        #   ≈ 0 : general weather-grid correlation (still useful as a feature)
        #   < 0 : signal degrades when stale — probably hour-of-day pattern
        # Minimum 50 rows per bucket required to avoid noise in the estimate.
        # BIAS CAVEAT: hour % 6 stratification is confounded with hour-of-day.
        # This test is diagnostic. Interpret lift > 0 as "consistent with"
        # publication-gap hypothesis, not proof of causation.
        fresh_heat = heat_mask & np.isin(hours_mod6, [0, 1])
        stale_heat = heat_mask & np.isin(hours_mod6, [4, 5])

        if fresh_heat.sum() >= 50 and stale_heat.sum() >= 50:
            p_fresh = product[fresh_heat]
            p_stale = product[stale_heat]
            y_fresh = y[fresh_heat]
            y_stale = y[stale_heat]

            if np.std(p_fresh) > 1e-9 and np.std(p_stale) > 1e-9:
                r_fresh_v, _ = spearmanr(p_fresh, y_fresh)
                r_stale_v, _ = spearmanr(p_stale, y_stale)
                r["r_at_fresh"]      = round(float(r_fresh_v), 4)
                r["r_at_stale"]      = round(float(r_stale_v), 4)
                r["staleness_lift"]  = round(
                    abs(float(r_stale_v)) - abs(float(r_fresh_v)), 4
                )
            else:
                r["r_at_fresh"]     = np.nan
                r["r_at_stale"]     = np.nan
                r["staleness_lift"] = np.nan
        else:
            r["r_at_fresh"]     = np.nan
            r["r_at_stale"]     = np.nan
            r["staleness_lift"] = np.nan

    print(f"  Enrichment done.")
    return results


def eliminate_subsets(results: list[dict], gain_key: str = "gain_heating") -> list[dict]:
    """
    Remove combination A if a proper superset B has gain(B) >= gain(A).

    A+B @ 0.10 is eliminated by A+B+C @ 0.12.
    A+B+C and A+B+D+E coexist — neither is a subset of the other.

    gain_key: which gain column to rank by ("gain_heating" for winter, "gain_cooling" for summer).
    """
    def _gain(r):
        g = r.get(gain_key, np.nan)
        return g if not (isinstance(g, float) and np.isnan(g)) else -np.inf

    sorted_results = sorted(results, key=_gain, reverse=True)
    combo_sets = [frozenset(r["combo"]) for r in sorted_results]

    keep = []
    keep_sets = []   # only the sets of KEPT items — much smaller scan target
    for r, cs in zip(sorted_results, combo_sets):
        dominated = any(cs < ks for ks in keep_sets)
        if not dominated:
            keep.append(r)
            keep_sets.append(cs)

    return keep


def eliminate_multicollinear(results: list[dict], anomalies: pd.DataFrame,
                              price_resid: pd.Series,
                              threshold: float = 0.85,
                              keep_top: int = 0,
                              gain_key: str = "gain_heating") -> list[dict]:
    """
    Greedy multicollinearity pruning, sorted by gain_heating (best first).

    Why still sequential: each decision (keep/drop) depends on what was kept
    before it. The order is determined by gain_heating, so it can't be batched
    without changing results.

    Speed: instead of a Python loop calling np.dot once per kept item, we
    maintain a pre-allocated float32 matrix of kept rank arrays and do one
    BLAS matrix-vector multiply per candidate:
        kept_buf[:n_kept] @ rv / n  →  (n_kept,) Spearman r values, one call

    This replaces O(n_kept) Python iterations with one BLAS SGEMV — roughly
    50–200x faster for large n_kept.

    Memory: n_kept × n_rows × 4 bytes. Buffer starts small and doubles as
    needed. Worst case (all kept): len(results) × 44k × 4 bytes.
    In practice subset elimination reduces this substantially.

    keep_top: if > 0, stop once this many features have been kept. Since results
    are sorted by gain_heating (best first), the top-keep_top non-redundant
    features are the ones worth hand-picking anyway. Set to 0 for no limit.
    """
    joined = pd.concat(
        [anomalies, price_resid.rename("__price_resid__")], axis=1
    ).dropna(subset=["__price_resid__"])
    n = len(joined)

    data = {col: joined[col].fillna(0).values
            for col in joined.columns if col != "__price_resid__"}

    def _make_rank(combo) -> np.ndarray | None:
        p = np.ones(n, dtype=np.float32)
        for col in combo:
            p *= data.get(col, np.zeros(n)).astype(np.float32)
        if np.std(p) < 1e-9:
            return None
        ranks = p.argsort().argsort().astype(np.float32)
        ranks -= ranks.mean()
        std = ranks.std()
        if std < 1e-9:
            return None
        return ranks / std    # unit std → dot(rv, kv)/n == Spearman r

    def _gain(r):
        g = r.get(gain_key, np.nan)
        return g if not (isinstance(g, float) and np.isnan(g)) else -np.inf

    sorted_results = sorted(results, key=_gain, reverse=True)
    total = len(sorted_results)

    # Pre-allocate buffer; starts at 2000 rows, doubles when full
    buf_size = min(2000, total)
    kept_buf = np.empty((buf_size, n), dtype=np.float32)
    n_kept   = 0
    kept     = []
    removed  = 0

    for i, r in enumerate(sorted_results):
        if i % 2000 == 0 and i > 0:
            print(f"    multicollinearity: {i:>7,}/{total:,}  "
                  f"kept={n_kept:,}  removed={removed:,}")

        rv = _make_rank(r["combo"])
        if rv is None:
            removed += 1
            continue

        redundant = False
        if n_kept > 0:
            # One BLAS SGEMV: (n_kept × n) @ (n,) → (n_kept,)
            corrs = kept_buf[:n_kept] @ rv / n
            if np.any(np.abs(corrs) > threshold):
                redundant = True

        if redundant:
            removed += 1
        else:
            # Grow buffer if full
            if n_kept >= buf_size:
                new_size  = buf_size * 2
                new_buf   = np.empty((new_size, n), dtype=np.float32)
                new_buf[:buf_size] = kept_buf
                kept_buf  = new_buf
                buf_size  = new_size
            kept_buf[n_kept] = rv
            n_kept          += 1
            kept.append(r)

            if keep_top > 0 and n_kept >= keep_top:
                skipped = total - i - 1
                print(f"  Early stop: reached keep_top={keep_top} "
                      f"(skipped {skipped:,} lower-gain candidates)")
                break

    print(f"  Multicollinearity removed: {removed:,}  remaining: {n_kept:,}")
    return kept


def _fmt(val, width: int, dec: int = 4) -> str:
    if isinstance(val, float) and np.isnan(val):
        return f"{'nan':>{width}}"
    return f"{val:>{width}.{dec}f}"


def _write_season_report(
    results_final: list[dict],
    season: str,                  # "WINTER (Oct–May)" or "SUMMER (Jun–Sep)"
    gain_key: str,                # "gain_heating" or "gain_cooling"
    r_key: str,                   # "r_heating" or "r_non_heating"
    p_key: str,                   # "p_heating" or "p_non_heating"
    r2_key: str,                  # "r2_heating" or "r2_cooling"
    freq_key: str,                # "freq_heat_pct" or "freq_cool_pct"
    baseline_key: str,            # "baseline_r" or "baseline_r_cool"
    stats: dict,
    n_after_sig: int,
    n_after_gain: int,
    n_after_subset: int,
    start_date: str,
    end_date: str,
    stationarize_desc: str,
    max_combo_size: int,
    sig_threshold: float,
    min_gain: float,
    mc_threshold: float,
    out_path: Path,
) -> None:

    sep  = "=" * 160
    thin = "-" * 160

    lines = []
    a = lines.append

    a(sep)
    a(f"WEATHER INTERACTION DISCOVERY — {season} REPORT")
    a(f"Period              : {start_date} to {end_date}")
    a(f"Season              : {season}")
    a(f"Weather input       : anomalies — monthly climatological mean removed per variable")
    a(f"Price stationarize  : {stationarize_desc}")
    a(f"Max combo size      : {max_combo_size}  (products of 1 up to {max_combo_size} variables)")
    a(f"Significance cutoff : {p_key} < {sig_threshold}")
    a(f"Min gain filter     : {gain_key} >= {min_gain}  (1% improvement floor)")
    a(f"Multicollinearity   : Spearman |r| > {mc_threshold}")
    a(thin)
    a(f"  Combinations generated          : {stats['generated']:>10,}")
    a(f"  Skipped (sparse / degenerate)   : {stats['sparse_skipped']:>10,}")
    a(f"  Passed sparsity filter          : {stats['valid']:>10,}")
    a(f"  After significance filter       : {n_after_sig:>10,}")
    a(f"  After gain filter (>= {min_gain})   : {n_after_gain:>10,}")
    a(f"  After subset elimination        : {n_after_subset:>10,}")
    a(f"  After multicollinearity pruning : {len(results_final):>10,}")
    a(sep)

    a("")
    a("COLUMNS:")
    a(f"  W×G        : number of weather vars × grid vars in the combo")
    a(f"  r_cross    : Spearman r of full product (weather×grid anomalies) vs price_resid")
    a(f"  r2_cross   : r² — variance explained by the joint product in {season}")
    a(f"  freq_%     : % of season hours where the product exceeds 1σ (signal is active)")
    a(f"  r_bias     : Spearman r of (grid_resid | weather_state) vs price_resid")
    a(f"               = after weather explains the grid, what residual surprise predicts price")
    a(f"               HIGH r_bias = market mispriced the grid given the weather — TRADE SIGNAL")
    a(f"  bias_lift  : |r_bias| − |r_cross| — extra signal in the mispricing beyond the product")
    a(f"               NOTE: r_bias uses in-sample OLS coefficients. Valid for discovery/ranking;")
    a(f"               a live signal would use rolling OLS to avoid in-sample coefficient leakage.")
    a(f"  base_r     : max |r_individual| in {season} — the single-variable baseline to beat")
    a(f"  gain       : |r_cross| − base_r — net improvement over best individual var")
    a(f"  hit%       : directional accuracy at tails (top/bot 20%) — % price moves correctly")
    a(f"  yr_stable  : Y if gain >= 0 in every calendar year")
    a(f"  yr_range   : max(year_gain) − min(year_gain) — lower = more consistent")
    a(f"  yr_min     : worst single-year gain")
    a(f"  r_fresh    : Spearman r at hours 0-1 after GFS publication (freshest data)")
    a(f"  r_stale    : Spearman r at hours 4-5 after GFS publication (most stale data)")
    a(f"  stale_lift : |r_stale| − |r_fresh|  > 0 → signal strengthens when GFS is stale")
    a(f"               DIAGNOSTIC ONLY — hour%6 is confounded with hour-of-day price patterns.")
    a(f"               Treat as 'consistent with' publication-gap hypothesis, not causal proof.")
    a("")
    a("INTERPRETATION:")
    a("  r_bias ≈ r_cross          → weather explains grid, grid explains price (indirect path)")
    a("  r_bias >> r_cross         → grid surprised vs weather → market likely didn't price this")
    a("  bias_lift > 0             → bias signal adds MORE than the joint product alone")
    a("  stale_lift > 0.02         → signal is stronger when GFS is most stale → publication gap")
    a("  yr_stable=Y, yr_range<0.05 → robust across years, not a 2022 gas-crisis artifact")
    a("  hit% > 65%                → directionally reliable at extremes")
    a("")
    a("FEATURE ENGINEERING:")
    a("  Cross-term (indirect):  df['feat'] = weather_anom_i * grid_anom_j")
    a("  Revision cross-term:    df['feat'] = weather_rev6_i * grid_anom_j    (--use-revisions)")
    a("  Bias signal (direct):   df['feat'] = grid_anom_j - rolling_OLS(grid_anom_j ~ weather_i)")
    a("                          → the part of grid deviation NOT explained by weather")
    a("")
    a(sep)

    hdr = (
        f"{'Rk':<5} {'W×G':>5}  {'combination':<50} "
        f"{'r_cross':>8} {'r2_crs':>7} {'freq_%':>7} "
        f"{'r_bias':>8} {'bias_lft':>9} "
        f"{'base_r':>7} {'gain':>7} "
        f"{'hit%':>6} {'yr_st':>6} {'yr_rng':>7} {'yr_min':>7} "
        f"{'r_fresh':>8} {'r_stale':>8} {'stale_lft':>10} {'p_cross':>12}"
    )
    a(hdr)
    a(thin)

    for rank, r in enumerate(results_final, 1):
        combo_str = r["combination"]
        if len(combo_str) > 48:
            combo_str = combo_str[:45] + "..."

        n_w       = r.get("n_weather", "?")
        n_g       = r.get("n_grid", "?")
        wxg       = f"{n_w}×{n_g}"
        r_cross   = r.get(r_key, np.nan)
        r2_cross  = r.get(r2_key, np.nan)
        freq_pct  = r.get(freq_key, np.nan)
        r_bias      = r.get("r_bias_heat", np.nan)
        bias_lift   = r.get("bias_lift_heat", np.nan)
        base_r      = r.get(baseline_key, np.nan)
        gain        = r.get(gain_key, np.nan)
        hit_rate    = r.get("hit_rate_heat", np.nan)
        yr_stable   = "Y" if r.get("year_stable", False) else "N"
        yr_range    = r.get("year_gain_range", np.nan)
        yr_min      = r.get("year_gain_min", np.nan)
        r_fresh     = r.get("r_at_fresh", np.nan)
        r_stale     = r.get("r_at_stale", np.nan)
        stale_lift  = r.get("staleness_lift", np.nan)
        p_season    = r.get(p_key, np.nan)

        hit_str = f"{hit_rate*100:>5.1f}%" if not (isinstance(hit_rate, float) and np.isnan(hit_rate)) else f"{'nan':>6}"

        a(
            f"{rank:<5} {wxg:>5}  {combo_str:<50} "
            f"{_fmt(r_cross, 8)} {_fmt(r2_cross, 7)} {_fmt(freq_pct, 7, 1)} "
            f"{_fmt(r_bias, 8)} {_fmt(bias_lift, 9)} "
            f"{_fmt(base_r, 7)} {_fmt(gain, 7)} "
            f"{hit_str} {yr_stable:>6} {_fmt(yr_range, 7)} {_fmt(yr_min, 7)} "
            f"{_fmt(r_fresh, 8)} {_fmt(r_stale, 8)} {_fmt(stale_lift, 10)} "
            f"{_fmt(p_season, 12, 6)}"
        )

        # Per-year gains
        year_gains = r.get("year_gains", {})
        if year_gains:
            a("  years: " + "  ".join(
                f"{yr}={g:+.3f}" for yr, g in sorted(year_gains.items())
            ))

        # Per-regime gains
        regime_gains = r.get("regime_gains", {})
        if regime_gains:
            a("  regime: " + "  ".join(
                f"{reg}={g:+.3f}" for reg, g in sorted(regime_gains.items())
            ))

    a(thin)
    a(f"Total features after all filters: {len(results_final)}")
    a(sep)

    text = "\n".join(lines)
    print(text)

    out_path.write_text(text, encoding="utf-8")
    print(f"\nReport saved: {out_path}")


def main():
    script_dir  = Path(__file__).resolve().parent
    default_cfg = script_dir.parent / "config" / "st_forecast.yaml"

    parser = argparse.ArgumentParser(
        description="Weather N-way interaction discovery with regime-aware stationarization"
    )
    parser.add_argument("--config",    default=str(default_cfg))
    parser.add_argument("--start",    default=None,
                        help="Override training start date (min 2018-01-01)")
    parser.add_argument("--max-combo-size", type=int, default=3,
                        help=(
                            "Maximum number of variables in one combination. "
                            "E.g. 3 = test 1-var, 2-var, and 3-var products. "
                            "4 = also 4-var products (~5 min), 5 = ~30 min, 6 = hours. "
                            "There is no hardcoded upper limit — runtime is the only constraint. "
                            "Default: 3."
                        ))
    parser.add_argument("--max-weather-vars", type=int, default=2,
                        help="Max weather variables per combo (default: 2). "
                             "Each combo must have ≥1 weather AND ≥1 grid var.")
    parser.add_argument("--max-grid-vars", type=int, default=2,
                        help="Max grid variables per combo (default: 2). "
                             "Each combo must have ≥1 weather AND ≥1 grid var.")
    parser.add_argument("--use-revisions", action="store_true", default=False,
                        help="Add GFS publication-cycle revision variables (diff6) to the "
                             "weather input pool alongside anomalies. Revision vars are named "
                             "{base}_rev6 and approximate the forecast surprise between "
                             "consecutive GFS publications. Increases combo count significantly. "
                             "Default: off (anomalies only).")
    parser.add_argument("--sig-threshold", type=float, default=0.05,
                        help="Significance cutoff applied per season; combos dropped "
                             "before subset elimination (default: 0.05)")
    parser.add_argument("--min-gain", type=float, default=0.01,
                        help="Minimum gain to keep per season. Gain is improvement in "
                             "|Spearman r| over the best single variable. "
                             "0.01 = 1%% improvement floor — below this is noise. "
                             "Applied after significance filter, before subset elimination. "
                             "(default: 0.01)")
    parser.add_argument("--mc-threshold", type=float, default=0.85,
                        help="Multicollinearity Spearman |r| cutoff (default: 0.85)")
    parser.add_argument("--mc-keep-top", type=int, default=0,
                        help="Stop multicollinearity pruning once this many features are kept. "
                             "0 = no limit (full run, slow). "
                             "Recommended: 500-2000 since you hand-pick the final list anyway.")
    parser.add_argument("--workers", type=int,
                        default=max(1, (os.cpu_count() or 1) - 1),
                        help="Parallel workers for combination testing. "
                             "Default: CPU count − 1. Set to 1 to disable multiprocessing.")
    args = parser.parse_args()

    cfg        = load_config(args.config)
    db_path    = get_db_path(cfg, args.config)
    start_date = args.start or cfg["training"]["start_date"]
    end_date   = pd.Timestamp.now().strftime("%Y-%m-%d")
    report_dir = get_report_dir(args.config)

    print("=" * 70)
    print("WEATHER × GRID FUNDAMENTAL BIAS DISCOVERY")
    print(f"Period          : {start_date} to {end_date}")
    print(f"Weather vars    : {len(WEATHER_VARS)}  (anomalies)")
    print(f"Revision vars   : {'enabled (diff6 of ' + str(len(REVISION6_BASE_VARS)) + ' vars)' if args.use_revisions else 'disabled (pass --use-revisions to enable)'}")
    print(f"Grid vars       : {len(GRID_VARS)}")
    print(f"Max combo size  : {args.max_combo_size}  (≤{args.max_weather_vars}W + ≤{args.max_grid_vars}G per combo)")
    print(f"Workers         : {args.workers}  (combination testing)")
    print(f"Sig threshold   : p < {args.sig_threshold}  (per season)")
    print(f"Min gain        : gain >= {args.min_gain}  (1% improvement floor, per season)")
    print(f"MC threshold    : |r| > {args.mc_threshold}")
    print(f"MC keep top     : {args.mc_keep_top if args.mc_keep_top > 0 else 'unlimited'}")
    print(f"DB              : {db_path}")
    print("=" * 70)

    conn = sqlite3.connect(db_path)

    print("\n[1/8] Loading weather data...")
    weather = load_weather_from_db(conn, start_date)
    if weather is None:
        print("  weather_gfs not found — fetching from GFS API...")
        weather = fetch_weather_api(start_date, end_date)
    if weather.empty:
        print("ERROR: no weather data available. Exiting.")
        conn.close()
        return

    weather = weather[[c for c in WEATHER_VARS if c in weather.columns]]
    print(f"  Variables present: {len(weather.columns)}/{len(WEATHER_VARS)}")
    missing_w = set(WEATHER_VARS) - set(weather.columns)
    if missing_w:
        print(f"  Missing: {missing_w}")

    print("\n[2/8] Loading grid fundamental variables...")
    grid_raw = load_grid_vars(conn, start_date)

    print("\n[3/8] Loading price and stationarizing...")
    price_resid, regime_labels, statz_desc = load_price_residual(conn, start_date)
    conn.close()

    print("\n[4/8] Computing monthly anomalies (weather + grid)...")
    weather_anom = compute_monthly_anomalies(weather)
    grid_anom    = compute_monthly_anomalies(grid_raw)
    print(f"  Weather anomalies: {len(weather_anom.columns)} vars")
    print(f"  Grid anomalies   : {len(grid_anom.columns)} vars  "
          f"({list(grid_anom.columns)})")

    if args.use_revisions:
        # Compute diff(6) revisions for key vars, then take monthly anomalies.
        # Monthly mean of diff(6) ≈ 0 so this is nearly a no-op, but keeps
        # the stationarization pipeline consistent.
        rev_raw  = compute_weather_revisions(weather)
        rev_anom = compute_monthly_anomalies(rev_raw)
        n_rev    = rev_anom.notna().any(axis=1).sum()
        # Drop first 6 rows which are NaN by definition of diff(6)
        rev_anom = rev_anom.dropna(how="all")
        print(f"  Revision vars    : {len(rev_anom.columns)} vars  "
              f"({len(rev_anom):,} non-NaN rows)")
        # Concat revision anomalies into weather_anom.
        # Column names are {base}_rev6 — distinct from base anomaly columns.
        weather_anom = pd.concat([weather_anom, rev_anom], axis=1)
        print(f"  Total weather pool (anomaly + revision): "
              f"{len(weather_anom.columns)} vars")

    _n_w_pool = len(weather_anom.columns)
    _n_g_pool = len(grid_anom.columns)
    n_cross = sum(
        1 for nw in range(1, args.max_weather_vars + 1)
        for ng in range(1, args.max_grid_vars + 1)
        if nw + ng <= args.max_combo_size
        for _ in itertools.combinations(range(_n_w_pool), nw)
        for _ in itertools.combinations(range(_n_g_pool), ng)
    )
    print(f"\n[5/8] Testing cross-domain combos "
          f"(≤{args.max_weather_vars}W × ≤{args.max_grid_vars}G, "
          f"total size ≤{args.max_combo_size}) — "
          f"up to {n_cross:,} possible")

    results, stats = run_discovery(
        weather_anom, grid_anom, price_resid,
        args.max_combo_size, args.max_weather_vars, args.max_grid_vars,
        args.workers,
    )

    if not results:
        print("No valid combinations found. Exiting.")
        return

    def _run_season_pipeline(
        all_results: list[dict],
        season_label: str,
        p_key: str,
        gain_key: str,
        min_gain: float,
        sig_threshold: float,
    ) -> tuple[list, int, int, int]:
        """
        Run significance → gain filter → subset elimination → multicollinearity
        for one season. Returns (final_results, n_after_sig, n_after_gain, n_after_subset).
        """
        print(f"\n── {season_label} pipeline ──")

        # Significance filter
        sig = [r for r in all_results
               if not (isinstance(r.get(p_key), float) and np.isnan(r.get(p_key, np.nan)))
               and r.get(p_key, 1.0) < sig_threshold
               and not (isinstance(r.get(gain_key), float) and np.isnan(r.get(gain_key, np.nan)))]
        n_after_sig = len(sig)
        print(f"  Significance ({p_key} < {sig_threshold}): "
              f"{len(all_results):,} → {n_after_sig:,}")

        if not sig:
            print(f"  No significant combinations. Skipping {season_label} report.")
            return [], 0, 0, 0

        # Gain filter
        gained = [r for r in sig if r.get(gain_key, -np.inf) >= min_gain]
        n_after_gain = len(gained)
        print(f"  Gain filter ({gain_key} >= {min_gain}): "
              f"{n_after_sig:,} → {n_after_gain:,}")

        if not gained:
            print(f"  No combinations above min_gain. Skipping {season_label} report.")
            return [], n_after_sig, 0, 0

        # Subset elimination
        print(f"  Subset elimination ({n_after_gain:,} candidates)...")
        after_subset = eliminate_subsets(gained, gain_key=gain_key)
        n_after_subset = len(after_subset)
        print(f"  Subset: {n_after_gain:,} → {n_after_subset:,}")

        # Multicollinearity — combine weather + grid anomalies into one frame
        all_anom = pd.concat([weather_anom, grid_anom], axis=1)
        print(f"  Multicollinearity (|r| > {args.mc_threshold}, "
              f"{n_after_subset:,} candidates)...")
        final = eliminate_multicollinear(
            after_subset, all_anom, price_resid,
            args.mc_threshold, args.mc_keep_top,
            gain_key=gain_key,
        )
        return final, n_after_sig, n_after_gain, n_after_subset

    print(f"\n[6/8] Winter pipeline (Oct–May)...")
    winter_final, w_sig, w_gain, w_subset = _run_season_pipeline(
        results, "WINTER (Oct–May)", "p_heating", "gain_heating",
        args.min_gain, args.sig_threshold,
    )

    print(f"\n[7/8] Summer pipeline (Jun–Sep)...")
    summer_final, s_sig, s_gain, s_subset = _run_season_pipeline(
        results, "SUMMER (Jun–Sep)", "p_non_heating", "gain_cooling",
        args.min_gain, args.sig_threshold,
    )

    all_survivors = list({id(r): r for r in winter_final + summer_final}.values())
    if all_survivors:
        print(f"\n[8/8] Enriching {len(all_survivors):,} survivors "
              f"(hit_rate | year_stability | regime_split | bias_lift)...")
        enrich_results(all_survivors, weather_anom, grid_anom, price_resid, regime_labels)
    else:
        print("\n[8/8] No survivors to enrich.")

    shared_kw = dict(
        stats=stats,
        start_date=start_date,
        end_date=end_date,
        stationarize_desc=statz_desc,
        max_combo_size=args.max_combo_size,
        sig_threshold=args.sig_threshold,
        min_gain=args.min_gain,
        mc_threshold=args.mc_threshold,
    )

    if winter_final:
        print(f"\n{'='*70}")
        print("[8/8] WINTER REPORT")
        _write_season_report(
            results_final=winter_final,
            season="WINTER (Oct–May)",
            gain_key="gain_heating",
            r_key="r_heating",
            p_key="p_heating",
            r2_key="r2_heating",
            freq_key="freq_heat_pct",
            baseline_key="baseline_r",
            n_after_sig=w_sig,
            n_after_gain=w_gain,
            n_after_subset=w_subset,
            out_path=report_dir / "interaction_discovery_winter.txt",
            **shared_kw,
        )

    if summer_final:
        print(f"\n{'='*70}")
        print("[8/8] SUMMER REPORT")
        _write_season_report(
            results_final=summer_final,
            season="SUMMER (Jun–Sep)",
            gain_key="gain_cooling",
            r_key="r_non_heating",
            p_key="p_non_heating",
            r2_key="r2_cooling",
            freq_key="freq_cool_pct",
            baseline_key="baseline_r_cool",
            n_after_sig=s_sig,
            n_after_gain=s_gain,
            n_after_subset=s_subset,
            out_path=report_dir / "interaction_discovery_summer.txt",
            **shared_kw,
        )


if __name__ == "__main__":
    mp.freeze_support()   # required for Windows multiprocessing with frozen executables
    main()
