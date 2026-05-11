"""
AESO/ST_Forecast/analysis/weather_significance.py

Statistical validation of Open-Meteo weather variables against pool price.

Two modes:
  Default  : test individual variables (Spearman r, mutual info, XGB importance)
  --interactions : test all N-way products (2-way up to --max-order), stratified
                   by season. Reports combinations where the product is more
                   correlated with price than any single variable in the group.
                   No limit on combination size — the data decides what matters.

DATA SOURCE — LOOK-AHEAD SAFETY
================================
Uses the Open-Meteo HISTORICAL FORECAST API (GFS Seamless), NOT ERA5 reanalysis.

Why this matters for backtest integrity:
  - ERA5 is a retrospective reanalysis that blends observations made AFTER the fact.
    Using it in training gives the model weather data that was never available in
    real-time — a subtle optimistic bias.
  - GFS Historical Forecast contains what the GFS model actually predicted at each
    historical hour. This is the same data source used in live prediction, ensuring
    train/live consistency.

GFS publication schedule (Alberta MST = UTC-7):
  00Z run -> published ~03:30Z = 20:30 MST previous day
  06Z run -> published ~09:30Z = 02:30 MST
  12Z run -> published ~15:30Z = 08:30 MST
  18Z run -> published ~21:30Z = 14:30 MST

At any Alberta hour the worst-case GFS forecast age is ~9 hours (12Z run used
until 21:30 MST). Weather features at row HE(T) were therefore published before
HE(T) started, making them safe to use as features predicting HE(T+1) or HE(T+2).

LIMITATION: GFS historical only available from 2018-01-01. Ensure training start
date is >= 2018-01-01. Script will warn and clip if not.

VARIABLES TESTED
================
Only variables confirmed to return non-null data for Alberta from the GFS
historical API are included. The following were tested and excluded:
  - wind_speed_180m       : all null in GFS historical
  - precipitation_probability : all null in GFS historical

Usage:
    python analysis/weather_significance.py --config config/st_forecast.yaml
    python analysis/weather_significance.py --config config/st_forecast.yaml --start 2022-01-01
    python analysis/weather_significance.py --config config/st_forecast.yaml --interactions
    python analysis/weather_significance.py --config config/st_forecast.yaml --interactions --max-order 3 --top 50
    python analysis/weather_significance.py --config config/st_forecast.yaml --interactions --max-order 5 --top 100
    Note: runtime grows with --max-order (order=3: ~seconds, order=4: ~minutes, order=5: ~10-15min)
"""

import argparse
import itertools
import json
import sqlite3
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import spearmanr
from sklearn.feature_selection import mutual_info_regression
from xgboost import XGBRegressor

# Variables confirmed available in GFS historical API for Alberta
# wind_speed_100m is now included (not available in ERA5 archive)
WEATHER_VARS = [
    "temperature_2m",
    "relative_humidity_2m",
    "dew_point_2m",
    "apparent_temperature",
    "precipitation",
    "rain",
    "snowfall",
    "snow_depth",
    "weather_code",
    "pressure_msl",
    "surface_pressure",
    "cloud_cover",
    "cloud_cover_low",
    "cloud_cover_mid",
    "cloud_cover_high",
    "visibility",
    "vapour_pressure_deficit",
    "wind_speed_10m",
    "wind_speed_80m",
    "wind_speed_100m",        # hub-height — not in ERA5, available here
    "wind_speed_120m",
    "wind_direction_10m",
    "wind_direction_80m",
    "wind_direction_120m",
    "wind_gusts_10m",
    "shortwave_radiation",
    "direct_radiation",
    "diffuse_radiation",
    "direct_normal_irradiance",
    "cape",
    "freezing_level_height",
    "sunshine_duration",
    "is_day",
]

LAT, LON    = 51.0, -113.5   # Central Alberta
GFS_MIN_DATE = "2018-01-01"  # GFS historical not available before this
FORECAST_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"
CHUNK_DAYS   = 90            # conservative chunk size for this API


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def get_db_path(cfg, config_path):
    raw  = cfg.get("db_path", "../data/sqlite/cache.db")
    base = Path(config_path).parent.parent
    return (base / raw).resolve()


def fetch_weather_chunk(start: str, end: str) -> pd.DataFrame:
    """
    Fetch one date chunk from GFS Historical Forecast API.

    model=gfs_seamless: Open-Meteo stitches successive GFS runs into a
    seamless time series — each hour uses the most recently published run,
    matching what would have been available in real-time. No look-ahead.
    """
    params = {
        "latitude":   LAT,
        "longitude":  LON,
        "start_date": start,
        "end_date":   end,
        "hourly":     ",".join(WEATHER_VARS),
        "timezone":   "America/Edmonton",
        "models":     "gfs_seamless",
    }
    url = FORECAST_URL + "?" + urllib.parse.urlencode(params)
    with urllib.request.urlopen(url, timeout=30) as r:
        data = json.loads(r.read())

    hourly = data["hourly"]
    df = pd.DataFrame(hourly)
    df["time"] = pd.to_datetime(df["time"])
    df = df.set_index("time")
    return df


def fetch_weather(start_date: str, end_date: str) -> pd.DataFrame:
    """Fetch full range in chunks, respecting GFS historical availability."""
    # GFS historical floor
    if start_date < GFS_MIN_DATE:
        print(f"  WARNING: GFS historical not available before {GFS_MIN_DATE}. "
              f"Clipping start from {start_date} to {GFS_MIN_DATE}.")
        start_date = GFS_MIN_DATE

    dates  = pd.date_range(start_date, end_date, freq=f"{CHUNK_DAYS}D")
    chunks = []

    for i, chunk_start in enumerate(dates):
        chunk_end = min(chunk_start + pd.Timedelta(days=CHUNK_DAYS - 1),
                        pd.Timestamp(end_date))
        s = chunk_start.strftime("%Y-%m-%d")
        e = chunk_end.strftime("%Y-%m-%d")
        print(f"  Fetching GFS weather {s} to {e}  ({i+1}/{len(dates)})")
        try:
            chunks.append(fetch_weather_chunk(s, e))
            time.sleep(0.3)
        except Exception as ex:
            print(f"    WARNING: chunk failed — {ex}")

    return pd.concat(chunks).sort_index() if chunks else pd.DataFrame()


def load_pool_price(conn, start_date):
    """Load hourly pool price from features table."""
    df = pd.read_sql(
        "SELECT interval_ts, pool_price FROM features "
        "WHERE interval_ts >= ? ORDER BY interval_ts",
        conn,
        params=(start_date,),
        index_col="interval_ts",
        parse_dates=["interval_ts"],
    )
    df.index = df.index.tz_localize(None)
    return df


def run_significance(weather: pd.DataFrame, prices: pd.DataFrame):
    """
    Join weather + price, compute three independent significance measures:
      1. Spearman r  — monotonic relationship (rank-based, robust to outliers)
      2. Mutual info — any non-linear relationship (model-free)
      3. XGBoost imp — predictive contribution in a tree model (handles collinearity)

    Look-ahead note: weather at row T (GFS forecast published before T) is
    joined to pool_price at T. The model then trains on (weather_T -> price_T).
    The ST model uses (weather_T -> price_T+1 / price_T+2), so the feature
    is one step OLDER than the target. No look-ahead.
    """
    joined = weather.join(prices, how="inner").dropna(subset=["pool_price"])
    y      = joined["pool_price"].values
    print(f"\nJoined dataset: {len(joined):,} hours")

    X_cols = [c for c in weather.columns if c in joined.columns]
    X      = joined[X_cols].infer_objects(copy=False).fillna(0).values

    # Spearman correlation
    print("Computing Spearman correlations...")
    spearman = {}
    for col in X_cols:
        col_vals = joined[col].infer_objects(copy=False).fillna(0)
        if col_vals.nunique() < 2:
            spearman[col] = (float("nan"), float("nan"))
        else:
            r, p = spearmanr(col_vals, y)
            spearman[col] = (r, p)

    # Mutual information
    print("Computing mutual information...")
    mi     = mutual_info_regression(X, y, random_state=42)
    mi_map = dict(zip(X_cols, mi))

    # XGBoost importance
    print("Fitting XGBoost for feature importance...")
    model = XGBRegressor(
        n_estimators=200, max_depth=4, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        tree_method="hist", random_state=42, verbosity=0,
    )
    model.fit(X, y)
    xgb_imp = dict(zip(X_cols, model.feature_importances_))

    results = []
    for col in X_cols:
        r, p = spearman[col]
        sig = "" if (p != p) else ("***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else "")))
        results.append({
            "variable":        col,
            "spearman_r":      round(r, 4) if r == r else float("nan"),
            "p_value":         round(p, 4) if p == p else float("nan"),
            "sig":             sig,
            "mutual_info":     round(mi_map[col], 4),
            "xgb_importance":  round(xgb_imp.get(col, 0), 4),
        })

    df = pd.DataFrame(results)
    df = df.sort_values("xgb_importance", ascending=False).reset_index(drop=True)
    df.index += 1
    return joined, df


def print_table(results):
    print("\n" + "=" * 78)
    print(f"{'Rank':<5} {'Variable':<30} {'Spearman r':>10} {'p-value':>9} "
          f"{'Sig':>4} {'Mut.Info':>9} {'XGB Imp':>8}")
    print("=" * 78)
    for rank, row in results.iterrows():
        p_str = f"{row['p_value']:>9.4f}" if row['p_value'] == row['p_value'] else f"{'nan':>9}"
        r_str = f"{row['spearman_r']:>10.4f}" if row['spearman_r'] == row['spearman_r'] else f"{'nan':>10}"
        print(
            f"{rank:<5} {row['variable']:<30} {r_str} {p_str} "
            f"{row['sig']:>4} {row['mutual_info']:>9.4f} {row['xgb_importance']:>8.4f}"
        )
    print("\nSig codes:  *** p<0.001   ** p<0.01   * p<0.05")


def save_outputs(results, joined, start_date, end_date, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_path = out_dir / "weather_significance.csv"
    results.to_csv(csv_path)

    txt_path = out_dir / "weather_significance.txt"
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("Weather Significance Test\n")
        f.write(f"Source  : GFS Seamless Historical Forecast (Open-Meteo)\n")
        f.write(f"Period  : {start_date} to {end_date}\n")
        f.write(f"Location: lat={LAT} lon={LON} (Central Alberta)\n")
        f.write(f"Hours   : {len(joined):,}\n")
        f.write("\nLook-ahead safety:\n")
        f.write("  GFS publishes 4x/day (00/06/12/18 UTC), available ~3.5h after run.\n")
        f.write("  Worst-case forecast age at any Alberta hour: ~9h.\n")
        f.write("  Weather at T was published before T started -> safe for predicting T+1/T+2.\n")
        f.write("  Historical forecast used (not ERA5) -> matches live prediction data source.\n")
        f.write("\n" + "=" * 78 + "\n")
        f.write(f"{'Rank':<5} {'Variable':<30} {'Spearman r':>10} {'p-value':>9} "
                f"{'Sig':>4} {'Mut.Info':>9} {'XGB Imp':>8}\n")
        f.write("=" * 78 + "\n")
        for rank, row in results.iterrows():
            p_str = f"{row['p_value']:>9.4f}" if row['p_value'] == row['p_value'] else f"{'nan':>9}"
            r_str = f"{row['spearman_r']:>10.4f}" if row['spearman_r'] == row['spearman_r'] else f"{'nan':>10}"
            f.write(
                f"{rank:<5} {row['variable']:<30} {r_str} {p_str} "
                f"{row['sig']:>4} {row['mutual_info']:>9.4f} {row['xgb_importance']:>8.4f}\n"
            )
        f.write("\nSig codes:  *** p<0.001   ** p<0.01   * p<0.05\n")
        f.write("\nTop 10 by XGBoost importance:\n")
        for rank, row in results.head(10).iterrows():
            f.write(f"  {rank:>2}. {row['variable']:<30} XGB={row['xgb_importance']:.4f}  "
                    f"r={row['spearman_r']:+.3f}  MI={row['mutual_info']:.4f}\n")

    print(f"\nResults saved:")
    print(f"  CSV : {csv_path}")
    print(f"  Text: {txt_path}")


HEATING_MONTHS = [10, 11, 12, 1, 2, 3, 4, 5]   # Oct–May


def run_interaction_significance(
    joined: pd.DataFrame, weather_cols: list, top_n: int = 50, max_order: int = 3
) -> pd.DataFrame:
    """
    For every combination of 2..max_order weather variables, test whether their
    product has higher |Spearman r| with pool_price than the best single variable
    in that combination.

    No combination size is assumed — the data decides what matters.
    Stratified by:
      full        — all months
      heating     — Oct–May (cold/snow/dark interactions; Alberta late-season snow included)
      non_heating — Jun–Sep (baseline: interactions should be weak here)

    Key metric: gain_heating = |r(product, price)| − max(|r_individual|) in heating season.
    A combination with high gain_heating and near-zero gain_non_heating is a genuine
    winter-only interaction (not just correlated because of seasonal level effects).

    Runtime warning:
      order=2: C(N,2) combos  — seconds
      order=3: C(N,3) combos  — ~10–30s
      order=4: C(N,4) combos  — ~2–5 min
      order=5: C(N,5) combos  — ~10–15 min

    Returns DataFrame sorted by gain_heating descending, capped at top_n rows.
    """
    y_all = joined["pool_price"].values
    is_heating = np.isin(joined.index.month, HEATING_MONTHS)
    non_heat   = ~is_heating

    # Pre-compute individual |Spearman r| (full dataset) — used as baseline
    print("  Pre-computing individual correlations...")
    indiv_r: dict[str, float] = {}
    for col in weather_cols:
        if col not in joined.columns or joined[col].nunique() < 2:
            indiv_r[col] = 0.0
        else:
            r, _ = spearmanr(joined[col].fillna(0).values, y_all)
            indiv_r[col] = abs(r)

    results = []

    for order in range(2, max_order + 1):
        combos = list(itertools.combinations(
            [c for c in weather_cols if c in joined.columns], order
        ))
        total = len(combos)
        print(f"  Order {order}: {total:,} combinations...")

        for i, combo in enumerate(combos):
            if i % 2000 == 0 and i > 0:
                print(f"    ... {i:,}/{total:,}")

            # Product of all variables in the combination
            product = np.ones(len(joined))
            for col in combo:
                product = product * joined[col].fillna(0).values

            # Skip if product is effectively constant (e.g. all-zero overlap)
            if np.std(product) < 1e-9:
                continue

            r_full, p_full = spearmanr(product, y_all)

            if is_heating.sum() >= 30:
                r_heat, p_heat = spearmanr(product[is_heating], y_all[is_heating])
            else:
                r_heat, p_heat = np.nan, np.nan

            if non_heat.sum() >= 30:
                r_cool, p_cool = spearmanr(product[non_heat], y_all[non_heat])
            else:
                r_cool, p_cool = np.nan, np.nan

            baseline     = max(indiv_r.get(c, 0.0) for c in combo)
            gain_heating = (abs(r_heat) - baseline) if not np.isnan(r_heat) else np.nan
            gain_cool    = (abs(r_cool) - baseline) if not np.isnan(r_cool) else np.nan

            results.append({
                "order":           order,
                "combination":     " × ".join(combo),
                "r_full":          round(r_full,  4),
                "p_full":          round(p_full,  6),
                "r_heating":       round(r_heat,  4) if not np.isnan(r_heat) else np.nan,
                "p_heating":       round(p_heat,  6) if not np.isnan(p_heat) else np.nan,
                "r_non_heating":   round(r_cool,  4) if not np.isnan(r_cool) else np.nan,
                "baseline_r":      round(baseline, 4),
                "gain_full":       round(abs(r_full) - baseline, 4),
                "gain_heating":    round(gain_heating, 4) if not np.isnan(gain_heating) else np.nan,
                "gain_non_heating":round(gain_cool,    4) if not np.isnan(gain_cool)    else np.nan,
            })

    df = pd.DataFrame(results)
    df = df.sort_values("gain_heating", ascending=False).reset_index(drop=True)
    df.index += 1
    return df.head(top_n)


def _fmt(val, width, decimals=4):
    """Format float or nan for tabular output."""
    if isinstance(val, float) and np.isnan(val):
        return f"{'nan':>{width}}"
    return f"{val:>{width}.{decimals}f}"


def print_interaction_table(df: pd.DataFrame) -> None:
    print("\n" + "=" * 110)
    print(f"{'Rk':<4} {'N':>2}  {'combination':<60} "
          f"{'r_heat':>7} {'r_cool':>7} {'baseline':>9} {'gain_heat':>10}")
    print("=" * 110)
    for rank, row in df.iterrows():
        combo = str(row["combination"])
        if len(combo) > 58:
            combo = combo[:55] + "..."
        print(
            f"{rank:<4} {int(row['order']):>2}  {combo:<60} "
            f"{_fmt(row['r_heating'], 7)} {_fmt(row['r_non_heating'], 7)} "
            f"{_fmt(row['baseline_r'], 9)} {_fmt(row['gain_heating'], 10)}"
        )
    print("\nHeating season : Oct–May")
    print("gain_heating   = |r(product, price)| − max(|r_individual|) in heating season")
    print("Positive gain  = combination adds predictive power beyond the best single variable.")
    print("High gain_heat + low gain_non_heating = winter-specific interaction.")


def save_interaction_outputs(df: pd.DataFrame, start_date: str, end_date: str,
                             out_dir: Path, max_order: int) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "weather_interactions.csv"
    df.to_csv(csv_path)

    txt_path = out_dir / "weather_interactions.txt"
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("Weather N-way Interaction Significance Test\n")
        f.write(f"Period       : {start_date} to {end_date}\n")
        f.write(f"Location     : lat={LAT} lon={LON} (Central Alberta)\n")
        f.write(f"Max order    : {max_order} variables per combination\n")
        f.write(f"Heating season: Oct–May\n\n")
        f.write("Metric: gain_heating = |r(product, price)| − max(|r_individual|) in Oct–May\n")
        f.write("Interpretation:\n")
        f.write("  gain_heating > 0.02 : combination adds meaningful signal in heating season\n")
        f.write("  gain_non_heating ≈ 0 : interaction is winter-specific (not summer noise)\n")
        f.write("  gain_heating ≈ gain_non_heating : year-round interaction\n\n")
        f.write("HOW TO USE THIS OUTPUT\n")
        f.write("======================\n")
        f.write("1. Look at top combinations by gain_heating.\n")
        f.write("2. Confirm p_heating < 0.01 (statistically significant).\n")
        f.write("3. Compare gain_heating vs gain_non_heating — high contrast = winter-only.\n")
        f.write("4. For validated combinations, add product column to build_features_rt.py\n")
        f.write("   and register in st_forecast.yaml under weather_interactions.\n\n")
        f.write("=" * 115 + "\n")
        f.write(f"{'Rk':<4} {'N':>2}  {'combination':<60} "
                f"{'r_heat':>7} {'r_cool':>7} {'baseline':>9} {'gain_heat':>10}\n")
        f.write("=" * 115 + "\n")
        for rank, row in df.iterrows():
            combo = str(row["combination"])
            if len(combo) > 58:
                combo = combo[:55] + "..."
            f.write(
                f"{rank:<4} {int(row['order']):>2}  {combo:<60} "
                f"{_fmt(row['r_heating'], 7)} {_fmt(row['r_non_heating'], 7)} "
                f"{_fmt(row['baseline_r'], 9)} {_fmt(row['gain_heating'], 10)}\n"
            )

    print(f"\nInteraction results saved:")
    print(f"  CSV : {csv_path}")
    print(f"  Text: {txt_path}")


def main():
    script_dir  = Path(__file__).resolve().parent
    default_cfg = script_dir.parent / "config" / "st_forecast.yaml"

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(default_cfg))
    parser.add_argument("--start",  default=None,
                        help="Override start date (min 2018-01-01 for GFS historical)")
    parser.add_argument("--interactions", action="store_true",
                        help="Run N-way interaction discovery instead of individual tests")
    parser.add_argument("--max-order", type=int, default=3,
                        help="Maximum number of variables per combination (default: 3). "
                             "Runtime: order=3 ~seconds, order=4 ~minutes, order=5 ~10-15min")
    parser.add_argument("--top", type=int, default=50,
                        help="Number of top combinations to report (default: 50)")
    args = parser.parse_args()

    cfg        = load_config(args.config)
    db_path    = get_db_path(cfg, args.config)
    start_date = args.start or cfg["training"]["start_date"]
    end_date   = pd.Timestamp.now().strftime("%Y-%m-%d")

    print("Weather Significance Test")
    print(f"Source    : GFS Seamless Historical Forecast (Open-Meteo)")
    print(f"Period    : {start_date} to {end_date}")
    print(f"Location  : lat={LAT} lon={LON} (Central Alberta)")
    print(f"Variables : {len(WEATHER_VARS)}")
    print(f"DB        : {db_path}")
    if args.interactions:
        print(f"Mode      : N-way interaction discovery (max_order={args.max_order}, top {args.top})")
    print()
    print("Look-ahead safety: GFS historical publishes what GFS actually predicted")
    print("at each historical hour — not ERA5 reanalysis. Safe for backtest.")
    print()

    print("Fetching GFS historical weather data...")
    weather = fetch_weather(start_date, end_date)
    if weather.empty:
        print("ERROR: no weather data fetched")
        return
    print(f"Weather rows: {len(weather):,}")

    conn   = sqlite3.connect(db_path)
    prices = load_pool_price(conn, start_date)
    conn.close()
    print(f"Price rows : {len(prices):,}")

    out_dir = script_dir.parent / "reports" / "weather"

    if args.interactions:
        joined = weather.join(prices, how="inner").dropna(subset=["pool_price"])
        print(f"\nJoined dataset: {len(joined):,} hours")
        weather_cols = [c for c in WEATHER_VARS if c in joined.columns]
        interaction_df = run_interaction_significance(
            joined, weather_cols, top_n=args.top, max_order=args.max_order
        )
        print_interaction_table(interaction_df)
        save_interaction_outputs(interaction_df, start_date, end_date, out_dir, args.max_order)
    else:
        joined, results = run_significance(weather, prices)
        print_table(results)

        print("\nTop 10 by XGBoost importance:")
        for rank, row in results.head(10).iterrows():
            print(f"  {rank:>2}. {row['variable']:<30} XGB={row['xgb_importance']:.4f}  "
                  f"r={row['spearman_r']:+.3f}")

        save_outputs(results, joined, start_date, end_date, out_dir)


if __name__ == "__main__":
    main()
