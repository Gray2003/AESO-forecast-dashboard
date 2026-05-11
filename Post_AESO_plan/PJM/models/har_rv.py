"""
models/har_rv.py — Heterogeneous Autoregressive Realised Volatility

Decomposes realised variance into daily/weekly/monthly components.
Complements GARCH(1,1) by capturing long-memory volatility structure.

Ref: D3 Corsi (2009), D4 Boudt et al. (2011) periodicity filter

Usage:
    python models/har_rv.py --config config/aeso_current.yaml --fit
"""

import argparse
import json
import os
import sqlite3
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from loguru import logger
from scipy import stats

DB_PATH = Path(os.environ.get("POWER_TRADING_DB", "data/sqlite/cache.db"))


def load_prices(conn, start_date="2015-01-01", end_date=None):
    if end_date:
        rows = conn.execute(
            "SELECT interval_ts, pool_price FROM features "
            "WHERE interval_ts >= ? AND interval_ts < ? ORDER BY interval_ts",
            (start_date, end_date)
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT interval_ts, pool_price FROM features "
            "WHERE interval_ts >= ? ORDER BY interval_ts",
            (start_date,)
        ).fetchall()
    ts = [pd.to_datetime(r[0]) for r in rows]
    vals = [float(r[1]) for r in rows]
    return pd.Series(vals, index=ts, name="pool_price")


def compute_realised_variance(prices, window=24):
    """Compute realised variance from hourly log returns over daily windows."""
    floored = prices.clip(lower=1.0)
    log_ret = np.log(floored).diff().dropna()
    # Daily RV = sum of squared hourly returns over 24h window
    rv = log_ret.pow(2).rolling(window, min_periods=window // 2).sum()
    return rv.dropna()


def boudt_croux_laurent_filter(rv, period=24):
    """
    Periodicity filter per Boudt-Croux-Laurent (2011).
    Removes intraday seasonality from realised variance using
    weighted standard deviation (WSD) estimator.
    """
    # Estimate hourly periodicity pattern
    hours = rv.index.hour
    hourly_median = rv.groupby(hours).transform("median")
    global_median = rv.median()
    periodicity = hourly_median / max(global_median, 1e-10)
    periodicity = periodicity.clip(lower=0.1, upper=10.0)
    filtered = rv / periodicity
    return filtered


def build_har_features(rv):
    """
    Build HAR-RV features in log-RV space.
    Ref: Andersen et al. (2003) — log(RV) approx Gaussian,
    reduces spike outlier influence on OLS.
    Corsi (2009) HAR applied to log(RV).
    write_output() exponentiates back to raw RV space.
    """
    rv_floored = rv.clip(lower=max(rv.median() * 0.01, 1e-10))
    log_rv = np.log(rv_floored)

    df = pd.DataFrame({
        "rv_d":      log_rv,
        "rv_w":      log_rv.rolling(5 * 24,  min_periods=3 * 24).mean(),
        "rv_m":      log_rv.rolling(22 * 24, min_periods=11 * 24).mean(),
        "rv_target": log_rv.shift(-24),
        "rv_raw":    rv,
    }).dropna()

    return df


def fit_har_rv(df):
    """Fit HAR-RV via OLS: RV_{t+1} = c + β_d*RV_d + β_w*RV_w + β_m*RV_m + ε"""
    X = df[["rv_d", "rv_w", "rv_m"]].values
    y = df["rv_target"].values

    # Add intercept
    X = np.column_stack([np.ones(len(X)), X])

    # OLS
    beta, residuals, rank, sv = np.linalg.lstsq(X, y, rcond=None)

    y_hat = X @ beta
    ss_res = np.sum((y - y_hat) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    r_squared = 1 - ss_res / ss_tot

    n, k = X.shape
    adj_r2 = 1 - (1 - r_squared) * (n - 1) / (n - k - 1)

    # Standard errors
    mse = ss_res / (n - k)
    var_beta = mse * np.linalg.inv(X.T @ X)
    se = np.sqrt(np.diag(var_beta))
    t_stats = beta / se
    p_values = 2 * (1 - stats.t.cdf(np.abs(t_stats), df=n - k))

    params = {
        "intercept": float(beta[0]),
        "beta_d": float(beta[1]),
        "beta_w": float(beta[2]),
        "beta_m": float(beta[3]),
        "r_squared": float(r_squared),
        "adj_r_squared": float(adj_r2),
        "n_obs": int(n),
        "se": [float(s) for s in se],
        "p_values": [float(p) for p in p_values],
    }

    logger.info(f"HAR-RV fit (log-RV space, Andersen 2003): R²={r_squared:.4f}, adj-R²={adj_r2:.4f}")
    logger.info(f"  β_d={beta[1]:.4f} (p={p_values[1]:.6f})")
    logger.info(f"  β_w={beta[2]:.4f} (p={p_values[2]:.6f})")
    logger.info(f"  β_m={beta[3]:.4f} (p={p_values[3]:.6f})")

    return params, beta, y_hat


def write_output(conn, rv_filtered, params, beta, har_df):
    """
    Write HAR-RV forecasts to SQLite.
    Forecasts are in log-RV space — exponentiate back to raw RV
    before writing so downstream models receive raw RV values.
    """
    conn.execute("""
        CREATE TABLE IF NOT EXISTS har_rv_output (
            interval_ts TEXT PRIMARY KEY,
            realised_var REAL,
            rv_forecast REAL,
            rv_vol_forecast REAL
        )
    """)
    conn.execute("DELETE FROM har_rv_output")

    X = har_df[["rv_d", "rv_w", "rv_m"]].values
    X = np.column_stack([np.ones(len(X)), X])
    log_forecasts = X @ beta  # forecasts in log-RV space

    # Vectorize: exp/sqrt over full arrays, then zip into tuples
    rv_forecast_arr = np.exp(log_forecasts)
    rv_raw_arr      = har_df["rv_raw"].values if "rv_raw" in har_df.columns else har_df["rv_d"].values
    rv_vol_arr      = np.sqrt(np.maximum(rv_forecast_arr, 0.0))
    timestamps      = [str(ts) for ts in har_df.index]

    rows = list(zip(timestamps,
                    rv_raw_arr.astype(float).tolist(),
                    rv_forecast_arr.tolist(),
                    rv_vol_arr.tolist()))

    conn.executemany(
        "INSERT OR REPLACE INTO har_rv_output VALUES (?,?,?,?)", rows
    )

    # Store params
    conn.execute("""
        CREATE TABLE IF NOT EXISTS har_rv_params (
            fitted_at TEXT PRIMARY KEY,
            r_squared REAL,
            beta_d REAL, beta_w REAL, beta_m REAL,
            n_obs INTEGER,
            params_json TEXT
        )
    """)
    conn.execute(
        "INSERT OR REPLACE INTO har_rv_params VALUES (?,?,?,?,?,?,?)",
        (datetime.utcnow().isoformat(), params["r_squared"],
         params["beta_d"], params["beta_w"], params["beta_m"],
         params["n_obs"], json.dumps(params))
    )
    conn.commit()
    logger.info(f"Written {len(rows)} rows to har_rv_output")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--fit", action="store_true")
    parser.add_argument("--start-date", default="2015-01-01")
    parser.add_argument("--end-date",   default=None,
                        help="Exclusive upper bound for training data (walk-forward folds)")
    args = parser.parse_args()

    conn = sqlite3.connect(str(DB_PATH))
    prices = load_prices(conn, args.start_date, args.end_date)
    logger.info(f"Loaded {len(prices)} prices")

    # Compute realised variance
    rv = compute_realised_variance(prices)
    rv_filtered = boudt_croux_laurent_filter(rv)
    logger.info(f"Realised variance: {len(rv_filtered)} observations")

    # Build HAR features
    har_df = build_har_features(rv_filtered)
    logger.info(f"HAR features: {len(har_df)} rows")

    # Fit
    params, beta, y_hat = fit_har_rv(har_df)
    write_output(conn, rv_filtered, params, beta, har_df)
    conn.close()
    logger.info("HAR-RV complete.")


if __name__ == "__main__":
    main()
