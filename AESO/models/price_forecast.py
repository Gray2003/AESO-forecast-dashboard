"""
models/price_forecast.py — Probabilistic Pool Price Forecast (P10–P99)

STRUCTURAL BREAK-AWARE CALIBRATION WITH CONTEXT FEATURES:
- Automatically detects structural breaks per regime using CUSUM test
- Trains on post-break data only for regimes with structural breaks
- Adds market context features (capacity factors, penetration rates)
- Calibrates on post-break holdout data

This fixes spike regime coverage collapse by learning current market dynamics directly
rather than trying to patch old dynamics with calibration offsets.

Theory:
    - Page (1954): CUSUM for sequential change detection
    - Brown, Durbin, Evans (1975): CUSUM of recursive residuals
    - Andrews (1993): Tests for parameter instability
    - Lei & Wasserman (2014): Split-conformal prediction

Architecture:
    - One XGBRegressor per quantile with objective='reg:quantileerror'
    - Feature set: physical grid + market context + regime + GARCH vol + HAR-RV
    - Target: next_day_flat_price (daily mean pool price, 24h ahead)
    - EVT tail correction: P99 replaced with GPD estimate when spike_prob high
    - Conformal calibration: regime-conditional with structural break detection

Usage:
    python models/price_forecast.py --config config/aeso_current.yaml --train
    python models/price_forecast.py --config config/aeso_current.yaml --predict
"""

import argparse
import json
import os
import pickle
import sqlite3
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from loguru import logger
from scipy import stats

try:
    from xgboost import XGBRegressor
    _XGB_OK = True
except ImportError:
    logger.warning("xgboost not installed — install with: pip install xgboost")
    _XGB_OK = False

DB_PATH    = Path(os.environ.get("POWER_TRADING_DB", "data/sqlite/cache.db"))
MODEL_PATH = Path(os.environ.get(
    "PRICE_FORECAST_MODEL_PATH",
    str(Path(__file__).parent / "saved" / "price_forecast_quantiles.pkl")
))

# Quantiles to forecast
QUANTILES = [0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99]

# Feature columns used for training
FEATURE_COLS = [
    # Physical grid (absolute values)
    "supply_cushion",
    "wind_gen",
    "gas_gen",
    "hydro_gen",
    "solar_gen",
    "ramp_deficit",
    "load_ramp",
    "price_vol_24h",
    "aeco_hh_basis",
    "total_max_cap",
    "gas_max_cap",
    "cutplane_flow_mw",
    "outage_count_mw",
    "forecast_pool_price_lag24",
    # Temporal
    "hour_sin",
    "hour_cos",
    # Market context (NEW - relative metrics)
    "renewable_penetration",
    "wind_capacity_factor",
    "solar_capacity_factor",
    "gas_capacity_factor",
    "supply_margin_pct",
    "gas_share",
    "wind_solar_penetration",   # combined RE share — key for 2024+ near-zero regime
    # From joined tables
    "current_regime",
    "cond_vol",
    "rv_vol_forecast",
    # Lagged price signals
    "pool_price_lag1d",
    "pool_price_lag7d",
    "pool_price_roll7d_mean",
    "pool_price_roll7d_std",
    # Classifier spike signal
    "spike_prob",
]

MODEL_VERSION = "price_forecast_v2_context_features_break_aware"


def _table_exists(conn: sqlite3.Connection, name: str) -> bool:
    return conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name=?", (name,)
    ).fetchone() is not None


def _safe_join(base: pd.DataFrame, other: pd.DataFrame,
               cols: list[str], label: str) -> pd.DataFrame:
    """Left-join other onto base on index; log coverage; never raise."""
    if other.empty:
        logger.warning(f"  {label}: empty — using NaN defaults")
        for c in cols:
            if c not in base.columns:
                base[c] = np.nan
        return base
    available = [c for c in cols if c in other.columns]
    if not available:
        logger.warning(f"  {label}: no matching columns — skipping")
        return base
    base = base.join(other[available], how="left", rsuffix=f"_{label}")
    coverage = base[available[0]].notna().mean() * 100
    logger.info(f"  {label}: joined {len(other)} rows (coverage {coverage:.1f}%)")
    return base


def load_training_data(conn: sqlite3.Connection,
                       start_date: str = "2021-01-01",
                       end_date: str | None = None) -> pd.DataFrame:
    """
    Load and align all inputs needed for quantile model training.
    Target: next_day_flat_price (must be non-null).
    Joins: regime_output, garch_output, har_rv_output, classifier_output.
    Adds market context features: capacity factors, penetration rates.
    """
    logger.info(f"Loading training data from {start_date}...")
    end_clause = f"AND interval_ts < '{end_date}'" if end_date else ""

    # Base: features table
    existing_cols = {
        r[1] for r in conn.execute("PRAGMA table_info(features)").fetchall()
    }
    select_cols = [
        "interval_ts", "pool_price", "next_day_flat_price",
        "spike_threshold", "is_spike",
    ]
    extra_phys = [
        "supply_cushion", "wind_gen", "gas_gen", "hydro_gen", "solar_gen",
        "ramp_deficit", "load_ramp", "price_vol_24h", "aeco_hh_basis",
        "total_max_cap", "gas_max_cap", "hour_sin", "hour_cos",
        "cutplane_flow_mw", "outage_count_mw", "forecast_pool_price_lag24",
        "wind_max_cap", "solar_max_cap", "total_gen", "gas_share",
    ]
    select_cols += [c for c in extra_phys if c in existing_cols]

    df = pd.read_sql(
        f"SELECT {', '.join(select_cols)} FROM features "
        f"WHERE interval_ts >= '{start_date}' {end_clause} ORDER BY interval_ts",
        conn, index_col="interval_ts", parse_dates=["interval_ts"]
    )
    logger.info(f"  features: {len(df)} rows")

    # Regime
    if _table_exists(conn, "regime_output"):
        regime = pd.read_sql(
            f"SELECT interval_ts, current_regime FROM regime_output "
            f"WHERE interval_ts >= '{start_date}' {end_clause} ORDER BY interval_ts",
            conn, index_col="interval_ts", parse_dates=["interval_ts"]
        )
        df = _safe_join(df, regime, ["current_regime"], "regime_output")
    else:
        df["current_regime"] = 0

    # GARCH vol
    if _table_exists(conn, "garch_output"):
        garch = pd.read_sql(
            f"SELECT interval_ts, cond_vol FROM garch_output "
            f"WHERE interval_ts >= '{start_date}' {end_clause} ORDER BY interval_ts",
            conn, index_col="interval_ts", parse_dates=["interval_ts"]
        )
        df = _safe_join(df, garch, ["cond_vol"], "garch_output")
    else:
        df["cond_vol"] = np.nan

    # HAR-RV
    if _table_exists(conn, "har_rv_output"):
        harv = pd.read_sql(
            f"SELECT interval_ts, rv_vol_forecast FROM har_rv_output "
            f"WHERE interval_ts >= '{start_date}' {end_clause} ORDER BY interval_ts",
            conn, index_col="interval_ts", parse_dates=["interval_ts"]
        )
        df = _safe_join(df, harv, ["rv_vol_forecast"], "har_rv_output")
    else:
        df["rv_vol_forecast"] = np.nan

    # Classifier spike prob
    if _table_exists(conn, "classifier_output"):
        clf = pd.read_sql(
            f"SELECT interval_ts, prob_spike AS spike_prob FROM classifier_output "
            f"WHERE interval_ts >= '{start_date}' {end_clause} ORDER BY interval_ts",
            conn, index_col="interval_ts", parse_dates=["interval_ts"]
        )
        df = _safe_join(df, clf, ["spike_prob"], "classifier_output")
    else:
        df["spike_prob"] = np.nan

    logger.info("  Computing market context features...")
    
    # Renewable penetration (% of total generation)
    if "wind_gen" in df.columns and "solar_gen" in df.columns and "total_gen" in df.columns:
        renewable_gen = df["wind_gen"].fillna(0) + df["solar_gen"].fillna(0)
        total_gen_safe = df["total_gen"].replace(0, np.nan)
        df["renewable_penetration"] = (renewable_gen / total_gen_safe).fillna(0)
        df["renewable_penetration"] = df["renewable_penetration"].clip(0, 1)
    else:
        df["renewable_penetration"] = 0.0
    
    # Wind capacity factor (actual / max capacity)
    if "wind_gen" in df.columns and "wind_max_cap" in df.columns:
        wind_max_safe = df["wind_max_cap"].replace(0, np.nan)
        df["wind_capacity_factor"] = (df["wind_gen"] / wind_max_safe).fillna(0)
        df["wind_capacity_factor"] = df["wind_capacity_factor"].clip(0, 1)
    else:
        df["wind_capacity_factor"] = 0.0
    
    # Solar capacity factor
    if "solar_gen" in df.columns and "solar_max_cap" in df.columns:
        solar_max_safe = df["solar_max_cap"].replace(0, np.nan)
        df["solar_capacity_factor"] = (df["solar_gen"] / solar_max_safe).fillna(0)
        df["solar_capacity_factor"] = df["solar_capacity_factor"].clip(0, 1)
    else:
        df["solar_capacity_factor"] = 0.0
    
    # Gas capacity factor
    if "gas_gen" in df.columns and "gas_max_cap" in df.columns:
        gas_max_safe = df["gas_max_cap"].replace(0, np.nan)
        df["gas_capacity_factor"] = (df["gas_gen"] / gas_max_safe).fillna(0)
        df["gas_capacity_factor"] = df["gas_capacity_factor"].clip(0, 1)
    else:
        df["gas_capacity_factor"] = 0.0
    
    # Supply margin as % of generation
    if "supply_cushion" in df.columns and "total_gen" in df.columns:
        total_gen_safe = df["total_gen"].replace(0, np.nan)
        df["supply_margin_pct"] = (df["supply_cushion"] / total_gen_safe).fillna(0)
        df["supply_margin_pct"] = df["supply_margin_pct"].clip(-1, 2)  # Allow negative (shortage)
    else:
        df["supply_margin_pct"] = 0.0
    
    # Gas share (already exists in features table, but ensure it's populated)
    if "gas_share" not in df.columns:
        if "gas_gen" in df.columns and "total_gen" in df.columns:
            total_gen_safe = df["total_gen"].replace(0, np.nan)
            df["gas_share"] = (df["gas_gen"] / total_gen_safe).fillna(0)
            df["gas_share"] = df["gas_share"].clip(0, 1)
        else:
            df["gas_share"] = 0.0
    
    logger.info(f"    renewable_penetration: {df['renewable_penetration'].notna().mean()*100:.1f}% coverage")
    logger.info(f"    wind_capacity_factor:  {df['wind_capacity_factor'].notna().mean()*100:.1f}% coverage")
    logger.info(f"    gas_capacity_factor:   {df['gas_capacity_factor'].notna().mean()*100:.1f}% coverage")

    df = df.sort_index()
    df["pool_price_lag1d"]      = df["pool_price"].shift(24)
    df["pool_price_lag7d"]      = df["pool_price"].shift(24 * 7)
    df["pool_price_roll7d_mean"]= df["pool_price"].rolling(24 * 7, min_periods=24).mean().shift(24)
    df["pool_price_roll7d_std"] = df["pool_price"].rolling(24 * 7, min_periods=24).std().shift(24)

    # Fill NaN
    df["current_regime"]  = df["current_regime"].fillna(0).astype(int)
    df["cond_vol"]        = df["cond_vol"].fillna(df["cond_vol"].median())
    df["rv_vol_forecast"] = df["rv_vol_forecast"].fillna(df["rv_vol_forecast"].median())
    df["spike_prob"]      = df["spike_prob"].fillna(0.0)

    # Drop rows with no target
    n_before = len(df)
    df = df.dropna(subset=["next_day_flat_price"])
    logger.info(f"  Dropped {n_before - len(df)} rows with no target label")
    logger.info(f"  Training set: {len(df)} rows "
                f"({df.index.min().date()} to {df.index.max().date()})")
    return df


def build_feature_matrix(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Return (X, feature_cols_used) with only columns present in df."""
    available = [c for c in FEATURE_COLS if c in df.columns]
    missing   = [c for c in FEATURE_COLS if c not in df.columns]
    if missing:
        logger.debug(f"  Features not available (will be NaN-filled): {missing}")
    X = df[available].copy()
    # Fill any remaining NaN
    for col in X.columns:
        if X[col].isna().any():
            med = X[col].median()
            X[col] = X[col].fillna(med if pd.notna(med) else 0.0)
    return X, available


def detect_regime_structural_break(residuals: np.ndarray,
                                   timestamps: pd.DatetimeIndex,
                                   min_segment_size: int = 100) -> tuple[int | None, float]:
    """
    Detect most recent structural break in residuals using CUSUM statistic.
    
    Theory:
        - Page (1954): CUSUM for sequential change detection
        - Brown, Durbin, Evans (1975): CUSUM of recursive residuals
        - Andrews (1993): Tests for parameter instability
    
    Method:
        1. Compute cumulative sum of standardized residuals
        2. Detrend to remove linear drift
        3. Find maximum absolute deviation (potential break)
        4. Test significance via two-sample t-test
    
    Args:
        residuals: Forecast errors (actual - predicted)
        timestamps: Corresponding timestamps
        min_segment_size: Minimum observations per segment (default 100)
    
    Returns:
        (break_index, test_statistic) or (None, 0.0) if no break detected
    """
    n = len(residuals)
    
    # Need at least 2 segments
    if n < 2 * min_segment_size:
        return None, 0.0
    
    # Standardize residuals
    res_mean = np.mean(residuals)
    res_std = np.std(residuals)
    if res_std < 1e-6:
        return None, 0.0
    
    std_residuals = (residuals - res_mean) / res_std
    
    # CUSUM statistic: cumulative sum of standardized residuals
    cusum = np.cumsum(std_residuals)
    
    # Detrend: remove linear drift
    cusum_detrended = cusum - np.linspace(cusum[0], cusum[-1], n)
    
    # Find maximum absolute deviation (potential break point)
    abs_cusum = np.abs(cusum_detrended)
    
    # Only consider points away from edges
    search_range = slice(min_segment_size, n - min_segment_size)
    valid_cusum = abs_cusum[search_range]
    
    if len(valid_cusum) == 0:
        return None, 0.0
    
    # Candidate break: maximum CUSUM deviation
    rel_break_idx = np.argmax(valid_cusum)
    break_idx = rel_break_idx + min_segment_size
    
    # Test significance: two-sample t-test for mean shift
    before = std_residuals[:break_idx]
    after = std_residuals[break_idx:]
    
    t_stat, p_val = stats.ttest_ind(before, after, equal_var=False)
    
    # Significance threshold: p < 0.05
    if p_val < 0.05:
        return break_idx, abs(t_stat)
    else:
        return None, 0.0


def _get_evt_params(conn: sqlite3.Connection) -> dict | None:
    """Fetch latest GPD parameters from evt_evaluation table."""
    if not _table_exists(conn, "evt_evaluation"):
        return None
    row = conn.execute(
        "SELECT xi, sigma, percentile FROM evt_evaluation "
        "ORDER BY evaluated_at DESC LIMIT 1"
    ).fetchone()
    if row:
        return {"xi": float(row[0]), "sigma": float(row[1]),
                "threshold": float(row[2])}
    return None


def _evt_tail_correction(p99_raw: np.ndarray,
                          spike_prob: np.ndarray,
                          rolling_95th: float,
                          evt_params: dict) -> tuple[np.ndarray, np.ndarray]:
    """When spike_prob > rolling 95th pct, replace P99 with GPD tail estimate."""
    from scipy.stats import genpareto
    evt_active = spike_prob > rolling_95th
    p99_out    = p99_raw.copy()

    if evt_params and evt_active.any():
        xi        = evt_params["xi"]
        sigma     = evt_params["sigma"]
        threshold = evt_params["threshold"]
        gpd_p99   = genpareto.ppf(0.99, xi, loc=0, scale=sigma)
        evt_p99   = threshold + gpd_p99
        p99_out[evt_active] = np.maximum(p99_raw[evt_active], evt_p99)
        logger.info(f"  EVT correction: {evt_active.sum()} rows "
                    f"→ GPD P99 = {evt_p99:.2f} CAD/MWh")

    return p99_out, evt_active.astype(int)


def _conformal_calibrate(models: dict,
                          X_cal: pd.DataFrame,
                          y_cal: pd.Series,
                          regime_cal: pd.Series) -> dict:
    """
    Regime-conditional conformal calibration.
    
    Theory:
        - Romano et al. (2019): Conformalized Quantile Regression
        - Christoffersen (1998): Conditional coverage test
        - Hamilton (1989): Regime-switching models
    
    Computes regime-specific offsets to achieve ~80% empirical coverage
    on calibration window (P10–P90 band).
    
    Returns:
        Calibration offsets {quantile: {regime: offset_cad_mwh}}
    """
    offsets = {}
    actuals = y_cal.values
    regimes = regime_cal.values

    for q, mdl in models.items():
        preds = mdl.predict(X_cal)
        residuals = actuals - preds
        
        # Compute offset PER REGIME
        regime_offsets = {}
        for regime in [0, 1, 2]:
            mask = regimes == regime
            n_regime = mask.sum()
            
            if n_regime < 30:  # Minimum sample for reliable quantile
                logger.warning(f"    τ={q:.2f} regime {regime}: only {n_regime} samples, "
                             f"using global offset as fallback")
                regime_offsets[regime] = float(np.quantile(residuals, q))
            else:
                regime_offsets[regime] = float(np.quantile(residuals[mask], q))
            
            # Log empirical coverage per regime
            empirical = float(np.mean(actuals[mask] < preds[mask])) if n_regime > 0 else 0
            logger.debug(f"    τ={q:.2f} regime {regime}: n={n_regime}, "
                       f"empirical={empirical:.3f}, offset={regime_offsets[regime]:+.2f} CAD/MWh")
        
        offsets[q] = regime_offsets

    # Verify 80% coverage per regime
    logger.info(f"  Regime-conditional calibration results:")
    for regime in [0, 1, 2]:
        mask = regimes == regime
        n_regime = mask.sum()
        
        if n_regime > 0:
            p10_cal = models[0.10].predict(X_cal[mask]) + offsets[0.10][regime]
            p90_cal = models[0.90].predict(X_cal[mask]) + offsets[0.90][regime]
            cov = float(np.mean((actuals[mask] >= p10_cal) & (actuals[mask] <= p90_cal)))
            
            flag = "✓" if 0.78 <= cov <= 0.82 else "⚠"
            logger.info(f"    {flag} Regime {regime}: coverage={cov*100:.1f}% (n={n_regime}, target: 78-82%)")
    
    # Overall coverage
    p10_all = models[0.10].predict(X_cal)
    p90_all = models[0.90].predict(X_cal)
    for regime in [0, 1, 2]:
        mask = regimes == regime
        p10_all[mask] += offsets[0.10][regime]
        p90_all[mask] += offsets[0.90][regime]
    
    overall_cov = float(np.mean((actuals >= p10_all) & (actuals <= p90_all)))
    logger.info(f"  Overall calibration coverage: {overall_cov*100:.1f}% (target: 78-82%)")
    
    if not (0.70 <= overall_cov <= 0.90):
        logger.warning(f"  Coverage {overall_cov*100:.1f}% outside 70-90% band "
                      f"— consider recalibrating with more data or checking regime model")
    
    return offsets


def pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, tau: float) -> float:
    """Pinball (quantile) loss for a single quantile level."""
    errors = y_true - y_pred
    return float(np.mean(np.where(errors >= 0, tau * errors, (tau - 1) * errors)))


def evaluate_forecasts(df_eval: pd.DataFrame,
                        forecast_df: pd.DataFrame) -> dict:
    """
    Compute evaluation metrics on aligned actual vs forecast.
    Returns dict with pinball losses per quantile + coverage metrics.
    """
    metrics = {}
    # Align on date
    df_eval["date"] = df_eval.index.date
    daily_actual = df_eval.groupby("date")["pool_price"].mean()

    forecast_df["date"] = forecast_df.index.date
    daily_fc = forecast_df.groupby("date").first()

    aligned = daily_fc.join(daily_actual.rename("actual"), how="inner")
    if len(aligned) == 0:
        logger.warning("No overlapping dates for evaluation")
        return metrics

    actuals = aligned["actual"].values

    # Pinball losses
    for q in QUANTILES:
        col = f"p{int(q*100):02d}"
        if col in aligned.columns:
            metrics[f"pinball_{col}"] = pinball_loss(actuals, aligned[col].values, q)

    # Coverage metrics
    if "p10" in aligned.columns and "p90" in aligned.columns:
        metrics["coverage_80"] = float(np.mean(
            (actuals >= aligned["p10"].values) & (actuals <= aligned["p90"].values)
        ))
        
        # Regime-stratified coverage
        if "regime_label" in aligned.columns:
            for regime in [0, 1, 2]:
                mask = aligned["regime_label"].values == regime
                if mask.sum() > 10:
                    regime_cov = float(np.mean(
                        (actuals[mask] >= aligned["p10"].values[mask]) & 
                        (actuals[mask] <= aligned["p90"].values[mask])
                    ))
                    metrics[f"coverage_80_regime{regime}"] = regime_cov
                    
    if "p25" in aligned.columns and "p75" in aligned.columns:
        metrics["coverage_50"] = float(np.mean(
            (actuals >= aligned["p25"].values) & (actuals <= aligned["p75"].values)
        ))
    if "p50" in aligned.columns:
        metrics["mae_p50"] = float(np.mean(np.abs(actuals - aligned["p50"].values)))
        # Naive baseline: 14-day rolling mean
        naive = pd.Series(actuals).rolling(14, min_periods=7).mean().shift(1).values
        valid = ~np.isnan(naive)
        if valid.sum() > 0:
            metrics["mae_naive_14d"] = float(np.mean(
                np.abs(actuals[valid] - naive[valid])
            ))
            metrics["skill_vs_naive"] = 1.0 - (
                metrics["mae_p50"] / max(metrics["mae_naive_14d"], 1e-6)
            )

    return metrics


def _compute_crossfit_spike_prob(
    conn: sqlite3.Connection,
    df_train: pd.DataFrame,
    start_date: str,
    end_date: str | None,
) -> "pd.Series | None":
    """
    Replace in-sample spike_prob with cross-fitted OOS predictions.

    During price_forecast training, classifier_output contains in-sample
    spike_prob for the calibrate+validate rows (~33% of training window).
    Those rows get better spike_prob than the model will see OOS, and the
    remaining ~67% get spike_prob=0.0 (missing fill) — creating an inconsistent
    feature distribution between training and prediction.

    Fix: use TimeSeriesSplit(n_splits=4) to cross-fit a lightweight XGBClassifier
    on the training window and generate OOS spike_prob for each row.  The first
    fold's training rows (~25%) keep 0.0 (no preceding data to learn from),
    which is conservative and avoids leakage.

    Returns a pd.Series aligned to df_train.index, or None on failure.
    """
    if not _XGB_OK:
        return None
    try:
        from xgboost import XGBClassifier
        from sklearn.model_selection import TimeSeriesSplit
    except ImportError:
        return None

    end_clause = f"AND interval_ts < '{end_date}'" if end_date else ""
    try:
        df_clf = pd.read_sql(
            f"SELECT * FROM features WHERE interval_ts >= '{start_date}' "
            f"{end_clause} ORDER BY interval_ts",
            conn, index_col="interval_ts", parse_dates=["interval_ts"],
        )
    except Exception as e:
        logger.warning(f"  crossfit spike_prob: failed to load features — {e}")
        return None

    if "price_class" not in df_clf.columns or len(df_clf) < 500:
        logger.warning("  crossfit spike_prob: price_class missing or too few rows — skipping")
        return None

    exclude = {
        "pool_price", "spike_threshold", "is_spike", "price_class",
        "hour_sin", "hour_cos", "forecast_pool_price", "next_day_flat_price",
    }
    feat_cols = [
        c for c in df_clf.columns
        if c not in exclude and df_clf[c].dtype in [np.float64, float, int, np.int64]
    ]

    X = df_clf[feat_cols].fillna(0.0).values
    y = df_clf["price_class"].values

    crossfit_prob = np.zeros(len(df_clf))
    tscv = TimeSeriesSplit(n_splits=4, gap=24)  # 24h gap: target is 24h-ahead daily price

    for train_idx, test_idx in tscv.split(X):
        y_train_fold = y[train_idx]
        unique_cls = np.unique(y_train_fold)
        if len(unique_cls) < 2:
            continue  # degenerate fold — leave as 0.0

        class_map = {old: new for new, old in enumerate(sorted(unique_cls))}
        y_mapped = np.array([class_map[c] for c in y_train_fold])

        clf = XGBClassifier(
            objective="multi:softprob",
            num_class=len(unique_cls),
            n_estimators=200,
            max_depth=5,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=-1,
            tree_method="hist",
            verbosity=0,
        )
        try:
            clf.fit(X[train_idx], y_mapped)
        except Exception as e:
            logger.warning(f"  crossfit spike_prob: fold failed — {e}")
            continue

        proba = clf.predict_proba(X[test_idx])  # (n_test, n_classes_in_fold)

        if 2 in class_map:
            spike_col = class_map[2]
            if spike_col < proba.shape[1]:
                crossfit_prob[test_idx] = proba[:, spike_col]
        # spike class absent in this fold → stays 0.0

    n_nonzero = (crossfit_prob > 0.05).sum()
    logger.info(
        f"  Cross-fit spike_prob: {n_nonzero}/{len(df_clf)} rows with prob>0.05 "
        f"({n_nonzero/len(df_clf)*100:.1f}%), mean={crossfit_prob.mean():.3f}"
    )
    return pd.Series(crossfit_prob, index=df_clf.index, name="spike_prob")


def train(conn: sqlite3.Connection,
          start_date: str = "2021-01-01",
          end_date: str | None = None,
          cfg: dict | None = None) -> dict:
    """
    Train quantile models with structural break detection and post-break training.
    
    PIPELINE:
        1. Load full dataset with context features
        2. Train temporary models for break detection (70% split)
        3. Detect structural breaks per regime using CUSUM test
        4. Build final training set (post-break only for regimes with breaks)
        5. Train final models on break-aware training set
        6. Build calibration sets (post-break holdout)
        7. Apply regime-conditional conformal calibration
    
    Returns:
        Model bundle dict with models, offsets, and break metadata
    """
    if not _XGB_OK:
        raise ImportError("xgboost required: pip install xgboost")

    df = load_training_data(conn, start_date, end_date)

    # Stacked generalization fix: replace in-sample spike_prob with cross-fitted values.
    # classifier_output contains in-sample predictions for ~33% of training rows; the rest
    # get spike_prob=0.0 fill.  Cross-fitting gives consistent OOS coverage for ~75% of rows.
    crossfit_sp = _compute_crossfit_spike_prob(conn, df, start_date, end_date)
    if crossfit_sp is not None:
        df["spike_prob"] = crossfit_sp.reindex(df.index).fillna(0.0)
        logger.info("  spike_prob replaced with cross-fitted OOS predictions")

    X, feat_cols = build_feature_matrix(df)
    y = df["next_day_flat_price"]
    regime_labels = df["current_regime"].values

    logger.info(f"Training quantile models on {len(X)} rows × {len(feat_cols)} features")
    logger.info(f"  NEW context features: renewable_penetration, wind/solar/gas capacity_factor, supply_margin_pct")

    
    logger.info("  PHASE 1: Training temporary models for break detection...")
    
    temp_train_idx = []
    for regime in [0, 1, 2]:
        regime_mask = regime_labels == regime
        regime_indices = np.where(regime_mask)[0]
        split_idx = int(len(regime_indices) * 0.70)
        temp_train_idx.extend(regime_indices[:split_idx])
    
    temp_train_idx = sorted(temp_train_idx)
    X_temp = X.iloc[temp_train_idx]
    y_temp = y.iloc[temp_train_idx]
    
    logger.info(f"  Temporary training set: {len(X_temp):,} rows (for break detection only)")
    
    # Train quick median model for break detection
    temp_model = XGBRegressor(
        objective="reg:quantileerror",
        quantile_alpha=0.50,
        n_estimators=200,
        max_depth=4,
        learning_rate=0.1,
        random_state=42,
        n_jobs=-1,
        tree_method="hist",
    )
    temp_model.fit(X_temp, y_temp, verbose=False)
    logger.info(f"  Trained temporary median model (200 trees, fast)")

    
    logger.info("  PHASE 2: Detecting structural breaks per regime...")
    
    break_info = {}
    
    for regime in [0, 1, 2]:
        regime_mask = regime_labels == regime
        regime_indices = np.where(regime_mask)[0]
        
        if len(regime_indices) < 200:
            break_info[regime] = {"has_break": False, "break_idx": None, "break_date": None}
            logger.info(f"    Regime {regime}: insufficient data ({len(regime_indices)} obs), skipping break detection")
            continue
        
        # Get residuals for this regime from temp model
        regime_X = X.iloc[regime_indices]
        regime_y = y.iloc[regime_indices]
        regime_preds = temp_model.predict(regime_X)
        residuals = regime_y.values - regime_preds
        
        # Detect break
        break_idx, t_stat = detect_regime_structural_break(
            residuals,
            df.index[regime_indices],
            min_segment_size=50
        )
        
        if break_idx is not None:
            # Convert regime-relative index to global index
            global_break_idx = regime_indices[break_idx]
            break_date = df.index[global_break_idx]
            
            break_info[regime] = {
                "has_break": True,
                "break_idx": global_break_idx,
                "break_date": break_date,
                "t_stat": t_stat
            }
            
            logger.info(f"    Regime {regime}: ✓ Structural break detected at {break_date.date()} (t={t_stat:.2f})")
        else:
            break_info[regime] = {"has_break": False, "break_idx": None, "break_date": None}
            logger.info(f"    Regime {regime}: No structural break detected (stable regime)")
    
    
    logger.info("  PHASE 3: Building break-aware training set...")
    
    final_train_idx = []
    
    for regime in [0, 1, 2]:
        regime_mask = regime_labels == regime
        regime_indices = np.where(regime_mask)[0]
        
        if break_info[regime]["has_break"]:
            # Use ONLY post-break data for training
            break_idx = break_info[regime]["break_idx"]
            post_break_mask = np.arange(len(X)) >= break_idx
            regime_post_break = regime_mask & post_break_mask
            post_break_indices = np.where(regime_post_break)[0]
            
            if len(post_break_indices) < 200:
                logger.warning(f"    Regime {regime}: only {len(post_break_indices)} post-break obs, "
                             f"using all observations as fallback")
                # Fallback: use standard 70% of all data
                split_idx = int(len(regime_indices) * 0.70)
                final_train_idx.extend(regime_indices[:split_idx])
            else:
                # Train on first 70% of POST-BREAK data
                split_idx = int(len(post_break_indices) * 0.70)
                final_train_idx.extend(post_break_indices[:split_idx])
                
                logger.info(f"    Regime {regime}: train on first {split_idx} post-break obs "
                           f"(total post-break: {len(post_break_indices)})")
        
        else:
            # No break: use standard 70% of all data
            split_idx = int(len(regime_indices) * 0.70)
            final_train_idx.extend(regime_indices[:split_idx])
            
            logger.info(f"    Regime {regime}: no break, train on first {split_idx} obs (standard 70%)")
    
    # Create final training set
    final_train_idx = sorted(final_train_idx)
    X_train = X.iloc[final_train_idx]
    y_train = y.iloc[final_train_idx]
    
    logger.info(f"  Final training set: {len(X_train):,} rows")
    
    
    logger.info("  PHASE 4: Training final quantile models on break-aware data...")
    
    # TimeSeriesSplit CV on final training set
    from sklearn.model_selection import TimeSeriesSplit
    tscv   = TimeSeriesSplit(n_splits=4, gap=24)
    splits = list(tscv.split(X_train))

    models    = {}
    cv_losses = {q: [] for q in QUANTILES}

    for q in QUANTILES:
        logger.info(f"  Training τ={q:.2f}...")
        mdl = XGBRegressor(
            objective="reg:quantileerror",
            quantile_alpha=q,
            n_estimators=400,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=20,
            reg_lambda=1.5,
            random_state=42,
            n_jobs=-1,
            tree_method="hist",
        )
        
        # Cross-validate
        for train_cv_idx, val_cv_idx in splits:
            mdl.fit(X_train.iloc[train_cv_idx], y_train.iloc[train_cv_idx],
                    eval_set=[(X_train.iloc[val_cv_idx], y_train.iloc[val_cv_idx])],
                    verbose=False)
            val_preds = mdl.predict(X_train.iloc[val_cv_idx])
            cv_losses[q].append(pinball_loss(y_train.iloc[val_cv_idx].values, val_preds, q))

        # Final fit on break-aware training set
        mdl.fit(X_train, y_train, verbose=False)
        models[q] = mdl
        mean_loss = np.mean(cv_losses[q]) if cv_losses[q] else float("nan")
        logger.info(f"    τ={q:.2f}  CV pinball={mean_loss:.4f}")

    
    logger.info("  PHASE 5: Building structural break-aware calibration set...")
    
    cal_idx = []
    
    for regime in [0, 1, 2]:
        regime_mask = regime_labels == regime
        regime_indices = np.where(regime_mask)[0]
        
        if break_info[regime]["has_break"]:
            # Use post-break holdout for calibration
            break_idx = break_info[regime]["break_idx"]
            post_break_mask = np.arange(len(X)) >= break_idx
            regime_post_break = regime_mask & post_break_mask
            calibration_pool = np.where(regime_post_break)[0]
            
            if len(calibration_pool) < 50:
                logger.warning(f"    Regime {regime}: only {len(calibration_pool)} post-break obs, "
                             f"using standard 30% holdout as fallback")
                split_idx = int(len(regime_indices) * 0.70)
                cal_idx.extend(regime_indices[split_idx:])
            else:
                # Take last 30% of post-break observations
                n_cal = max(int(len(calibration_pool) * 0.30), 50)
                cal_idx.extend(calibration_pool[-n_cal:])
                
                logger.info(f"    Regime {regime}: {len(calibration_pool)} post-break obs, "
                           f"using last {n_cal} for calibration")
        
        else:
            # No break: use standard 30% holdout
            split_idx = int(len(regime_indices) * 0.70)
            cal_idx.extend(regime_indices[split_idx:])
            
            n_cal = len(regime_indices) - split_idx
            logger.info(f"    Regime {regime}: no break, using last {n_cal} obs for calibration (standard 30%)")
    
    # Create calibration set
    cal_idx = sorted(cal_idx)
    X_cal = X.iloc[cal_idx]
    y_cal = y.iloc[cal_idx]
    regime_cal = df["current_regime"].iloc[cal_idx]
    
    logger.info(f"  Total calibration set: {len(X_cal):,} rows")
    
    
    logger.info("  PHASE 6: Running regime-conditional conformal calibration...")
    offsets = _conformal_calibrate(models, X_cal, y_cal, regime_cal)

    
    bundle = {
        "models":      models,
        "feat_cols":   feat_cols,
        "offsets":     offsets,
        "break_info":  break_info,
        "cv_losses":   cv_losses,
        "trained_at":  datetime.utcnow().isoformat(),
        "train_start": start_date,
        "train_end":   end_date or "latest",
        "n_rows":      len(X),
        "version":     MODEL_VERSION,
    }

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(bundle, f)
    logger.info(f"  Saved model bundle → {MODEL_PATH}")

    return bundle


def predict(conn: sqlite3.Connection,
            start_date: str = "2021-01-01",
            end_date: str | None = None,
            bundle: dict | None = None) -> pd.DataFrame:
    """
    Generate quantile forecasts using structural break-aware model.
    Writes to forecast_output table and ensemble_output shim.
    Returns forecast DataFrame.
    """
    if bundle is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"No trained model at {MODEL_PATH}. Run --train first."
            )
        with open(MODEL_PATH, "rb") as f:
            bundle = pickle.load(f)

    models    = bundle["models"]
    feat_cols = bundle["feat_cols"]
    offsets   = bundle.get("offsets", {})
    trained_at = bundle.get("trained_at", "unknown")

    df = load_training_data(conn, start_date, end_date)
    X, _ = build_feature_matrix(df)
    X = X.reindex(columns=feat_cols, fill_value=0.0)

    logger.info(f"  Generating forecasts for {len(X)} rows...")

    # Predict all quantiles with regime-conditional offsets
    regime_labels = df["current_regime"].fillna(0).values.astype(int)
    preds = {}
    
    for q in QUANTILES:
        raw = models[q].predict(X)
        
        # Apply regime-specific offset
        offset_dict = offsets.get(q, {})
        adjusted = raw.copy()
        
        for regime in [0, 1, 2]:
            mask = regime_labels == regime
            offset = offset_dict.get(regime, 0.0)
            adjusted[mask] += offset
        
        preds[q] = adjusted
        
        # Log regime distribution
        regime_counts = {r: (regime_labels == r).sum() for r in [0, 1, 2]}
        logger.debug(f"    τ={q:.2f}: regime distribution = {regime_counts}")

    # EVT tail correction on P99
    evt_params   = _get_evt_params(conn)
    spike_prob   = df["spike_prob"].fillna(0.0).values
    roll_95th    = float(np.percentile(spike_prob[spike_prob > 0], 95)) \
                   if (spike_prob > 0).any() else 0.5
    p99_corr, evt_flag = _evt_tail_correction(
        preds[0.99], spike_prob, roll_95th, evt_params
    )
    preds[0.99] = p99_corr

    # Enforce quantile monotonicity
    q_sorted = sorted(QUANTILES)
    arr = np.column_stack([preds[q] for q in q_sorted])
    arr = np.sort(arr, axis=1)
    for i, q in enumerate(q_sorted):
        preds[q] = arr[:, i]

    # Build output DataFrame
    out = pd.DataFrame(index=df.index)
    for q in QUANTILES:
        col = f"p{int(q*100):02d}"
        out[col] = preds[q]
    out["evt_active"]   = evt_flag
    out["regime_label"] = df["current_regime"].values
    out["garch_vol"]    = df.get("cond_vol", pd.Series(np.nan, index=df.index)).values
    out["model_version"]= MODEL_VERSION
    out["trained_at"]   = trained_at

    # Write to forecast_output
    _write_forecast_output(conn, out)

    # Write backward-compat shim
    _write_ensemble_shim(conn, out, df)

    # Evaluate
    if "next_day_flat_price" in df.columns and df["next_day_flat_price"].notna().any():
        metrics = evaluate_forecasts(df, out)
        _log_metrics(metrics, start_date, end_date)

    return out


def _write_forecast_output(conn: sqlite3.Connection,
                            out: pd.DataFrame) -> None:
    """Write quantile forecasts to forecast_output table."""
    conn.execute("""
        CREATE TABLE IF NOT EXISTS forecast_output (
            interval_ts   TEXT PRIMARY KEY,
            p10           REAL,
            p25           REAL,
            p50           REAL,
            p75           REAL,
            p90           REAL,
            p95           REAL,
            p99           REAL,
            evt_active    INTEGER DEFAULT 0,
            regime_label  INTEGER DEFAULT 0,
            garch_vol     REAL,
            model_version TEXT,
            trained_at    TEXT
        )
    """)
    conn.execute("DELETE FROM forecast_output")
    rows = [
        (
            str(ts),
            float(row["p10"]), float(row["p25"]), float(row["p50"]),
            float(row["p75"]), float(row["p90"]), float(row["p95"]),
            float(row["p99"]),
            int(row["evt_active"]),
            int(row["regime_label"]) if pd.notna(row["regime_label"]) else 0,
            float(row["garch_vol"]) if pd.notna(row["garch_vol"]) else None,
            row["model_version"],
            row["trained_at"],
        )
        for ts, row in out.iterrows()
    ]
    conn.executemany(
        "INSERT OR REPLACE INTO forecast_output VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
        rows
    )
    conn.commit()
    logger.info(f"Written {len(rows)} rows to forecast_output")


def _write_ensemble_shim(conn: sqlite3.Connection,
                          out: pd.DataFrame,
                          df_src: pd.DataFrame) -> None:
    """Write backward-compatible ensemble_output."""
    conn.execute("""
        CREATE TABLE IF NOT EXISTS ensemble_output (
            interval_ts         TEXT PRIMARY KEY,
            ensemble_spike_prob REAL,
            actual_spike        INTEGER
        )
    """)
    conn.execute("DELETE FROM ensemble_output")

    is_spike = df_src.get("is_spike", pd.Series(0, index=df_src.index))
    rows = []
    for ts, row in out.iterrows():
        p50 = float(row["p50"])
        p99 = float(row["p99"])
        spike_proxy = np.clip((p99 - p50) / max(p50, 1.0), 0.0, 1.0)
        actual      = int(is_spike.get(ts, 0))
        rows.append((str(ts), float(spike_proxy), actual))

    conn.executemany(
        "INSERT OR REPLACE INTO ensemble_output VALUES (?,?,?)", rows
    )
    conn.commit()
    logger.info(f"Written {len(rows)} rows to ensemble_output (backward-compat shim)")


def _log_metrics(metrics: dict, start_date: str, end_date: str | None) -> None:
    logger.info(f"\n{'='*55}")
    logger.info(f"FORECAST EVALUATION  ({start_date} → {end_date or 'latest'})")
    logger.info(f"{'='*55}")
    
    # Overall metrics
    priority_keys = ["mae_p50", "skill_vs_naive", "coverage_80", "coverage_50"]
    for k in priority_keys:
        if k in metrics:
            logger.info(f"  {k:<30} {metrics[k]:>10.4f}")
    
    # Regime-stratified coverage
    regime_covs = {k: v for k, v in metrics.items() if k.startswith("coverage_80_regime")}
    if regime_covs:
        logger.info(f"\n  Regime-conditional coverage (Christoffersen 1998):")
        for regime in [0, 1, 2]:
            key = f"coverage_80_regime{regime}"
            if key in regime_covs:
                cov_pct = regime_covs[key] * 100
                flag = "✓" if 75 <= cov_pct <= 85 else "⚠"
                logger.info(f"    {flag} Regime {regime}: {cov_pct:>5.1f}%")
    
    # Rest of metrics
    skip_keys = set(priority_keys) | set(regime_covs.keys())
    for k, v in sorted(metrics.items()):
        if k not in skip_keys:
            logger.info(f"  {k:<30} {v:>10.4f}")
    
    # Summary flags
    if "skill_vs_naive" in metrics:
        skill = metrics["skill_vs_naive"]
        flag  = "✓ BEATS NAIVE" if skill > 0 else "✗ WORSE THAN NAIVE"
        logger.info(f"\n  → P50 skill vs 14d rolling avg: {skill:+.3f}  {flag}")
    
    if "coverage_80" in metrics:
        cov = metrics["coverage_80"] * 100
        flag = "✓ CALIBRATED" if 70 <= cov <= 90 else "⚠ MISCALIBRATED"
        logger.info(f"  → 80% interval coverage: {cov:.1f}%  {flag}")


def main():
    parser = argparse.ArgumentParser(
        description="Structural break-aware quantile price forecast with context features"
    )
    parser.add_argument("--config",     required=True)
    parser.add_argument("--train",      action="store_true")
    parser.add_argument("--predict",    action="store_true")
    parser.add_argument("--start-date", default="2021-01-01")
    parser.add_argument("--end-date",   default=None)
    parser.add_argument("--fold-end",   default=None)
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    end_date = args.fold_end or args.end_date
    conn     = sqlite3.connect(str(DB_PATH))

    bundle = None

    if args.train:
        logger.info("=== TRAINING structural break-aware quantile models with context features ===")
        bundle = train(conn, start_date=args.start_date, end_date=end_date, cfg=cfg)
        logger.info(f"Training complete — {len(QUANTILES)} quantile models saved")

    if args.predict:
        logger.info("=== GENERATING structural break-aware forecasts ===")
        out = predict(conn, start_date=args.start_date, end_date=end_date, bundle=bundle)
        logger.info(f"Forecast complete — {len(out)} rows written to forecast_output")
        logger.info("Backward-compat shim written to ensemble_output for S1–S6 strategies")

    if not args.train and not args.predict:
        parser.print_help()

    conn.close()


if __name__ == "__main__":
    main()