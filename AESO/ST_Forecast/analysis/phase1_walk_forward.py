"""
analysis/phase1_walk_forward.py — Walk-Forward Evaluation (All Models)

Expanding window walk-forward from oos_start (default 2023-01-01) to data cutoff.
Trains and scores all competing models at each monthly fold.

Models:
  naive_rw     — last observed price (random walk)
  hourly_mean  — historical mean by target hour-of-day (expanding window)
  ar3          — AR(3) direct multi-step via OLS
  ar24         — AR(24) direct multi-step via OLS
  lear         — Lasso Estimated AutoRegressive (ElasticNetCV)
  aeso_pub     — AESO's published forecast_pool_price (no training)
  xgb_p10/50/90 — XGBoost quantile regressors (P10, P50, P90)

Output schema (predictions_wf.csv):
  interval_ts, horizon_h, actual, fold,
  naive_rw, hourly_mean, ar3, ar24, lear, aeso_pub,
  xgb_p10, xgb_p50, xgb_p90

Outputs saved to reports/phase1/:
  predictions_wf.csv    — primary artifact consumed by all later phases
  fold_summary.csv      — per-fold MAE summary
  walk_forward_log.txt  — execution log

Usage:
    python analysis/phase1_walk_forward.py --config config/st_forecast.yaml
    python analysis/phase1_walk_forward.py --config config/st_forecast.yaml --oos-start 2023-01-01
    python analysis/phase1_walk_forward.py --config config/st_forecast.yaml --folds 6
"""

import argparse
import sqlite3
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from loguru import logger
from sklearn.linear_model import ElasticNetCV
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).parent.parent))
from pipeline.build_features_rt import build_features_st


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def get_db_path(cfg, config_path):
    raw = cfg.get("db_path", "../data/sqlite/cache.db")
    base = Path(config_path).parent.parent
    return (base / raw).resolve()


def get_report_dir(config_path):
    base = Path(config_path).parent.parent
    d = base / "reports" / "phase1"
    d.mkdir(parents=True, exist_ok=True)
    return d


def load_features(conn, cfg):
    """Load features_st, build if missing, compute extended lags for AR24/LEAR."""
    start = cfg["training"]["start_date"]
    tables = {r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'"
    ).fetchall()}
    if "features_st" not in tables:
        logger.info("features_st not found — building...")
        build_features_st(conn, cfg)

    df = pd.read_sql(
        "SELECT * FROM features_st WHERE interval_ts >= ? ORDER BY interval_ts",
        conn, params=(start,),
        index_col="interval_ts", parse_dates=["interval_ts"],
    )
    logger.info(f"Loaded {len(df):,} rows from features_st")

    # Extended lags for AR24 and LEAR
    for lag in range(4, 25):
        df[f"pool_price_lag{lag}"] = df["pool_price"].shift(lag)
    df["pool_price_lag48"] = df["pool_price"].shift(48)

    return df


def get_feature_cols(cfg):
    cols = []
    for group in cfg.get("features", {}).values():
        if isinstance(group, list):
            cols.extend(group)
    return list(dict.fromkeys(cols))  # deduplicate, preserve order


def predict_naive_rw(test_df):
    """Predict last observed pool_price for every test row (both horizons)."""
    return test_df["pool_price"].values


def predict_hourly_mean(train_df, test_df, horizon):
    """Historical mean of target hour-of-day, expanding window."""
    target_col = f"price_{horizon}h_ahead"
    if target_col not in train_df.columns:
        return np.full(len(test_df), np.nan)
    train_copy = train_df.copy()
    train_copy["target_hour"] = (train_copy.index.hour + horizon) % 24
    means = train_copy.groupby("target_hour")[target_col].mean()
    global_mean = train_df[target_col].mean()
    return np.array([means.get((ts.hour + horizon) % 24, global_mean)
                     for ts in test_df.index])


def predict_ar(train_df, test_df, horizon, n_lags):
    """OLS AR(n_lags) — direct multi-step."""
    target_col = f"price_{horizon}h_ahead"
    lag_cols = [f"pool_price_lag{i}" for i in range(1, n_lags + 1)]
    available = [c for c in lag_cols if c in train_df.columns]
    if not available or target_col not in train_df.columns:
        return np.full(len(test_df), np.nan)

    sub = train_df[available + [target_col]].dropna()
    Xtr = np.column_stack([np.ones(len(sub)), sub[available].values])
    coef, _, _, _ = np.linalg.lstsq(Xtr, sub[target_col].values, rcond=None)

    Xte = np.column_stack([np.ones(len(test_df)),
                           test_df[available].fillna(0).values])
    return Xte @ coef


def predict_lear(train_df, test_df, horizon):
    """Lasso Estimated AutoRegressive (Uniejewski et al. 2019).
    Features: price lags 1,2,3,24,48 + hour_sin/cos + AESO forecast.
    """
    target_col = f"price_{horizon}h_ahead"
    lag_cols   = [f"pool_price_lag{i}" for i in [1, 2, 3, 24, 48]]
    other_cols = ["hour_sin", "hour_cos", "forecast_pool_price"]
    feat_cols  = [c for c in lag_cols + other_cols if c in train_df.columns]

    if target_col not in train_df.columns or not feat_cols:
        return np.full(len(test_df), np.nan)

    sub = train_df[feat_cols + [target_col]].dropna()
    scaler = StandardScaler()
    Xtr = scaler.fit_transform(sub[feat_cols].values)

    model = ElasticNetCV(l1_ratio=[0.1, 0.5, 0.9, 1.0], cv=3,
                         max_iter=5000, n_jobs=-1)
    model.fit(Xtr, sub[target_col].values)

    Xte = scaler.transform(test_df[feat_cols].fillna(0).values)
    return model.predict(Xte)


def predict_aeso_pub(test_df):
    """AESO's own published forecast (forecast_pool_price column)."""
    if "forecast_pool_price" not in test_df.columns:
        return np.full(len(test_df), np.nan)
    return test_df["forecast_pool_price"].values


def predict_xgb(train_df, test_df, cfg, horizon, quantiles):
    """Train XGBoost quantile models and predict. Returns dict {q: array}."""
    target_col   = f"price_{horizon}h_ahead"
    feature_cols = get_feature_cols(cfg)
    optional     = cfg["features"].get("optional", [])

    train = train_df.copy()
    test  = test_df.copy()
    for col in optional:
        if col in train.columns:
            med = train[col].median()
            med = med if pd.notna(med) else 0.0
            train[col] = train[col].fillna(med)
            test[col]  = test[col].fillna(med)
        else:
            train[col] = 0.0
            test[col]  = 0.0

    available = [c for c in feature_cols if c in train.columns]
    sub = train[available + [target_col]].dropna()
    min_rows = cfg["training"].get("min_train_rows", 2000)
    if len(sub) < min_rows:
        return {q: np.full(len(test_df), np.nan) for q in quantiles}

    Xtr = sub[available].values
    ytr = sub[target_col].values
    Xte = test[available].fillna(0).values

    # Time decay weights — expanding window but recent data dominates
    halflife = cfg["training"].get("time_decay_halflife_years", None)
    if halflife:
        idx = sub.index
        max_date = idx.max()
        age_years = (max_date - idx).total_seconds() / (365.25 * 24 * 3600)
        w_tr = np.exp(-np.log(2) / halflife * age_years)
    else:
        w_tr = None

    xgb_params = {k: v for k, v in cfg.get("xgb_params", {}).items()
                  if k != "random_state"}
    seed = cfg.get("xgb_params", {}).get("random_state", 42)

    results = {}
    for q in quantiles:
        m = XGBRegressor(
            objective="reg:quantileerror",
            quantile_alpha=q,
            tree_method="hist",
            random_state=seed,
            **xgb_params,
        )
        m.fit(Xtr, ytr, sample_weight=w_tr, verbose=False)
        results[q] = m.predict(Xte)
    return results


def run_walk_forward(conn, cfg, config_path, oos_start="2023-01-01", n_folds=None):
    """
    Expanding window monthly walk-forward across all models.

    Returns predictions DataFrame and saves to reports/phase1/predictions_wf.csv.
    """
    df        = load_features(conn, cfg)
    report_dir = get_report_dir(config_path)

    oos_ts    = pd.Timestamp(oos_start)
    horizons  = cfg.get("horizons", [1, 2])
    quantiles = cfg.get("quantiles", [0.1, 0.5, 0.9])
    min_rows  = cfg["training"].get("min_train_rows", 2000)

    fold_starts = pd.date_range(oos_ts, df.index.max(), freq="MS")
    if n_folds is not None:
        fold_starts = fold_starts[:n_folds]

    all_records  = []
    fold_records = []
    log_lines    = [
        f"Walk-Forward Configuration",
        f"  OOS start:  {oos_start}",
        f"  Folds:      {len(fold_starts)}",
        f"  Horizons:   {horizons}",
        f"  Quantiles:  {quantiles}",
        "",
    ]

    for fi, fold_start in enumerate(fold_starts):
        fold_end   = fold_start + pd.DateOffset(months=1)
        fold_label = fold_start.strftime("%Y-%m")

        window_months = cfg["training"].get("rolling_window_months", None)
        if window_months:
            train_start = fold_start - pd.DateOffset(months=window_months)
            train_df = df[(df.index >= train_start) & (df.index < fold_start)]
        else:
            train_df = df[df.index < fold_start]
        test_df  = df[(df.index >= fold_start) & (df.index < fold_end)]

        if len(train_df) < min_rows or len(test_df) == 0:
            log_lines.append(f"  {fold_label}: SKIPPED (train={len(train_df)}, test={len(test_df)})")
            continue

        logger.info(
            f"Fold {fi + 1}/{len(fold_starts)}: {fold_label}  "
            f"train={len(train_df):,}  test={len(test_df):,}"
        )

        # Pre-compute benchmarks shared across horizons
        naive_rw = predict_naive_rw(test_df)
        aeso_pub = predict_aeso_pub(test_df)

        fold_mae_row = {"fold": fold_label, "n_test": len(test_df)}

        for horizon in horizons:
            target_col = f"price_{horizon}h_ahead"

            hourly_mean = predict_hourly_mean(train_df, test_df, horizon)
            ar3         = predict_ar(train_df, test_df, horizon, n_lags=3)
            ar24        = predict_ar(train_df, test_df, horizon, n_lags=24)
            lear        = predict_lear(train_df, test_df, horizon)
            xgb         = predict_xgb(train_df, test_df, cfg, horizon, quantiles)

            actuals = test_df[target_col].values if target_col in test_df.columns else np.full(len(test_df), np.nan)

            for i, (ts, actual) in enumerate(zip(test_df.index, actuals)):
                if np.isnan(actual):
                    continue
                all_records.append({
                    "interval_ts": str(ts),
                    "horizon_h":   horizon,
                    "actual":      actual,
                    "fold":        fold_label,
                    "naive_rw":    float(naive_rw[i]),
                    "hourly_mean": float(hourly_mean[i]),
                    "ar3":         float(ar3[i]),
                    "ar24":        float(ar24[i]),
                    "lear":        float(lear[i]),
                    "aeso_pub":    float(aeso_pub[i]),
                    "xgb_p10":     float(xgb[0.1][i]),
                    "xgb_p50":     float(xgb[0.5][i]),
                    "xgb_p90":     float(xgb[0.9][i]),
                })

            # Fold-level MAE for log
            valid = [r for r in all_records
                     if r["fold"] == fold_label and r["horizon_h"] == horizon]
            if valid:
                y_v = np.array([r["actual"] for r in valid])
                for model in ["naive_rw", "ar24", "lear", "aeso_pub", "xgb_p50"]:
                    p_v = np.array([r[model] for r in valid])
                    fold_mae_row[f"{model}_h{horizon}"] = round(float(np.mean(np.abs(y_v - p_v))), 2)

        fold_records.append(fold_mae_row)
        log_lines.append(f"  {fold_label}: n_test={len(test_df)}  xgb_p50_h1_MAE={fold_mae_row.get('xgb_p50_h1', 'N/A')}")

    predictions = pd.DataFrame(all_records)
    predictions.to_csv(report_dir / "predictions_wf.csv", index=False)
    logger.info(f"predictions_wf.csv saved: {len(predictions):,} rows")

    if fold_records:
        pd.DataFrame(fold_records).to_csv(report_dir / "fold_summary.csv", index=False)
        logger.info("fold_summary.csv saved")

    log_lines += ["", f"Total prediction rows: {len(predictions):,}"]
    (report_dir / "walk_forward_log.txt").write_text("\n".join(log_lines), encoding="utf-8")

    return predictions


def main():
    parser = argparse.ArgumentParser(description="Phase 1: Walk-Forward Evaluation")
    parser.add_argument("--config",    default="config/st_forecast.yaml")
    parser.add_argument("--oos-start", default="2023-01-01",
                        help="OOS start date (default: 2023-01-01)")
    parser.add_argument("--folds",    type=int, default=None,
                        help="Max folds to run (default: all available)")
    args = parser.parse_args()

    cfg  = load_config(args.config)
    db   = get_db_path(cfg, args.config)
    conn = sqlite3.connect(db)

    logger.info("Phase 1: Walk-Forward Evaluation")
    logger.info(f"  OOS start: {args.oos_start}")

    try:
        preds = run_walk_forward(
            conn, cfg, args.config,
            oos_start=args.oos_start,
            n_folds=args.folds,
        )
        logger.info(f"Phase 1 complete. {len(preds):,} predictions saved.")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
