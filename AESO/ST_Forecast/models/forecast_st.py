"""
short term forecast/models/forecast_st.py — Short-Term Price Forecast (1h & 2h)

Pure price forecasting — NOT a trading signal generator.

Outputs P10 / P50 / P90 quantile forecasts of pool price for the next
1 hour and 2 hours, written to `forecast_st_output`.

Architecture:
    - One XGBRegressor per (horizon, quantile) → 6 models total
    - Features: real-time grid state + lagged prices + temporal encodings
    - Target: price_1h_ahead or price_2h_ahead from features_st
    - Optional features (outage_count_mw, cutplane_flow_mw) imputed with median
      when NaN — model degrades gracefully if those columns aren't populated

Model persistence:
    --train saves all 6 models + metadata to MODEL_DIR (pickle)
    --predict loads pickles and scores the latest available row

Usage:
    python models/forecast_st.py --config config/st_forecast.yaml --train
    python models/forecast_st.py --config config/st_forecast.yaml --predict
    python models/forecast_st.py --config config/st_forecast.yaml --train --start-date 2023-01-01
    python models/forecast_st.py --config config/st_forecast.yaml --evaluate
"""

import argparse
import os
import pickle
import sqlite3
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

# Suppress noisy-but-harmless warnings that fire on every fold
warnings.filterwarnings("ignore", message="Mean of empty slice", category=RuntimeWarning)
pd.set_option("future.no_silent_downcasting", True)
import yaml
from loguru import logger

try:
    from xgboost import XGBRegressor
    from xgboost.callback import TrainingCallback
    _XGB_OK = True
except ImportError:
    logger.error("xgboost not installed — pip install xgboost")
    _XGB_OK = False


class DeltaEarlyStopping(TrainingCallback):
    """
    Stop training when val loss improvement drops below min_delta for
    `patience` consecutive rounds. Data-backed alternative to count-only
    early_stopping_rounds.

    min_delta=0.0001 means: if the best val loss hasn't improved by at
    least 0.0001 CAD/MWh in `patience` rounds, stop.
    patience=10: require 10 consecutive sub-delta rounds before stopping
                 (guards against single noisy rounds).
    """
    def __init__(self, min_delta: float = 0.0001, patience: int = 10):
        self.min_delta = min_delta
        self.patience  = patience
        self._best     = np.inf
        self._counter  = 0
        self.best_iteration = 0

    def after_iteration(self, model, epoch, evals_log):
        # Last eval set, last metric
        scores = list(evals_log.values())[-1]
        metric = list(scores.values())[-1]
        score  = metric[-1]

        improvement = self._best - score
        if improvement > self.min_delta:
            self._best          = score
            self._counter       = 0
            self.best_iteration = epoch
        else:
            self._counter += 1
            if self._counter >= self.patience:
                return True   # signal XGBoost to stop
        return False

try:
    from sklearn.isotonic import IsotonicRegression
    _ISO_OK = True
except ImportError:
    _ISO_OK = False

DB_PATH    = Path(os.environ.get("POWER_TRADING_DB", "../data/sqlite/cache.db"))
MODEL_DIR  = Path("models/saved")


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def get_db_path(cfg: dict, config_path: str) -> Path:
    raw = cfg.get("db_path", "../data/sqlite/cache.db")
    base = Path(config_path).parent.parent
    return (base / raw).resolve()


def get_model_dir(cfg: dict, config_path: str) -> Path:
    raw = cfg.get("model_dir", "models/saved")
    base = Path(config_path).parent.parent
    p = (base / raw).resolve()
    p.mkdir(parents=True, exist_ok=True)
    return p


def get_feature_cols(cfg: dict) -> list[str]:
    """Flatten all feature groups from config into a deduplicated list.
    Preserves order; weather vars appear in both 'weather' and 'optional'
    groups (optional ensures median imputation) so dedup is required.
    """
    feat_cfg = cfg.get("features", {})
    cols = []
    for group in feat_cfg.values():
        if isinstance(group, list):
            cols.extend(group)
    return list(dict.fromkeys(cols))  # deduplicate, preserve order


def compute_time_weights(index: pd.DatetimeIndex, halflife_years: float) -> np.ndarray:
    """
    Exponential decay weights so recent data dominates without discarding history.
    weight_t = exp(-ln(2) / halflife_years * age_in_years)
    e.g. halflife=1.5 -> data 1.5yr old has 50% weight of today's data.
    """
    max_date = index.max()
    age_years = (max_date - index).total_seconds() / (365.25 * 24 * 3600)
    decay = np.log(2) / halflife_years
    return np.exp(-decay * age_years)


def compute_regime_weights(index: pd.DatetimeIndex, regime_weights_path: str) -> np.ndarray:
    """
    Per-year regime weights loaded from CSV (output of tune_halflife.py method 2).
    CSV must have columns: year, weight.
    Years not in the CSV default to weight=1.0.
    """
    wdf = pd.read_csv(regime_weights_path)
    year_map = dict(zip(wdf["year"].astype(int), wdf["weight"].astype(float)))
    years = index.year
    return np.array([year_map.get(yr, 1.0) for yr in years])


def get_sample_weights(index: pd.DatetimeIndex, cfg: dict) -> np.ndarray | None:
    """
    Returns sample weights based on config:
      - regime_weights_path set -> per-year weights from CSV
      - time_decay_halflife_years set -> exponential decay
      - neither -> None (uniform)
    regime_weights_path takes priority if both are set.
    """
    regime_path = cfg["training"].get("regime_weights_path", None)
    halflife    = cfg["training"].get("time_decay_halflife_years", None)

    if regime_path:
        return compute_regime_weights(index, regime_path)
    if halflife:
        return compute_time_weights(index, halflife)
    return None


def load_training_data(conn: sqlite3.Connection, cfg: dict,
                       start_date: str = None) -> pd.DataFrame:
    """
    Load features_st. Requires build_features_rt.py to have been run first.
    """
    start = start_date or cfg["training"]["start_date"]
    df = pd.read_sql(
        "SELECT * FROM features_st WHERE interval_ts >= ? ORDER BY interval_ts",
        conn,
        params=(start,),
        index_col="interval_ts",
        parse_dates=["interval_ts"],
    )
    logger.info(f"Loaded {len(df):,} rows from features_st (from {start})")
    return df


def prepare_X_y(df: pd.DataFrame, feature_cols: list[str],
                target_col: str, optional_cols: list[str]) -> tuple:
    """
    Select features, impute optional NaN columns with median, drop rows
    where mandatory features or target are NaN.
    """
    # Impute optional columns with their median (fall back to 0 if all-null)
    for col in optional_cols:
        if col in df.columns:
            median = df[col].median()
            df[col] = df[col].fillna(median if pd.notna(median) else 0.0).infer_objects(copy=False)
        else:
            df[col] = 0.0

    available = [c for c in feature_cols if c in df.columns]
    missing   = [c for c in feature_cols if c not in df.columns]
    if missing:
        logger.warning(f"Missing feature columns (will skip): {missing}")

    sub = df[available + [target_col]].dropna()
    X   = sub[available].values
    y   = sub[target_col].values
    return X, y, sub.index, available


def _fit_isotonic_calibrators(models, X_cal, y_cal, quantiles, horizon):
    """
    Fit isotonic regression calibrators on a held-out calibration set.
    Corrects over/under-coverage in P10 and P50 found in phase3 analysis.
    Returns dict {q: IsotonicRegression} or empty dict if sklearn unavailable.
    """
    if not _ISO_OK:
        return {}
    calibrators = {}
    for q in quantiles:
        raw_preds = models[(horizon, q)].predict(X_cal)
        # Isotonic regression: map raw quantile predictions to better-calibrated ones
        iso = IsotonicRegression(out_of_bounds="clip")
        iso.fit(raw_preds, y_cal)
        calibrators[(horizon, q)] = iso
        logger.info(f"  Calibrator fitted horizon={horizon}h  q={q:.0%}  ✓")
    return calibrators


def train_models(conn: sqlite3.Connection, cfg: dict, config_path: str,
                 start_date: str = None) -> dict:
    """
    Train one XGBRegressor per (horizon, quantile) with three post-processing layers:
      1. Bias correction  — removes systematic under-forecast (phase4: +$7-12 mean residual)
      2. Isotonic calibration — fixes P10/P50 over-coverage found in phase3
      3. Naive blend at 1h — at 1h, XGBoost can't beat naive_rw (phase2 MCS);
                             blend 70/30 XGBoost/naive to improve MCS survival

    Calibration uses the last 20% of training data as a held-out cal set.
    """
    if not _XGB_OK:
        raise RuntimeError("xgboost not installed")

    df           = load_training_data(conn, cfg, start_date)
    feature_cols = get_feature_cols(cfg)
    optional     = cfg["features"].get("optional", [])
    quantiles    = cfg.get("quantiles", [0.1, 0.5, 0.9])
    horizons     = cfg.get("horizons", [1, 2])
    xgb_params   = cfg.get("xgb_params", {})
    model_dir    = get_model_dir(cfg, config_path)
    # Naive blend weight at 1h (from phase2: XGBoost rMAE=1.14 vs naive, 2h is fine)
    naive_blend_weight = cfg.get("naive_blend_weight_1h", 0.30)

    models      = {}
    bias_terms  = {}   # {horizon: float}  mean residual on cal set
    calibrators = {}   # {(horizon, q): IsotonicRegression}

    for horizon in horizons:
        target_col = f"price_{horizon}h_ahead"
        X, y, idx, used_cols = prepare_X_y(
            df.copy(), feature_cols, target_col, optional
        )
        logger.info(
            f"Horizon {horizon}h: {len(X):,} training rows, "
            f"{len(used_cols)} features, target={target_col}"
        )

        # Split last 20% for calibration (chronological — no leakage)
        cal_split = int(len(X) * 0.80)
        X_tr, y_tr = X[:cal_split], y[:cal_split]
        X_cal, y_cal = X[cal_split:], y[cal_split:]

        # Sample weights — regime or halflife decay (from get_sample_weights)
        w_tr  = get_sample_weights(idx[:cal_split], cfg)
        w_all = get_sample_weights(idx, cfg)
        if w_tr is not None:
            logger.info(f"  Sample weights: range [{w_tr.min():.3f}, {w_tr.max():.3f}]")

        min_delta = xgb_params.get("early_stopping_min_delta", 0.01)
        es_patience = xgb_params.get("early_stopping_patience", 10)
        xgb_kw = {k: v for k, v in xgb_params.items()
                  if k not in ("random_state", "early_stopping_rounds",
                               "early_stopping_min_delta", "early_stopping_patience")}

        for q in quantiles:
            stopper = DeltaEarlyStopping(min_delta=min_delta, patience=es_patience)
            model = XGBRegressor(
                objective="reg:quantileerror",
                quantile_alpha=q,
                tree_method="hist",
                callbacks=[stopper],
                **xgb_kw,
                random_state=xgb_params.get("random_state", 42),
            )
            model.fit(
                X_tr, y_tr,
                sample_weight=w_tr,
                eval_set=[(X_cal, y_cal)],
                verbose=False,
            )
            best_n = stopper.best_iteration + 1
            models[(horizon, q)] = model
            logger.info(f"  Trained horizon={horizon}h  q={q:.0%}  trees={best_n}  ✓")

        # Bias correction: mean residual on calibration set (P50 only)
        p50_cal = models[(horizon, 0.5)].predict(X_cal)
        bias    = float(np.mean(p50_cal - y_cal))
        bias_terms[horizon] = bias
        logger.info(f"  Bias correction horizon={horizon}h: {bias:+.3f} CAD/MWh")

        # Isotonic calibration on cal set
        cal_dict = _fit_isotonic_calibrators(models, X_cal, y_cal, quantiles, horizon)
        calibrators.update(cal_dict)

        # Retrain on full data after calibration is fitted
        # Use last 10% as stopping signal only (not for calibration — already done above)
        stop_split = int(len(X) * 0.90)
        for q in quantiles:
            stopper = DeltaEarlyStopping(min_delta=min_delta, patience=es_patience)
            model = XGBRegressor(
                objective="reg:quantileerror",
                quantile_alpha=q,
                tree_method="hist",
                callbacks=[stopper],
                **xgb_kw,
                random_state=xgb_params.get("random_state", 42),
            )
            model.fit(
                X[:stop_split], y[:stop_split],
                sample_weight=w_all[:stop_split] if w_all is not None else None,
                eval_set=[(X[stop_split:], y[stop_split:])],
                verbose=False,
            )
            models[(horizon, q)] = model

    # Save bundle
    bundle = {
        "models":             models,
        "feature_cols":       used_cols,
        "quantiles":          quantiles,
        "horizons":           horizons,
        "bias_terms":         bias_terms,
        "calibrators":        calibrators,
        "naive_blend_weight": naive_blend_weight,
        "trained_at":         datetime.now().isoformat(),
        "start_date":         start_date or cfg["training"]["start_date"],
        "n_train":            len(X),
    }
    model_path = model_dir / "st_forecast_models.pkl"
    with open(model_path, "wb") as f:
        pickle.dump(bundle, f)
    logger.info(f"Models saved → {model_path}")
    return bundle


def predict(conn: sqlite3.Connection, cfg: dict, config_path: str,
            as_of: str = None) -> pd.DataFrame:
    """
    Load saved models and predict on the most recent available row
    (or a specific as_of timestamp).

    Returns DataFrame with columns:
        interval_ts, horizon, p10, p50, p90, predicted_at
    """
    model_dir  = get_model_dir(cfg, config_path)
    model_path = model_dir / "st_forecast_models.pkl"

    if not model_path.exists():
        raise FileNotFoundError(
            f"No saved models at {model_path} — run --train first"
        )

    with open(model_path, "rb") as f:
        bundle = pickle.load(f)

    models            = bundle["models"]
    feature_cols      = bundle["feature_cols"]
    quantiles         = bundle["quantiles"]
    horizons          = bundle["horizons"]
    bias_terms        = bundle.get("bias_terms", {})
    calibrators       = bundle.get("calibrators", {})
    naive_blend_weight = bundle.get("naive_blend_weight", 0.0)

    # Load the row to predict on
    if as_of:
        query = "SELECT * FROM features_st WHERE interval_ts <= ? ORDER BY interval_ts DESC LIMIT 1"
        params = (as_of,)
    else:
        query  = "SELECT * FROM features_st ORDER BY interval_ts DESC LIMIT 1"
        params = ()

    row = pd.read_sql(query, conn, params=params,
                      index_col="interval_ts", parse_dates=["interval_ts"])
    if row.empty:
        raise ValueError("No rows in features_st — run build_features_rt.py first")

    # Impute optional cols
    optional = cfg["features"].get("optional", [])
    for col in optional:
        if col not in row.columns or pd.isna(row[col].iloc[0]):
            row[col] = 0.0

    # Build X
    available = [c for c in feature_cols if c in row.columns]
    X = row[available].values  # shape (1, n_features)

    # Naive benchmark value (last observed price)
    naive_price = float(row["pool_price_lag1"].iloc[0]) if "pool_price_lag1" in row.columns else None

    rows = []
    interval_ts  = row.index[0]
    predicted_at = datetime.now().isoformat()

    for horizon in horizons:
        result = {"interval_ts": str(interval_ts), "horizon_h": horizon,
                  "predicted_at": predicted_at}
        bias = bias_terms.get(horizon, 0.0)

        for q in quantiles:
            raw = float(models[(horizon, q)].predict(X)[0])

            # 1. Isotonic calibration
            if (horizon, q) in calibrators:
                raw = float(calibrators[(horizon, q)].predict([raw])[0])

            # 2. Bias correction (subtract systematic under-forecast)
            raw -= bias

            # 3. Naive blend at 1h only (phase2: XGBoost rMAE=1.14 at 1h)
            if horizon == 1 and naive_price is not None and q == 0.5:
                raw = (1 - naive_blend_weight) * raw + naive_blend_weight * naive_price

            key = f"p{int(q * 100)}"
            result[key] = raw

        # Enforce quantile monotonicity (isotonic calibrators applied independently
        # can cause crossing — sort P10 ≤ P50 ≤ P90)
        p_vals = sorted([result["p10"], result["p50"], result["p90"]])
        result["p10"], result["p50"], result["p90"] = p_vals[0], p_vals[1], p_vals[2]

        rows.append(result)
        logger.info(
            f"  {horizon}h ahead  →  "
            f"P10={result['p10']:.2f}  "
            f"P50={result['p50']:.2f}  "
            f"P90={result['p90']:.2f}  CAD/MWh"
        )

    out = pd.DataFrame(rows)
    _write_forecast(conn, out)
    return out


def _write_forecast(conn: sqlite3.Connection, df: pd.DataFrame) -> None:
    """Upsert forecast rows to forecast_st_output table."""
    conn.execute("""
        CREATE TABLE IF NOT EXISTS forecast_st_output (
            interval_ts  TEXT NOT NULL,
            horizon_h    INTEGER NOT NULL,
            p10          REAL,
            p50          REAL,
            p90          REAL,
            predicted_at TEXT,
            PRIMARY KEY (interval_ts, horizon_h)
        )
    """)
    for _, row in df.iterrows():
        conn.execute(
            """INSERT OR REPLACE INTO forecast_st_output
               (interval_ts, horizon_h, p10, p50, p90, predicted_at)
               VALUES (?,?,?,?,?,?)""",
            (row["interval_ts"], int(row["horizon_h"]),
             row["p10"], row["p50"], row["p90"], row["predicted_at"]),
        )
    conn.commit()


def evaluate(conn: sqlite3.Connection, cfg: dict, config_path: str,
             n_folds: int = 12) -> pd.DataFrame:
    """
    Rolling walk-forward evaluation.
    Trains on all data up to fold boundary, evaluates on next month.
    Reports MAE and RMSE per horizon.
    """
    if not _XGB_OK:
        raise RuntimeError("xgboost not installed")

    df           = load_training_data(conn, cfg)
    feature_cols = get_feature_cols(cfg)
    optional     = cfg["features"].get("optional", [])
    quantiles    = cfg.get("quantiles", [0.1, 0.5, 0.9])
    horizons     = cfg.get("horizons", [1, 2])
    xgb_params   = cfg.get("xgb_params", {})
    min_train    = cfg["training"].get("min_train_rows", 2000)
    # Build monthly fold boundaries
    # Data is hourly: 720 rows per month (24h * 30d), not daily
    min_train_months = max(1, min_train // 720)
    months = pd.date_range(
        df.index.min() + pd.DateOffset(months=min_train_months),
        df.index.max(),
        freq="MS",
    )
    fold_boundaries = months[-n_folds:]

    records = []

    window_months = cfg["training"].get("rolling_window_months", None)

    for fold_end in fold_boundaries:
        if window_months:
            train_mask = (df.index >= fold_end - pd.DateOffset(months=window_months)) & (df.index < fold_end)
        else:
            train_mask = df.index < fold_end
        eval_mask  = (df.index >= fold_end) & (df.index < fold_end + pd.DateOffset(months=1))
        if train_mask.sum() < min_train or eval_mask.sum() == 0:
            continue

        for horizon in horizons:
            target_col = f"price_{horizon}h_ahead"
            X_tr, y_tr, tr_idx, used_cols = prepare_X_y(
                df[train_mask].copy(), feature_cols, target_col, optional
            )
            X_ev, y_ev, ev_idx, _ = prepare_X_y(
                df[eval_mask].copy(), feature_cols, target_col, optional
            )
            if len(X_tr) < min_train or len(X_ev) == 0:
                continue

            w_tr = get_sample_weights(tr_idx, cfg)
            # Train P50 only for evaluation metric
            model = XGBRegressor(
                objective="reg:quantileerror",
                quantile_alpha=0.5,
                tree_method="hist",
                **{k: v for k, v in xgb_params.items() if k != "random_state"},
                random_state=xgb_params.get("random_state", 42),
            )
            model.fit(X_tr, y_tr, sample_weight=w_tr)
            preds = model.predict(X_ev)

            mae  = float(np.mean(np.abs(preds - y_ev)))
            rmse = float(np.sqrt(np.mean((preds - y_ev) ** 2)))
            records.append({
                "fold":      fold_end.strftime("%Y-%m"),
                "horizon_h": horizon,
                "n_train":   len(X_tr),
                "n_eval":    len(X_ev),
                "mae":       round(mae, 2),
                "rmse":      round(rmse, 2),
            })
            logger.info(
                f"  Fold {fold_end.strftime('%Y-%m')}  {horizon}h  "
                f"MAE={mae:.2f}  RMSE={rmse:.2f}"
            )

    results = pd.DataFrame(records)
    if not results.empty:
        summary = results.groupby("horizon_h")[["mae", "rmse"]].mean().round(2)
        print("\nWalk-Forward Summary (avg across folds):")
        print(summary.to_string())
    return results


def show_importance(cfg: dict, config_path: str, top_n: int = 30) -> None:
    """
    Print ranked feature importances averaged across all trained models.
    Uses XGBoost gain importance (how much each split improves the loss).
    """
    model_dir  = get_model_dir(cfg, config_path)
    model_path = model_dir / "st_forecast_models.pkl"
    if not model_path.exists():
        raise FileNotFoundError(f"No saved models at {model_path} — run --train first")

    with open(model_path, "rb") as f:
        bundle = pickle.load(f)

    models       = bundle["models"]
    feature_cols = bundle["feature_cols"]
    trained_at   = bundle.get("trained_at", "unknown")
    n_train      = bundle.get("n_train", "unknown")

    # Average gain importance across all (horizon, quantile) models
    importance_sum = np.zeros(len(feature_cols))
    n_models = 0
    for model in models.values():
        imp = model.get_booster().get_score(importance_type="gain")
        for i, col in enumerate(feature_cols):
            importance_sum[i] += imp.get(f"f{i}", 0.0)
        n_models += 1

    avg_importance = importance_sum / max(n_models, 1)
    total = avg_importance.sum()
    pct   = avg_importance / total * 100 if total > 0 else avg_importance

    ranked = sorted(zip(feature_cols, avg_importance, pct),
                    key=lambda x: x[1], reverse=True)

    print(f"\nFeature Importance (avg gain across {n_models} models)")
    print(f"Trained: {trained_at[:16]}  |  N train rows: {n_train:,}")
    print(f"{'Rank':<5} {'Feature':<35} {'Avg Gain':>10} {'% Total':>8}")
    print("-" * 62)
    for rank, (col, gain, p) in enumerate(ranked[:top_n], 1):
        bar = "█" * int(p / 2)
        print(f"{rank:<5} {col:<35} {gain:>10.1f} {p:>7.1f}%  {bar}")
    if len(ranked) > top_n:
        remaining_pct = sum(p for _, _, p in ranked[top_n:])
        print(f"      {'... ' + str(len(ranked) - top_n) + ' more features':<35} {'':>10} {remaining_pct:>7.1f}%")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",          default="config/st_forecast.yaml")
    parser.add_argument("--train",           action="store_true")
    parser.add_argument("--predict",         action="store_true")
    parser.add_argument("--evaluate",        action="store_true")
    parser.add_argument("--importance",      action="store_true",
                        help="Print ranked feature importances from saved model")
    parser.add_argument("--top-n",           type=int, default=30,
                        help="Number of top features to show with --importance (default: 30)")
    parser.add_argument("--backfill-hours",  type=int, default=0,
                        help="Backfill predictions for the last N hours from features_st")
    parser.add_argument("--start-date",      default=None,
                        help="Override training start date (YYYY-MM-DD)")
    parser.add_argument("--as-of",           default=None,
                        help="Predict as of this timestamp (for backtesting)")
    parser.add_argument("--folds",           type=int, default=12,
                        help="Number of walk-forward folds for --evaluate")
    args = parser.parse_args()

    cfg  = load_config(args.config)
    db   = get_db_path(cfg, args.config)

    if args.importance:
        show_importance(cfg, args.config, args.top_n)
        return

    conn = sqlite3.connect(db)

    if args.train:
        train_models(conn, cfg, args.config, start_date=args.start_date)

    if args.predict:
        out = predict(conn, cfg, args.config, as_of=args.as_of)
        print("\nForecast output:")
        print(out.to_string(index=False))

    if args.backfill_hours:
        timestamps = [
            r[0] for r in reversed(conn.execute(
                "SELECT interval_ts FROM features_st ORDER BY interval_ts DESC LIMIT ?",
                (args.backfill_hours,)
            ).fetchall())
        ]
        logger.info(f"Backfilling predictions for {len(timestamps)} hours...")
        for i, ts in enumerate(timestamps, 1):
            try:
                predict(conn, cfg, args.config, as_of=ts)
            except Exception as e:
                logger.warning(f"  Skipped {ts}: {e}")
            if i % 24 == 0:
                logger.info(f"  {i}/{len(timestamps)} done")
        logger.info("Backfill complete")

    if args.evaluate:
        evaluate(conn, cfg, args.config, n_folds=args.folds)

    conn.close()


if __name__ == "__main__":
    main()
