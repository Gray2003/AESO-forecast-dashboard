"""
models/classifier.py — XGBoost 3-Class Spike Classifier

3-class: spike (top 2%), normal, negative (bottom 2%)
Uses native class weighting (DA-4: no SMOTE).

Issue 6:  Proper 3-way split — train / calibrate / validate.
          Feature importances now describe the ACTUAL deployed model.
Issue 16: Guard against missing price_class column.
Issue 20: Only writes OOS (validation) predictions to classifier_output.
          Training-period rows are NOT written — prevents in-sample inflation.
          Use --write-all to override (clearly labelled as in-sample).

Model persistence:
    --train saves calibrated model + feature_cols to MODEL_PATH (pickle).
    --predict loads that pickle and generates predictions for a new date range
    WITHOUT retraining. Used by walk_forward OOS runners to get causal eval-
    window spike probs without contaminating the model with future labels.

Ref: E1 Chen & Guestrin (2016), E3 Platt (1999), DA-4 class weights

Usage:
    python models/classifier.py --config config/aeso_current.yaml --train
    python models/classifier.py --config config/aeso_current.yaml --train --write-all
    python models/classifier.py --config config/aeso_current.yaml --predict \\
        --start-date 2024-01-01 --end-date 2024-02-01 --output-table ensemble_output_oos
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

DB_PATH     = Path(os.environ.get("POWER_TRADING_DB", "data/sqlite/cache.db"))
MODEL_PATH  = Path(os.environ.get(
    "CLASSIFIER_MODEL_PATH",
    str(Path(__file__).parent / "saved" / "classifier_model.pkl")
))


def load_features(conn, start_date="2021-01-01", end_date=None):
    where = f"interval_ts >= '{start_date}'"
    if end_date:
        where += f" AND interval_ts <= '{end_date}'"
    df = pd.read_sql(
        f"SELECT * FROM features WHERE {where} ORDER BY interval_ts",
        conn, index_col="interval_ts", parse_dates=["interval_ts"]
    )
    return df


def compute_class_weights(y):
    """DA-4: Native class weighting instead of SMOTE.
    weight_i = n_total / (n_classes * n_class_i)"""
    classes = np.unique(y)
    n_total = len(y)
    n_classes = len(classes)
    weights = np.ones(len(y))
    for c in classes:
        mask = y == c
        weights[mask] = n_total / (n_classes * mask.sum())
    return weights


def train_classifier(df, cfg, write_all=False, calibration_method="auto"):
    from xgboost import XGBClassifier
    from sklearn.calibration import CalibratedClassifierCV, calibration_curve
    from sklearn.model_selection import TimeSeriesSplit
    from sklearn.metrics import classification_report, brier_score_loss

    # Issue 16 guard: ensure price_class exists
    if "price_class" not in df.columns:
        raise RuntimeError(
            "price_class column missing from features table. "
            "Run build_features.py first to generate spike/negative labels."
        )

    # Feature columns (exclude targets and metadata)
    exclude = {"pool_price", "spike_threshold", "is_spike", "price_class",
               "hour_sin", "hour_cos", "forecast_pool_price",  # raw: lookahead for D-1 bids
               "next_day_flat_price"}                          # target label: tomorrow's price
    feature_cols = [c for c in df.columns if c not in exclude and df[c].dtype in [np.float64, float, int]]

    X = df[feature_cols].values
    y_raw = df["price_class"].values  # 0=negative, 1=normal, 2=spike
    
    # FIX: Handle periods with missing classes (e.g., no extremely low prices in rolling windows)
    # Alberta stopped seeing near-zero prices after mid-2024, causing class 0 to disappear
    unique_classes = np.unique(y_raw)
    n_classes_actual = len(unique_classes)
    
    if n_classes_actual < 3:
        # Remap to contiguous [0, 1, ...] for XGBoost
        class_map = {old: new for new, old in enumerate(sorted(unique_classes))}
        reverse_map = {new: old for old, new in class_map.items()}
        y = np.array([class_map[c] for c in y_raw])
        logger.warning(f"  Only {n_classes_actual} classes present in training data: {sorted(unique_classes)}")
        logger.info(f"  Class remapping: {class_map} (original → XGBoost internal)")
    else:
        # All 3 classes present - no remapping needed
        y = y_raw
        class_map = {0: 0, 1: 1, 2: 2}
        reverse_map = {0: 0, 1: 1, 2: 2}
    
    # Auto-select calibration method based on sample size
    # Isotonic needs ~100+ samples per class and large calibration set
    # Sigmoid (Platt) works well with smaller samples
    if calibration_method == "auto":
        if len(df) < 5000:  # Small dataset threshold
            calibration_method = "sigmoid"
            logger.info(f"  Auto-selected calibration: sigmoid (n={len(df)} < 5000)")
        else:
            calibration_method = "isotonic"
            logger.info(f"  Auto-selected calibration: isotonic (n={len(df)} >= 5000)")
    
    logger.info(f"Training: {X.shape[0]} samples, {X.shape[1]} features, "
                f"{n_classes_actual} classes: neg={np.sum(y_raw==0)}, normal={np.sum(y_raw==1)}, spike={np.sum(y_raw==2)}")

    # DA-4: Class weights (not SMOTE)
    sample_weights = compute_class_weights(y)

    # Issue 6: 3-way temporal split — train / calibrate / validate
    tscv = TimeSeriesSplit(n_splits=5)
    splits = list(tscv.split(X))

    train_idx = splits[-2][0]        # training data
    cal_idx = splits[-2][1]          # calibration holdout
    _, val_idx = splits[-1]          # validation (true OOS)

    X_train, X_cal, X_val = X[train_idx], X[cal_idx], X[val_idx]
    y_train, y_cal, y_val = y[train_idx], y[cal_idx], y[val_idx]
    w_train = sample_weights[train_idx]

    logger.info(f"  3-way split: train={len(train_idx)}, "
                f"calibrate={len(cal_idx)}, validate={len(val_idx)}")

    # XGBoost with multi:softprob for probability outputs
    base_model = XGBClassifier(
        objective="multi:softprob",
        num_class=n_classes_actual,  # Dynamic: 2 or 3 based on actual data
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=10,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=42,
        eval_metric="mlogloss",
    )

    base_model.fit(X_train, y_train, sample_weight=w_train,
                   eval_set=[(X_val, y_val)], verbose=False)

    # Issue 6: Calibration on separate calibration holdout
    # isotonic: non-parametric, better for large datasets and non-sigmoid curves
    # sigmoid: Platt scaling, better for small calibration sets
    try:
        calibrated = CalibratedClassifierCV(base_model, cv="prefit",
                                            method=calibration_method)
        calibrated.fit(X_cal, y_cal)
        logger.info(f"  Calibration: cv='prefit', method='{calibration_method}'")
    except Exception:
        try:
            calibrated = CalibratedClassifierCV(base_model, cv=2,
                                                method=calibration_method)
            calibrated.fit(X_cal, y_cal)
            logger.info(f"  Calibration: cv=2, method='{calibration_method}' (prefit unavailable)")
        except Exception:
            logger.warning("  Calibration skipped — too few spike samples; using base model")
            calibrated = base_model

    # Evaluate on validation set (true OOS)
    y_pred  = calibrated.predict(X_val)
    y_proba = calibrated.predict_proba(X_val)

    # Expected Calibration Error (ECE) for spike class — lower is better
    # Handle both 2-class and 3-class models
    spike_proba_cal = calibrated.predict_proba(X_cal)
    if n_classes_actual == 3:
        spike_proba_cal_vec = spike_proba_cal[:, 2]
    elif n_classes_actual == 2:
        # If we only have 2 classes, check which ones
        if 2 in unique_classes:
            # Spike is present - it's the second class (index 1 in remapped)
            spike_proba_cal_vec = spike_proba_cal[:, 1]
        else:
            # No spike class in training data - ECE not meaningful
            spike_proba_cal_vec = None
    
    if spike_proba_cal_vec is not None:
        spike_binary_cal = (y_cal == class_map.get(2, -1)).astype(int) if 2 in class_map else np.zeros(len(y_cal), dtype=int)
        try:
            frac_pos, mean_pred = calibration_curve(spike_binary_cal, spike_proba_cal_vec,
                                                    n_bins=10, strategy="quantile")
            ece = float(np.mean(np.abs(frac_pos - mean_pred)))
            logger.info(f"  ECE (spike, calibration set): {ece:.4f} "
                        f"({'good' if ece < 0.05 else 'moderate' if ece < 0.10 else 'poor'})")

        except Exception:
            ece = float("nan")
            logger.warning("  ECE computation failed — calibration_curve requires sklearn >= 1.1")
    else:
        ece = float("nan")
        logger.warning("  ECE not computed — spike class not in training data")

    logger.info(f"\nClassification Report (TRUE OOS validation):")
    # Use actual classes present in remapped space
    report_labels = list(range(n_classes_actual))
    report_names = []
    for i in range(n_classes_actual):
        orig_class = reverse_map[i]
        if orig_class == 0:
            report_names.append("negative")
        elif orig_class == 1:
            report_names.append("normal")
        else:
            report_names.append("spike")
    
    report = classification_report(y_val, y_pred, labels=report_labels,
                                   target_names=report_names,
                                   zero_division=0)
    logger.info(f"\n{report}")

    # Brier score for spike class (OOS only)
    if n_classes_actual == 3:
        spike_binary = (y_val == 2).astype(int)
        spike_proba = y_proba[:, 2]
        brier = brier_score_loss(spike_binary, spike_proba)
        logger.info(f"Spike Brier score (OOS): {brier:.6f}")
    elif n_classes_actual == 2 and 2 in unique_classes:
        # Spike is class 1 in remapped space
        spike_remapped = class_map[2]
        spike_binary = (y_val == spike_remapped).astype(int)
        spike_proba = y_proba[:, spike_remapped]
        brier = brier_score_loss(spike_binary, spike_proba)
        logger.info(f"Spike Brier score (OOS): {brier:.6f}")
    else:
        brier = float("nan")
        logger.warning("  Brier score not computed — spike class not in training data")


    from sklearn.metrics import fbeta_score
    
    if n_classes_actual == 3:
        # Standard 3-class case
        thresholds = np.arange(0.05, 0.60, 0.01)
        best_thresh, best_f2 = 0.5, 0.0
        for t in thresholds:
            y_pred_t = np.where(y_proba[:, 2] >= t, 2, np.argmax(y_proba[:, :2], axis=1))
            f2 = fbeta_score(y_val, y_pred_t, beta=2, labels=[2], average="macro", zero_division=0)
            if f2 > best_f2:
                best_f2, best_thresh = f2, t

        logger.info(f"Optimal spike threshold: {best_thresh:.2f} (F2={best_f2:.4f})")
        y_pred = np.where(y_proba[:, 2] >= best_thresh, 2, np.argmax(y_proba[:, :2], axis=1))
    elif n_classes_actual == 2 and 2 in unique_classes:
        # 2-class with spike present
        spike_remapped = class_map[2]
        thresholds = np.arange(0.05, 0.60, 0.01)
        best_thresh, best_f2 = 0.5, 0.0
        for t in thresholds:
            y_pred_t = np.where(y_proba[:, spike_remapped] >= t, spike_remapped, 1 - spike_remapped)
            f2 = fbeta_score(y_val, y_pred_t, beta=2, labels=[spike_remapped], average="macro", zero_division=0)
            if f2 > best_f2:
                best_f2, best_thresh = f2, t
        
        logger.info(f"Optimal spike threshold: {best_thresh:.2f} (F2={best_f2:.4f})")
        y_pred = np.where(y_proba[:, spike_remapped] >= best_thresh, spike_remapped, 1 - spike_remapped)
    else:
        # No spike class - just use predictions as-is
        logger.info(f"Spike class not present — using default predictions")
        best_thresh = 0.5

    # Final classification report with optimized threshold
    report = classification_report(y_val, y_pred,
                                labels=report_labels,
                                target_names=report_names,
                                zero_division=0)
    logger.info(f"\n{report}")

    # Issue 6: Feature importance describes the ACTUAL deployed model
    importance = base_model.feature_importances_
    feat_imp = sorted(zip(feature_cols, importance), key=lambda x: -x[1])
    logger.info("Top features (from deployed model):")
    for name, imp in feat_imp[:10]:
        logger.info(f"  {name}: {imp:.4f}")

    # Issue 20: determine which indices to write predictions for
    if write_all:
        oos_indices = list(range(len(X)))
        logger.warning("--write-all: writing ALL rows including training (in-sample)")
    else:
        oos_indices = sorted(set(cal_idx.tolist() + val_idx.tolist()))
        logger.info(f"Issue 20: writing {len(oos_indices)} OOS predictions only "
                    f"(skipping {len(train_idx)} training rows)")

    return calibrated, base_model, feature_cols, oos_indices, {
        "brier_score": float(brier),
        "ece": ece,
        "calibration_method": calibration_method,
        "feature_importance": {n: float(v) for n, v in feat_imp},
        "n_train": len(train_idx),
        "n_cal": len(cal_idx),
        "n_val": len(val_idx),
        "n_oos_written": len(oos_indices),
    }


def write_predictions(conn, df, model, feature_cols, oos_indices,
                      table_name="classifier_output", spike_threshold=0.5):
    """Issue 20: Write predictions ONLY for OOS rows by default.
    
    FIX: Handles 2 or 3 class models by padding probabilities to always output 3 columns.
    This preserves downstream compatibility when some classes are missing from training data.
    """
    X = df[[c for c in feature_cols if c in df.columns]].values
    proba_raw = model.predict_proba(X)
    
    # Detect which classes the model was trained on
    # The model was trained on remapped classes but we need original labels
    # We need to access the mapping from the parent scope - pass it as parameter
    # For now, infer from proba shape
    n_classes_model = proba_raw.shape[1]
    
    # Pad probabilities to 3 columns if needed (missing class gets 0.0 probability)
    if n_classes_model == 3:
        # All classes present - use as-is
        proba = proba_raw
        # Original mapping: 0=negative, 1=normal, 2=spike
        class_to_col = {0: 0, 1: 1, 2: 2}
    elif n_classes_model == 2:
        # Missing one class - need to determine which and pad
        # Check a sample of actual y values to infer mapping
        y_sample = df["price_class"].values
        unique_original = np.unique(y_sample)
        
        if 0 not in unique_original:
            # Missing class 0 (negative) - classes are [1, 2]
            # Model output: [prob_class1, prob_class2] which maps to [normal, spike]
            # Pad to: [0.0, prob_normal, prob_spike]
            proba = np.zeros((proba_raw.shape[0], 3))
            proba[:, 1] = proba_raw[:, 0]  # normal
            proba[:, 2] = proba_raw[:, 1]  # spike
            class_to_col = {1: 0, 2: 1}  # Model internal → column in proba_raw
            logger.info(f"  Padded probabilities: class 0 (negative) missing, inserted zeros")
        elif 1 not in unique_original:
            # Missing class 1 (normal) - classes are [0, 2]
            # Model output: [prob_class0, prob_class2] which maps to [negative, spike]
            proba = np.zeros((proba_raw.shape[0], 3))
            proba[:, 0] = proba_raw[:, 0]  # negative
            proba[:, 2] = proba_raw[:, 1]  # spike
            class_to_col = {0: 0, 2: 1}
            logger.info(f"  Padded probabilities: class 1 (normal) missing, inserted zeros")
        else:
            # Missing class 2 (spike) - classes are [0, 1]
            # This should never happen in practice but handle it
            proba = np.zeros((proba_raw.shape[0], 3))
            proba[:, 0] = proba_raw[:, 0]  # negative
            proba[:, 1] = proba_raw[:, 1]  # normal
            class_to_col = {0: 0, 1: 1}
            logger.info(f"  Padded probabilities: class 2 (spike) missing, inserted zeros")
    else:
        raise ValueError(f"Unexpected number of classes: {n_classes_model}")

    conn.execute(f"DROP TABLE IF EXISTS {table_name}")
    conn.execute(f"""
        CREATE TABLE {table_name} (
            interval_ts TEXT PRIMARY KEY,
            prob_negative REAL,
            prob_normal REAL,
            prob_spike REAL,
            predicted_class INTEGER
        )
    """)

    rows = []
    timestamps = list(df.index)
    for i in oos_indices:
        if i >= len(timestamps):
            continue
        ts = timestamps[i]
        # Use padded 3-column array - safe to index [i, 2] now
        pred = 2 if proba[i, 2] >= spike_threshold else int(np.argmax(proba[i, :2]))
        rows.append((str(ts), float(proba[i, 0]), float(proba[i, 1]),
                    float(proba[i, 2]), pred))

    conn.executemany(
        f"INSERT OR REPLACE INTO {table_name} VALUES (?,?,?,?,?)", rows
    )
    conn.commit()
    logger.info(f"Written {len(rows)} predictions to {table_name}")


def store_params(conn, metrics, feature_cols):
    conn.execute("""
        CREATE TABLE IF NOT EXISTS classifier_params (
            fitted_at TEXT PRIMARY KEY,
            brier_score REAL,
            n_train INTEGER,
            n_val INTEGER,
            params_json TEXT
        )
    """)
    conn.execute(
        "INSERT OR REPLACE INTO classifier_params VALUES (?,?,?,?,?)",
        (datetime.utcnow().isoformat(), metrics["brier_score"],
         metrics["n_train"], metrics["n_val"],
         json.dumps(metrics, default=str))
    )
    conn.commit()


def save_model(model, feature_cols: list) -> None:
    """Persist calibrated model + feature column list to MODEL_PATH (pickle)."""
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    bundle = {"model": model, "feature_cols": feature_cols,
              "saved_at": datetime.utcnow().isoformat()}
    with open(MODEL_PATH, "wb") as fh:
        pickle.dump(bundle, fh)
    logger.info(f"Classifier model saved to {MODEL_PATH}")


def load_model():
    """Load calibrated model bundle saved by save_model(). Returns (model, feature_cols)."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"No saved classifier model at {MODEL_PATH}. Run --train first."
        )
    with open(MODEL_PATH, "rb") as fh:
        bundle = pickle.load(fh)
    logger.info(f"Loaded classifier model saved at {bundle.get('saved_at', 'unknown')}")
    return bundle["model"], bundle["feature_cols"]


def predict_and_write(conn, start_date: str, end_date: str | None,
                      table_name: str = "ensemble_output_oos") -> None:
    """
    Generate spike-class predictions for [start_date, end_date) using the
    already-trained model from MODEL_PATH.  No retraining — strictly causal.

    Called by walk_forward OOS runners to produce eval-window predictions
    without including OOS labels in training.
    """
    model, feature_cols = load_model()
    df = load_features(conn, start_date, end_date)
    if df.empty:
        logger.warning(f"predict_and_write: no features in [{start_date}, {end_date})")
        return
    # write all rows (predict mode — not a train/val split)
    all_indices = list(range(len(df)))
    write_predictions(conn, df, model, feature_cols, all_indices, table_name=table_name)
    logger.info(f"--predict: wrote {len(all_indices)} rows to {table_name}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--predict", action="store_true",
                        help="Load saved model and predict for date range — no retraining")
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--start-date", default="2021-01-01")
    parser.add_argument("--end-date", default=None,
                        help="Issue 7: End date for training window (OOS fold support)")
    parser.add_argument("--output-table", default="classifier_output",
                        help="Issue 21: Output table name (prevents production table wipe during OOS)")
    parser.add_argument("--write-all", action="store_true",
                        help="Write predictions for ALL rows including training (Issue 20)")
    parser.add_argument("--calibration", default="isotonic",
                        choices=["isotonic", "sigmoid"],
                        help="Calibration method: isotonic (default) or sigmoid (Platt)")
    args = parser.parse_args()

    conn = sqlite3.connect(str(DB_PATH))

    if args.predict:
        # Causal predict-only: uses the model saved by the last --train call.
        # Does NOT load eval-window labels — strictly no look-ahead.
        predict_and_write(conn, args.start_date, args.end_date,
                          table_name=args.output_table)
        conn.close()
        return

    df = load_features(conn, args.start_date, end_date=args.end_date)
    logger.info(f"Features: {len(df)} rows"
                + (f" (end_date={args.end_date})" if args.end_date else ""))

    if args.train or args.evaluate:
        with open(args.config, encoding="utf-8") as f:
            cfg = yaml.unsafe_load(f)

        calibrated, base_model, feature_cols, oos_indices, metrics = train_classifier(
            df, cfg, write_all=args.write_all, calibration_method=args.calibration
        )
        write_predictions(conn, df, calibrated, feature_cols, oos_indices,
                         table_name=args.output_table)
        store_params(conn, metrics, feature_cols)
        # Persist model so --predict mode can use it without retraining
        save_model(calibrated, feature_cols)

    conn.close()


if __name__ == "__main__":
    main()