"""
models/combiner.py — Ensemble Combiner (v4)

Issue 2:  This file was identified as the PRIMARY BLOCKER for the entire
          backtest pipeline. walk_forward_retail_v2.py JOINs on
          ensemble_output(interval_ts, ensemble_spike_prob). If this table
          does not exist, the backtest crashes immediately.

Architecture: Classifier-primary with conservative regime/vol modifiers
              + isotonic recalibration.

The XGBoost classifier is the ONLY calibrated spike probability source.
GARCH and HAR-RV are volatility models — they modify confidence, not predict.
Regime model provides context for regime-conditional decisions.

Combined spike probability:
    P_raw = P_classifier * regime_modifier * volatility_modifier
    P_final = isotonic_recalibrate(P_raw)

Graceful degradation:
    - If classifier_output missing → FATAL (cannot proceed)
    - If regime_output missing → regime_mod = 1.0 (neutral)
    - If garch_output missing → vol_mod = 1.0 (neutral)
    - If har_rv_output missing → vol_mod = 1.0 (neutral)

Usage:
    python models/combiner.py --config config/aeso_current.yaml --combine
    python models/combiner.py --config config/aeso_current.yaml --combine --write-all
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
from sklearn.isotonic import IsotonicRegression

DB_PATH = Path(os.environ.get("POWER_TRADING_DB", "data/sqlite/cache.db"))
WARMUP_INTERVALS = 144


def _table_exists(conn, table_name):
    """Check if a SQLite table exists."""
    row = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name=?",
        (table_name,)
    ).fetchone()
    return row is not None


def _safe_read(conn, query, table_name, start_date):
    """Read a table, returning empty DataFrame if it doesn't exist."""
    if not _table_exists(conn, table_name):
        logger.warning(f"{table_name} table not found — using neutral defaults")
        return pd.DataFrame()
    try:
        df = pd.read_sql(query, conn, index_col="interval_ts", parse_dates=["interval_ts"])
        logger.info(f"  {table_name}: {len(df)} rows")
        return df
    except Exception as e:
        logger.warning(f"  {table_name}: read failed ({e}) — using neutral defaults")
        return pd.DataFrame()


def load_all_outputs(conn, start_date="2021-01-01", end_date=None):
    """Load and align all model outputs with graceful degradation."""
    logger.info("Loading model outputs...")

    # Build date filter clause used in all queries
    date_filter = f"interval_ts >= '{start_date}'"
    if end_date:
        date_filter += f" AND interval_ts < '{end_date}'"

    # Features (ground truth) — REQUIRED
    if not _table_exists(conn, "features"):
        raise RuntimeError("features table not found. Run build_features.py first.")
    features = pd.read_sql(
        f"SELECT interval_ts, pool_price, is_spike, price_class, spike_threshold "
        f"FROM features WHERE {date_filter} ORDER BY interval_ts",
        conn, index_col="interval_ts", parse_dates=["interval_ts"]
    )
    logger.info(f"  features: {len(features)} rows, spike rate: {features['is_spike'].mean():.4f}")

    # Classifier — REQUIRED (primary signal)
    if not _table_exists(conn, "classifier_output"):
        raise RuntimeError(
            "classifier_output table not found. Run classifier.py --train first. "
            "The classifier is the primary signal source — combiner cannot proceed without it."
        )
    classifier = pd.read_sql(
        f"SELECT interval_ts, prob_spike, prob_negative, predicted_class "
        f"FROM classifier_output WHERE {date_filter} ORDER BY interval_ts",
        conn, index_col="interval_ts", parse_dates=["interval_ts"]
    )
    logger.info(f"  classifier_output: {len(classifier)} rows")

    # Regime — OPTIONAL (modifier)
    regime = _safe_read(
        conn,
        f"SELECT interval_ts, current_regime, prob_spike as regime_spike_prob "
        f"FROM regime_output WHERE {date_filter} ORDER BY interval_ts",
        "regime_output", start_date
    )

    # GARCH — OPTIONAL (modifier)
    garch = _safe_read(
        conn,
        f"SELECT interval_ts, cond_vol "
        f"FROM garch_output WHERE {date_filter} ORDER BY interval_ts",
        "garch_output", start_date
    )

    # HAR-RV — OPTIONAL (modifier)
    har_rv = _safe_read(
        conn,
        f"SELECT interval_ts, rv_vol_forecast "
        f"FROM har_rv_output WHERE {date_filter} ORDER BY interval_ts",
        "har_rv_output", start_date
    )

    # Start with features + classifier (required)
    aligned = features.join(classifier[["prob_spike", "prob_negative"]], how="inner")

    # Add optional columns with defaults
    if not regime.empty:
        aligned = aligned.join(regime[["current_regime", "regime_spike_prob"]], how="left")
    if "current_regime" not in aligned.columns:
        aligned["current_regime"] = 0
        aligned["regime_spike_prob"] = 0.0

    if not garch.empty:
        aligned = aligned.join(garch[["cond_vol"]], how="left")
    if "cond_vol" not in aligned.columns:
        aligned["cond_vol"] = np.nan

    if not har_rv.empty:
        aligned = aligned.join(har_rv[["rv_vol_forecast"]], how="left")
    if "rv_vol_forecast" not in aligned.columns:
        aligned["rv_vol_forecast"] = np.nan

    # Fill NaN in optional columns with neutral defaults
    aligned["current_regime"] = aligned["current_regime"].fillna(0).astype(int)
    aligned["regime_spike_prob"] = aligned["regime_spike_prob"].fillna(0.0)

    # Drop rows where classifier has no prediction (Issue 20: OOS-only)
    aligned = aligned.dropna(subset=["prob_spike"])

    logger.info(f"  Aligned: {len(aligned)} rows")
    return aligned


def combine_raw(aligned):
    """
    Produce raw combined probability with conservative modifiers.
    Regime modifier: ±5%. Volatility modifier: ±5%.
    Vectorized: replaces iterrows() loop with numpy operations.
    """
    has_vol_any = aligned["cond_vol"].notna().any()
    vol_p75 = aligned["cond_vol"].quantile(0.75) if has_vol_any else np.inf
    vol_p25 = aligned["cond_vol"].quantile(0.25) if has_vol_any else -np.inf

    p_clf  = aligned["prob_spike"].values
    regime = aligned["current_regime"].values.astype(int)
    cv     = aligned["cond_vol"].values.astype(float)
    rv     = aligned["rv_vol_forecast"].values.astype(float)

    # Regime modifier: ±5%
    regime_mod = np.where(regime == 2, 1.05, np.where(regime == 1, 1.02, 0.95))

    # Vol modifier: ±5% (both signals must be valid and above/below threshold)
    both_valid = ~np.isnan(cv) & ~np.isnan(rv)
    vol_mod = np.where(
        both_valid & (cv > vol_p75) & (rv > vol_p75), 1.05,
        np.where(both_valid & (cv < vol_p25) & (rv < vol_p25), 0.95, 1.0)
    )

    raw_probs = np.clip(p_clf * regime_mod * vol_mod, 0.0, 1.0)
    return raw_probs


def isotonic_recalibrate(aligned, raw_probs):
    """Train isotonic on first 80%, apply only to held-out last 20%.
    Training rows keep raw probs to avoid in-sample calibration leakage."""
    n = len(aligned)
    actuals = aligned["is_spike"].values
    split_idx = int(n * 0.8)

    if split_idx < 100:
        logger.warning("Insufficient data for isotonic recalibration — using raw probs")
        return raw_probs, None

    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
    iso.fit(raw_probs[:split_idx], actuals[:split_idx])

    # Apply calibration only to the held-out portion — not to training rows
    calibrated = raw_probs.copy()
    calibrated[split_idx:] = iso.predict(raw_probs[split_idx:])
    return calibrated, iso


def evaluate(aligned, ensemble_probs, label="Ensemble"):
    actuals = aligned["is_spike"].values
    brier = float(np.mean((ensemble_probs - actuals) ** 2))

    n_bins = 10
    bin_edges = np.linspace(0, 1, n_bins + 1)
    bin_errors = []
    for i in range(n_bins):
        mask = (ensemble_probs >= bin_edges[i]) & (ensemble_probs < bin_edges[i + 1])
        if mask.sum() > 0:
            bin_errors.append(abs(np.mean(ensemble_probs[mask]) - np.mean(actuals[mask])))
    cal_error = float(np.mean(bin_errors)) if bin_errors else 1.0

    return {
        "brier": brier,
        "cal_error": cal_error,
        "mean_forecast": float(np.mean(ensemble_probs)),
        "actual_rate": float(np.mean(actuals)),
    }


def write_output(conn, aligned, ensemble_probs, metrics, table_name="ensemble_output"):
    """Write ensemble output — this is the table walk_forward_retail_v2 reads."""
    conn.execute(f"DROP TABLE IF EXISTS {table_name}")
    conn.execute(f"""
        CREATE TABLE {table_name} (
            interval_ts TEXT PRIMARY KEY,
            ensemble_spike_prob REAL,
            actual_spike INTEGER
        )
    """)

    rows = []
    for i, (ts, row) in enumerate(aligned.iterrows()):
        rows.append((str(ts), float(ensemble_probs[i]), int(row["is_spike"])))
    conn.executemany(
        f"INSERT OR REPLACE INTO {table_name} VALUES (?,?,?)", rows
    )

    conn.execute("DROP TABLE IF EXISTS ensemble_params")
    conn.execute("""
        CREATE TABLE IF NOT EXISTS ensemble_params (
            fitted_at TEXT PRIMARY KEY,
            brier_score REAL,
            clf_brier_score REAL,
            architecture TEXT
        )
    """)
    conn.execute(
        "INSERT OR REPLACE INTO ensemble_params VALUES (?,?,?,?)",
        (datetime.utcnow().isoformat(),
         metrics["ensemble"]["brier"],
         metrics["classifier"]["brier"],
         "classifier_primary_isotonic_v4")
    )
    conn.commit()
    logger.info(f"Written {len(rows)} ensemble forecasts to {table_name}")


def main():
    parser = argparse.ArgumentParser(description="Ensemble Combiner (v4 — Issue 2 fix)")
    parser.add_argument("--config", required=True)
    parser.add_argument("--combine", action="store_true")
    parser.add_argument("--start-date", default="2021-01-01")
    parser.add_argument("--end-date",   default=None,
                        help="Upper bound for training data (OOS fold use)")
    parser.add_argument("--output-table", default="ensemble_output",
                        help="Output table name (for OOS fold writing)")
    args = parser.parse_args()

    with open(args.config, encoding="utf-8", errors="replace") as f:
        cfg = yaml.unsafe_load(f)

    conn = sqlite3.connect(str(DB_PATH))

    if args.combine:
        aligned = load_all_outputs(conn, args.start_date, end_date=args.end_date)

        if len(aligned) == 0:
            logger.error("No aligned data — check that all model outputs exist")
            conn.close()
            return

        # Step 1: Classifier baseline
        clf_metrics = evaluate(aligned, aligned["prob_spike"].values, "Classifier-only")

        # Step 2: Raw combination with conservative modifiers
        raw_probs = combine_raw(aligned)
        raw_metrics = evaluate(aligned, raw_probs, "Raw combined")

        # Step 3: Isotonic recalibration
        calibrated_probs, iso = isotonic_recalibrate(aligned, raw_probs)
        ens_metrics = evaluate(aligned, calibrated_probs, "Ensemble+isotonic")

        # Report
        logger.info(f"\n{'='*55}")
        logger.info(f"COMBINER COMPARISON (v4)")
        logger.info(f"{'='*55}")
        logger.info(f"  {'Model':<25} {'Brier':>8} {'Cal.Err':>8} {'Mean P':>8}")
        logger.info(f"  {'-'*49}")
        for name, m in [("Classifier only", clf_metrics),
                        ("Raw combined", raw_metrics),
                        ("Ensemble+isotonic", ens_metrics)]:
            logger.info(f"  {name:<25} {m['brier']:>8.4f} {m['cal_error']:>8.4f} {m['mean_forecast']:>8.4f}")
        logger.info(f"  {'-'*49}")
        logger.info(f"  Actual spike rate: {ens_metrics['actual_rate']:.4f}")

        # Pick best
        if ens_metrics["brier"] <= clf_metrics["brier"]:
            final_probs = calibrated_probs
            final_metrics = ens_metrics
            logger.info(f"\n  ✓ Using ensemble+isotonic (Brier: {ens_metrics['brier']:.4f})")
        else:
            final_probs = aligned["prob_spike"].values
            final_metrics = clf_metrics
            logger.info(f"\n  ⚠ Ensemble didn't help — falling back to classifier only")

        metrics = {"ensemble": final_metrics, "classifier": clf_metrics}
        write_output(conn, aligned, final_probs, metrics, table_name=args.output_table)

        # Compare to EVT baseline
        try:
            evt = conn.execute(
                "SELECT brier_score FROM evt_evaluation ORDER BY evaluated_at DESC LIMIT 1"
            ).fetchone()
            if evt:
                evt_brier = abs(evt[0])
                best_brier = final_metrics["brier"]
                logger.info(f"\n  EVT baseline Brier:  {evt_brier:.6f} (walk-forward OOS)")
                logger.info(f"  Best ensemble Brier: {best_brier:.6f}")
        except Exception:
            pass

    conn.close()


if __name__ == "__main__":
    main()
