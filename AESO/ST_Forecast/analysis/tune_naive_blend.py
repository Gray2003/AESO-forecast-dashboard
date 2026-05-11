"""
analysis/tune_naive_blend.py — Naive Blend Weight Tuning (1h horizon)

At 1h ahead, XGBoost alone struggles to beat naive random walk (rMAE > 1.0).
Blending XGBoost with naive (last observed price) often improves accuracy.

This script finds the optimal blend weight via neighbor search:
  blended = (1 - w) * xgb_p50 + w * pool_price_lag1
  w=0.0 → pure XGBoost
  w=1.0 → pure naive

Strategy:
  1. Coarse scan [0.0, 0.1, 0.2, ..., 1.0] in 3 parallel batches of 4
  2. Neighbor search at 0.01 resolution around coarse minimum
     evaluating w-0.01 and w+0.01 in parallel, follow lower, stop when both higher

The blend is applied to P50 only — P10/P90 are not blended since they
represent tails that naive doesn't model.

Output:
  reports/tuning/naive_blend_tuning.csv    — all evaluations
  reports/tuning/naive_blend_summary.txt   — recommendation

Usage:
    python analysis/tune_naive_blend.py --config config/st_forecast.yaml
    python analysis/tune_naive_blend.py --config config/st_forecast.yaml --folds 37
"""

import argparse
import pickle
import sqlite3
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from loguru import logger

warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).parent.parent))
from models.forecast_st import (
    get_feature_cols, load_training_data, prepare_X_y,
    get_sample_weights, DeltaEarlyStopping,
)

try:
    from xgboost import XGBRegressor
except ImportError:
    logger.error("xgboost not installed")
    sys.exit(1)

N_WORKERS  = 4
COARSE_STEP = 0.1
FINE_STEP   = 0.01
W_MIN, W_MAX = 0.0, 1.0


_W_DF  = None
_W_CFG = None


def _worker_init(df_bytes, cfg_bytes):
    global _W_DF, _W_CFG
    _W_DF  = pickle.loads(df_bytes)
    _W_CFG = pickle.loads(cfg_bytes)


def _eval_task(task):
    """task = (blend_weight: float, n_folds: int)"""
    blend_w, n_folds = task
    mae = _run_folds(_W_DF, _W_CFG, blend_w, n_folds)
    return blend_w, mae


def _run_folds(df, cfg, blend_w, n_folds):
    """
    Expanding walk-forward. For each fold:
      - Train XGBoost P50 on train set
      - Predict on test set
      - Blend: (1-w)*xgb + w*naive (last observed price)
      - Measure MAE on 1h horizon only
    """
    feature_cols = get_feature_cols(cfg)
    optional     = cfg["features"].get("optional", [])
    raw_xgb      = cfg.get("xgb_params", {})
    min_delta    = raw_xgb.get("early_stopping_min_delta", 0.01)
    es_patience  = raw_xgb.get("early_stopping_patience", 10)
    xgb_kw       = {k: v for k, v in raw_xgb.items()
                    if k not in ("random_state", "early_stopping_rounds",
                                 "early_stopping_min_delta", "early_stopping_patience")}
    xgb_kw["n_estimators"] = 500  # cap during tuning — ranking stable at 500 trees
    xgb_kw["nthread"] = 1
    seed         = raw_xgb.get("random_state", 42)
    min_train    = cfg["training"].get("min_train_rows", 2000)

    months = pd.date_range(
        df.index.min() + pd.DateOffset(months=max(1, min_train // 720)),
        df.index.max(), freq="MS",
    )
    fold_boundaries = months[-n_folds:]
    maes = []

    for fold_end in fold_boundaries:
        train_mask = df.index < fold_end
        eval_mask  = (df.index >= fold_end) & \
                     (df.index < fold_end + pd.DateOffset(months=1))
        if train_mask.sum() < min_train or eval_mask.sum() == 0:
            continue

        target_col = "price_1h_ahead"
        X_tr, y_tr, tr_idx, _ = prepare_X_y(
            df[train_mask].copy(), feature_cols, target_col, optional)
        X_ev, y_ev, _, _       = prepare_X_y(
            df[eval_mask].copy(), feature_cols, target_col, optional)
        if len(X_tr) < min_train or len(X_ev) == 0:
            continue

        # Naive = last observed price (pool_price_lag1 in the eval set)
        naive = df[eval_mask]["pool_price_lag1"].values[:len(y_ev)]

        w_tr      = get_sample_weights(tr_idx, cfg)
        val_split = int(len(X_tr) * 0.80)

        stopper = DeltaEarlyStopping(min_delta=min_delta, patience=es_patience)
        m = XGBRegressor(
            objective="reg:quantileerror", quantile_alpha=0.5,
            tree_method="hist", random_state=seed,
            callbacks=[stopper], **xgb_kw,
        )
        m.fit(
            X_tr[:val_split], y_tr[:val_split],
            sample_weight=w_tr[:val_split] if w_tr is not None else None,
            eval_set=[(X_tr[val_split:], y_tr[val_split:])],
            verbose=False,
        )
        xgb_preds = m.predict(X_ev)

        # Apply blend
        blended = (1 - blend_w) * xgb_preds + blend_w * naive
        maes.append(float(np.mean(np.abs(blended - y_ev))))

    return float(np.mean(maes)) if maes else np.inf


def parallel_eval(pool, tasks):
    futures = [pool.submit(_eval_task, t) for t in tasks]
    return [f.result() for f in futures]


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def get_db_path(cfg, config_path):
    raw = cfg.get("db_path", "../data/sqlite/cache.db")
    return (Path(config_path).parent.parent / raw).resolve()


def get_report_dir(config_path):
    d = Path(config_path).parent.parent / "reports" / "tuning"
    d.mkdir(parents=True, exist_ok=True)
    return d


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/st_forecast.yaml")
    parser.add_argument("--folds",  type=int, default=37)
    args = parser.parse_args()

    cfg        = load_config(args.config)
    db_path    = get_db_path(cfg, args.config)
    report_dir = get_report_dir(args.config)
    conn       = sqlite3.connect(db_path)
    df         = load_training_data(conn, cfg)
    conn.close()

    df_bytes  = pickle.dumps(df)
    cfg_bytes = pickle.dumps(cfg)

    logger.info("Naive Blend Weight Tuning (1h horizon)")
    logger.info(f"  Folds: {args.folds}  Workers: {N_WORKERS}")

    all_evals = {}

    with ProcessPoolExecutor(
        max_workers=N_WORKERS,
        initializer=_worker_init,
        initargs=(df_bytes, cfg_bytes),
    ) as pool:

        coarse_ws = [round(w, 2) for w in np.arange(W_MIN, W_MAX + 0.01, COARSE_STEP)]
        logger.info(f"  Coarse scan: {coarse_ws} (parallel batches of {N_WORKERS})")

        for i in range(0, len(coarse_ws), N_WORKERS):
            batch   = coarse_ws[i:i + N_WORKERS]
            tasks   = [(w, args.folds) for w in batch]
            results = parallel_eval(pool, tasks)
            for w, mae in results:
                all_evals[w] = mae
                logger.info(f"    w={w:.2f}  MAE={mae:.4f}")

        best_w   = min(all_evals, key=all_evals.get)
        best_mae = all_evals[best_w]
        logger.info(f"  Coarse min: w={best_w:.2f}  MAE={best_mae:.4f}")

        logger.info("  Fine neighbor search (step=0.01)...")
        step_num = 0

        while True:
            step_num += 1
            lo = round(best_w - FINE_STEP, 3)
            hi = round(best_w + FINE_STEP, 3)

            tasks_needed = []
            for v in [lo, hi]:
                if W_MIN <= v <= W_MAX and v not in all_evals:
                    tasks_needed.append((v, args.folds))

            if tasks_needed:
                results = parallel_eval(pool, tasks_needed)
                for w, mae in results:
                    all_evals[w] = mae

            mae_lo = all_evals.get(lo, np.inf)
            mae_hi = all_evals.get(hi, np.inf)

            logger.info(
                f"  step {step_num}: w={best_w:.3f} mae={best_mae:.4f} | "
                f"lo={lo:.3f} mae={mae_lo:.4f}  hi={hi:.3f} mae={mae_hi:.4f}"
            )

            if mae_lo < best_mae or mae_hi < best_mae:
                if mae_lo <= mae_hi:
                    best_w, best_mae = lo, mae_lo
                else:
                    best_w, best_mae = hi, mae_hi
            else:
                logger.info(f"  Converged: w={best_w:.3f}  MAE={best_mae:.4f}")
                break

    df_out = pd.DataFrame(
        sorted(all_evals.items()), columns=["blend_weight", "mae_1h"]
    )
    df_out.to_csv(report_dir / "naive_blend_tuning.csv", index=False)

    current_w    = cfg.get("naive_blend_weight_1h", 0.30)
    current_mae  = all_evals.get(current_w, np.nan)
    baseline_mae = all_evals.get(0.0, np.nan)  # pure XGBoost

    lines = [
        "=" * 60,
        "NAIVE BLEND WEIGHT TUNING — 1h Horizon",
        "=" * 60,
        f"  pure XGBoost (w=0.0):   MAE = {baseline_mae:.4f}",
        f"  config value (w={current_w:.2f}): MAE = {current_mae:.4f}",
        f"  optimised   (w={best_w:.3f}): MAE = {best_mae:.4f}",
        f"  improvement over config: {current_mae - best_mae:+.4f}",
        "",
        "All evaluations:",
        f"  {'Weight':>8}  {'MAE':>10}  {'vs pure XGB':>12}",
        f"  {'-'*8}  {'-'*10}  {'-'*12}",
    ]
    for _, row in df_out.iterrows():
        delta  = row["mae_1h"] - baseline_mae
        marker = " <-- best" if abs(row["blend_weight"] - best_w) < 0.001 else ""
        lines.append(
            f"  {row['blend_weight']:>8.3f}  {row['mae_1h']:>10.4f}  "
            f"{delta:>+12.4f}{marker}"
        )
    lines += [
        "",
        "RECOMMENDATION:",
        f"  Set in config: naive_blend_weight_1h: {best_w:.3f}",
        "=" * 60,
    ]
    txt = "\n".join(lines)
    (report_dir / "naive_blend_summary.txt").write_text(txt, encoding="utf-8")
    print("\n" + txt)
    logger.info(f"Outputs -> {report_dir}")


if __name__ == "__main__":
    main()
