"""
analysis/tune_min_train.py — Minimum Training Rows Learning Curve

Finds the true minimum useful training size by training on increasing
subsets and measuring OOS MAE. The optimal min_train_rows is the elbow
point — where MAE flattens and adding more data yields diminishing returns.

Method:
  For each candidate training size N:
    - Use the most recent N rows as training data (most recent = most relevant)
    - Evaluate on the next month (OOS)
    - Repeat across 12 fixed OOS months (recent months, same for all N)
    - Average OOS MAE

  The elbow is found automatically:
    - Compute MAE improvement per 1000 additional rows
    - Elbow = first point where marginal improvement < threshold (0.05 CAD/MWh per 1000 rows)

Candidates: 500, 1000, 2000, 3000, 4000, 6000, 8000, 12000, 17520 (2yr)
  Evaluated in 2 parallel batches — independent across sizes.

Output:
  reports/tuning/min_train_curve.csv     — MAE at each training size
  reports/tuning/min_train_curve.png     — learning curve plot
  reports/tuning/min_train_summary.txt   — elbow recommendation

Usage:
    python analysis/tune_min_train.py --config config/st_forecast.yaml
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

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _PLT = True
except ImportError:
    _PLT = False

N_WORKERS = 4
N_OOS_MONTHS = 12          # fixed OOS evaluation window (most recent 12 months)
MARGINAL_THRESHOLD = 0.05  # CAD/MWh improvement per 1000 additional rows — below = plateau

CANDIDATES = [500, 1000, 2000, 3000, 4000, 6000, 8000, 12000, 17520]


_W_DF  = None
_W_CFG = None


def _worker_init(df_bytes, cfg_bytes):
    global _W_DF, _W_CFG
    _W_DF  = pickle.loads(df_bytes)
    _W_CFG = pickle.loads(cfg_bytes)


def _eval_task(task):
    """task = (n_train: int,)"""
    n_train, = task
    mae_h1, mae_h2 = _run_curve_point(_W_DF, _W_CFG, n_train)
    return n_train, mae_h1, mae_h2


def _run_curve_point(df, cfg, n_train):
    """
    For a given training size, evaluate across N_OOS_MONTHS fixed OOS months.
    Uses the n_train rows immediately before each OOS month as training data.
    Returns avg MAE for 1h and 2h horizons.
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
    seed = raw_xgb.get("random_state", 42)

    # Fixed OOS months — most recent N_OOS_MONTHS in the dataset
    months = pd.date_range(df.index.min(), df.index.max(), freq="MS")
    oos_months = months[-N_OOS_MONTHS:]

    maes = {1: [], 2: []}

    for fold_start in oos_months:
        fold_end = fold_start + pd.DateOffset(months=1)

        # Take exactly n_train rows before this fold
        available = df[df.index < fold_start]
        if len(available) < n_train:
            continue   # not enough data for this training size
        train_df = available.iloc[-n_train:]
        eval_df  = df[(df.index >= fold_start) & (df.index < fold_end)]

        if len(eval_df) == 0:
            continue

        for h in [1, 2]:
            tc = f"price_{h}h_ahead"
            X_tr, y_tr, tr_idx, _ = prepare_X_y(
                train_df.copy(), feature_cols, tc, optional)
            X_ev, y_ev, _, _ = prepare_X_y(
                eval_df.copy(), feature_cols, tc, optional)

            if len(X_tr) < 100 or len(X_ev) == 0:
                continue

            w         = get_sample_weights(tr_idx, cfg)
            val_split = int(len(X_tr) * 0.80)

            stopper = DeltaEarlyStopping(min_delta=min_delta, patience=es_patience)
            m = XGBRegressor(
                objective="reg:quantileerror", quantile_alpha=0.5,
                tree_method="hist", random_state=seed,
                callbacks=[stopper], **xgb_kw,
            )
            m.fit(
                X_tr[:val_split], y_tr[:val_split],
                sample_weight=w[:val_split] if w is not None else None,
                eval_set=[(X_tr[val_split:], y_tr[val_split:])],
                verbose=False,
            )
            maes[h].append(float(np.mean(np.abs(m.predict(X_ev) - y_ev))))

    mae_h1 = float(np.mean(maes[1])) if maes[1] else np.inf
    mae_h2 = float(np.mean(maes[2])) if maes[2] else np.inf
    return mae_h1, mae_h2


def parallel_eval(pool, tasks):
    futures = [pool.submit(_eval_task, t) for t in tasks]
    return [f.result() for f in futures]


def find_elbow(sizes, maes, threshold=MARGINAL_THRESHOLD):
    """
    Find first point where marginal improvement per 1000 rows < threshold.
    Returns the training size at that elbow.
    """
    for i in range(1, len(sizes)):
        delta_mae  = maes[i - 1] - maes[i]           # improvement
        delta_rows = (sizes[i] - sizes[i - 1]) / 1000 # in thousands
        if delta_rows <= 0:
            continue
        marginal = delta_mae / delta_rows
        if marginal < threshold:
            return sizes[i - 1]   # previous size was the elbow
    return sizes[-1]   # never plateaued — use max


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
    args = parser.parse_args()

    cfg        = load_config(args.config)
    db_path    = get_db_path(cfg, args.config)
    report_dir = get_report_dir(args.config)
    conn       = sqlite3.connect(db_path)
    df         = load_training_data(conn, cfg)
    conn.close()

    # Filter out sizes larger than available data
    max_available = len(df)
    candidates    = [n for n in CANDIDATES if n < max_available]
    logger.info(f"Learning Curve: min_train_rows")
    logger.info(f"  Candidates: {candidates}")
    logger.info(f"  OOS months: {N_OOS_MONTHS} (most recent)")
    logger.info(f"  Workers:    {N_WORKERS}")

    df_bytes  = pickle.dumps(df)
    cfg_bytes = pickle.dumps(cfg)
    results   = []

    with ProcessPoolExecutor(
        max_workers=N_WORKERS,
        initializer=_worker_init,
        initargs=(df_bytes, cfg_bytes),
    ) as pool:
        # Evaluate in parallel batches
        for i in range(0, len(candidates), N_WORKERS):
            batch   = candidates[i:i + N_WORKERS]
            tasks   = [(n,) for n in batch]
            outputs = parallel_eval(pool, tasks)
            for n, mae1, mae2 in outputs:
                results.append({"n_train": n, "mae_1h": round(mae1, 4),
                                 "mae_h2": round(mae2, 4),
                                 "mae_avg": round((mae1 + mae2) / 2, 4)})
                logger.info(f"  n={n:>6}  1h={mae1:.4f}  2h={mae2:.4f}")

    df_out = pd.DataFrame(results).sort_values("n_train")
    df_out.to_csv(report_dir / "min_train_curve.csv", index=False)

    # Elbow detection
    valid     = df_out[df_out["mae_avg"] < np.inf]
    sizes     = valid["n_train"].tolist()
    maes_avg  = valid["mae_avg"].tolist()
    maes_1h   = valid["mae_1h"].tolist()

    elbow_avg = find_elbow(sizes, maes_avg)
    elbow_1h  = find_elbow(sizes, maes_1h)

    # Use 1h elbow as it's the harder horizon — more data needed
    recommendation = elbow_1h

    if _PLT:
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.plot(valid["n_train"], valid["mae_1h"],  "o-", label="1h MAE", color="#3498db")
        ax.plot(valid["n_train"], valid["mae_h2"],  "s-", label="2h MAE", color="#e74c3c")
        ax.plot(valid["n_train"], valid["mae_avg"], "^--", label="avg MAE",
                color="#2ecc71", alpha=0.7)
        ax.axvline(recommendation, color="orange", linestyle="--", linewidth=1.5,
                   label=f"Elbow (1h): {recommendation:,}")
        ax.axvline(cfg["training"].get("min_train_rows", 2000),
                   color="gray", linestyle=":", linewidth=1.2,
                   label=f"Current: {cfg['training'].get('min_train_rows', 2000):,}")
        ax.set_xlabel("Training rows")
        ax.set_ylabel("OOS MAE (CAD/MWh)")
        ax.set_title("Learning Curve — min_train_rows")
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        fig.savefig(report_dir / "min_train_curve.png", dpi=150)
        plt.close(fig)
        logger.info(f"  Plot saved -> {report_dir / 'min_train_curve.png'}")

    current_min = cfg["training"].get("min_train_rows", 2000)
    lines = [
        "=" * 65,
        "MINIMUM TRAINING ROWS — Learning Curve",
        "=" * 65,
        f"Elbow threshold: {MARGINAL_THRESHOLD} CAD/MWh improvement per 1,000 rows",
        f"OOS evaluation:  {N_OOS_MONTHS} most recent months",
        "",
        f"  {'N rows':>8}  {'1h MAE':>10}  {'2h MAE':>10}  {'Avg MAE':>10}  "
        f"{'Marginal /1k rows':>18}",
        f"  {'-'*8}  {'-'*10}  {'-'*10}  {'-'*10}  {'-'*18}",
    ]
    for i, (_, row) in enumerate(valid.iterrows()):
        n    = int(row["n_train"])
        if i > 0:
            prev_n   = int(valid.iloc[i - 1]["n_train"])
            prev_avg = valid.iloc[i - 1]["mae_avg"]
            delta_k  = (n - prev_n) / 1000
            marginal = (prev_avg - row["mae_avg"]) / delta_k if delta_k > 0 else 0
            marg_str = f"{marginal:+.4f}"
        else:
            marg_str = "—"
        marker = " <-- elbow" if n == recommendation else ""
        lines.append(
            f"  {n:>8,}  {row['mae_1h']:>10.4f}  {row['mae_h2']:>10.4f}  "
            f"{row['mae_avg']:>10.4f}  {marg_str:>18}{marker}"
        )
    lines += [
        "",
        f"RECOMMENDATION:",
        f"  Elbow at 1h:  {elbow_1h:,} rows",
        f"  Elbow at avg: {elbow_avg:,} rows",
        f"  Current setting: {current_min:,} rows",
        "",
        f"  Set in config: min_train_rows: {recommendation}",
        "",
        "  Note: this is the minimum. Expanding window uses all available",
        "  data — min_train_rows only gates the first fold.",
        "=" * 65,
    ]
    txt = "\n".join(lines)
    (report_dir / "min_train_summary.txt").write_text(txt, encoding="utf-8")
    print("\n" + txt)
    logger.info(f"Outputs -> {report_dir}")


if __name__ == "__main__":
    main()
