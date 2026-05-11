"""
analysis/tune_xgb_params.py — XGBoost Hyperparameter Tuning

Tunes 5 XGBoost parameters via coordinate descent with exponential step search.
Each parameter is optimised one at a time while others are held at current best.
Repeats until no parameter moves more than CONVERGE_DELTA between outer iterations.

Parameters tuned:
  max_depth        integer  [2, 10]     tree depth — controls complexity
  learning_rate    float    [0.005, 0.3] shrinkage — paired with n_estimators
  subsample        float    [0.4, 1.0]  row sampling — reduces variance
  colsample_bytree float    [0.4, 1.0]  column sampling — reduces correlation
  min_child_weight float    [1, 200]    min sum of weights in leaf — spike regularisation

Search strategy per parameter:
  1. Exponential step outward in both directions (parallel 4 speculative evals)
     until MAE increases (sign flip) or bounds hit — finds bracket [lo, hi]
  2. Neighbor search within bracket at resolution FINE_STEP
     evaluating lo_candidate and hi_candidate in parallel at each step
  3. Stop when both neighbors higher than current

Parallelism:
  4-core ProcessPoolExecutor, data serialised once at startup.
  XGBoost nthread=1 per worker — no core contention.

Early stopping:
  DeltaEarlyStopping(min_delta=0.01, patience=10) — stops when val loss
  improvement < $0.01/MWh for 10 consecutive rounds. Data-backed, not count-based.

Output:
  reports/tuning/xgb_params_tuning.csv   — all evaluations
  reports/tuning/xgb_params_best.yaml    — best params ready to paste into config
  reports/tuning/xgb_params_summary.txt  — human-readable report

Usage:
    python analysis/tune_xgb_params.py --config config/st_forecast.yaml
    python analysis/tune_xgb_params.py --config config/st_forecast.yaml --folds 37
    python analysis/tune_xgb_params.py --config config/st_forecast.yaml --only max_depth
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

N_WORKERS = 4

# (min, max, is_integer, init_step, fine_step)
PARAM_SPACE = {
    "max_depth":        (2,     10,    True,  1.0,  1.0),
    "learning_rate":    (0.005, 0.3,   False, 0.01, 0.005),
    "subsample":        (0.4,   1.0,   False, 0.1,  0.05),
    "colsample_bytree": (0.4,   1.0,   False, 0.1,  0.05),
    "min_child_weight": (1,     200,   False, 5.0,  1.0),
}

CONVERGE_DELTA = 0.02   # outer loop: stop when no param moves more than this


_W_DF  = None
_W_CFG = None


def _worker_init(df_bytes, cfg_bytes):
    global _W_DF, _W_CFG
    _W_DF  = pickle.loads(df_bytes)
    _W_CFG = pickle.loads(cfg_bytes)


def _eval_task(task):
    """task = (param_overrides: dict, n_folds: int)"""
    overrides, n_folds = task
    avg, maes = _run_folds(_W_DF, _W_CFG, overrides, n_folds)
    return avg, maes, overrides


def _run_folds(df, cfg, param_overrides, n_folds):
    """Expanding walk-forward with given XGBoost param overrides."""
    feature_cols = get_feature_cols(cfg)
    optional     = cfg["features"].get("optional", [])
    horizons     = cfg.get("horizons", [1, 2])
    raw_xgb      = cfg.get("xgb_params", {})

    min_delta   = raw_xgb.get("early_stopping_min_delta", 0.01)
    es_patience = raw_xgb.get("early_stopping_patience", 10)

    # Base params — strip meta keys, apply overrides
    base_kw = {k: v for k, v in raw_xgb.items()
               if k not in ("random_state", "early_stopping_rounds",
                            "early_stopping_min_delta", "early_stopping_patience")}
    base_kw.update(param_overrides)
    base_kw["n_estimators"] = 500  # cap during tuning — ranking stable at 500 trees
    base_kw["nthread"] = 1         # 1 thread per worker
    seed = raw_xgb.get("random_state", 42)

    min_train = cfg["training"].get("min_train_rows", 2000)
    months = pd.date_range(
        df.index.min() + pd.DateOffset(months=max(1, min_train // 720)),
        df.index.max(), freq="MS",
    )
    fold_boundaries = months[-n_folds:]
    mae_by_h = {h: [] for h in horizons}

    for fold_end in fold_boundaries:
        train_mask = df.index < fold_end
        eval_mask  = (df.index >= fold_end) & \
                     (df.index < fold_end + pd.DateOffset(months=1))
        if train_mask.sum() < min_train or eval_mask.sum() == 0:
            continue

        for h in horizons:
            tc = f"price_{h}h_ahead"
            X_tr, y_tr, tr_idx, _ = prepare_X_y(
                df[train_mask].copy(), feature_cols, tc, optional)
            X_ev, y_ev, _, _ = prepare_X_y(
                df[eval_mask].copy(), feature_cols, tc, optional)
            if len(X_tr) < min_train or len(X_ev) == 0:
                continue

            w = get_sample_weights(tr_idx, cfg)
            val_split = int(len(X_tr) * 0.80)

            stopper = DeltaEarlyStopping(min_delta=min_delta, patience=es_patience)
            m = XGBRegressor(
                objective="reg:quantileerror",
                quantile_alpha=0.5,
                tree_method="hist",
                random_state=seed,
                callbacks=[stopper],
                **base_kw,
            )
            m.fit(
                X_tr[:val_split], y_tr[:val_split],
                sample_weight=w[:val_split] if w is not None else None,
                eval_set=[(X_tr[val_split:], y_tr[val_split:])],
                verbose=False,
            )
            mae_by_h[h].append(np.mean(np.abs(m.predict(X_ev) - y_ev)))

    avg_maes = {h: float(np.mean(v)) if v else np.inf for h, v in mae_by_h.items()}
    return float(np.mean(list(avg_maes.values()))), avg_maes


def parallel_eval(pool, tasks):
    futures = [pool.submit(_eval_task, t) for t in tasks]
    return [f.result() for f in futures]


def _clip(val, p_min, p_max, is_int):
    val = max(p_min, min(p_max, val))
    return round(val) if is_int else val


def _exp_search_bound(pool, current_params, param_name, direction,
                      current_mae, n_folds):
    """
    Exponential step outward along one parameter in given direction.
    Returns (bound_value, bound_mae) at the first point where MAE increases.
    Evaluates 4 speculative doublings in parallel per iteration.
    Stops immediately when hitting parameter bounds (no wasted evals).
    """
    p_min, p_max, is_int, init_step, _ = PARAM_SPACE[param_name]
    base_val  = current_params[param_name]
    step      = init_step
    last_good = base_val
    best_mae  = current_mae

    while True:
        # Build 4 speculative doublings — stop generating at boundary
        spec_vals = []
        for i in range(4):
            s   = step * (2 ** i)
            val = _clip(base_val + direction * s, p_min, p_max, is_int)
            if val == last_good:
                break   # hit boundary and clipped to same value — stop
            spec_vals.append(val)
            if val in (p_min, p_max):
                break   # reached boundary — include it but don't go further

        if not spec_vals:
            break

        tasks = [({**current_params, param_name: v}, n_folds) for v in spec_vals]
        results = parallel_eval(pool, tasks)

        for val, (mae, _, _) in zip(spec_vals, results):
            if mae < best_mae:
                last_good = val
                best_mae  = mae
                step      = abs(val - base_val) * 2
            else:
                return last_good, best_mae   # sign flip — bound found

        if last_good in (p_min, p_max):
            break   # reached hard boundary

        base_val = last_good

    return last_good, best_mae


def _neighbor_search(pool, current_params, param_name, lo, hi,
                     current_mae, n_folds):
    """
    Fine neighbor search within [lo, hi].
    Evaluates current-fine_step and current+fine_step in parallel.
    Moves toward whichever is lower. Stops when both neighbors higher.
    """
    p_min, p_max, is_int, _, fine_step = PARAM_SPACE[param_name]
    best_val = current_params[param_name]
    best_mae = current_mae
    all_evals = {best_val: current_mae}

    step_num = 0
    while True:
        step_num += 1
        lo_val = _clip(best_val - fine_step, lo, hi, is_int)
        hi_val = _clip(best_val + fine_step, lo, hi, is_int)

        tasks_needed = []
        for v in [lo_val, hi_val]:
            if v != best_val and v not in all_evals:
                tasks_needed.append(({**current_params, param_name: v}, n_folds))

        if tasks_needed:
            results = parallel_eval(pool, tasks_needed)
            for task, (mae, _, _) in zip(tasks_needed, results):
                v = task[0][param_name]
                all_evals[v] = mae

        mae_lo = all_evals.get(lo_val, np.inf)
        mae_hi = all_evals.get(hi_val, np.inf)

        logger.info(
            f"      neighbor step {step_num}: {param_name}={best_val}  "
            f"lo={lo_val} mae={mae_lo:.4f}  hi={hi_val} mae={mae_hi:.4f}"
        )

        if mae_lo < best_mae or mae_hi < best_mae:
            if mae_lo <= mae_hi:
                best_val, best_mae = lo_val, mae_lo
            else:
                best_val, best_mae = hi_val, mae_hi
        else:
            break   # both neighbors higher — converged

        if best_val == lo_val and lo_val == lo:
            break   # at lower bound
        if best_val == hi_val and hi_val == hi:
            break   # at upper bound

    return best_val, best_mae


def tune_param(pool, current_params, param_name, current_mae, n_folds):
    """Full search for one parameter: exp bound finding + neighbor refinement."""
    p_min, p_max, is_int, _, _ = PARAM_SPACE[param_name]
    logger.info(f"  Tuning {param_name} (current={current_params[param_name]})...")

    # Find bounds in both directions
    lo_val, lo_mae = _exp_search_bound(
        pool, current_params, param_name, -1, current_mae, n_folds)
    hi_val, hi_mae = _exp_search_bound(
        pool, current_params, param_name, +1, current_mae, n_folds)

    logger.info(f"    bracket: [{lo_val}, {hi_val}]  "
                f"lo_mae={lo_mae:.4f}  hi_mae={hi_mae:.4f}")

    # Refine within bracket
    best_val, best_mae = _neighbor_search(
        pool, current_params, param_name, lo_val, hi_val, current_mae, n_folds)

    move = abs(best_val - current_params[param_name])
    logger.info(
        f"    {param_name}: {current_params[param_name]} -> {best_val}  "
        f"MAE: {current_mae:.4f} -> {best_mae:.4f}  (move={move:.4f})"
    )
    return best_val, best_mae, move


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
    parser = argparse.ArgumentParser(description="Tune XGBoost hyperparameters")
    parser.add_argument("--config", default="config/st_forecast.yaml")
    parser.add_argument("--folds",  type=int, default=37)
    parser.add_argument("--only",   default=None,
                        choices=list(PARAM_SPACE.keys()),
                        help="Tune only one parameter")
    args = parser.parse_args()

    cfg        = load_config(args.config)
    db_path    = get_db_path(cfg, args.config)
    report_dir = get_report_dir(args.config)
    conn       = sqlite3.connect(db_path)
    df         = load_training_data(conn, cfg)
    conn.close()

    # Starting point from config
    raw_xgb = cfg.get("xgb_params", {})
    current_params = {
        p: raw_xgb.get(p, {
            "max_depth":        5,
            "learning_rate":    0.05,
            "subsample":        0.8,
            "colsample_bytree": 0.8,
            "min_child_weight": 10,
        }[p])
        for p in PARAM_SPACE
    }

    params_to_tune = [args.only] if args.only else list(PARAM_SPACE.keys())

    logger.info("XGBoost Hyperparameter Tuning")
    logger.info(f"  Config:     {args.config}")
    logger.info(f"  Folds:      {args.folds}")
    logger.info(f"  Workers:    {N_WORKERS}")
    logger.info(f"  Tuning:     {params_to_tune}")
    logger.info(f"  Starting:   {current_params}")

    df_bytes  = pickle.dumps(df)
    cfg_bytes = pickle.dumps(cfg)
    all_rows  = []

    with ProcessPoolExecutor(
        max_workers=N_WORKERS,
        initializer=_worker_init,
        initargs=(df_bytes, cfg_bytes),
    ) as pool:
        # Baseline
        (baseline_mae, baseline_h, _), = parallel_eval(pool, [(current_params, args.folds)])
        logger.info(f"  Baseline MAE={baseline_mae:.4f}  {baseline_h}")
        all_rows.append({"iteration": 0, "param": "baseline",
                         "value": None, "avg_mae": baseline_mae, **baseline_h})

        current_mae = baseline_mae
        outer_iter  = 0

        while True:
            outer_iter += 1
            logger.info(f"\n=== Outer iteration {outer_iter} ===")
            max_move = 0.0

            for param_name in params_to_tune:
                best_val, best_mae, move = tune_param(
                    pool, current_params, param_name, current_mae, args.folds)

                all_rows.append({
                    "iteration": outer_iter,
                    "param":     param_name,
                    "value":     best_val,
                    "avg_mae":   best_mae,
                })
                current_params[param_name] = best_val
                current_mae = best_mae
                max_move    = max(max_move, move)

            logger.info(
                f"Outer iter {outer_iter} done: max_move={max_move:.4f}  "
                f"MAE={current_mae:.4f}  params={current_params}"
            )

            if max_move < CONVERGE_DELTA:
                logger.info("Converged.")
                break
            if outer_iter >= 5:
                logger.warning("Max outer iterations reached.")
                break

    df_out = pd.DataFrame(all_rows)
    df_out.to_csv(report_dir / "xgb_params_tuning.csv", index=False)

    # Best params YAML
    best_yaml_path = report_dir / "xgb_params_best.yaml"
    best_block = {
        "xgb_params": {
            "n_estimators":              2000,
            "early_stopping_min_delta":  0.01,
            "early_stopping_patience":   10,
            **{p: (int(v) if PARAM_SPACE[p][2] else round(float(v), 4))
               for p, v in current_params.items()},
            "random_state": 42,
        }
    }
    with open(best_yaml_path, "w") as f:
        yaml.dump(best_block, f, default_flow_style=False, sort_keys=False)

    # Summary report
    lines = [
        "=" * 65,
        "XGBoost Hyperparameter Tuning — Results",
        "=" * 65,
        f"Folds: {args.folds}  Workers: {N_WORKERS}",
        f"Baseline MAE: {baseline_mae:.4f}",
        f"Final    MAE: {current_mae:.4f}  "
        f"(improvement: {baseline_mae - current_mae:+.4f})",
        "",
        "Best parameters found:",
        f"  {'Parameter':<22}  {'Config value':>14}  {'Tuned value':>12}  {'Change'}",
        f"  {'-'*22}  {'-'*14}  {'-'*12}  {'-'*10}",
    ]
    for p, tuned_val in current_params.items():
        orig = raw_xgb.get(p, "?")
        chg  = "" if tuned_val == orig else f"{orig} -> {tuned_val}"
        lines.append(f"  {p:<22}  {str(orig):>14}  {str(tuned_val):>12}  {chg}")

    lines += [
        "",
        "Paste into config/st_forecast.yaml xgb_params section:",
        f"  (see {best_yaml_path})",
        "",
        "REMAINING ARBITRARY PARAMETERS (not tuned by this script):",
        "  cal_split=0.80       train/cal split in train_models — standard, not tuned",
        "  stop_split=0.90      final retrain stop signal split — standard, not tuned",
        "  val_split=0.80       tuning fold internal val split — standard, not tuned",
        "  naive_blend_1h=0.30  re-run phase 2 after retraining to get data-backed value",
        "  COORD_CONVERGE=0.02  coord descent stop delta — insensitive above 0.01",
        "  W_MIN/W_MAX=0.05/4   regime weight bounds — domain constraint not a tuning param",
        "  MIN_HL/MAX_HL=0.2/3  halflife bounds — domain constraint",
        "=" * 65,
    ]

    txt = "\n".join(lines)
    (report_dir / "xgb_params_summary.txt").write_text(txt, encoding="utf-8")
    print("\n" + txt)
    logger.info(f"All outputs -> {report_dir}")


if __name__ == "__main__":
    main()
