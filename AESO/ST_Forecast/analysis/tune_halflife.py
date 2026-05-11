"""
analysis/tune_halflife.py — Time Decay Halflife Tuning

PARALLELISM
-----------
4-core ProcessPoolExecutor. Workers are initialised ONCE with the full
DataFrame (serialised via pickle at startup, not per-task). XGBoost is
capped at nthread=1 per worker so 4 processes * 1 thread = 4 logical cores
with no contention.

WHY NOT JULIA?
--------------
The bottleneck is XGBoost tree fitting, implemented in C++ regardless of
whether we call it from Python or Julia. Julia would only help if we wrote
our own tree algorithm. The Python overhead per fold is <5ms vs ~1-3s for
fitting — not worth the dependency.

METHOD 1 — Parallel golden section search on halflife
------------------------------------------------------
Step 1  Coarse parallel scan: evaluate [null, 0.5, 1.0, 1.5, 2.0, 2.5] all
        in parallel (2 batches of 4 on 4 cores). Identifies bracket [lo, hi]
        around the minimum.

Step 2  Golden section within bracket. Each iteration evaluates 2 candidate
        points in parallel. Converges in O(log(1/precision)) evaluations.

        Golden section ratio phi=(sqrt(5)-1)/2≈0.618 guarantees minimum
        evaluations per bit of precision for unimodal functions. Better than
        bisection for 1D continuous optimisation.

        If sign flipped between e.g. 1.0 and 2.0:
          c = 2.0 - 0.618*(2.0-1.0) = 1.382
          d = 1.0 + 0.618*(2.0-1.0) = 1.618
          Evaluate c and d in parallel.
          If MAE(c) < MAE(d): new bracket = [1.0, 1.618], else [1.382, 2.0]
          Repeat until bracket width < 0.05yr.

METHOD 2 — Coordinate descent with exponential step search
----------------------------------------------------------
One weight per regime year (2021, 2022, ..., present). For each coordinate:

  Forward exponential:  try w + 0.1, w + 0.2, w + 0.4, w + 0.8 in parallel
                        (4 speculative evals). Keep doubling from last
                        improvement until sign flip — upper bound found.

  Backward exponential: from last good position, try w - 0.1, -0.2, -0.4,
                        -0.8 in parallel. Keep until sign flip — lower
                        bound found.

  Golden section:       find exact minimum within [lower, upper] bounds.
                        2 parallel evals per step.

  Repeat all coordinates until no coordinate moves more than delta=0.02.

Output
------
  reports/tuning/halflife_search.csv / .txt    — method 1
  reports/tuning/regime_weights.csv / .txt     — method 2
  reports/tuning/tuning_summary.txt            — recommendation

Usage:
    python analysis/tune_halflife.py --config config/st_forecast.yaml
    python analysis/tune_halflife.py --config config/st_forecast.yaml --folds 37
    python analysis/tune_halflife.py --config config/st_forecast.yaml --method 1
"""

import argparse
import pickle
import sqlite3
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from loguru import logger

warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).parent.parent))
from models.forecast_st import get_feature_cols, load_training_data, prepare_X_y, DeltaEarlyStopping

try:
    from xgboost import XGBRegressor
except ImportError:
    logger.error("xgboost not installed")
    sys.exit(1)

COORD_CONVERGE_DELTA = 0.02          # stop coord descent when no weight moves > 0.02
N_WORKERS = 4


# DataFrame is serialised ONCE at worker startup via initializer.
# Not re-sent for every task — avoids 100MB serialization overhead per eval.

_W_DF  = None
_W_CFG = None


def _worker_init(df_bytes, cfg_bytes):
    global _W_DF, _W_CFG
    _W_DF  = pickle.loads(df_bytes)
    _W_CFG = pickle.loads(cfg_bytes)


def _eval_task(task):
    """
    Picklable task executed in worker process.
    task = ("halflife", value, n_folds)
          | ("regime",  np.ndarray of weights per year, years_list, n_folds)
    Returns (avg_mae, {horizon: mae})
    """
    kind = task[0]
    n_folds = task[-1]

    if kind == "halflife":
        halflife = task[1]
        def weight_fn(idx):
            if halflife is None:
                return None
            max_date = idx.max()
            age = (max_date - idx).total_seconds() / (365.25 * 24 * 3600)
            return np.exp(-np.log(2) / halflife * age)

    elif kind == "regime":
        weights_arr, years_list = task[1], task[2]
        year_map = dict(zip(years_list, weights_arr))
        def weight_fn(idx):
            return np.array([year_map.get(yr, 1.0) for yr in idx.year])

    maes = _run_folds(_W_DF, _W_CFG, weight_fn, n_folds)
    avg  = float(np.mean(list(maes.values())))
    return avg, maes


def _run_folds(df, cfg, weight_fn, n_folds):
    """Run expanding walk-forward. Returns {horizon: avg_mae}."""
    feature_cols = get_feature_cols(cfg)
    optional     = cfg["features"].get("optional", [])
    horizons     = cfg.get("horizons", [1, 2])
    raw_xgb      = cfg.get("xgb_params", {})
    min_delta    = raw_xgb.get("early_stopping_min_delta", 0.01)
    es_patience  = raw_xgb.get("early_stopping_patience", 10)
    xgb_params   = {k: v for k, v in raw_xgb.items()
                    if k not in ("random_state", "early_stopping_rounds",
                                 "early_stopping_min_delta", "early_stopping_patience")}
    # Cap trees during tuning — ranking between candidates is stable at 500 trees.
    # Production training (run_st_pipeline.py) still uses the full 2000 ceiling.
    xgb_params["n_estimators"] = 500
    xgb_params["nthread"] = 1   # 1 thread per worker — 4 workers = 4 cores total
    seed         = raw_xgb.get("random_state", 42)
    min_train    = cfg["training"].get("min_train_rows", 2000)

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

            w = weight_fn(tr_idx)
            val_split = int(len(X_tr) * 0.80)
            stopper = DeltaEarlyStopping(min_delta=min_delta, patience=es_patience)
            m = XGBRegressor(objective="reg:quantileerror", quantile_alpha=0.5,
                             tree_method="hist", random_state=seed,
                             callbacks=[stopper], **xgb_params)
            m.fit(X_tr[:val_split], y_tr[:val_split],
                  sample_weight=w[:val_split] if w is not None else None,
                  eval_set=[(X_tr[val_split:], y_tr[val_split:])],
                  verbose=False)
            mae_by_h[h].append(np.mean(np.abs(m.predict(X_ev) - y_ev)))

    return {h: float(np.mean(v)) if v else np.inf for h, v in mae_by_h.items()}


def parallel_eval(pool, tasks):
    """Submit tasks, return list of (avg_mae, horizon_maes) in same order."""
    futures = [pool.submit(_eval_task, t) for t in tasks]
    return [f.result() for f in futures]


def method1_neighbor_search(pool, n_folds, report_dir):
    """
    Step 1 — Coarse parallel scan to find approximate minimum.
    Step 2 — Neighbor search: evaluate current-0.1 and current+0.1 in parallel.
             Follow whichever is lower. Stop when both neighbors are higher.

    Example:
      Coarse min at 1.0 -> eval [0.9, 1.1] in parallel
      0.9=29.4 < 1.0=29.8 -> move to 0.9, eval [0.8, 1.0]
      0.8=29.5 > 0.9=29.4 and 1.0=29.8 > 0.9=29.4 -> 0.9 is minimum, stop
    """
    logger.info("METHOD 1: Parallel neighbor search")
    STEP = 0.1
    MIN_HL = 0.2
    MAX_HL = 3.0

    coarse_candidates = [None, 0.5, 1.0, 1.5, 2.0, 2.5]
    logger.info(f"  Coarse scan: {coarse_candidates} (parallel)")
    tasks   = [("halflife", hl, n_folds) for hl in coarse_candidates]
    results = parallel_eval(pool, tasks)

    coarse_rows = []
    for hl, (avg_mae, h_maes) in zip(coarse_candidates, results):
        label = f"{hl}yr" if hl else "no_decay"
        logger.info(f"    {label:<10}  avg_mae={avg_mae:.4f}")
        coarse_rows.append({"halflife": hl, "avg_mae": avg_mae})

    baseline_mae = next(r["avg_mae"] for r in coarse_rows if r["halflife"] is None)

    # Find coarse minimum (numeric halflives only)
    numeric = [(r["halflife"], r["avg_mae"]) for r in coarse_rows if r["halflife"] is not None]
    numeric.sort(key=lambda x: x[0])
    best_hl, best_mae = min(numeric, key=lambda x: x[1])
    logger.info(f"  Coarse min at {best_hl}yr  MAE={best_mae:.4f}")

    all_evals = {hl: mae for hl, mae in numeric}
    step_num = 0

    while True:
        step_num += 1
        lo = round(best_hl - STEP, 2)
        hi = round(best_hl + STEP, 2)

        # Build tasks only for neighbors not already evaluated
        tasks_needed = []
        if lo >= MIN_HL and lo not in all_evals:
            tasks_needed.append(("halflife", lo, n_folds))
        if hi <= MAX_HL and hi not in all_evals:
            tasks_needed.append(("halflife", hi, n_folds))

        # Fetch missing neighbors in parallel
        if tasks_needed:
            new_results = parallel_eval(pool, tasks_needed)
            for task, (mae, _) in zip(tasks_needed, new_results):
                all_evals[task[1]] = mae
                coarse_rows.append({"halflife": task[1], "avg_mae": mae})

        mae_lo = all_evals.get(lo, np.inf)
        mae_hi = all_evals.get(hi, np.inf)

        logger.info(
            f"  step {step_num}: current={best_hl}yr mae={best_mae:.4f} | "
            f"lo={lo}yr mae={mae_lo:.4f}  hi={hi}yr mae={mae_hi:.4f}"
        )

        if mae_lo < best_mae or mae_hi < best_mae:
            # Move toward lower neighbor
            if mae_lo <= mae_hi:
                best_hl, best_mae = lo, mae_lo
                logger.info(f"    -> moved left to {best_hl}yr")
            else:
                best_hl, best_mae = hi, mae_hi
                logger.info(f"    -> moved right to {best_hl}yr")
        else:
            # Both neighbors are higher — found minimum
            logger.info(f"  Converged: {best_hl}yr is minimum  MAE={best_mae:.4f}")
            break

    df_out = pd.DataFrame(coarse_rows).sort_values("halflife")
    df_out.to_csv(report_dir / "halflife_search.csv", index=False)

    lines = [
        "=" * 60,
        "METHOD 1: Parallel Neighbor Search",
        "=" * 60,
        f"{'Halflife':<12}  {'Avg MAE':>10}  {'vs baseline':>12}",
        f"  {'-'*12}  {'-'*10}  {'-'*12}",
    ]
    for _, row in df_out.iterrows():
        hl_s  = f"{row['halflife']}yr" if row["halflife"] else "no_decay"
        delta = row["avg_mae"] - baseline_mae
        marker = " <-- best" if row["halflife"] == best_hl else ""
        lines.append(f"  {hl_s:<12}  {row['avg_mae']:>10.4f}  {delta:>+12.4f}{marker}")
    lines += [
        "",
        f"Converged at: {best_hl}yr",
        f"  MAE = {best_mae:.4f}  (baseline={baseline_mae:.4f}  "
        f"delta={best_mae - baseline_mae:+.4f})",
    ]
    txt = "\n".join(lines)
    (report_dir / "halflife_search.txt").write_text(txt, encoding="utf-8")
    print("\n" + txt)
    return best_hl, best_mae, baseline_mae


def _exp_search_bound(pool, weights, years, fixed_dim, direction, n_folds):
    """
    Exponential forward search along one coordinate.
    Returns (bound_value, bound_mae) where MAE first increased.
    Evaluates 4 speculative steps in parallel, keeps doubling from last improvement.
    """
    w        = list(weights)
    base_val = w[fixed_dim]
    step     = 0.1
    last_good_val = base_val
    current_mae   = np.inf   # will be overwritten first iteration

    # Evaluate baseline
    w_base = np.array(w)
    (current_mae, _), = parallel_eval(pool, [("regime", w_base, years, n_folds)])

    W_MIN, W_MAX = 0.05, 4.0   # hard bounds on regime weights

    while True:
        # Build 4 speculative doublings — but only include values inside bounds
        # and stop generating once we hit the boundary (no point evaluating clips)
        speculative_vals = []
        for i in range(4):
            s   = step * (2 ** i)
            val = base_val + direction * s
            if val < W_MIN or val > W_MAX:
                break       # hit boundary — no further steps possible
            speculative_vals.append(round(val, 4))

        if not speculative_vals:
            # Already at boundary — nothing left to search
            break

        spec_tasks = []
        for sv in speculative_vals:
            w_try = list(weights)
            w_try[fixed_dim] = sv
            spec_tasks.append(("regime", np.array(w_try), years, n_folds))

        spec_results = parallel_eval(pool, spec_tasks)

        # Walk through results: keep going as long as MAE improves
        for sv, (mae, _) in zip(speculative_vals, spec_results):
            if mae < current_mae:
                last_good_val = sv
                current_mae   = mae
                step          = abs(sv - base_val) * 2  # next doubling from new base
            else:
                # MAE increased — sign flip, bound found
                return last_good_val, current_mae

        # All 4 improved — advance base and keep doubling
        base_val = last_good_val

    return last_good_val, current_mae


def _parallel_bracket_scan_coord(pool, weights, years, dim, lo, hi, n_folds, n_points=8):
    """
    Parallel bracket scan along one coordinate within [lo, hi].

    Replaces golden section (22 sequential single-evals, 3 workers idle) with
    two rounds of n_points parallel evaluations — all 4 workers active each batch.

    Round 1: n_points evenly spaced in [lo, hi]         → 2 batches of 4
    Round 2: n_points around the Round 1 best (±1 step) → 2 batches of 4
    Total: 4 batches vs ~22 sequential evals — ~5x faster per coordinate.
    """
    def eval_grid(pts):
        tasks = []
        for v in pts:
            w = list(weights); w[dim] = round(float(v), 4)
            tasks.append(("regime", np.array(w), years, n_folds))
        results = parallel_eval(pool, tasks)
        return [(float(v), mae) for v, (mae, _) in zip(pts, results)]

    # Round 1 — coarse scan across full bracket
    pts1 = np.linspace(lo, hi, n_points)
    res1 = eval_grid(pts1)
    best_v, best_mae = min(res1, key=lambda x: x[1])

    # Round 2 — fine scan in ±1 step around best
    step = (hi - lo) / (n_points - 1)
    lo2  = max(lo, best_v - step)
    hi2  = min(hi, best_v + step)
    if hi2 - lo2 > COORD_CONVERGE_DELTA:
        pts2 = np.linspace(lo2, hi2, n_points)
        res2 = eval_grid(pts2)
        best_v2, best_mae2 = min(res2, key=lambda x: x[1])
        if best_mae2 < best_mae:
            best_v, best_mae = best_v2, best_mae2

    return round(best_v, 3), best_mae


def method2_coord_descent(pool, df, n_folds, report_dir):
    logger.info("METHOD 2: Coordinate descent with exponential step search")

    years   = sorted(df.index.year.unique().tolist())
    n_years = len(years)
    weights = [1.0] * n_years

    logger.info(f"  Regime years: {years}")

    # Baseline
    (baseline_mae, _), = parallel_eval(
        pool, [("regime", np.array(weights), years, n_folds)])
    logger.info(f"  Baseline (all weights=1.0): MAE={baseline_mae:.4f}")

    iteration = 0
    current_mae = baseline_mae

    while True:
        iteration += 1
        max_move = 0.0
        logger.info(f"  --- Iteration {iteration} ---")

        for i, yr in enumerate(years):
            old_w = weights[i]

            # Forward exponential search
            fwd_val, fwd_mae = _exp_search_bound(
                pool, weights, years, i, +1, n_folds)
            # Backward exponential search (in parallel with forward would need
            # async — sequential here since they share the same coordinate)
            bwd_val, bwd_mae = _exp_search_bound(
                pool, weights, years, i, -1, n_folds)

            lo = min(bwd_val, old_w)
            hi = max(fwd_val, old_w)

            if hi - lo < COORD_CONVERGE_DELTA:
                logger.info(f"    yr={yr}  no improvement, skipping")
                continue

            best_val, best_mae = _parallel_bracket_scan_coord(
                pool, weights, years, i, lo, hi, n_folds)

            move = abs(best_val - old_w)
            max_move = max(max_move, move)
            weights[i] = best_val
            current_mae = best_mae

            w_str = "  ".join(f"{y}:{w:.2f}" for y, w in zip(years, weights))
            logger.info(
                f"    yr={yr}  {old_w:.3f} -> {best_val:.3f} "
                f"(move={move:.3f})  MAE={best_mae:.4f}  [{w_str}]"
            )

        logger.info(f"  Iteration {iteration} done: max_move={max_move:.4f}  MAE={current_mae:.4f}")

        if max_move < COORD_CONVERGE_DELTA:
            logger.info(f"  Converged after {iteration} iterations")
            break
        if iteration >= 15:
            logger.warning(f"  Max iterations reached without full convergence")
            break

    # Normalise weights so max=1.0
    w_arr = np.array(weights)
    w_arr = w_arr / w_arr.max()
    weights = w_arr.tolist()

    weight_df = pd.DataFrame({"year": years, "weight": [round(w, 4) for w in weights]})
    weight_df.to_csv(report_dir / "regime_weights.csv", index=False)

    lines = [
        "=" * 60,
        "METHOD 2: Coordinate Descent — Per-Regime Weights",
        "=" * 60,
        f"Iterations: {iteration}  Converged: {max_move < COORD_CONVERGE_DELTA}",
        "",
        f"{'Year':<8}  {'Weight':>8}  {'Influence'}",
        f"  {'-'*8}  {'-'*8}  {'-'*20}",
    ]
    for _, row in weight_df.iterrows():
        w = row["weight"]
        interp = ("high" if w >= 0.85 else
                  "moderate" if w >= 0.5 else
                  "low" if w >= 0.2 else "near-ignored")
        lines.append(f"  {int(row['year']):<8}  {w:>8.4f}  {interp}")
    lines += ["", f"Final avg MAE: {current_mae:.4f}",
              f"vs baseline:   {current_mae - baseline_mae:+.4f}"]
    txt = "\n".join(lines)
    (report_dir / "regime_weights.txt").write_text(txt, encoding="utf-8")
    print("\n" + txt)
    return weight_df, current_mae, baseline_mae


def write_summary(report_dir, best_hl, hl_mae, regime_df, regime_mae, baseline_mae):
    lines = [
        "=" * 70,
        "TUNING SUMMARY",
        "=" * 70,
        f"Baseline (uniform weights):       MAE = {baseline_mae:.4f}",
        f"Method 1 (halflife={best_hl}yr):  MAE = {hl_mae:.4f}"
        f"  delta={hl_mae - baseline_mae:+.4f}",
        f"Method 2 (per-regime):            MAE = {regime_mae:.4f}"
        f"  delta={regime_mae - baseline_mae:+.4f}",
        "",
    ]
    best = 1 if hl_mae <= regime_mae else 2
    lines.append(f"WINNER: Method {best}")
    lines.append("")
    if best == 1:
        lines += [
            f"  Set in config:",
            f"    time_decay_halflife_years: {best_hl}",
            f"    # remove regime_weights_path if set",
        ]
    else:
        margin = hl_mae - regime_mae
        if margin < 0.5:
            lines.append(
                "  WARNING: Method 2 wins by only {:.4f} MAE. "
                "Prefer Method 1 — fewer parameters, less tuning-fold overfit.".format(margin)
            )
        lines += [
            f"  Set in config:",
            f"    regime_weights_path: {report_dir / 'regime_weights.csv'}",
            f"    time_decay_halflife_years: null",
            "",
            "  Per-regime weights:",
        ]
        for _, row in regime_df.iterrows():
            lines.append(f"    {int(row['year'])}: {row['weight']:.4f}")
    lines.append("=" * 70)
    txt = "\n".join(lines)
    (report_dir / "tuning_summary.txt").write_text(txt, encoding="utf-8")
    print("\n" + txt)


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
    parser.add_argument("--method", type=int, default=0, choices=[0, 1, 2],
                        help="0=both (default), 1=golden section only, 2=regime only")
    args = parser.parse_args()

    cfg        = load_config(args.config)
    db_path    = get_db_path(cfg, args.config)
    report_dir = get_report_dir(args.config)
    conn       = sqlite3.connect(db_path)
    df         = load_training_data(conn, cfg)
    conn.close()

    # Serialise once — workers load from bytes, not re-sent per task
    df_bytes  = pickle.dumps(df)
    cfg_bytes = pickle.dumps(cfg)

    logger.info(f"Tuning with {N_WORKERS} workers, {args.folds} folds")
    logger.info(f"Data: {len(df):,} rows  "
                f"[{df.index.min().date()} -> {df.index.max().date()}]")
    logger.info(f"Regimes (years): {sorted(df.index.year.unique().tolist())}")
    logger.info("")

    best_hl = hl_mae = baseline_mae = None
    regime_df = regime_mae = None

    with ProcessPoolExecutor(
        max_workers=N_WORKERS,
        initializer=_worker_init,
        initargs=(df_bytes, cfg_bytes),
    ) as pool:
        if args.method in (0, 1):
            best_hl, hl_mae, baseline_mae = method1_neighbor_search(
                pool, args.folds, report_dir)

        if args.method in (0, 2):
            regime_df, regime_mae, bm = method2_coord_descent(
                pool, df, args.folds, report_dir)
            if baseline_mae is None:
                baseline_mae = bm

    if args.method == 0:
        write_summary(report_dir, best_hl, hl_mae, regime_df, regime_mae, baseline_mae)

    logger.info(f"All outputs -> {report_dir}")


if __name__ == "__main__":
    main()
