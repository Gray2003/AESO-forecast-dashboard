"""
walk_forward_oos.py — True Out-of-Sample Walk-Forward Orchestrator

FIX-8:  True walk-forward — at each fold boundary the full model stack
        (classifier, regime, garch, har_rv, combiner, price_forecast) is
        retrained on data up to that date, then evaluated on the next OOS window.

FIX-9:  Regime label alignment — after each retraining, new regime labels
        are mapped to canonical identities (0=base, 1=pre-spike, 2=spike)
        using mean price ordering so labels stay consistent across folds.

Architecture:
    1. Split history into folds of training_window_months + eval_window_months
    2. Per fold:
       a. Retrain: classifier, regime.jl, garch.jl, har_rv, combiner, price_forecast
       b. Generate OOS predictions into _oos temp tables
       c. Swap live ↔ oos tables
       d. Run walk_forward_retail_v2 strategies on the OOS window
       e. Restore live tables
    3. Concatenate fold OOS P&L and report aggregate metrics + forecast quality

Usage (run from power_trading root):
        python backtest/walk_forward_oos.py --config config/aeso_current.yaml --run --folds 36 --parallel
"""

import argparse
import importlib.util
import os
import sqlite3
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from loguru import logger

# Import analysis module (merged: tables + charts + stats)
# Also insert project root so worker processes (Windows spawn) can resolve `pipeline.*`
sys.path.insert(0, str(Path(__file__).parent.parent))  # project root → `from pipeline import …`
sys.path.insert(0, str(Path(__file__).parent))
try:
    import oos_analysis
    # Bump output dir number so previous results are never overwritten
    oos_analysis.OUTPUT_DIR = oos_analysis.next_output_dir("analysis_output")
except ImportError:
    oos_analysis = None  # Fallback if not available

# Configure logging - less verbose
logger.remove()
logger.add(sys.stderr, format="<level>{message}</level>", level="INFO", colorize=True)

# All scripts live flat in the same directory as this file.
HERE    = Path(__file__).parent.resolve()
ROOT    = HERE.parent  # project root (one level up from backtest/)
DB_PATH = ROOT / "data" / "sqlite" / "cache.db"


def _table_exists(conn: sqlite3.Connection, name: str) -> bool:
    return conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name=?", (name,)
    ).fetchone() is not None


def _run(cmd: list, label: str, timeout: int = 600, env: dict = None) -> bool:
    """Run a subprocess command. Returns True on success."""
    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout,
            cwd=str(ROOT), env=env  # env=None inherits parent environment
        )
        if result.returncode != 0:
            snippet = result.stderr[-3000:] if len(result.stderr) > 3000 else result.stderr
            logger.error(f"  ✗ {label}\n{snippet}")
            return False
        logger.info(f"  ✓ {label}")
        return True
    except subprocess.TimeoutExpired:
        logger.error(f"  ✗ {label} — timed out after {timeout}s")
        return False
    except FileNotFoundError as e:
        logger.error(f"  ✗ {label} — executable not found: {e}")
        return False


def generate_folds(start_date: str, end_date: str,
                   training_months: int = 12,
                   eval_months: int = 1) -> list[dict]:
    """
    Generate expanding-window walk-forward fold definitions.
    train_start is fixed; training window grows by eval_months each fold.

    Returns list of dicts:
        train_start, train_end, eval_start, eval_end  (str YYYY-MM-DD)
    """
    train_start = pd.to_datetime(start_date)
    end         = pd.to_datetime(end_date)
    first_eval  = train_start + pd.DateOffset(months=training_months)

    if first_eval >= end:
        raise ValueError(
            f"Not enough history for even one fold: "
            f"{training_months}m training window exceeds available range "
            f"({start_date} → {end_date})."
        )

    folds      = []
    eval_start = first_eval
    while eval_start < end:
        eval_end = min(eval_start + pd.DateOffset(months=eval_months), end)
        folds.append({
            "train_start": train_start.strftime("%Y-%m-%d"),
            "train_end":   eval_start.strftime("%Y-%m-%d"),
            "eval_start":  eval_start.strftime("%Y-%m-%d"),
            "eval_end":    eval_end.strftime("%Y-%m-%d"),
        })
        eval_start = eval_end

    logger.info(
        f"Generated {len(folds)} walk-forward folds "
        f"(train={training_months}m expanding, eval={eval_months}m rolling)"
    )
    return folds


def align_regime_labels(conn: sqlite3.Connection,
                         fold_train_end: str,
                         reference_table: str = "regime_output") -> dict:
    """
    FIX-9: Map newly trained regime labels to canonical labels.
    Canonical: lowest mean price → 0 (base), highest → 2 (spike).
    Returns {trained_label: canonical_label} or {} on failure.
    """
    try:
        df = pd.read_sql(
            f"""
            SELECT r.current_regime, AVG(f.pool_price) AS mean_price
            FROM {reference_table} r
            JOIN features f ON f.interval_ts = r.interval_ts
            WHERE r.interval_ts < '{fold_train_end}'
            GROUP BY r.current_regime
            ORDER BY mean_price ASC
            """,
            conn
        )
        if df.empty or len(df) < 3:
            n_found = len(df)
            logger.info(
                f"FIX-9: {n_found} regime state(s) in training — "
                f"keeping Julia canonical labels (identity mapping)"
            )
            return {}
        df = df.reset_index(drop=True)
        mapping = {int(df.loc[i, "current_regime"]): i for i in df.index}
        logger.info(
            f"FIX-9 regime alignment: {mapping}  "
            f"mean prices: {df['mean_price'].round(1).tolist()}"
        )
        return mapping
    except Exception as e:
        logger.warning(f"FIX-9 alignment failed ({e}) — using identity mapping")
        return {}


def apply_regime_mapping(conn: sqlite3.Connection,
                          mapping: dict,
                          table: str = "regime_output_oos") -> None:
    """Apply canonical regime label mapping to an OOS output table.
    Two-pass to prevent label collision when mapping swaps indices (e.g. {0→1, 1→0}).
    Pass 1 shifts all old labels to a temp range (+100); pass 2 writes final values."""
    if not mapping:
        return
    TEMP_OFFSET = 100
    for old_label in mapping:
        conn.execute(
            f"UPDATE {table} SET current_regime = ? WHERE current_regime = ?",
            (old_label + TEMP_OFFSET, old_label)
        )
    for old_label, new_label in mapping.items():
        conn.execute(
            f"UPDATE {table} SET current_regime = ? WHERE current_regime = ?",
            (new_label, old_label + TEMP_OFFSET)
        )
    conn.commit()
    logger.info(f"Applied regime mapping to {table}: {mapping}")


def retrain_fold(fold: dict, cfg: dict, config_path: str, env: dict = None) -> bool:
    """
    Retrain the full model stack on data up to fold['train_end'].

    Script locations: all flat in HERE (same dir as this file).
    CLI flags verified against each script's actual argparse definition.
    """
    train_start  = fold["train_start"]
    train_end    = fold["train_end"]
    eval_end     = fold["eval_end"]
    python       = sys.executable
    config_abs   = str(ROOT / config_path) if not Path(config_path).is_absolute() else config_path

    logger.info(f"Retraining: {train_start} → {train_end}")

    # Regime EM fitting is O(T) per iteration and runs many iterations — cap to 2 years
    # so runtime stays bounded as the expanding window grows across folds.
    # Markov switching parameters are relatively stationary; recent history is sufficient.
    regime_start = max(
        pd.to_datetime(train_start),
        pd.to_datetime(eval_end) - pd.DateOffset(years=2)
    ).strftime("%Y-%m-%d")

    steps = [
        # 1. Classifier — --train writes OOS predictions to classifier_output
        #    (no --predict flag; --train does both train + predict)
        (
            [python, str(ROOT / "models/classifier.py"),
             "--config", config_abs,
             "--train",
             "--start-date", train_start,
             "--end-date",   train_end],
            "classifier --train", 600
        ),

        # 2. Regime model (Julia MarSwitching)
        #    FIX: Fit ONLY on training data (train_end), not eval window.
        #    The prior code used --end-date=eval_end, which fed eval-period pool
        #    prices into the Kalman smoother (γ = forward × backward variables).
        #    Smoothed probs at day D incorporate data through eval_end — e.g. the
        #    May 2023 regime was retrospectively labeled Pre-Spike because the smoother
        #    saw the June 2023 spike.  This is pure lookahead bias.
        #    Using train_end here ensures the smoother only sees past data.
        #    The eval-window regime is then forward-filled from the last training day
        #    in generate_oos_predictions (causal, no future data).
        (
            ["julia", f"--project={ROOT / 'env'}/",
             str(ROOT / "models/regime.jl"),
             "--config", config_abs,
             "--fit",
             "--start-date", regime_start,
             "--end-date",   train_end],  # FIX: train_end only — no eval lookahead
            "regime.jl --fit (training window only)", 1800
        ),

        # 3. GARCH (Julia)
        #    Uses full history from 2015 — volatility persistence is stationary
        #    across the 2021 structural break (Bai & Perron 1998, confirmed).
        #    Do NOT use train_start here — EGARCH needs maximum history.
        (
            ["julia", f"--project={ROOT / 'env'}/",
             str(ROOT / "models/garch.jl"),
             "--config", config_abs,
             "--fit",
             "--start-date", "2015-01-01",
             "--end-date",   train_end],
            "garch.jl --fit", 1800
        ),

        # 4. HAR-RV — uses full history from 2015
        #    Long-memory d=0.31 (fractional differencing, validate.py confirmed).
        #    HAR monthly component (β_m) needs maximum history to estimate well.
        #    Do NOT use train_start — HAR-RV needs maximum history.
        #    --end-date caps at train_end to prevent future data leakage.
        (
            [python, str(ROOT / "models/har_rv.py"),
             "--config", config_abs,
             "--fit",
             "--start-date", "2015-01-01",
             "--end-date",   train_end],
            "har_rv.py --fit", 600
        ),

        # 5. Combiner — no --end-date arg; uses --start-date only
        (
            [python, str(ROOT / "models/combiner.py"),
             "--config", config_abs,
             "--combine",
             "--start-date", train_start],
            "combiner.py --combine", 600
        ),

        # 6. Quantile price forecast — new model (price_forecast.py)
        #    Only add this step if the file exists (it's a new file from this sprint)
        (
            [python, str(ROOT / "models/price_forecast.py"),
             "--config", config_abs,
             "--train",
             "--start-date", train_start,
             "--fold-end",   train_end],
            "price_forecast.py --train", 600
        ) if (ROOT / "models/price_forecast.py").exists() else None,
    ]

    for item in steps:
        if item is None:
            continue
        cmd, label, step_timeout = item
        if not _run(cmd, label, timeout=step_timeout, env=env):
            return False

    return True


def generate_oos_predictions(fold: dict, cfg: dict,
                              config_path: str,
                              conn: sqlite3.Connection,
                              env: dict = None) -> bool:
    """
    Generate OOS predictions for [eval_start, eval_end) into _oos tables.

    Key design:
    - classifier.py --train (retrain_fold) saves model to pickle, then
      --predict (generate_oos_predictions) runs the saved model on eval window.
    - regime.jl --fit writes regime_output; we then copy to regime_output_oos.
    - garch.jl --fit writes garch_output; used as feature input only (no swap needed).
    - price_forecast.py --predict writes forecast_output using the model saved by --train.
    """
    train_start = fold["train_start"]
    eval_start = fold["eval_start"]
    eval_end   = fold["eval_end"]
    train_end  = fold["train_end"]
    python     = sys.executable
    config_abs = str(ROOT / config_path) if not Path(config_path).is_absolute() else config_path

    logger.info(f"Generating OOS predictions: {eval_start} → {eval_end}")

    # Use --predict mode: loads the model saved by retrain_fold (trained only
    # on [train_start, train_end]) and generates predictions for the eval window.
    # This is STRICTLY CAUSAL — no eval-window labels are seen during training.
    # Previous approach (--train --end-date eval_end) was LOOK-AHEAD: the model
    # was retrained on training + eval data, leaking future spike labels into the
    # ensemble_spike_prob signal used by all strategies.
    ok = _run(
        [python, str(ROOT / "models/classifier.py"),
         "--config", config_abs,
         "--predict",
         "--start-date", eval_start,
         "--end-date",   eval_end,
         "--output-table", "ensemble_output_oos"],
        "classifier --predict → ensemble_output_oos (causal, no retraining)",
        timeout=300, env=env
    )
    if not ok:
        return False

    # Add ensemble_spike_prob alias so load_data (which queries e.ensemble_spike_prob)
    # works after the table swap — ensemble_output_oos has prob_spike, not ensemble_spike_prob.
    # Use CREATE TABLE AS instead of ALTER TABLE to avoid SQLite schema-cache inconsistencies
    # when a subprocess drops/recreates the table and the parent connection sees a stale schema.
    try:
        conn.execute("DROP TABLE IF EXISTS _ens_oos_tmp")
        conn.execute("""
            CREATE TABLE _ens_oos_tmp AS
            SELECT interval_ts, prob_negative, prob_normal, prob_spike, predicted_class,
                   prob_spike AS ensemble_spike_prob
            FROM ensemble_output_oos
        """)
        conn.execute("DROP TABLE ensemble_output_oos")
        conn.execute("ALTER TABLE _ens_oos_tmp RENAME TO ensemble_output_oos")
        conn.commit()
    except Exception as e:
        logger.warning(f"  Could not add ensemble_spike_prob alias: {e}")

    # regime.jl --fit was called with --end-date=train_end and saved frozen
    # parameters (μ, σ, α, β, π0) to regime_params.
    # --predict-filtered runs the HMM forward pass on the eval window using
    # those frozen parameters: P(s_t=k | y_1:t, λ_train).
    # This is strictly causal — no future eval data influences the probabilities.
    # If the Julia call fails, fall back to the conservative forward-fill.
    regime_oos_ok = False
    ok_filtered = _run(
        ["julia", f"--project={ROOT / 'env'}/",
         str(ROOT / "models/regime.jl"),
         "--config",         config_abs,
         "--predict-filtered",
         "--predict-start",  eval_start,
         "--predict-end",    eval_end,
         "--output-table",   "regime_output_oos"],
        "regime.jl --predict-filtered → regime_output_oos",
        timeout=300, env=env
    )
    if ok_filtered:
        n = conn.execute("SELECT COUNT(*) FROM regime_output_oos").fetchone()[0]
        logger.info(f"  ✓ regime_output_oos — {n} rows via HMM forward-filter (causal)")
        regime_oos_ok = True

    if not regime_oos_ok:
        # Fallback: forward-fill last training regime into eval window
        logger.warning("  regime.jl --predict-filtered failed; falling back to forward-fill")
        try:
            conn.execute("DROP TABLE IF EXISTS regime_output_oos")
            conn.execute("""
                CREATE TABLE regime_output_oos (
                    interval_ts    TEXT PRIMARY KEY,
                    current_regime INTEGER,
                    prob_base      REAL,
                    prob_pre_spike REAL,
                    prob_spike     REAL
                )
            """)
            last_row = conn.execute(f"""
                SELECT current_regime, prob_base, prob_pre_spike, prob_spike
                FROM regime_output
                WHERE interval_ts < '{eval_start}'
                ORDER BY interval_ts DESC
                LIMIT 1
            """).fetchone()
            if last_row is None:
                logger.error("  ✗ regime_output has no rows before eval_start — cannot forward-fill")
                return False
            last_regime, last_base, last_pre, last_spike = last_row
            conn.execute(f"""
                INSERT INTO regime_output_oos
                    (interval_ts, current_regime, prob_base, prob_pre_spike, prob_spike)
                SELECT interval_ts, ?, ?, ?, ?
                FROM features
                WHERE interval_ts >= '{eval_start}'
                  AND interval_ts <  '{eval_end}'
            """, (last_regime, last_base, last_pre, last_spike))
            conn.commit()
            n = conn.execute("SELECT COUNT(*) FROM regime_output_oos").fetchone()[0]
            logger.info(
                f"  ✓ regime_output_oos — {n} rows forward-filled "
                f"(last training regime={last_regime}, fallback)"
            )
        except Exception as e:
            logger.error(f"  ✗ regime_output_oos fallback forward-fill failed: {e}")
            return False

    if (ROOT / "models/price_forecast.py").exists():
        # Generate predictions for 120-day history (S7/S8 need rolling thresholds)
        history_start = (pd.to_datetime(eval_start) - pd.Timedelta(days=120)).strftime('%Y-%m-%d')
        ok = _run(
            [python, str(ROOT / "models/price_forecast.py"),
             "--config", config_abs,
             "--predict",
             "--start-date", history_start,  # 120 days before OOS
             "--end-date",   eval_end],
            "price_forecast.py --predict → forecast_output (history + OOS)",
            timeout=300, env=env
        )
        if not ok:
            logger.warning("price_forecast --predict failed — S7/S8 will be skipped this fold")
            # Non-fatal: S1–S6 don't need forecast_output
        else:
            try:
                conn.execute("DROP TABLE IF EXISTS forecast_output_oos")
                conn.execute(f"""
                    CREATE TABLE forecast_output_oos AS
                    SELECT * FROM forecast_output
                    WHERE interval_ts >= '{history_start}'
                      AND interval_ts <  '{eval_end}'
                """)
                conn.commit()
                n = conn.execute("SELECT COUNT(*) FROM forecast_output_oos").fetchone()[0]
                logger.info(f"  ✓ forecast_output_oos — {n} rows copied (history + OOS)")
            except Exception as e:
                logger.warning(f"  forecast_output_oos copy failed ({e}) — S7/S8 will be skipped this fold")

    mapping = align_regime_labels(conn, train_end)
    apply_regime_mapping(conn, mapping, table="regime_output_oos")

    return True


def backtest_oos_window(fold: dict, cfg: dict, conn: sqlite3.Connection) -> dict | None:
    """
    Run walk_forward_retail_v2 strategies on the OOS window.
    Returns dict of strategy results or None on failure.
    """
    eval_start = fold["eval_start"]
    eval_end   = fold["eval_end"]

    # Load walk_forward module
    wf_path = ROOT / "backtest" / "walk_forward_retail_v2.py"
    spec = importlib.util.spec_from_file_location("wf", wf_path)
    if spec is None or spec.loader is None:
        logger.error(f"Failed to load {wf_path}")
        return None
    wf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(wf)

    # Swap tables: live ↔ oos (preserves OOS predictions across folds)
    swaps = [
        ("ensemble_output", "ensemble_output_oos"),
        ("regime_output",   "regime_output_oos"),
        ("forecast_output", "forecast_output_oos"),  # S7/S8 depend on this!
    ]
    for live, oos in swaps:
        if not _table_exists(conn, oos):
            logger.warning(f"Table {oos} doesn't exist — skipping swap")
            continue
        conn.execute(f"DROP TABLE IF EXISTS {live}_backup")
        conn.execute(f"ALTER TABLE {live} RENAME TO {live}_backup")
        conn.execute(f"ALTER TABLE {oos} RENAME TO {live}")
    conn.commit()

    try:
        # Load 120 days before OOS to populate rolling windows (90d lookback + 30d buffer)
        # Without this, thresh_prob_buy_mid and thresh_prob_sell are all NaN → no trades
        history_start = (pd.to_datetime(eval_start) - pd.Timedelta(days=120)).strftime('%Y-%m-%d')
        df, ctx = wf.load_data(conn, start_date=history_start)
        daily = wf.build_daily_data(df, ctx)
        
        # CRITICAL: Compute dynamic thresholds on full history
        # This creates _adj columns that strategies need to trade
        daily = wf.compute_dynamic_thresholds(daily, cfg)
        daily = wf.apply_risk_premium(daily, cfg)

        # Filter to eval window (convert strings to datetime for comparison)
        eval_start_dt = pd.to_datetime(eval_start).date()
        eval_end_dt = pd.to_datetime(eval_end).date()
        daily = daily[(daily.index >= eval_start_dt) & (daily.index < eval_end_dt)]
        n_days = len(daily)
        logger.info(f"OOS window: {n_days} trading days ({eval_start} to {eval_end})")

        if n_days == 0:
            logger.warning(f"Fold {eval_start}–{eval_end}: only 0 trading days — skipping")
            return None

        # Run strategies
        fold_results = {}
        
        # Always available strategies (use classifier/regime signals)
        fold_results["flat_directional"] = wf.strategy_flat_directional(daily, cfg)
        fold_results["flat_benchmark"]   = wf.strategy_flat_benchmark(daily, cfg)
        fold_results["spread"]            = wf.strategy_spread(daily, cfg)
        fold_results["spread_benchmark"]  = wf.strategy_spread_benchmark(daily, cfg)
        fold_results["superpeak"]         = wf.strategy_superpeak(daily, cfg)
        fold_results["regime_multi"]      = wf.strategy_regime_multi(daily, cfg)
        fold_results["fundamental_gated"] = wf.strategy_fundamental_gated(daily, cfg)
        
        # Forecast-dependent strategies (S7, S8)
        if ctx.get("has_forecast"):
            fold_results["fair_value"]     = wf.strategy_fair_value(daily, cfg)
            fold_results["quantile_width"] = wf.strategy_quantile_width(daily, cfg)

            # Pass forecast vs actual data for calibration chart
            fc_cols = ["signal_fc_p10", "signal_fc_p50", "signal_fc_p90",
                       "flat_settlement", "regime"]
            fc_available = [c for c in fc_cols if c in daily.columns]
            fc_df = daily[fc_available].copy()
            fc_df.index.name = "date"
            fold_results["_forecast_data"] = fc_df.reset_index().to_dict("records")

        return fold_results

    finally:
        # Restore tables: oos ↔ live
        for live, oos in swaps:
            if not _table_exists(conn, f"{live}_backup"):
                continue
            conn.execute(f"ALTER TABLE {live} RENAME TO {oos}")
            conn.execute(f"ALTER TABLE {live}_backup RENAME TO {live}")
        conn.commit()


def aggregate_oos_results(all_fold_results: list, all_folds: list, conn: sqlite3.Connection):
    """Aggregate and report OOS results with comprehensive analysis."""
    valid = [r for r in all_fold_results if r is not None]
    if not valid:
        logger.warning("No valid folds — cannot aggregate results")
        return

    # Date range for reporting
    if all_folds:
        date_range = f"{all_folds[0]['eval_start']} to {all_folds[-1]['eval_end']}"
    else:
        date_range = "Unknown"

    # Pair valid results with their corresponding folds (preserves alignment when folds fail)
    valid_folds = [f for r, f in zip(all_fold_results, all_folds) if r is not None]

    # Use rich analysis if available
    if oos_analysis:
        try:
            analysis = oos_analysis.analyze_strategies(valid, valid_folds)
            rich_output = oos_analysis.format_rich_summary(analysis, len(valid), date_range)
            print(rich_output)
            return  # Skip simple summary if rich analysis worked
        except Exception as e:
            logger.error(f"Rich analysis failed: {e}, falling back to simple summary")

    # Fallback: simple summary
    strategies = [k for k in valid[0].keys() if not k.startswith("_")]
    totals = {s: {"total_pnl": 0, "n_trades": 0, "total_wins": 0} for s in strategies}

    for fold_r in valid:
        for s in strategies:
            if s not in fold_r:
                continue
            if "total_pnl" in fold_r[s]:
                totals[s]["total_pnl"] += fold_r[s]["total_pnl"]
            fold_n = fold_r[s].get("n_trades", 0)
            if fold_n > 0:
                totals[s]["n_trades"] += fold_n
                totals[s]["total_wins"] += fold_r[s].get("win_rate", 0) / 100.0 * fold_n

    print("\n" + "=" * 80)
    print(f"OOS AGGREGATE RESULTS ({len(valid)} folds | {date_range})")
    print("=" * 80)

    # Sort by P&L descending
    sorted_strategies = sorted(totals.items(), key=lambda x: x[1]["total_pnl"], reverse=True)

    for s, metrics in sorted_strategies:
        avg_win_rate = (metrics["total_wins"] / metrics["n_trades"] * 100) if metrics["n_trades"] > 0 else 0
        print(f"{s:25s} | P&L: ${metrics['total_pnl']:>10,.0f} | "
              f"Trades: {metrics['n_trades']:>4d} | Win%: {avg_win_rate:>5.1f}%")
    print("=" * 80)


def setup_fold_db(fold_db_path: Path, features_start: str, features_end: str) -> None:
    """
    Copy the features slice needed for one fold into a fresh temp SQLite database.
    Each parallel worker gets its own DB so model scripts never share tables.
    features_start = "2015-01-01" for expanding window (garch/har_rv need full history).
    """
    if fold_db_path.exists():
        fold_db_path.unlink()

    main_conn = sqlite3.connect(str(DB_PATH))
    fold_conn = sqlite3.connect(str(fold_db_path))
    try:
        # Recreate features table structure
        schema = main_conn.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name='features'"
        ).fetchone()[0]
        fold_conn.execute(schema)

        # Copy the relevant slice in one bulk operation
        rows = main_conn.execute(
            "SELECT * FROM features "
            "WHERE interval_ts >= ? AND interval_ts <= ? ORDER BY interval_ts",
            (features_start, features_end),
        ).fetchall()

        if rows:
            placeholders = ",".join(["?"] * len(rows[0]))
            fold_conn.executemany(f"INSERT INTO features VALUES ({placeholders})", rows)

        # Copy any indexes so model queries stay fast
        for (idx_sql,) in main_conn.execute(
            "SELECT sql FROM sqlite_master "
            "WHERE type='index' AND tbl_name='features' AND sql IS NOT NULL"
        ).fetchall():
            try:
                fold_conn.execute(idx_sql)
            except Exception:
                pass

        fold_conn.commit()
        n = fold_conn.execute("SELECT COUNT(*) FROM features").fetchone()[0]
        logger.info(f"  Temp DB {fold_db_path.name}: {n} features rows ({features_start} → {features_end})")
    finally:
        main_conn.close()
        fold_conn.close()


def run_fold_isolated(fold: dict, cfg: dict, config_path: str,
                      fold_idx: int, total_folds: int,
                      features_start: str) -> tuple:
    """
    Top-level picklable worker for ProcessPoolExecutor.
    Creates a per-fold temp DB, runs the full pipeline in isolation,
    cleans up the temp DB, and returns (fold_idx, results_or_None).
    """
    eval_tag        = fold["eval_start"].replace("-", "")
    fold_db_path    = ROOT / "data" / "sqlite" / f"_fold_{eval_tag}.db"
    fold_model_path = ROOT / "data" / "sqlite" / f"_fold_{eval_tag}_pf.pkl"
    fold_clf_path   = ROOT / "data" / "sqlite" / f"_fold_{eval_tag}_clf.pkl"
    fold_env        = {
        **os.environ,
        "POWER_TRADING_DB":          str(fold_db_path),
        "PRICE_FORECAST_MODEL_PATH": str(fold_model_path),
        "CLASSIFIER_MODEL_PATH":     str(fold_clf_path),
        "BACKTEST_EVAL_START":       fold["eval_start"],
    }

    logger.info(
        f"\n{'='*60}\n"
        f"[Worker] Fold {fold_idx+1}/{total_folds}: "
        f"train {fold['train_start']}–{fold['train_end']} | "
        f"eval  {fold['eval_start']}–{fold['eval_end']}"
    )

    fold_conn = None
    try:
        setup_fold_db(fold_db_path, features_start, fold["eval_end"])
        fold_conn = sqlite3.connect(str(fold_db_path))

        if not retrain_fold(fold, cfg, config_path, env=fold_env):
            logger.warning(f"[Worker] Fold {fold_idx+1}: retrain failed")
            return fold_idx, None

        if not generate_oos_predictions(fold, cfg, config_path, fold_conn, env=fold_env):
            logger.warning(f"[Worker] Fold {fold_idx+1}: OOS prediction failed")
            return fold_idx, None

        result = backtest_oos_window(fold, cfg, fold_conn)

        if result is not None:
            top = max(
                ((k, v) for k, v in result.items() if not k.startswith("_")),
                key=lambda x: x[1].get("total_pnl", 0)
            )
            logger.info(
                f"✓ [Worker] Fold {fold_idx+1}/{total_folds} | "
                f"Best: {top[0]} ${top[1]['total_pnl']:,.0f}"
            )
        else:
            logger.warning(f"✗ [Worker] Fold {fold_idx+1}: backtest returned no results")

        return fold_idx, result

    except Exception as e:
        logger.error(f"[Worker] Fold {fold_idx+1} exception: {e}")
        return fold_idx, None

    finally:
        if fold_conn is not None:
            try:
                fold_conn.close()
            except Exception:
                pass
        try:
            fold_db_path.unlink(missing_ok=True)
        except Exception:
            pass
        try:
            fold_model_path.unlink(missing_ok=True)
        except Exception:
            pass
        try:
            fold_clf_path.unlink(missing_ok=True)
        except Exception:
            pass


def main():
    parser = argparse.ArgumentParser(
        description="True Out-of-Sample Walk-Forward Backtest Orchestrator"
    )
    parser.add_argument("--config", required=True, help="Path to market config YAML")
    parser.add_argument("--run", action="store_true", help="Run full OOS backtest")
    parser.add_argument("--start-date", default="2022-01-01", help="First training start date")
    parser.add_argument("--end-date", default=None, help="Last eval end date (default: today)")
    parser.add_argument("--training-months", type=int, default=12,
                        help="Training window months (default: 12)")
    parser.add_argument("--eval-months", type=int, default=1,
                        help="Eval window months (default: 1)")
    parser.add_argument("--folds", type=int, default=None,
                        help="Run first N folds only (for testing)")
    parser.add_argument("--skip-retrain", action="store_true",
                        help="Skip retraining (use existing models)")
    parser.add_argument("--parallel", action="store_true",
                        help="Run folds in parallel using per-fold temp databases")
    parser.add_argument("--workers", type=int, default=4,
                        help="Number of parallel workers (default: 4)")
    parser.add_argument("--exclude-months", nargs="*", default=[],
                        metavar="YYYY-MM",
                        help="Exclude these months from analysis/reporting (e.g. 2024-01)")
    args = parser.parse_args()

    if not args.run:
        parser.print_help()
        return

    # Load config
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.unsafe_load(f)

    # Default end date: today
    end_date = args.end_date or datetime.now().strftime("%Y-%m-%d")

    # Generate folds
    folds = generate_folds(
        args.start_date, end_date,
        training_months=args.training_months,
        eval_months=args.eval_months,
    )
    if args.folds:
        folds = folds[:args.folds]
        logger.info(f"Running first {args.folds} folds only")

    all_fold_results = [None] * len(folds)
    n_success        = 0

    if args.parallel and not args.skip_retrain:
        # Each fold runs in an isolated worker process with its own temp DB.
        # garch and har_rv use full history from 2015-01-01 in expanding window.
        features_start = "2015-01-01"
        logger.info(
            f"Running {len(folds)} folds in parallel "
            f"(workers={args.workers}, features_start={features_start})"
        )
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            future_to_idx = {
                executor.submit(
                    run_fold_isolated,
                    fold, cfg, args.config, i, len(folds), features_start
                ): i
                for i, fold in enumerate(folds)
            }
            for future in as_completed(future_to_idx):
                idx, fold_r = future.result()
                all_fold_results[idx] = fold_r
                if fold_r is not None:
                    n_success += 1

    else:
        conn = sqlite3.connect(str(DB_PATH))

        for i, fold in enumerate(folds):
            logger.info(f"\n{'='*60}")
            logger.info(
                f"Fold {i+1}/{len(folds)}: "
                f"train {fold['train_start']}–{fold['train_end']} | "
                f"eval  {fold['eval_start']}–{fold['eval_end']}"
            )

            # Close and reopen conn before retrain so Julia subprocesses see no
            # competing open Python connection (sqlite3_finalize crash prevention).
            conn.close()
            conn = sqlite3.connect(str(DB_PATH))

            # Step 1: retrain
            if not args.skip_retrain:
                if not retrain_fold(fold, cfg, args.config):
                    logger.warning(f"Fold {i+1}: retraining failed — skipping")
                    continue

            # Step 2: generate OOS predictions into _oos tables
            if not generate_oos_predictions(fold, cfg, args.config, conn):
                logger.warning(f"Fold {i+1}: OOS prediction failed — skipping")
                continue

            # Step 3: backtest on OOS window
            fold_r = backtest_oos_window(fold, cfg, conn)
            all_fold_results[i] = fold_r

            if fold_r is not None:
                n_success += 1
                if fold_r:
                    top_strategy = max(fold_r.items(), key=lambda x: x[1].get('total_pnl', 0))
                    logger.info(f"✓ Fold {i+1}/{len(folds)} complete | Best: {top_strategy[0]} ${top_strategy[1]['total_pnl']:,.0f}")
            else:
                logger.warning(f"✗ Fold {i+1}: backtest returned no results")

        conn.close()

    logger.info(f"\nCompleted {n_success}/{len(folds)} folds successfully")

    # Re-open read-only for metrics (avoids holding conn open during long run)
    conn_ro = sqlite3.connect(str(DB_PATH))
    excl = set(args.exclude_months or [])
    aggregate_oos_results(all_fold_results, folds, conn=conn_ro)
    conn_ro.close()

    # Run comprehensive analysis (tables + charts + stats)
    if oos_analysis and n_success > 0:
        try:
            valid_results = [r for r, f in zip(all_fold_results, folds)
                             if r is not None and f["eval_start"][:7] not in excl]
            valid_folds   = [f for r, f in zip(all_fold_results, folds)
                             if r is not None and f["eval_start"][:7] not in excl]
            if excl:
                logger.info(f"Excluding months from analysis: {sorted(excl)}"
                            f" ({len(folds) - len(valid_folds)} folds removed)")
            oos_analysis.generate_all_analyses(valid_results, valid_folds)
        except Exception as e:
            logger.error(f"Analysis generation failed: {e}")


if __name__ == "__main__":
    main()