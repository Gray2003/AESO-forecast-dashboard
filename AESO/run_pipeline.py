#!/usr/bin/env python
"""
AESO/run_pipeline.py — Pipeline Orchestrator

Three modes:

  --setup      First-time machine setup.  Backfills data, builds all features,
               trains the ST model and saves the pickle.  Run once on a new machine.

  --retrain    Daily retrain.  Rebuilds features from today's data and retrains
               the ST model.  Run with --retrain each morning, or let api_live.py
               handle it automatically after midnight.

  --backtest   Full 9-step research backtest (features → Julia models → walk-forward).
               Requires Julia.  Run separately from the dashboard workflow.

Usage:
    # New machine — run once
    python run_pipeline.py --setup

    # Daily retrain (optional — api_live.py does this automatically)
    python run_pipeline.py --retrain

    # Resume a failed setup from a specific step
    python run_pipeline.py --setup --from-step 3

    # Full backtest pipeline (research)
    python run_pipeline.py --backtest --config config/aeso_current.yaml
    python run_pipeline.py --backtest --config config/aeso_current.yaml --skip-julia
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

from loguru import logger

HERE   = Path(__file__).resolve().parent
ROOT   = HERE.parent
ST     = HERE / "ST_Forecast"
PYTHON = sys.executable


GREEN  = "\033[92m"
YELLOW = "\033[93m"
RED    = "\033[91m"
RESET  = "\033[0m"
BOLD   = "\033[1m"


# On failure the orchestrator prints:
#   cd <working_dir relative to power_trading root>
#   <command>   ← exact retry command

ST_SETUP_STEPS = [
    (1, "Backfill prices",
     [PYTHON, "pipeline/backfill_aeso.py", "--config", "config/aeso_current.yaml"],
     HERE,
     "Pull full historical pool prices + AIL from AESO API into cache.db"),

    (2, "Build features",
     [PYTHON, "pipeline/build_features.py", "--config", "config/aeso_current.yaml"],
     HERE,
     "Compute all engineered features from raw_api → features table"),

    (3, "Backfill weather",
     [PYTHON, "-m", "pipeline.backfill_weather", "--config", "config/st_forecast.yaml"],
     ST,
     "Pull historical GFS weather forecasts into weather_gfs table"),

    (4, "Build ST features (full)",
     [PYTHON, "-m", "pipeline.build_features_rt", "--config", "config/st_forecast.yaml"],
     ST,
     "Build features_st table from features + weather"),

    (5, "Train ST model → pickle",
     [PYTHON, "-m", "models.forecast_st", "--config", "config/st_forecast.yaml", "--train"],
     ST,
     "Train XGBoost quantile models (P10/P50/P90), save to st_forecast_models.pkl"),

    (6, "Backfill 48h forecasts",
     [PYTHON, "-m", "models.forecast_st", "--config", "config/st_forecast.yaml",
      "--backfill-hours", "48"],
     ST,
     "Generate historical P10/P50/P90 overlay for the dashboard price chart"),
]

ST_RETRAIN_STEPS = [
    (1, "Backfill prices",
     [PYTHON, "pipeline/backfill_aeso.py", "--config", "config/aeso_current.yaml"],
     HERE,
     "Pull latest pool prices + AIL"),

    (2, "Rebuild features",
     [PYTHON, "pipeline/build_features.py", "--config", "config/aeso_current.yaml"],
     HERE,
     "Full features rebuild with today's data"),

    (3, "Fetch weather",
     [PYTHON, "-m", "pipeline.ingest_weather", "--config", "config/st_forecast.yaml"],
     ST,
     "Fetch latest GFS weather forecast"),

    (4, "Rebuild ST features",
     [PYTHON, "-m", "pipeline.build_features_rt", "--config", "config/st_forecast.yaml"],
     ST,
     "Full rebuild of features_st with latest data"),

    (5, "Retrain ST model → pickle",
     [PYTHON, "-m", "models.forecast_st", "--config", "config/st_forecast.yaml", "--train"],
     ST,
     "Retrain XGBoost quantile models on latest data, overwrite pickle"),

    (6, "Backfill 48h forecasts",
     [PYTHON, "-m", "models.forecast_st", "--config", "config/st_forecast.yaml",
      "--backfill-hours", "48"],
     ST,
     "Regenerate historical forecast overlay for dashboard"),
]


BACKTEST_STEPS = [
    {
        "id": 1, "name": "Build Features",
        "cmd": [PYTHON, "pipeline/build_features.py", "--config", "{config}",
                "--start-date", "{start_date}"],
        "cwd": HERE, "requires_julia": False,
        "description": "Materialise features table from raw_api",
    },
    {
        "id": 2, "name": "EVT-PoT Baseline",
        "cmd": [PYTHON, "models/baseline/evt_pot.py", "--config", "{config}", "--fit"],
        "cwd": HERE, "requires_julia": False,
        "description": "Fit GPD to price tails — benchmark Brier score",
    },
    {
        "id": 3, "name": "XGBoost Classifier",
        "cmd": [PYTHON, "models/classifier.py", "--config", "{config}",
                "--train", "--write-all"],
        "cwd": HERE, "requires_julia": False,
        "description": "Train 3-class spike classifier with Platt calibration",
    },
    {
        "id": 4, "name": "Regime Model (Julia)",
        "cmd": ["julia", "--project=env/", "models/regime.jl",
                "--config", "{config}", "--fit", "--summarise"],
        "cwd": HERE, "requires_julia": True,
        "description": "3-regime TVTP Markov-switching via MarSwitching.jl",
    },
    {
        "id": 5, "name": "GARCH (Julia)",
        "cmd": ["julia", "--project=env/", "models/garch.jl",
                "--config", "{config}", "--fit", "--summarise"],
        "cwd": HERE, "requires_julia": True,
        "description": "GARCH(1,1) conditional variance via ARCHModels.jl",
    },
    {
        "id": 6, "name": "HAR-RV",
        "cmd": [PYTHON, "models/har_rv.py", "--config", "{config}", "--fit"],
        "cwd": HERE, "requires_julia": False,
        "description": "HAR-RV multi-horizon realised volatility",
    },
    {
        "id": 7, "name": "Ensemble Combiner",
        "cmd": [PYTHON, "models/combiner.py", "--config", "{config}", "--combine"],
        "cwd": HERE, "requires_julia": False,
        "description": "Combine classifier + regime + GARCH + HAR-RV",
    },
    {
        "id": 8, "name": "Price Forecast",
        "cmd": [PYTHON, "models/price_forecast.py", "--config", "{config}",
                "--train", "--predict", "--start-date", "{start_date}"],
        "cwd": HERE, "requires_julia": False,
        "description": "Quantile GBM price forecast (needed by fair_value / quantile_width)",
    },
    {
        "id": 9, "name": "Backtest",
        "cmd": [PYTHON, "backtest/walk_forward_retail_v2.py",
                "--config", "{config}", "--run"],
        "cwd": HERE, "requires_julia": False,
        "description": "Walk-forward backtest across all strategies",
    },
]


def _rel(path: Path) -> str:
    """Return path relative to project root for display."""
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def run_st_step(step_id, label, cmd, cwd, description,
                timeout: int = 1800) -> bool:
    """Run one ST forecast step. Returns True on success, prints fix on failure."""
    print(f"\n  {BOLD}Step {step_id}: {label}{RESET}", flush=True)
    print(f"  {description}", flush=True)

    t0 = time.perf_counter()
    try:
        result = subprocess.run(cmd, cwd=str(cwd), timeout=timeout)
        elapsed = time.perf_counter() - t0

        if result.returncode == 0:
            print(f"  {GREEN}✓ OK{RESET}  ({elapsed:.0f}s)", flush=True)
            return True

        print(f"  {RED}✗ FAILED{RESET}  (exit {result.returncode}, {elapsed:.0f}s)",
              flush=True)

    except subprocess.TimeoutExpired:
        print(f"  {RED}✗ TIMEOUT{RESET}  (>{timeout}s)", flush=True)

    except FileNotFoundError as e:
        print(f"  {RED}✗ NOT FOUND{RESET}  {e}", flush=True)

    rel_cwd  = _rel(cwd)
    cmd_str  = " ".join(
        p.replace(str(ROOT) + "\\", "")
          .replace(str(ROOT) + "/", "")
        for p in cmd
    )
    print(f"\n  {YELLOW}To retry this step:{RESET}", flush=True)
    print(f"    cd \"{rel_cwd}\"", flush=True)
    print(f"    {cmd_str}", flush=True)
    print(f"\n  Then resume the pipeline:", flush=True)
    print(f"    python run_pipeline.py --setup --from-step {step_id}", flush=True)
    return False


def run_backtest_step(step: dict, config: str, start_date: str,
                      skip_julia: bool, timeout: int) -> bool:
    """Run one backtest step. Returns True on success."""
    if step["requires_julia"] and skip_julia:
        logger.warning(f"  SKIPPED (--skip-julia): {step['name']}")
        return True

    cmd = [
        s.replace("{config}", config).replace("{start_date}", start_date)
        for s in step["cmd"]
    ]

    logger.info(f"\n{'─'*60}")
    logger.info(f"Step {step['id']}: {step['name']}")
    logger.info(f"  {step['description']}")

    t0 = time.time()
    try:
        result = subprocess.run(cmd, cwd=str(step["cwd"]),
                                capture_output=True, text=True, timeout=timeout)
        elapsed = time.time() - t0

        if result.returncode != 0:
            logger.error(f"  FAILED ({elapsed:.0f}s)")
            for line in result.stderr.strip().split("\n")[-20:]:
                logger.error(f"    {line}")
            return False

        logger.info(f"  ✓ OK ({elapsed:.0f}s)")
        return True

    except subprocess.TimeoutExpired:
        logger.error(f"  TIMEOUT after {timeout}s")
        return False
    except FileNotFoundError as e:
        logger.error(f"  COMMAND NOT FOUND: {e}")
        if step["requires_julia"]:
            logger.error("  → Is Julia installed and on PATH?")
        return False


def run_st_pipeline(steps, mode_label: str, from_step: int, timeout: int):
    pkl = ST / "models" / "saved" / "st_forecast_models.pkl"

    print(f"\n{'═'*56}", flush=True)
    print(f"  AESO ST Forecast — {mode_label}", flush=True)
    print(f"  {len(steps)} steps  |  pickle: {_rel(pkl)}", flush=True)
    print(f"{'═'*56}", flush=True)

    steps_to_run = [(sid, lbl, cmd, cwd, desc)
                    for sid, lbl, cmd, cwd, desc in steps if sid >= from_step]

    t_total = time.perf_counter()
    for step in steps_to_run:
        ok = run_st_step(*step, timeout=timeout)
        if not ok:
            print(f"\n  {RED}Pipeline stopped at step {step[0]}.{RESET}", flush=True)
            sys.exit(1)

    elapsed = time.perf_counter() - t_total
    print(f"\n{'═'*56}", flush=True)
    print(f"  {GREEN}All steps complete{RESET}  ({elapsed:.0f}s total)", flush=True)

    if pkl.exists():
        from datetime import datetime
        mtime = datetime.fromtimestamp(pkl.stat().st_mtime)
        print(f"  Pickle: {_rel(pkl)}", flush=True)
        print(f"  Trained: {mtime.strftime('%Y-%m-%d %H:%M')}", flush=True)
        print(f"\n  {BOLD}Start the dashboard:{RESET}", flush=True)
        print(f"    cd dashboard && npm run dev", flush=True)

    print(f"{'═'*56}\n", flush=True)


def run_backtest(args):
    logger.info("AESO NGX Full Backtest Pipeline")
    logger.info(f"  Config:     {args.config}")
    logger.info(f"  Start date: {args.start_date}")
    logger.info(f"  Skip Julia: {args.skip_julia}")
    logger.info(f"  From step:  {args.from_step}")

    steps_to_run = [s for s in BACKTEST_STEPS if s["id"] >= args.from_step]
    n_ok, n_fail = 0, 0
    t_total = time.time()

    for step in steps_to_run:
        ok = run_backtest_step(step, args.config, args.start_date,
                               args.skip_julia, args.timeout)
        if ok:
            n_ok += 1
        else:
            n_fail += 1
            logger.error(
                f"\nPipeline stopped at step {step['id']}. "
                f"Fix the error and restart with --backtest --from-step {step['id']}"
            )
            break

    elapsed = time.time() - t_total
    logger.info(f"\n{'═'*60}")
    logger.info(f"Backtest complete: {n_ok} OK, {n_fail} FAILED ({elapsed:.0f}s)")
    logger.info(f"{'═'*60}")

    if n_fail:
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(
        description="AESO Pipeline Orchestrator",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run_pipeline.py --setup              # new machine: full ST forecast setup
  python run_pipeline.py --retrain            # daily: rebuild features + retrain model
  python run_pipeline.py --setup --from-step 4  # resume after a failure at step 4
  python run_pipeline.py --backtest --config config/aeso_current.yaml
        """,
    )

    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--setup",    action="store_true",
                      help="First-time machine setup: backfill + build + train → pickle")
    mode.add_argument("--retrain",  action="store_true",
                      help="Daily retrain: rebuild features + retrain model → overwrite pickle")
    mode.add_argument("--backtest", action="store_true",
                      help="Full 9-step research backtest (requires Julia)")

    parser.add_argument("--from-step", type=int, default=1,
                        help="Resume from this step number (default: 1)")
    parser.add_argument("--timeout", type=int, default=1800,
                        help="Timeout per step in seconds (default: 1800)")

    # Backtest-only flags
    parser.add_argument("--config",     default="config/aeso_current.yaml",
                        help="Config YAML for backtest mode")
    parser.add_argument("--start-date", default="2021-01-01",
                        help="Training start date for backtest mode")
    parser.add_argument("--skip-julia", action="store_true",
                        help="Skip Julia steps in backtest mode")

    args = parser.parse_args()

    if args.setup:
        run_st_pipeline(ST_SETUP_STEPS,  "First-Time Setup",  args.from_step, args.timeout)
    elif args.retrain:
        run_st_pipeline(ST_RETRAIN_STEPS, "Daily Retrain",    args.from_step, args.timeout)
    else:
        run_backtest(args)


if __name__ == "__main__":
    main()
