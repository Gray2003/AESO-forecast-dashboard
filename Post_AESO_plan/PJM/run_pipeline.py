#!/usr/bin/env python
"""
run_pipeline.py — AESO NGX Power Trading Pipeline Orchestrator

Issue 19: Documents and executes the correct run order for all pipeline steps.
           Runs can be stopped and restarted — each step is idempotent.

Execution order (dependency-respecting):
    1. build_features.py         — materialise features table from raw_api
    2. evt_pot.py                — EVT-PoT baseline (benchmark model)
    3. classifier.py             — XGBoost 3-class spike classifier
    4. regime.jl                 — 3-regime TVTP Markov-switching (Julia)
    5. garch.jl                  — GARCH(1,1) conditional variance (Julia)
    6. har_rv.py                 — HAR-RV multi-horizon volatility
    7. combiner.py               — ensemble combiner (reads 3+4+5+6 outputs)
    8. price_forecast.py         — quantile price forecast (reads 1+3+4+5+6+7)
                                   Required by fair_value and quantile_width strategies.
    9. walk_forward_retail_v2.py — backtest (reads all model outputs)

Optional steps (run separately):
    - rpcmci.py                — causal DAG re-estimation (expensive, quarterly)
    - fair_value.py            — live fair-value signal engine (production use)
    - walk_forward_oos_roll.py — rolling-window OOS walk-forward
                                 Handles all retraining + forecasting internally per fold.
    - walk_forward_oos.py      — expanding-window OOS walk-forward
                                 Handles all retraining + forecasting internally per fold.

Usage:
    python run_pipeline.py --config config/aeso_current.yaml
    python run_pipeline.py --config config/aeso_current.yaml --skip-julia
    python run_pipeline.py --config config/aeso_current.yaml --backtest-only
    python run_pipeline.py --config config/aeso_current.yaml --from-step 5
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

from loguru import logger


PYTHON = sys.executable

STEPS = [
    {
        "id": 1,
        "name": "Build Features",
        "cmd": [PYTHON, "pipeline/build_features.py",
                "--config", "{config}", "--start-date", "{start_date}"],
        "requires_julia": False,
        "description": "Materialise features table from raw_api (historical data)",
    },
    {
        "id": 2,
        "name": "EVT-PoT Baseline",
        "cmd": [PYTHON, "models/baseline/evt_pot.py",
                "--config", "{config}", "--fit"],
        "requires_julia": False,
        "description": "Fit GPD to price tails — benchmark Brier score",
    },
    {
        "id": 3,
        "name": "XGBoost Classifier",
        "cmd": [PYTHON, "models/classifier.py",
                "--config", "{config}", "--train", "--write-all"],
        "requires_julia": False,
        "description": "Train 3-class spike classifier with Platt calibration",
    },
    {
        "id": 4,
        "name": "Regime Model (Julia)",
        "cmd": ["julia", "--project=env/", "models/regime.jl",
                "--config", "{config}", "--fit", "--summarise"],
        "requires_julia": True,
        "description": "3-regime TVTP Markov-switching via MarSwitching.jl",
    },
    {
        "id": 5,
        "name": "GARCH (Julia)",
        "cmd": ["julia", "--project=env/", "models/garch.jl",
                "--config", "{config}", "--fit", "--summarise"],
        "requires_julia": True,
        "description": "GARCH(1,1) conditional variance via ARCHModels.jl",
    },
    {
        "id": 6,
        "name": "HAR-RV",
        "cmd": [PYTHON, "models/har_rv.py",
                "--config", "{config}", "--fit"],
        "requires_julia": False,
        "description": "HAR-RV multi-horizon realised volatility",
    },
    {
        "id": 7,
        "name": "Ensemble Combiner",
        "cmd": [PYTHON, "models/combiner.py",
                "--config", "{config}", "--combine"],
        "requires_julia": False,
        "description": "Combine classifier + regime + GARCH + HAR-RV → ensemble_output",
    },
    {
        "id": 8,
        "name": "Price Forecast (quantile model)",
        "cmd": [PYTHON, "models/price_forecast.py",
                "--config", "{config}", "--train", "--predict",
                "--start-date", "{start_date}"],
        "requires_julia": False,
        "description": "Train quantile GBM + generate forecast_output (needed by fair_value/quantile_width strategies)",
    },
    {
        "id": 9,
        "name": "Backtest",
        "cmd": [PYTHON, "backtest/walk_forward_retail_v2.py",
                "--config", "{config}", "--run"],
        "requires_julia": False,
        "description": "Walk-forward backtest with all strategies on ICE NGX daily contracts",
    },
]


def run_step(step: dict, config: str, start_date: str,
             skip_julia: bool = False, timeout: int = 1800) -> bool:
    """Run a single pipeline step. Returns True on success."""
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
    logger.info(f"  Command: {' '.join(cmd)}")

    t0 = time.time()
    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout
        )
        elapsed = time.time() - t0

        if result.returncode != 0:
            logger.error(f"  FAILED ({elapsed:.0f}s)")
            # Show last 20 lines of stderr
            stderr_lines = result.stderr.strip().split("\n")
            for line in stderr_lines[-20:]:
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


def main():
    parser = argparse.ArgumentParser(
        description="AESO NGX Pipeline Orchestrator (Issue 19)"
    )
    parser.add_argument("--config", required=True,
                        help="Path to market config YAML")
    parser.add_argument("--start-date", default="2021-01-01",
                        help="Training start date")
    parser.add_argument("--skip-julia", action="store_true",
                        help="Skip Julia steps (regime.jl, garch.jl)")
    parser.add_argument("--backtest-only", action="store_true",
                        help="Only run step 8 (backtest) — assumes models already trained")
    parser.add_argument("--from-step", type=int, default=1,
                        help="Start from this step number (skip earlier steps)")
    parser.add_argument("--stop-on-error", action="store_true", default=True,
                        help="Stop pipeline on first error (default: True)")
    parser.add_argument("--timeout", type=int, default=1800,
                        help="Timeout per step in seconds (default: 1800)")
    args = parser.parse_args()

    logger.info(f"AESO NGX Pipeline Orchestrator")
    logger.info(f"  Config: {args.config}")
    logger.info(f"  Start date: {args.start_date}")
    logger.info(f"  Skip Julia: {args.skip_julia}")
    logger.info(f"  From step: {args.from_step}")

    if args.backtest_only:
        steps_to_run = [s for s in STEPS if s["id"] == 8]
    else:
        steps_to_run = [s for s in STEPS if s["id"] >= args.from_step]

    logger.info(f"  Steps to run: {[s['id'] for s in steps_to_run]}")

    n_ok = 0
    n_fail = 0
    t_total = time.time()

    for step in steps_to_run:
        ok = run_step(step, args.config, args.start_date,
                      skip_julia=args.skip_julia, timeout=args.timeout)
        if ok:
            n_ok += 1
        else:
            n_fail += 1
            if args.stop_on_error:
                logger.error(f"\nPipeline stopped at step {step['id']}. "
                             f"Fix the error and restart with --from-step {step['id']}")
                break

    elapsed = time.time() - t_total
    logger.info(f"\n{'═'*60}")
    logger.info(f"Pipeline complete: {n_ok} OK, {n_fail} FAILED ({elapsed:.0f}s total)")
    logger.info(f"{'═'*60}")

    if n_fail > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
