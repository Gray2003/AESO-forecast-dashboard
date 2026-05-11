"""
short term forecast/run_analysis.py — Full Analysis Pipeline Runner

Executes all 9 phases in the correct dependency order.
Each phase saves its outputs to reports/phase{N}/ before the next begins.

Dependency order:
    Phase 0  — data characterization          (no dependencies)
    Phase 1  — walk-forward predictions       (no dependencies, but slow)
    Phase 2  — point accuracy + DM/Wilcoxon   (requires Phase 1)
    Phase 3  — quantile calibration           (requires Phase 1)
    Phase 4  — residual diagnostics           (requires Phase 1)
    Phase 5  — conditional error analysis     (requires Phase 1)
    Phase 6  — feature attribution (SHAP etc) (no prediction dependency)
    Phase 7  — robustness checks              (requires Phase 1)
    Phase 8  — forecast conditions report     (requires Phases 2,5,6,7)

Usage:
    # Full pipeline
    python run_analysis.py --config config/st_forecast.yaml

    # Skip Phase 1 if predictions_wf.csv already exists
    python run_analysis.py --config config/st_forecast.yaml --skip-wf

    # Run a single phase only
    python run_analysis.py --config config/st_forecast.yaml --only 6

    # Run from a specific phase onward (phases that depend on phase 1 still need it)
    python run_analysis.py --config config/st_forecast.yaml --from-phase 4

    # Override OOS start date for walk-forward
    python run_analysis.py --config config/st_forecast.yaml --oos-start 2023-06-01
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

from loguru import logger


PHASES = {
    0: ("phase0_data_characterization.py", "Data Characterization"),
    1: ("phase1_walk_forward.py",           "Walk-Forward Evaluation (SLOW — ~10-30 min)"),
    2: ("phase2_point_accuracy.py",         "Point Forecast Accuracy + DM/HLN/Wilcoxon"),
    3: ("phase3_quantile_calibration.py",   "Quantile Calibration (Kupiec/Christoffersen/CRPS)"),
    4: ("phase4_residual_diagnostics.py",   "Residual Diagnostics (LB/ARCH/White)"),
    5: ("phase5_conditional_errors.py",     "Conditional Error Analysis (KW/MW/Spearman)"),
    6: ("phase6_feature_attribution.py",    "Feature Attribution (SHAP/Permutation/Granger)"),
    7: ("phase7_robustness.py",             "Robustness Checks (subperiod/spike/ablation)"),
    8: ("phase8_forecast_conditions.py",    "Forecast Conditions & Requirements Report"),
}

# Phases that depend on Phase 1 predictions_wf.csv
REQUIRES_PHASE1 = {2, 3, 4, 5, 7, 8}


def run_phase(phase_num, script_name, config, extra_args=None):
    analysis_dir = Path(__file__).parent / "analysis"
    script = analysis_dir / script_name

    if not script.exists():
        logger.error(f"Script not found: {script}")
        return False

    cmd = [sys.executable, str(script), "--config", config]
    if extra_args:
        cmd.extend(extra_args)

    logger.info(f"{'=' * 70}")
    logger.info(f"PHASE {phase_num}: {PHASES[phase_num][1]}")
    logger.info(f"{'=' * 70}")

    t0 = time.time()
    result = subprocess.run(cmd, cwd=str(Path(__file__).parent))
    elapsed = time.time() - t0

    if result.returncode == 0:
        logger.info(f"Phase {phase_num} completed in {elapsed:.1f}s")
        return True
    else:
        logger.error(f"Phase {phase_num} FAILED (returncode={result.returncode})")
        return False


def phase1_predictions_exist(config):
    base = Path(config).parent.parent
    return (base / "reports" / "phase1" / "predictions_wf.csv").exists()


def main():
    parser = argparse.ArgumentParser(
        description="Short-Term Forecast Analysis Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Phase descriptions:
  0  Data characterization (ADF, KPSS, JB, ACF, CUSUM, spike analysis)
  1  Walk-forward predictions — all models (SLOW)
  2  Point accuracy: MAE, RMSE, DM, HLN, Wilcoxon, MCS
  3  Quantile calibration: Kupiec, Christoffersen, CRPS, Winkler
  4  Residual diagnostics: Ljung-Box, ARCH-LM, White, regime KS
  5  Conditional errors: KW, Mann-Whitney, Spearman by hour/regime/season
  6  Feature attribution: SHAP, permutation, Granger causality
  7  Robustness: sub-period, spike-only, horizon degradation, ablation
  8  Forecast conditions & requirements (synthesis report)
        """,
    )
    parser.add_argument("--config",     default="config/st_forecast.yaml")
    parser.add_argument("--skip-wf",    action="store_true",
                        help="Skip Phase 1 if predictions_wf.csv already exists")
    parser.add_argument("--only",       type=int, default=None,
                        help="Run only this phase number (0-8)")
    parser.add_argument("--from-phase", type=int, default=0,
                        help="Start from this phase number (default: 0)")
    parser.add_argument("--oos-start",  default="2023-01-01",
                        help="OOS start date for walk-forward (default: 2023-01-01)")
    parser.add_argument("--folds",      type=int, default=None,
                        help="Limit number of walk-forward folds (for testing)")
    args = parser.parse_args()

    config = args.config
    logger.info("Short-Term Forecast Analysis Pipeline")
    logger.info(f"  Config:    {config}")
    logger.info(f"  OOS start: {args.oos_start}")

    # Determine which phases to run
    if args.only is not None:
        phases_to_run = [args.only]
    else:
        phases_to_run = [p for p in sorted(PHASES.keys()) if p >= args.from_phase]

    # Guard: phases requiring Phase 1 need predictions to exist
    needs_phase1 = any(p in REQUIRES_PHASE1 for p in phases_to_run)
    if needs_phase1 and 1 not in phases_to_run:
        if not phase1_predictions_exist(config):
            logger.error(
                "predictions_wf.csv not found and Phase 1 is not in the run list.\n"
                "Either include Phase 1 or run with --skip-wf after it already exists."
            )
            sys.exit(1)

    results = {}
    total_start = time.time()

    for phase_num in phases_to_run:
        script_name, description = PHASES[phase_num]

        # Skip Phase 1 if requested and predictions already exist
        if phase_num == 1 and args.skip_wf and phase1_predictions_exist(config):
            logger.info(f"Phase 1 SKIPPED — predictions_wf.csv already exists (--skip-wf)")
            results[phase_num] = True
            continue

        # Phase 1 extra args
        extra = None
        if phase_num == 1:
            extra = ["--oos-start", args.oos_start]
            if args.folds:
                extra += ["--folds", str(args.folds)]

        success = run_phase(phase_num, script_name, config, extra_args=extra)
        results[phase_num] = success

        if not success and phase_num == 1:
            logger.error("Phase 1 failed — aborting pipeline (downstream phases require its output)")
            break
        if not success:
            logger.warning(f"Phase {phase_num} failed — continuing with next phase")

    # Final summary
    elapsed_total = time.time() - total_start
    logger.info("")
    logger.info("=" * 70)
    logger.info("PIPELINE SUMMARY")
    logger.info("=" * 70)
    for phase_num in phases_to_run:
        status = "OK" if results.get(phase_num) else ("SKIPPED" if phase_num not in results else "FAILED")
        logger.info(f"  Phase {phase_num}: {PHASES[phase_num][1][:50]:<50} [{status}]")

    logger.info(f"\nTotal elapsed: {elapsed_total/60:.1f} min")

    report_base = Path(config).parent.parent / "reports"
    logger.info(f"\nAll reports saved to: {report_base}")
    logger.info(f"Key output: {report_base}/phase8/forecast_conditions_report.txt")

    failed = [p for p, ok in results.items() if not ok]
    if failed:
        logger.warning(f"Phases with errors: {failed}")
        sys.exit(1)


if __name__ == "__main__":
    main()
