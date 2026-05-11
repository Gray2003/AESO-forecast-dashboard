"""
short term forecast/run_st_pipeline.py — Short-Term Forecast Pipeline

Runs the full pipeline in order:
    Step 1: build_features_rt  — materialize features_st from features table
    Step 2: forecast_st train  — train 6 XGBoost models (2 horizons × 3 quantiles)
    Step 3: forecast_st predict — score latest row, write to forecast_st_output

Usage:
    # Full pipeline (build + train + predict)
    python run_st_pipeline.py --config config/st_forecast.yaml

    # Build features only
    python run_st_pipeline.py --config config/st_forecast.yaml --step build

    # Train only (features already built)
    python run_st_pipeline.py --config config/st_forecast.yaml --step train

    # Predict only (models already trained)
    python run_st_pipeline.py --config config/st_forecast.yaml --step predict

    # Evaluate walk-forward (12 monthly folds)
    python run_st_pipeline.py --config config/st_forecast.yaml --step evaluate
"""

import argparse
import sqlite3
import sys
from pathlib import Path

import yaml
from loguru import logger

sys.path.insert(0, str(Path(__file__).parent))
from pipeline.build_features_rt import build_features_st, verify
from pipeline.ingest_weather import ingest as ingest_weather
from models.forecast_st import train_models, predict, evaluate


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def get_db_path(cfg: dict, config_path: str) -> Path:
    raw  = cfg.get("db_path", "../data/sqlite/cache.db")
    base = Path(config_path).parent.parent
    return (base / raw).resolve()


def run_weather(conn):
    logger.info("=== STEP 0: Fetching live GFS weather ===")
    rows = ingest_weather(conn)
    logger.info(f"weather_gfs updated: {rows} rows")


def run_build(conn, cfg):
    logger.info("=== STEP 1: Building features_st ===")
    n = build_features_st(conn, cfg)
    verify(conn)
    logger.info(f"features_st ready: {n:,} rows")


def run_train(conn, cfg, config_path, start_date=None):
    logger.info("=== STEP 2: Training models ===")
    bundle = train_models(conn, cfg, config_path, start_date=start_date)
    logger.info(f"Trained {len(bundle['models'])} models — saved ✓")


def run_predict(conn, cfg, config_path, as_of=None):
    logger.info("=== STEP 3: Predicting ===")
    out = predict(conn, cfg, config_path, as_of=as_of)
    print("\n" + out.to_string(index=False))


def run_evaluate(conn, cfg, config_path, n_folds=12):
    logger.info(f"=== Evaluating ({n_folds} folds) ===")
    evaluate(conn, cfg, config_path, n_folds=n_folds)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",     default="config/st_forecast.yaml")
    parser.add_argument("--step",       default="all",
                        choices=["all", "weather", "build", "train", "predict", "evaluate"])
    parser.add_argument("--start-date", default=None)
    parser.add_argument("--as-of",      default=None)
    parser.add_argument("--folds",      type=int, default=12)
    args = parser.parse_args()

    cfg     = load_config(args.config)
    db_path = get_db_path(cfg, args.config)
    conn    = sqlite3.connect(db_path)

    try:
        if args.step == "weather":
            run_weather(conn)
        if args.step in ("all", "build", "train"):  # train always rebuilds features first
            run_build(conn, cfg)
        if args.step in ("all", "train"):
            run_train(conn, cfg, args.config, start_date=args.start_date)
        if args.step in ("all", "predict"):
            run_predict(conn, cfg, args.config, as_of=args.as_of)
        if args.step == "evaluate":
            run_build(conn, cfg)  # ensure features_st is fresh before evaluate
            run_evaluate(conn, cfg, args.config, n_folds=args.folds)
    finally:
        conn.close()


if __name__ == "__main__":
    main()
