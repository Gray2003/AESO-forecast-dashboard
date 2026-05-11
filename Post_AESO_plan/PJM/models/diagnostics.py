"""
models/diagnostics.py — Forecast Diagnostic Analytics

Splits forecast performance by fixed calendar periods to detect:
- Structural bias across market regimes
- Coverage drift (conformal calibration failures)
- Spike prediction accuracy by era

Periods:
    2014-2018: Pre-carbon-tax, stable gas
    2019-2020: Carbon tax, COVID demand shock
    2021-2022: Gas crisis, extreme volatility
    2023-2026: Post-crisis normalization

Usage:
    python models/diagnostics.py --config config/aeso_current.yaml
    python models/diagnostics.py --config config/aeso_current.yaml --export-csv
"""

import argparse
import sqlite3
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from loguru import logger

DB_PATH = Path("data/sqlite/cache.db")

# Fixed calendar periods for Alberta market structure
PERIODS = {
    "2014-18": ("2014-01-01", "2018-12-31"),
    "2019-20": ("2019-01-01", "2020-12-31"),
    "2021-22": ("2021-01-01", "2022-12-31"),
    "2023-26": ("2023-01-01", "2026-12-31"),
}


def load_forecast_vs_actual(conn: sqlite3.Connection,
                             start_date: str = "2014-01-01") -> pd.DataFrame:
    """
    Load forecast_output + actual pool prices for validation.
    Returns daily aggregated data.
    """
    query = """
        SELECT 
            fc.interval_ts,
            fc.p10, fc.p25, fc.p50, fc.p75, fc.p90, fc.p95, fc.p99,
            fc.evt_active,
            fc.regime_label,
            f.pool_price as actual_price
        FROM forecast_output fc
        JOIN features f ON fc.interval_ts = f.interval_ts
        WHERE fc.interval_ts >= ?
        ORDER BY fc.interval_ts
    """
    df = pd.read_sql(query, conn, params=(start_date,),
                     index_col="interval_ts", parse_dates=["interval_ts"])
    
    # Aggregate to daily
    df["date"] = df.index.date
    daily = df.groupby("date").agg({
        "p10": "mean",
        "p50": "mean",
        "p90": "mean",
        "actual_price": "mean",
        "evt_active": "max",
        "regime_label": lambda x: x.mode().iloc[0] if len(x) else 1,
    })
    
    daily["forecast_date"] = pd.to_datetime(daily.index)
    return daily.reset_index(drop=True)


def compute_period_diagnostics(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute bias, coverage, and spike stats for each period.
    Returns diagnostic table.
    """
    results = []
    
    for period_name, (start, end) in PERIODS.items():
        mask = (df["forecast_date"] >= start) & (df["forecast_date"] <= end)
        period_df = df[mask]
        
        if len(period_df) == 0:
            continue
        
        # P50 bias
        bias = (period_df["actual_price"] - period_df["p50"]).mean()
        
        # P10-P90 coverage
        in_interval = (
            (period_df["actual_price"] >= period_df["p10"]) &
            (period_df["actual_price"] <= period_df["p90"])
        )
        coverage = in_interval.mean()
        
        # Spike days (>95th percentile)
        spike_threshold = period_df["actual_price"].quantile(0.95)
        spike_days = (period_df["actual_price"] > spike_threshold).sum()
        
        # MAE
        mae = (period_df["actual_price"] - period_df["p50"]).abs().mean()
        
        # Regime distribution
        regime_dist = period_df["regime_label"].value_counts(normalize=True).to_dict()
        
        results.append({
            "period": period_name,
            "start_date": start,
            "end_date": end,
            "n_days": len(period_df),
            "mean_p50_bias_cad": bias,
            "p10_p90_coverage_pct": coverage * 100,
            "spike_days": spike_days,
            "mae_cad": mae,
            "regime_0_pct": regime_dist.get(0, 0) * 100,
            "regime_1_pct": regime_dist.get(1, 0) * 100,
            "regime_2_pct": regime_dist.get(2, 0) * 100,
        })
    
    return pd.DataFrame(results)


def print_diagnostics_table(diagnostics: pd.DataFrame):
    """Print formatted diagnostics table."""
    logger.info("\n" + "="*100)
    logger.info("FORECAST PERIOD DIAGNOSTICS (Structural Bias & Coverage Analysis)")
    logger.info("="*100)
    
    # Format table
    print(f"\n{'PERIOD':<12} | {'Mean P50 Bias':<15} | {'P10-P90 Coverage':<18} | "
          f"{'N_days':<8} | {'Spike Days':<12} | {'MAE':<8}")
    print("-" * 100)
    
    for _, row in diagnostics.iterrows():
        bias_flag = "⚠️ HIGH" if abs(row["mean_p50_bias_cad"]) > 5.0 else ""
        cov_flag = "⚠️ OOR" if not (75 <= row["p10_p90_coverage_pct"] <= 85) else "✓"
        
        print(f"{row['period']:<12} | "
              f"{row['mean_p50_bias_cad']:>+6.1f} CAD {bias_flag:<7} | "
              f"{row['p10_p90_coverage_pct']:>5.1f}% {cov_flag:<10} | "
              f"{row['n_days']:>6} | "
              f"{row['spike_days']:>6} | "
              f"{row['mae_cad']:>6.1f}")
    
    print("\n" + "="*100)
    logger.info("✓ Coverage target: 78-82% (±3% tolerance)")
    logger.info("⚠️ Bias threshold: ±5 CAD/MWh")
    logger.info("="*100 + "\n")


def export_diagnostics_csv(diagnostics: pd.DataFrame, output_path: Path):
    """Export diagnostics to CSV."""
    diagnostics.to_csv(output_path, index=False)
    logger.info(f"Exported diagnostics to {output_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--start-date", default="2014-01-01")
    parser.add_argument("--export-csv", action="store_true",
                        help="Export diagnostics to CSV")
    parser.add_argument("--output-dir", default="data/",
                        help="Output directory for CSV export")
    args = parser.parse_args()
    
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    
    conn = sqlite3.connect(str(DB_PATH))
    
    # Load data
    logger.info("Loading forecast vs actual data...")
    df = load_forecast_vs_actual(conn, args.start_date)
    logger.info(f"Loaded {len(df)} daily forecasts")
    
    # Compute diagnostics
    diagnostics = compute_period_diagnostics(df)
    
    # Print results
    print_diagnostics_table(diagnostics)
    
    # Export if requested
    if args.export_csv:
        output_path = Path(args.output_dir) / "forecast_period_diagnostics.csv"
        export_diagnostics_csv(diagnostics, output_path)
    
    conn.close()
    logger.info("Diagnostics complete.")


if __name__ == "__main__":
    main()
