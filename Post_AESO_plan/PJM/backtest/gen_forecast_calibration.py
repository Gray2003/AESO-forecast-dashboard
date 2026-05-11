"""
Standalone forecast calibration chart generator.

Runs price_forecast --predict across a date range using the currently saved model,
then generates forecast_calibration.png showing P10/P50/P90 vs actual settlement.

Usage:
    python backtest/gen_forecast_calibration.py --config config/aeso_current.yaml
    python backtest/gen_forecast_calibration.py --config config/aeso_current.yaml \
        --start 2023-01-01 --end 2026-01-01 --out analysis_output_1

NOTE: Uses the LAST TRAINED model (models/saved/price_forecast_quantiles.pkl).
      Predictions for early dates may be in-sample if the model was trained through
      the end of the date range. The calibration shape (band width, P50 bias by regime)
      is still informative even in this mode.
      True OOS calibration requires a full walk-forward re-run.
"""
import argparse
import sqlite3
import sys
import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _run_predict(config_path: str, start: str, end: str) -> bool:
    """Run price_forecast.py --predict for the given date range."""
    import subprocess
    python = sys.executable
    cmd = [
        python,
        str(ROOT / "models" / "price_forecast.py"),
        "--config", config_path,
        "--predict",
        "--start-date", start,
        "--end-date",   end,
    ]
    print(f"Running price_forecast --predict {start} to {end} ...")
    result = subprocess.run(cmd, capture_output=False)
    return result.returncode == 0


def _build_daily(conn: sqlite3.Connection, start: str, end: str) -> pd.DataFrame:
    """
    Join forecast_output with actual pool_price and regime labels.
    Aggregate hourly data to daily flat (all 24 hours) and compute
    the morning-snapshot signal the same way walk_forward_retail_v2 does:
      signal_fc_X[D] = avg(fc_X, hours 0-6 of D-1)
    """
    fc_sql = f"""
        SELECT interval_ts,
               p10, p50, p90
        FROM   forecast_output
        WHERE  interval_ts >= '{start} 00:00:00'
          AND  interval_ts <  '{end} 00:00:00'
        ORDER  BY interval_ts
    """
    fc = pd.read_sql(fc_sql, conn, parse_dates=["interval_ts"])
    if fc.empty:
        print("ERROR: forecast_output is empty for the requested range.")
        print("       Run with --predict-first to generate forecasts first.")
        return pd.DataFrame()

    fc = fc.set_index("interval_ts")

    px_sql = f"""
        SELECT interval_ts, pool_price
        FROM   features
        WHERE  interval_ts >= '{start} 00:00:00'
          AND  interval_ts <  '{end} 00:00:00'
          AND  pool_price  IS NOT NULL
        ORDER  BY interval_ts
    """
    px = pd.read_sql(px_sql, conn, parse_dates=["interval_ts"]).set_index("interval_ts")

    rg_sql = f"""
        SELECT interval_ts, predicted_class
        FROM   classifier_output
        WHERE  interval_ts >= '{start} 00:00:00'
          AND  interval_ts <  '{end} 00:00:00'
        ORDER  BY interval_ts
    """
    rg = pd.read_sql(rg_sql, conn, parse_dates=["interval_ts"]).set_index("interval_ts")

    def _morning(series: pd.Series) -> pd.Series:
        return series.between_time("00:00", "05:00").resample("D").mean()

    fc_morning_p10 = _morning(fc["p10"])
    fc_morning_p50 = _morning(fc["p50"])
    fc_morning_p90 = _morning(fc["p90"])

    flat_settle = px["pool_price"].resample("D").mean()

    if not rg.empty:
        # Map class int to label
        class_map = {0: "Negative", 1: "Base", 2: "Spike"}
        daily_regime = (
            rg["predicted_class"]
            .resample("D")
            .agg(lambda x: x.mode().iloc[0] if len(x) > 0 else 1)
            .map(lambda v: class_map.get(int(v), "Base"))
        )
    else:
        daily_regime = pd.Series(dtype=str)

    daily = pd.DataFrame({
        "fc_p10_morning": fc_morning_p10,
        "fc_p50_morning": fc_morning_p50,
        "fc_p90_morning": fc_morning_p90,
        "flat_settlement": flat_settle,
    })
    if not daily_regime.empty:
        daily["regime"] = daily_regime.reindex(daily.index)

    daily.index = pd.to_datetime(daily.index)

    # This mirrors walk_forward_retail_v2's signal_fc_X construction.
    daily["signal_fc_p10"] = daily["fc_p10_morning"].shift(1)
    daily["signal_fc_p50"] = daily["fc_p50_morning"].shift(1)
    daily["signal_fc_p90"] = daily["fc_p90_morning"].shift(1)

    # Drop first row (NaN from shift) and rows missing actuals
    daily = daily.dropna(subset=["signal_fc_p50", "flat_settlement"])
    return daily


def plot_calibration(daily: pd.DataFrame, out_dir: Path, label: str = "") -> str:
    """Generate the two-panel calibration chart."""
    out_dir.mkdir(parents=True, exist_ok=True)

    df = daily.copy()

    # Coverage
    df["covered"] = (
        (df["flat_settlement"] >= df["signal_fc_p10"]) &
        (df["flat_settlement"] <= df["signal_fc_p90"])
    ).astype(float)

    overall_coverage = df["covered"].mean() * 100
    monthly_cov = df["covered"].resample("MS").mean() * 100

    # Regime
    has_regime = "regime" in df.columns
    if has_regime:
        spike_mask = df["regime"].str.lower().str.contains("spike", na=False)
    else:
        spike_mask = pd.Series(False, index=df.index)

    # Per-regime coverage stats
    regime_stats = ""
    if has_regime:
        for reg in df["regime"].dropna().unique():
            sub = df[df["regime"] == reg]
            cov = sub["covered"].mean() * 100
            mae = (sub["flat_settlement"] - sub["signal_fc_p50"]).abs().mean()
            regime_stats += f"  {reg}: coverage {cov:.1f}%, P50 MAE ${mae:.1f}/MWh\n"

    print(f"\nForecast Calibration Summary{' — ' + label if label else ''}")
    print(f"  Date range: {df.index[0].date()} -> {df.index[-1].date()}  ({len(df)} trading days)")
    print(f"  P10–P90 coverage: {overall_coverage:.1f}%  (expected ~80%)")
    p50_mae = (df["flat_settlement"] - df["signal_fc_p50"]).abs().mean()
    p50_bias = (df["flat_settlement"] - df["signal_fc_p50"]).mean()
    print(f"  P50 MAE: ${p50_mae:.1f}/MWh   P50 bias: ${p50_bias:+.1f}/MWh")
    if regime_stats:
        print(regime_stats, end="")

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(16, 10), gridspec_kw={"height_ratios": [3, 1]}
    )
    title = (
        f"Price Forecast Calibration{' — ' + label if label else ''}\n"
        f"P10–P90 band vs Actual Flat Settlement  |  "
        f"Coverage: {overall_coverage:.1f}%  (expected ~80%)  |  "
        f"P50 MAE ${p50_mae:.1f}/MWh  bias ${p50_bias:+.1f}/MWh"
    )
    fig.suptitle(title, fontsize=12, fontweight="bold")

    ax1.fill_between(
        df.index, df["signal_fc_p10"], df["signal_fc_p90"],
        alpha=0.20, color="#0066CC", label="P10–P90 forecast band"
    )
    ax1.plot(df.index, df["signal_fc_p50"], color="#0066CC", linewidth=1.2,
             label="P50 forecast (D-1 morning signal)", zorder=3)
    ax1.plot(df.index, df["flat_settlement"], color="#CC0000", linewidth=0.9,
             alpha=0.85, label="Actual flat settlement", zorder=4)

    if has_regime and spike_mask.any():
        for sd in df.index[spike_mask]:
            ax1.axvspan(
                sd - pd.Timedelta(hours=12), sd + pd.Timedelta(hours=12),
                color="#FF9900", alpha=0.12, linewidth=0, zorder=1
            )
        legend_handles = [
            plt.Line2D([0], [0], color="#0066CC", linewidth=1.5,
                       label="P50 forecast (D-1 morning signal)"),
            Patch(facecolor="#0066CC", alpha=0.25, label="P10–P90 band"),
            plt.Line2D([0], [0], color="#CC0000", linewidth=1.2,
                       label="Actual flat settlement"),
            Patch(facecolor="#FF9900", alpha=0.35, label="Spike regime day"),
        ]
        ax1.legend(handles=legend_handles, fontsize=9, loc="upper left", framealpha=0.9)
    else:
        ax1.legend(fontsize=9, loc="upper left", framealpha=0.9)

    ax1.set_ylabel("Price ($/MWh)", fontsize=11, fontweight="bold")
    ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"${x:,.0f}"))
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax1.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    ax1.minorticks_on()
    ax1.grid(True, which="both", alpha=0.3, linewidth=0.5)

    bar_colors = [
        "#00AA00" if v >= 70 else "#FF6600" if v >= 50 else "#CC0000"
        for v in monthly_cov.values
    ]
    ax2.bar(monthly_cov.index, monthly_cov.values, width=25,
            color=bar_colors, alpha=0.85, edgecolor="white", linewidth=0.3)
    ax2.axhline(80, color="#0066CC", linewidth=1.5, linestyle="--",
                label="Expected 80%")
    ax2.axhline(overall_coverage, color="#333333", linewidth=1.0, linestyle=":",
                label=f"Actual avg {overall_coverage:.1f}%")
    ax2.set_ylim(0, 105)
    ax2.set_ylabel("Coverage %", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Month", fontsize=11, fontweight="bold")
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    ax2.legend(fontsize=9, loc="lower left", framealpha=0.9)
    ax2.minorticks_on()
    ax2.grid(True, which="both", alpha=0.3, linewidth=0.5, axis="y")

    fig.autofmt_xdate()
    filepath = out_dir / "forecast_calibration.png"
    plt.tight_layout()
    plt.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved -> {filepath}")
    return str(filepath)


def main():
    parser = argparse.ArgumentParser(description="Generate forecast calibration chart")
    parser.add_argument("--config",        required=True, help="Config YAML path")
    parser.add_argument("--start",         default="2023-01-01",
                        help="Start date for calibration range (default: 2023-01-01)")
    parser.add_argument("--end",           default="2026-01-01",
                        help="End date for calibration range (default: 2026-01-01)")
    parser.add_argument("--out",           default="analysis_output_1",
                        help="Output folder for the chart (default: analysis_output_1)")
    parser.add_argument("--predict-first", action="store_true",
                        help="Re-run price_forecast --predict before plotting "
                             "(needed if forecast_output doesn't cover the range)")
    args = parser.parse_args()

    # Load config to find DB path
    import yaml
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    db_path = cfg.get("db_path", "data/sqlite/cache.db")
    db_path = ROOT / db_path if not os.path.isabs(db_path) else Path(db_path)

    if args.predict_first:
        ok = _run_predict(args.config, args.start, args.end)
        if not ok:
            print("price_forecast --predict failed — aborting.")
            sys.exit(1)

    conn = sqlite3.connect(str(db_path))
    try:
        # Check if forecast_output covers the requested range
        fc_range = conn.execute(
            "SELECT MIN(interval_ts), MAX(interval_ts), COUNT(*) FROM forecast_output"
        ).fetchone()
        print(f"forecast_output covers: {fc_range[0]} to {fc_range[1]}  ({fc_range[2]} rows)")

        if fc_range[2] == 0 or fc_range[0] is None:
            print("forecast_output is empty. Re-run with --predict-first.")
            sys.exit(1)

        daily = _build_daily(conn, args.start, args.end)
        if daily.empty:
            print(f"\nNo data in forecast_output for {args.start} -> {args.end}.")
            print("Re-run with --predict-first to generate forecasts for this range.")
            sys.exit(1)

        out_dir = Path(args.out)
        plot_calibration(daily, out_dir, label=f"current model  ({args.start} -> {args.end})")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
