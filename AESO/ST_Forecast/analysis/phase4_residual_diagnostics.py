"""
analysis/phase4_residual_diagnostics.py — Residual Diagnostics

Tests whether XGBoost P50 residuals are well-behaved.
Unexploited autocorrelation or heteroskedasticity means the model is
leaving predictable signal on the table.

Tests:
  Ljung-Box Q        — serial correlation in residuals (parametric)
  ARCH-LM            — conditional heteroskedasticity (volatility clustering)
  White's test       — general heteroskedasticity vs fitted values
  KS test by regime  — spike vs base residuals from same distribution?
  Mann-Whitney U     — median |error| higher in spike hours?

Outputs saved to reports/phase4/:
  residual_stats.csv         — mean, std, skew, kurtosis of residuals per horizon
  ljungbox_residuals.csv     — Q-stat + p-value at lags 1,4,8,24,48
  arch_lm_tests.csv          — ARCH-LM stat + p-value per horizon
  whites_test.csv            — White's test stat + p-value
  regime_ks_test.csv         — KS test: base vs spike residuals
  regime_mannwhitney.csv     — Mann-Whitney: |error| spike vs base
  residual_ts.png            — residual time series + rolling std
  residual_acf.png           — ACF/PACF of residuals and squared residuals
  residual_scatter.png       — residuals vs fitted + residuals vs supply_cushion

Usage:
    python analysis/phase4_residual_diagnostics.py --config config/st_forecast.yaml
"""

import argparse
import sqlite3
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats as scipy_stats
import yaml
from loguru import logger
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.tsa.stattools import acf

warnings.filterwarnings("ignore")

SPIKE_THRESHOLD = 200.0


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def get_db_path(cfg, config_path):
    raw = cfg.get("db_path", "../data/sqlite/cache.db")
    base = Path(config_path).parent.parent
    return (base / raw).resolve()


def get_report_dir(config_path):
    base = Path(config_path).parent.parent
    d = base / "reports" / "phase4"
    d.mkdir(parents=True, exist_ok=True)
    return d


def get_phase1_path(config_path):
    return Path(config_path).parent.parent / "reports" / "phase1" / "predictions_wf.csv"


def load_features_for_merge(conn, cfg):
    start = cfg["training"]["start_date"]
    return pd.read_sql(
        "SELECT interval_ts, supply_cushion, wind_penetration, gas_share FROM features WHERE interval_ts >= ?",
        conn, params=(start,),
        index_col="interval_ts", parse_dates=["interval_ts"],
    )


def residual_stats(df, report_dir):
    records = []
    for h in sorted(df["horizon_h"].unique()):
        sub = df[df["horizon_h"] == h].dropna(subset=["actual", "xgb_p50"])
        r = sub["actual"].values - sub["xgb_p50"].values
        records.append({
            "horizon_h":       h,
            "n":               len(r),
            "mean":            round(float(r.mean()), 4),
            "median":          round(float(np.median(r)), 4),
            "std":             round(float(r.std()), 4),
            "skewness":        round(float(pd.Series(r).skew()), 4),
            "excess_kurtosis": round(float(pd.Series(r).kurtosis()), 4),
            "mae":             round(float(np.mean(np.abs(r))), 4),
            "rmse":            round(float(np.sqrt(np.mean(r ** 2))), 4),
            "pct_pos":         round(float((r > 0).mean() * 100), 2),
        })
    pd.DataFrame(records).to_csv(report_dir / "residual_stats.csv", index=False)
    logger.info("  residual_stats.csv saved")


def ljungbox_residuals(df, report_dir):
    records = []
    lags = [1, 4, 8, 24, 48]
    for h in sorted(df["horizon_h"].unique()):
        sub = df[df["horizon_h"] == h].sort_values("interval_ts").dropna(subset=["actual", "xgb_p50"])
        r   = sub["actual"].values - sub["xgb_p50"].values
        lb  = acorr_ljungbox(r, lags=lags, return_df=True)
        for lag, row in lb.iterrows():
            records.append({
                "horizon_h": h,
                "lag":       int(lag),
                "lb_stat":   round(float(row["lb_stat"]),   4),
                "lb_pvalue": round(float(row["lb_pvalue"]), 4),
                "sig":       ("***" if row["lb_pvalue"] < 0.01
                              else ("**" if row["lb_pvalue"] < 0.05
                              else ("*"  if row["lb_pvalue"] < 0.10 else ""))),
                "autocorrelated": "YES" if row["lb_pvalue"] < 0.05 else "NO",
            })
    pd.DataFrame(records).to_csv(report_dir / "ljungbox_residuals.csv", index=False)
    logger.info("  ljungbox_residuals.csv saved")


def arch_lm_tests(df, report_dir):
    """
    Engle (1982) ARCH-LM test on residuals.
    Significant result means error variance is predictable — model doesn't
    fully capture volatility dynamics.
    """
    records = []
    for h in sorted(df["horizon_h"].unique()):
        sub = df[df["horizon_h"] == h].sort_values("interval_ts").dropna(subset=["actual", "xgb_p50"])
        r   = sub["actual"].values - sub["xgb_p50"].values
        for nlags in [4, 24]:
            try:
                lm, lm_p, F, F_p = het_arch(r, nlags=nlags)
                records.append({
                    "horizon_h":  h,
                    "nlags":      nlags,
                    "lm_stat":    round(float(lm),   4),
                    "lm_pvalue":  round(float(lm_p), 4),
                    "F_stat":     round(float(F),    4),
                    "F_pvalue":   round(float(F_p),  4),
                    "sig":        ("***" if lm_p < 0.01
                                   else ("**" if lm_p < 0.05
                                   else ("*"  if lm_p < 0.10 else ""))),
                    "volatility_clustering": "YES" if lm_p < 0.05 else "NO",
                })
            except Exception as e:
                logger.warning(f"  ARCH-LM h{h} nlags={nlags}: {e}")
    pd.DataFrame(records).to_csv(report_dir / "arch_lm_tests.csv", index=False)
    logger.info("  arch_lm_tests.csv saved")


def whites_test(df, report_dir):
    """
    White (1980) test for heteroskedasticity.
    Regresses squared residuals on fitted values and fitted values squared.
    """
    records = []
    for h in sorted(df["horizon_h"].unique()):
        sub = df[df["horizon_h"] == h].dropna(subset=["actual", "xgb_p50"])
        r2  = (sub["actual"].values - sub["xgb_p50"].values) ** 2
        f   = sub["xgb_p50"].values
        f2  = f ** 2
        X   = np.column_stack([np.ones(len(r2)), f, f2])
        try:
            coef, _, _, _ = np.linalg.lstsq(X, r2, rcond=None)
            r2_hat = X @ coef
            ss_res = np.sum((r2 - r2_hat) ** 2)
            ss_tot = np.sum((r2 - r2.mean()) ** 2)
            R2     = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
            n      = len(r2)
            stat   = n * R2
            p_val  = 1 - scipy_stats.chi2.cdf(stat, df=2)
            records.append({
                "horizon_h":        h,
                "n":                n,
                "white_stat":       round(float(stat), 4),
                "p_value":          round(float(p_val), 4),
                "R2_aux":           round(float(R2), 4),
                "sig":              ("***" if p_val < 0.01
                                     else ("**" if p_val < 0.05
                                     else ("*"  if p_val < 0.10 else ""))),
                "heteroskedastic":  "YES" if p_val < 0.05 else "NO",
            })
        except Exception as e:
            logger.warning(f"  White's test h{h}: {e}")
    pd.DataFrame(records).to_csv(report_dir / "whites_test.csv", index=False)
    logger.info("  whites_test.csv saved")


def regime_tests(df, report_dir):
    ks_records = []
    mw_records = []

    for h in sorted(df["horizon_h"].unique()):
        sub    = df[df["horizon_h"] == h].dropna(subset=["actual", "xgb_p50"])
        r      = sub["actual"].values - sub["xgb_p50"].values
        is_spike = sub["actual"].values > SPIKE_THRESHOLD

        r_base  = r[~is_spike]
        r_spike = r[is_spike]

        if len(r_spike) < 10:
            logger.warning(f"  h{h}: only {len(r_spike)} spike hours — skipping regime tests")
            continue

        ks, ks_p = scipy_stats.ks_2samp(r_base, r_spike)
        ks_records.append({
            "horizon_h":      h,
            "n_base":         len(r_base),
            "n_spike":        len(r_spike),
            "ks_stat":        round(float(ks),   4),
            "ks_pvalue":      round(float(ks_p), 4),
            "sig":            "***" if ks_p < 0.01 else ("**" if ks_p < 0.05 else ("*" if ks_p < 0.10 else "")),
            "same_dist":      "NO" if ks_p < 0.05 else "YES",
            "base_mae":       round(float(np.mean(np.abs(r_base))), 3),
            "spike_mae":      round(float(np.mean(np.abs(r_spike))), 3),
            "spike_base_ratio": round(float(np.mean(np.abs(r_spike)) / np.mean(np.abs(r_base))), 2),
        })

        stat, mw_p = scipy_stats.mannwhitneyu(
            np.abs(r_spike), np.abs(r_base), alternative="greater"
        )
        mw_records.append({
            "horizon_h":  h,
            "mw_stat":    round(float(stat), 2),
            "mw_pvalue":  round(float(mw_p), 4),
            "sig":        "***" if mw_p < 0.01 else ("**" if mw_p < 0.05 else ("*" if mw_p < 0.10 else "")),
            "spike_errors_larger": "YES" if mw_p < 0.05 else "NO",
            "median_abs_base":    round(float(np.median(np.abs(r_base))), 3),
            "median_abs_spike":   round(float(np.median(np.abs(r_spike))), 3),
        })

    pd.DataFrame(ks_records).to_csv(report_dir / "regime_ks_test.csv", index=False)
    pd.DataFrame(mw_records).to_csv(report_dir / "regime_mannwhitney.csv", index=False)
    logger.info("  regime_ks_test.csv and regime_mannwhitney.csv saved")


def plot_residual_ts(df, report_dir):
    df2 = df.copy()
    df2["interval_ts"] = pd.to_datetime(df2["interval_ts"])
    horizons = sorted(df["horizon_h"].unique())
    fig, axes = plt.subplots(len(horizons) * 2, 1, figsize=(16, 6 * len(horizons)))

    idx = 0
    for h in horizons:
        sub = df2[df2["horizon_h"] == h].sort_values("interval_ts").dropna(subset=["actual", "xgb_p50"])
        r   = sub["actual"].values - sub["xgb_p50"].values
        ts  = sub["interval_ts"].values

        ax = axes[idx]
        ax.plot(ts, r, linewidth=0.4, alpha=0.5, color="steelblue")
        ax.axhline(0, color="black", linewidth=0.8)
        roll_std = pd.Series(r).rolling(168, min_periods=24).std()
        ax.fill_between(range(len(r)), -roll_std, roll_std, alpha=0.2, color="red")
        ax.set_title(f"Residuals — {h}h Ahead (grey = ±1 rolling week SD)")
        ax.set_ylabel("Residual (CAD/MWh)")
        idx += 1

        ax = axes[idx]
        ax.plot(ts, np.abs(r), linewidth=0.4, alpha=0.5, color="darkorange")
        ax.plot(ts, pd.Series(np.abs(r)).rolling(168, min_periods=24).mean(),
                color="red", linewidth=1.5, label="168h rolling MAE")
        ax.set_title(f"|Residuals| — {h}h Ahead")
        ax.set_ylabel("|Residual| (CAD/MWh)")
        ax.legend(fontsize=8)
        idx += 1

    plt.tight_layout()
    fig.savefig(report_dir / "residual_ts.png", dpi=150)
    plt.close(fig)
    logger.info("  residual_ts.png saved")


def plot_residual_acf(df, report_dir):
    horizons = sorted(df["horizon_h"].unique())
    fig, axes = plt.subplots(len(horizons) * 2, 1, figsize=(14, 5 * len(horizons)))
    ci = 1.96 / np.sqrt(10000)
    lags = np.arange(49)

    idx = 0
    for h in horizons:
        sub = df[df["horizon_h"] == h].sort_values("interval_ts").dropna(subset=["actual", "xgb_p50"])
        r   = sub["actual"].values - sub["xgb_p50"].values

        for label, series, color in [
            (f"ACF of Residuals — {h}h",          r,       "steelblue"),
            (f"ACF of Squared Residuals — {h}h",  r ** 2,  "darkorange"),
        ]:
            ax = axes[idx]
            try:
                acf_vals = acf(series, nlags=48, fft=True)
                ax.bar(lags, acf_vals, color=color, alpha=0.8)
                ax.axhline(ci,  color="red", linestyle="--", linewidth=0.8)
                ax.axhline(-ci, color="red", linestyle="--", linewidth=0.8)
            except Exception:
                ax.text(0.5, 0.5, "ACF failed", transform=ax.transAxes, ha="center")
            ax.set_title(label); ax.set_xlabel("Lag (hours)")
            ax.set_xticks(range(0, 49, 4))
            idx += 1

    plt.tight_layout()
    fig.savefig(report_dir / "residual_acf.png", dpi=150)
    plt.close(fig)
    logger.info("  residual_acf.png saved")


def plot_residual_scatter(df, report_dir):
    horizons = sorted(df["horizon_h"].unique())
    fig, axes = plt.subplots(len(horizons), 2, figsize=(14, 5 * len(horizons)))
    if len(horizons) == 1:
        axes = [axes]

    for row_idx, h in enumerate(horizons):
        sub    = df[df["horizon_h"] == h].dropna(subset=["actual", "xgb_p50"])
        r      = sub["actual"].values - sub["xgb_p50"].values
        fitted = sub["xgb_p50"].values

        ax = axes[row_idx][0]
        ax.scatter(fitted, r, s=1, alpha=0.2, color="steelblue")
        ax.axhline(0, color="red", linewidth=1)
        ax.set_xlabel("Fitted P50 (CAD/MWh)"); ax.set_ylabel("Residual")
        ax.set_title(f"Residual vs Fitted — {h}h Ahead")

        ax = axes[row_idx][1]
        is_spike = sub["actual"].values > SPIKE_THRESHOLD
        ax.scatter(fitted[~is_spike], np.abs(r[~is_spike]), s=1, alpha=0.2,
                   color="steelblue", label="Base")
        ax.scatter(fitted[is_spike],  np.abs(r[is_spike]),  s=3, alpha=0.5,
                   color="red",       label=f"Spike (>{SPIKE_THRESHOLD:.0f})")
        ax.set_xlabel("Fitted P50"); ax.set_ylabel("|Residual|")
        ax.set_title(f"|Residual| vs Fitted by Regime — {h}h Ahead")
        ax.legend(fontsize=8)

    plt.tight_layout()
    fig.savefig(report_dir / "residual_scatter.png", dpi=150)
    plt.close(fig)
    logger.info("  residual_scatter.png saved")


def main():
    parser = argparse.ArgumentParser(description="Phase 4: Residual Diagnostics")
    parser.add_argument("--config", default="config/st_forecast.yaml")
    args = parser.parse_args()

    report_dir  = get_report_dir(args.config)
    phase1_path = get_phase1_path(args.config)

    if not phase1_path.exists():
        logger.error(f"Phase 1 predictions not found: {phase1_path}")
        return

    logger.info("Phase 4: Residual Diagnostics")
    df = pd.read_csv(phase1_path)
    logger.info(f"  Loaded {len(df):,} predictions")

    residual_stats(df, report_dir)
    ljungbox_residuals(df, report_dir)
    arch_lm_tests(df, report_dir)
    whites_test(df, report_dir)
    regime_tests(df, report_dir)
    plot_residual_ts(df, report_dir)
    plot_residual_acf(df, report_dir)
    plot_residual_scatter(df, report_dir)

    logger.info(f"Phase 4 complete. Outputs in {report_dir}")


if __name__ == "__main__":
    main()
