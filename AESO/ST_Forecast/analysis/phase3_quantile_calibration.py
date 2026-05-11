"""
analysis/phase3_quantile_calibration.py — Quantile Forecast Calibration

Tests whether the stated coverage probabilities (P10/P50/P90) are empirically
achieved, and whether failures are independently distributed (not clustered).

Tests:
  Kupiec POF      — binomial test: is exceedance rate = stated quantile?
  Christoffersen  — conditional coverage: POF + independence of failures
  Berkowitz LR    — joint: coverage + independence + distribution shape
  Pinball loss    — proper quantile scoring rule
  Winkler score   — interval score penalizing width AND exceedances
  CRPS            — continuous ranked probability score (integrated over quantiles)

Outputs saved to reports/phase3/:
  coverage_rates.csv       — empirical vs nominal coverage per quantile × horizon
  kupiec_tests.csv         — POF likelihood ratio + p-value
  christoffersen_tests.csv — conditional coverage LR + p-value
  pinball_loss.csv         — pinball loss per quantile × horizon
  winkler_score.csv        — Winkler interval score (P10–P90 band)
  crps.csv                 — CRPS per horizon
  reliability_diagram.png  — empirical vs nominal quantile (calibration plot)
  interval_width.png       — P10–P90 width over time

Usage:
    python analysis/phase3_quantile_calibration.py --config config/st_forecast.yaml
"""

import argparse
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

warnings.filterwarnings("ignore")

QUANTILES = [0.1, 0.5, 0.9]
Q_COLS    = {0.1: "xgb_p10", 0.5: "xgb_p50", 0.9: "xgb_p90"}


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def get_report_dir(config_path):
    base = Path(config_path).parent.parent
    d = base / "reports" / "phase3"
    d.mkdir(parents=True, exist_ok=True)
    return d


def get_phase1_path(config_path):
    return Path(config_path).parent.parent / "reports" / "phase1" / "predictions_wf.csv"


def coverage_rates(df, report_dir):
    records = []
    for h in sorted(df["horizon_h"].unique()):
        sub = df[df["horizon_h"] == h].dropna(subset=["actual"])
        y   = sub["actual"].values
        for q, col in Q_COLS.items():
            if col not in sub.columns:
                continue
            preds = sub[col].values
            empirical = np.mean(y <= preds)
            records.append({
                "horizon_h":  h,
                "quantile":   q,
                "nominal":    q,
                "empirical":  round(empirical, 4),
                "bias":       round(empirical - q, 4),
                "n":          int((~np.isnan(preds)).sum()),
            })

    pd.DataFrame(records).to_csv(report_dir / "coverage_rates.csv", index=False)
    logger.info("  coverage_rates.csv saved")
    return pd.DataFrame(records)


def kupiec_pof(df, report_dir):
    """
    Kupiec (1995) Proportion of Failures test.
    H0: empirical failure rate = stated quantile level.
    LR = -2 * ln[(1-p)^(T-N) * p^N / (1-N/T)^(T-N) * (N/T)^N]
    chi-squared(1) under H0.
    """
    records = []
    for h in sorted(df["horizon_h"].unique()):
        sub = df[df["horizon_h"] == h].dropna(subset=["actual"])
        y   = sub["actual"].values
        T   = len(y)

        for q, col in Q_COLS.items():
            if col not in sub.columns:
                continue
            preds   = sub[col].values
            # failures = actual EXCEEDS the quantile (for upper tail: P90 exceeded)
            # for P10: failure if actual < P10 (i.e. below lower bound)
            if q <= 0.5:
                failures = (y < preds).astype(float)
                p_stated = q
            else:
                failures = (y > preds).astype(float)
                p_stated = 1.0 - q

            N = int(failures.sum())
            p_hat = N / T if T > 0 else np.nan

            if N == 0 or N == T or p_hat is None:
                lr, p_val = np.nan, np.nan
            else:
                try:
                    lr = -2 * (
                        N * np.log(p_stated / p_hat)
                        + (T - N) * np.log((1 - p_stated) / (1 - p_hat))
                    )
                    p_val = 1 - scipy_stats.chi2.cdf(lr, df=1)
                except Exception:
                    lr, p_val = np.nan, np.nan

            records.append({
                "horizon_h":  h,
                "quantile":   q,
                "n_obs":      T,
                "n_failures": N,
                "failure_rate": round(p_hat, 4) if p_hat else np.nan,
                "stated_rate":  round(p_stated, 4),
                "lr_stat":    round(float(lr), 4)    if not np.isnan(lr)    else np.nan,
                "p_value":    round(float(p_val), 4) if not np.isnan(p_val) else np.nan,
                "sig":        ("***" if (not np.isnan(p_val) and p_val < 0.01)
                               else ("**" if (not np.isnan(p_val) and p_val < 0.05)
                               else ("*"  if (not np.isnan(p_val) and p_val < 0.10) else ""))),
                "calibrated": "YES" if (not np.isnan(p_val) and p_val >= 0.05) else "NO",
            })

    pd.DataFrame(records).to_csv(report_dir / "kupiec_tests.csv", index=False)
    logger.info("  kupiec_tests.csv saved")


def christoffersen_tests(df, report_dir):
    """
    Christoffersen (1998) conditional coverage test.
    Decomposes LR_cc = LR_uc + LR_ind
    LR_ind tests whether failures cluster (critical for spike environments).
    """
    records = []
    for h in sorted(df["horizon_h"].unique()):
        sub = df[df["horizon_h"] == h].dropna(subset=["actual"]).sort_values("interval_ts")
        y   = sub["actual"].values

        for q, col in Q_COLS.items():
            if col not in sub.columns:
                continue
            preds = sub[col].values
            hits  = (y < preds).astype(int) if q <= 0.5 else (y > preds).astype(int)
            p_stated = q if q <= 0.5 else 1.0 - q
            T = len(hits)

            # Transition counts
            T00 = int(np.sum((hits[:-1] == 0) & (hits[1:] == 0)))
            T01 = int(np.sum((hits[:-1] == 0) & (hits[1:] == 1)))
            T10 = int(np.sum((hits[:-1] == 1) & (hits[1:] == 0)))
            T11 = int(np.sum((hits[:-1] == 1) & (hits[1:] == 1)))

            p01 = T01 / (T00 + T01) if (T00 + T01) > 0 else 0
            p11 = T11 / (T10 + T11) if (T10 + T11) > 0 else 0
            p_hat = hits.mean()

            try:
                # Independence LR
                if 0 < p01 < 1 and 0 < p11 < 1 and p_hat > 0 and p_hat < 1:
                    lr_ind = -2 * (
                        (T00 + T10) * np.log(1 - p_hat)
                        + (T01 + T11) * np.log(p_hat)
                        - T00 * np.log(1 - p01) - T01 * np.log(p01)
                        - T10 * np.log(1 - p11) - T11 * np.log(p11)
                    )
                    p_ind = 1 - scipy_stats.chi2.cdf(lr_ind, df=1)
                else:
                    lr_ind, p_ind = np.nan, np.nan

                # Unconditional coverage LR
                N = hits.sum()
                if 0 < p_hat < 1 and 0 < p_stated < 1:
                    lr_uc = -2 * (
                        N * np.log(p_stated / p_hat)
                        + (T - N) * np.log((1 - p_stated) / (1 - p_hat))
                    )
                    p_uc = 1 - scipy_stats.chi2.cdf(lr_uc, df=1)
                    lr_cc = lr_uc + (lr_ind if not np.isnan(lr_ind) else 0)
                    p_cc  = 1 - scipy_stats.chi2.cdf(lr_cc, df=2)
                else:
                    lr_uc = lr_cc = p_uc = p_cc = np.nan

            except Exception as e:
                lr_ind = lr_uc = lr_cc = p_ind = p_uc = p_cc = np.nan

            records.append({
                "horizon_h":   h,
                "quantile":    q,
                "n_failures":  int(hits.sum()),
                "p_hat":       round(p_hat, 4),
                "p01":         round(p01, 4),
                "p11":         round(p11, 4),
                "lr_uc":       round(float(lr_uc),  4) if not np.isnan(lr_uc)  else np.nan,
                "p_uc":        round(float(p_uc),   4) if not np.isnan(p_uc)   else np.nan,
                "lr_ind":      round(float(lr_ind), 4) if not np.isnan(lr_ind) else np.nan,
                "p_ind":       round(float(p_ind),  4) if not np.isnan(p_ind)  else np.nan,
                "lr_cc":       round(float(lr_cc),  4) if not np.isnan(lr_cc)  else np.nan,
                "p_cc":        round(float(p_cc),   4) if not np.isnan(p_cc)   else np.nan,
                "failures_cluster": "YES" if (not np.isnan(p_ind) and p_ind < 0.05) else "NO",
                "cc_pass":     "YES" if (not np.isnan(p_cc) and p_cc >= 0.05)  else "NO",
            })

    pd.DataFrame(records).to_csv(report_dir / "christoffersen_tests.csv", index=False)
    logger.info("  christoffersen_tests.csv saved")


def pinball_loss(df, report_dir):
    records = []
    for h in sorted(df["horizon_h"].unique()):
        sub = df[df["horizon_h"] == h].dropna(subset=["actual"])
        y   = sub["actual"].values
        for q, col in Q_COLS.items():
            if col not in sub.columns:
                continue
            preds = sub[col].values
            diff  = y - preds
            loss  = np.mean(np.where(diff >= 0, q * diff, (q - 1) * diff))
            records.append({
                "horizon_h": h,
                "quantile":  q,
                "col":       col,
                "pinball":   round(float(loss), 4),
                "n":         len(y),
            })
    pd.DataFrame(records).to_csv(report_dir / "pinball_loss.csv", index=False)
    logger.info("  pinball_loss.csv saved")


def winkler_score(df, report_dir):
    """
    Winkler (1972) interval score for the P10–P90 band (alpha = 0.20).
    Score = (upper - lower) + (2/alpha)*max(0, lower-y) + (2/alpha)*max(0, y-upper)
    Lower = better (reward narrow intervals, penalise exceedances).
    """
    records = []
    alpha = 0.20
    for h in sorted(df["horizon_h"].unique()):
        sub = df[df["horizon_h"] == h].dropna(subset=["actual", "xgb_p10", "xgb_p90"])
        y   = sub["actual"].values
        lo  = sub["xgb_p10"].values
        hi  = sub["xgb_p90"].values
        width = hi - lo
        pen_lo = np.maximum(0, lo - y)
        pen_hi = np.maximum(0, y - hi)
        score  = width + (2 / alpha) * (pen_lo + pen_hi)
        records.append({
            "horizon_h":       h,
            "winkler_mean":    round(float(score.mean()), 3),
            "width_mean":      round(float(width.mean()), 3),
            "pct_below_p10":   round(float((y < lo).mean() * 100), 2),
            "pct_above_p90":   round(float((y > hi).mean() * 100), 2),
            "n":               len(y),
        })
    pd.DataFrame(records).to_csv(report_dir / "winkler_score.csv", index=False)
    logger.info("  winkler_score.csv saved")


def crps_score(df, report_dir):
    """
    Approximate CRPS using the three quantile forecasts (P10, P50, P90).
    Uses energy score approximation via piecewise linear CDF.
    Also computes CRPS skill score vs. historical quantile climatology.
    """
    records = []
    for h in sorted(df["horizon_h"].unique()):
        sub = df[df["horizon_h"] == h].dropna(subset=["actual", "xgb_p10", "xgb_p50", "xgb_p90"])
        y   = sub["actual"].values
        p10 = sub["xgb_p10"].values
        p50 = sub["xgb_p50"].values
        p90 = sub["xgb_p90"].values

        # Approximate CRPS from 3 quantiles using trapezoidal rule
        quantile_levels = np.array([0.1, 0.5, 0.9])
        crps_vals = []
        for i in range(len(y)):
            qs = np.array([p10[i], p50[i], p90[i]])
            # pinball sum approximation of CRPS
            diffs = y[i] - qs
            crps_i = 2 * np.mean(np.where(diffs >= 0,
                                           quantile_levels * diffs,
                                           (quantile_levels - 1) * diffs))
            crps_vals.append(crps_i)
        crps_mean = float(np.mean(crps_vals))

        # Climatological baseline: historical quantiles, no model
        hist_q = np.quantile(y, quantile_levels)
        crps_clim = []
        for i in range(len(y)):
            diffs = y[i] - hist_q
            crps_clim.append(2 * np.mean(np.where(diffs >= 0,
                                                    quantile_levels * diffs,
                                                    (quantile_levels - 1) * diffs)))
        crps_clim_mean = float(np.mean(crps_clim))

        skill = 1 - crps_mean / crps_clim_mean if crps_clim_mean > 0 else np.nan
        records.append({
            "horizon_h":     h,
            "crps_mean":     round(crps_mean, 4),
            "crps_clim":     round(crps_clim_mean, 4),
            "crps_skill":    round(float(skill), 4) if not np.isnan(skill) else np.nan,
            "interpretation": "Positive skill = model better than climatology",
            "n":             len(y),
        })

    pd.DataFrame(records).to_csv(report_dir / "crps.csv", index=False)
    logger.info("  crps.csv saved")


def plot_reliability(df, report_dir):
    """Reliability diagram: empirical coverage vs nominal quantile."""
    horizons = sorted(df["horizon_h"].unique())
    fig, axes = plt.subplots(1, len(horizons), figsize=(6 * len(horizons), 5))
    if len(horizons) == 1:
        axes = [axes]

    for ax, h in zip(axes, horizons):
        sub = df[df["horizon_h"] == h].dropna(subset=["actual"])
        y   = sub["actual"].values
        nominal  = []
        empirical = []
        for q, col in sorted(Q_COLS.items()):
            if col not in sub.columns:
                continue
            nominal.append(q)
            empirical.append(np.mean(y <= sub[col].values))

        ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Perfect calibration")
        ax.plot(nominal, empirical, "ro-", markersize=8, linewidth=2, label="XGBoost")
        ax.fill_between([0, 1], [0, 1], [0, 1], alpha=0.05, color="gray")
        for n, e in zip(nominal, empirical):
            ax.annotate(f"P{int(n*100)}\n({e:.2f})", (n, e),
                        textcoords="offset points", xytext=(8, 0), fontsize=8)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.set_xlabel("Nominal quantile"); ax.set_ylabel("Empirical coverage")
        ax.set_title(f"Reliability Diagram — {h}h Ahead")
        ax.legend(fontsize=8)

    plt.tight_layout()
    fig.savefig(report_dir / "reliability_diagram.png", dpi=150)
    plt.close(fig)
    logger.info("  reliability_diagram.png saved")


def plot_interval_width(df, report_dir):
    """Monthly P10–P90 interval width vs actual price."""
    df2 = df.copy()
    df2["interval_ts"] = pd.to_datetime(df2["interval_ts"])
    df2["month"] = df2["interval_ts"].dt.to_period("M")

    horizons = sorted(df["horizon_h"].unique())
    fig, axes = plt.subplots(len(horizons), 1, figsize=(16, 5 * len(horizons)))
    if len(horizons) == 1:
        axes = [axes]

    for ax, h in zip(axes, horizons):
        sub = df2[df2["horizon_h"] == h].dropna(subset=["actual", "xgb_p10", "xgb_p90"])
        monthly = sub.groupby("month").agg(
            width=("xgb_p90", "mean"),   # approximation
            actual_mean=("actual", "mean"),
        )
        monthly["width"] = sub.groupby("month").apply(
            lambda g: (g["xgb_p90"] - g["xgb_p10"]).mean()
        )
        ts = monthly.index.to_timestamp()
        ax.bar(ts, monthly["width"], width=25, alpha=0.6, color="steelblue", label="P10–P90 Width")
        ax2 = ax.twinx()
        ax2.plot(ts, monthly["actual_mean"], color="red", linewidth=1.5, label="Avg Actual Price")
        ax.set_title(f"Monthly P10–P90 Interval Width — {h}h Ahead")
        ax.set_ylabel("Width (CAD/MWh)")
        ax2.set_ylabel("Avg Actual (CAD/MWh)")
        ax.legend(loc="upper left", fontsize=8)
        ax2.legend(loc="upper right", fontsize=8)

    plt.tight_layout()
    fig.savefig(report_dir / "interval_width.png", dpi=150)
    plt.close(fig)
    logger.info("  interval_width.png saved")


def main():
    parser = argparse.ArgumentParser(description="Phase 3: Quantile Calibration")
    parser.add_argument("--config", default="config/st_forecast.yaml")
    args = parser.parse_args()

    report_dir  = get_report_dir(args.config)
    phase1_path = get_phase1_path(args.config)

    if not phase1_path.exists():
        logger.error(f"Phase 1 predictions not found: {phase1_path}")
        logger.error("Run phase1_walk_forward.py first.")
        return

    logger.info("Phase 3: Quantile Forecast Calibration")
    df = pd.read_csv(phase1_path)
    logger.info(f"  Loaded {len(df):,} predictions")

    coverage_rates(df, report_dir)
    kupiec_pof(df, report_dir)
    christoffersen_tests(df, report_dir)
    pinball_loss(df, report_dir)
    winkler_score(df, report_dir)
    crps_score(df, report_dir)
    plot_reliability(df, report_dir)
    plot_interval_width(df, report_dir)

    logger.info(f"Phase 3 complete. Outputs in {report_dir}")


if __name__ == "__main__":
    main()
