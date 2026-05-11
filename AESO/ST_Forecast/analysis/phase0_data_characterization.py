"""
analysis/phase0_data_characterization.py — Data Characterization

Econometric profiling of Alberta pool price.
Full data window: training_start_date (config) to latest row in features table.

Outputs saved to reports/phase0/:
  descriptive_stats.csv        — mean, median, std, skew, kurtosis, quantiles
  stationarity_tests.txt       — ADF, KPSS on level and first differences
  distribution_tests.txt       — Jarque-Bera, Anderson-Darling, KS vs normal
  autocorrelation_tests.txt    — Ljung-Box Q at lags 1,2,4,8,24,48,168
  structural_breaks.txt        — Chow test at candidate break dates + CUSUM
  spike_by_hour.csv            — spike stats by hour-of-day
  spike_by_month.csv           — spike stats by month
  spike_by_season.csv          — spike stats by season
  plots/price_series.png
  plots/distribution_hist.png
  plots/acf_pacf.png
  plots/spike_heatmap.png
  plots/cusum.png

Usage:
    python analysis/phase0_data_characterization.py --config config/st_forecast.yaml
"""

import argparse
import sqlite3
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats as stats
import seaborn as sns
import yaml
from loguru import logger
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.stattools import adfuller, kpss, acf, pacf

warnings.filterwarnings("ignore")


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def get_db_path(cfg, config_path):
    raw = cfg.get("db_path", "../data/sqlite/cache.db")
    base = Path(config_path).parent.parent
    return (base / raw).resolve()


def get_report_dir(config_path):
    base = Path(config_path).parent.parent
    d = base / "reports" / "phase0"
    (d / "plots").mkdir(parents=True, exist_ok=True)
    return d


def load_price_series(conn, cfg):
    start = cfg["training"]["start_date"]
    df = pd.read_sql(
        """SELECT interval_ts, pool_price, supply_cushion, wind_penetration,
                  gas_share, ail, forecast_pool_price, price_vol_24h
           FROM features WHERE interval_ts >= ? ORDER BY interval_ts""",
        conn, params=(start,),
        index_col="interval_ts", parse_dates=["interval_ts"],
    )
    return df


def descriptive_stats(df, report_dir):
    p = df["pool_price"]
    d = {
        "n_obs":             len(p),
        "start":             str(p.index.min()),
        "end":               str(p.index.max()),
        "mean":              p.mean(),
        "median":            p.median(),
        "std":               p.std(),
        "skewness":          p.skew(),
        "excess_kurtosis":   p.kurtosis(),
        "min":               p.min(),
        "p1":                p.quantile(0.01),
        "p5":                p.quantile(0.05),
        "p25":               p.quantile(0.25),
        "p75":               p.quantile(0.75),
        "p90":               p.quantile(0.90),
        "p95":               p.quantile(0.95),
        "p99":               p.quantile(0.99),
        "p999":              p.quantile(0.999),
        "max":               p.max(),
        "iqr":               p.quantile(0.75) - p.quantile(0.25),
        "mean_median_ratio": p.mean() / p.median(),
        "pct_gt_200":        (p > 200).mean() * 100,
        "pct_gt_500":        (p > 500).mean() * 100,
        "pct_at_cap":        (p >= 999.0).mean() * 100,
        "pct_zero":          (p == 0).mean() * 100,
    }
    pd.DataFrame.from_dict(d, orient="index", columns=["value"]).to_csv(
        report_dir / "descriptive_stats.csv"
    )
    logger.info("  descriptive_stats.csv saved")


def stationarity_tests(df, report_dir):
    p = df["pool_price"].dropna()
    lines = ["=" * 72, "STATIONARITY TESTS — Pool Price (Level)", "=" * 72, ""]

    # ADF
    adf = adfuller(p, maxlag=24, regression="c", autolag="AIC")
    lines += [
        "Augmented Dickey-Fuller (ADF)",
        "  H0: Unit root present (non-stationary)",
        f"  Statistic: {adf[0]:.4f}",
        f"  p-value:   {adf[1]:.6f}",
        f"  Lags used: {adf[2]}",
    ]
    for k, v in adf[4].items():
        lines.append(f"  Critical ({k}): {v:.4f}")
    lines.append(f"  => {'REJECT H0 — stationary' if adf[1] < 0.05 else 'FAIL TO REJECT — non-stationary'}")
    lines.append("")

    # KPSS
    try:
        kp = kpss(p, regression="c", nlags="auto")
        lines += [
            "KPSS Test",
            "  H0: Series is stationary",
            f"  Statistic: {kp[0]:.4f}",
            f"  p-value:   {kp[1]:.6f}",
        ]
        for k, v in kp[3].items():
            lines.append(f"  Critical ({k}): {v:.4f}")
        lines.append(f"  => {'REJECT H0 — non-stationary' if kp[1] < 0.05 else 'FAIL TO REJECT — stationary'}")
        lines.append("")
    except Exception as e:
        lines.append(f"KPSS failed: {e}\n")

    # ADF on first differences
    p_diff = p.diff().dropna()
    adf_d = adfuller(p_diff, maxlag=24, regression="c", autolag="AIC")
    lines += [
        "ADF on First Differences",
        f"  Statistic: {adf_d[0]:.4f}",
        f"  p-value:   {adf_d[1]:.6f}",
        f"  => {'REJECT H0 — differences are stationary' if adf_d[1] < 0.05 else 'FAIL TO REJECT'}",
        "",
    ]

    (report_dir / "stationarity_tests.txt").write_text("\n".join(lines), encoding="utf-8")
    logger.info("  stationarity_tests.txt saved")


def distribution_tests(df, report_dir):
    from statsmodels.stats.stattools import jarque_bera
    p = df["pool_price"].dropna()
    lines = ["=" * 72, "DISTRIBUTION TESTS — Pool Price", "=" * 72, ""]

    # Jarque-Bera
    jb, jb_p, jb_skew, jb_kurt = jarque_bera(p)
    lines += [
        "Jarque-Bera Test",
        "  H0: Data is normally distributed",
        f"  JB statistic: {jb:.2f}",
        f"  p-value:      {jb_p:.2e}",
        f"  Skewness:     {jb_skew:.4f}",
        f"  Kurtosis:     {jb_kurt:.4f}  (excess)",
        f"  => {'REJECT H0 — non-normal' if jb_p < 0.05 else 'Fail to reject'}",
        "",
    ]

    # Anderson-Darling
    ad = stats.anderson(p, dist="norm")
    lines.append("Anderson-Darling Test")
    lines.append("  H0: Data follows normal distribution")
    lines.append(f"  Statistic: {ad.statistic:.4f}")
    for sl, cv in zip(ad.significance_level, ad.critical_values):
        marker = " *** REJECT" if ad.statistic > cv else ""
        lines.append(f"  Critical at {sl}%: {cv:.4f}{marker}")
    lines.append("")

    # KS vs normal
    p_std = (p - p.mean()) / p.std()
    ks, ks_p = stats.kstest(p_std, "norm")
    lines += [
        "Kolmogorov-Smirnov vs Normal",
        f"  KS statistic: {ks:.4f}",
        f"  p-value:      {ks_p:.2e}",
        f"  => {'REJECT normality' if ks_p < 0.05 else 'Fail to reject'}",
        "",
        "Tail Analysis",
        f"  P99 / P95 ratio:    {p.quantile(0.99)/p.quantile(0.95):.2f}x",
        f"  P99.9 / P99 ratio:  {p.quantile(0.999)/p.quantile(0.99):.2f}x",
        f"  Hours at price cap (>=999 CAD/MWh): {(p >= 999).sum()} ({(p >= 999).mean()*100:.2f}%)",
    ]

    (report_dir / "distribution_tests.txt").write_text("\n".join(lines), encoding="utf-8")
    logger.info("  distribution_tests.txt saved")


def autocorrelation_tests(df, report_dir):
    p = df["pool_price"].dropna()
    lines = ["=" * 72, "AUTOCORRELATION TESTS — Pool Price", "=" * 72, ""]

    lags = [1, 2, 4, 8, 24, 48, 168]
    lb = acorr_ljungbox(p, lags=lags, return_df=True)
    lines += [
        "Ljung-Box Q Test (H0: No autocorrelation up to lag k)",
        f"{'Lag':>6}  {'Q-stat':>10}  {'p-value':>10}  Conclusion",
        "-" * 55,
    ]
    for lag, row in lb.iterrows():
        sig = ("REJECT ***" if row["lb_pvalue"] < 0.01
               else ("REJECT *" if row["lb_pvalue"] < 0.05 else "Fail to reject"))
        lines.append(f"{lag:>6}  {row['lb_stat']:>10.2f}  {row['lb_pvalue']:>10.4f}  {sig}")
    lines.append("")

    acf_vals = acf(p, nlags=168, fft=True)
    lines.append("ACF at Key Lags:")
    for lag in [1, 2, 3, 4, 8, 12, 24, 48, 72, 168]:
        lines.append(f"  Lag {lag:>3}: {acf_vals[lag]:.4f}")
    lines += [
        "",
        f"  Lag-24 ACF ({acf_vals[24]:.4f}) confirms strong daily seasonality.",
        f"  Lag-1  ACF ({acf_vals[1]:.4f}) justifies lagged price as primary feature.",
        f"  Lag-168 ACF ({acf_vals[168]:.4f}) — weekly periodicity.",
    ]

    (report_dir / "autocorrelation_tests.txt").write_text("\n".join(lines), encoding="utf-8")
    logger.info("  autocorrelation_tests.txt saved")


def structural_breaks(df, report_dir):
    p = df["pool_price"].dropna()
    lines = ["=" * 72, "STRUCTURAL BREAK TESTS — Pool Price", "=" * 72, ""]

    def chow_test(series, break_str):
        bp = pd.Timestamp(break_str)
        idx = series.index.searchsorted(bp)
        if idx < 20 or idx > len(series) - 20:
            return None, None
        y = series.values[1:]
        X = np.column_stack([np.ones(len(y)), series.values[:-1]])
        c, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
        rss = np.sum((y - X @ c) ** 2)
        y1 = series.values[1:idx]; X1 = np.column_stack([np.ones(len(y1)), series.values[:idx - 1]])
        c1, _, _, _ = np.linalg.lstsq(X1, y1, rcond=None); rss1 = np.sum((y1 - X1 @ c1) ** 2)
        y2 = series.values[idx:]; X2 = np.column_stack([np.ones(len(y2)), series.values[idx - 1:-1]])
        c2, _, _, _ = np.linalg.lstsq(X2, y2, rcond=None); rss2 = np.sum((y2 - X2 @ c2) ** 2)
        k = 2; n1, n2 = len(y1), len(y2)
        denom = (rss1 + rss2) / (n1 + n2 - 2 * k)
        if denom == 0:
            return None, None
        F = ((rss - rss1 - rss2) / k) / denom
        return F, 1 - stats.f.cdf(F, k, n1 + n2 - 2 * k)

    break_dates = {
        "2022-07-01 (gas shock)":  "2022-07-01",
        "2023-01-01 (post-spike)": "2023-01-01",
        "2024-01-01 (Q1-2024)":    "2024-01-01",
    }
    lines += [
        "Chow Test (H0: No structural break at candidate date)",
        f"{'Break Date':>28}  {'F-stat':>8}  {'p-value':>10}  Conclusion",
        "-" * 68,
    ]
    for label, bd in break_dates.items():
        F, pval = chow_test(p, bd)
        if F is not None:
            sig = ("Break detected ***" if pval < 0.01
                   else ("Break detected *" if pval < 0.05 else "No break"))
            lines.append(f"{label:>28}  {F:>8.2f}  {pval:>10.4f}  {sig}")
        else:
            lines.append(f"{label:>28}  {'N/A':>8}  {'N/A':>10}  Insufficient data")
    lines.append("")

    # CUSUM via recursive LS
    lines.append("CUSUM of Recursive Residuals")
    try:
        from statsmodels.regression.recursive_ls import RecursiveLS
        y_s = pd.Series(p.values[1:], index=p.index[1:])
        X_df = pd.DataFrame(
            {"const": 1.0, "lag1": p.values[:-1]}, index=p.index[1:]
        )
        res = RecursiveLS(y_s, X_df).fit()
        cusum = res.cusum
        lines.append(f"  CUSUM range: [{float(np.min(cusum)):.3f}, {float(np.max(cusum)):.3f}]")
        lines.append("  See plots/cusum.png for visual inspection.")

        fig, ax = plt.subplots(figsize=(14, 4))
        ts = p.index[1: len(cusum) + 1]
        ax.plot(ts, cusum, color="steelblue", linewidth=0.8, label="CUSUM")
        ax.axhline(0, color="black", linewidth=0.6)
        ax.fill_between(ts, -1.36 * np.sqrt(np.arange(1, len(cusum) + 1)),
                        1.36 * np.sqrt(np.arange(1, len(cusum) + 1)),
                        alpha=0.15, color="red", label="5% boundary")
        ax.set_title("CUSUM of Recursive Residuals — Pool Price AR(1)")
        ax.set_ylabel("CUSUM"); ax.legend(fontsize=9)
        plt.tight_layout()
        fig.savefig(report_dir / "plots" / "cusum.png", dpi=150)
        plt.close(fig)
        logger.info("  cusum.png saved")
    except Exception as e:
        lines.append(f"  CUSUM failed: {e}")

    (report_dir / "structural_breaks.txt").write_text("\n".join(lines), encoding="utf-8")
    logger.info("  structural_breaks.txt saved")


def spike_analysis(df, report_dir):
    d = df.copy()
    d["hour"]   = d.index.hour
    d["month"]  = d.index.month
    d["season"] = d["month"].map({
        12: "Winter", 1: "Winter", 2: "Winter",
        3:  "Spring", 4: "Spring", 5: "Spring",
        6:  "Summer", 7: "Summer", 8: "Summer",
        9:  "Fall",   10: "Fall",  11: "Fall",
    })
    d["is_spike"] = d["pool_price"] > 200

    for label, groupby in [("hour", "hour"), ("month", "month"), ("season", "season")]:
        out = d.groupby(groupby).agg(
            mean_price=("pool_price", "mean"),
            median_price=("pool_price", "median"),
            spike_rate=("is_spike", "mean"),
            n_spikes=("is_spike", "sum"),
            max_price=("pool_price", "max"),
        ).round(3)
        out.to_csv(report_dir / f"spike_by_{label}.csv")
    logger.info("  spike CSVs saved")


def plot_price_series(df, report_dir):
    p = df["pool_price"]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 8))

    ax1.plot(p.index, p, linewidth=0.4, alpha=0.7, color="steelblue")
    ax1.axhline(p.mean(),   color="red",   linestyle="--", linewidth=1, label=f"Mean ${p.mean():.0f}")
    ax1.axhline(p.median(), color="green", linestyle="--", linewidth=1, label=f"Median ${p.median():.0f}")
    ax1.set_title("Alberta Pool Price — Full Training Window"); ax1.set_ylabel("CAD/MWh"); ax1.legend(fontsize=9)

    roll_med = p.rolling(720, min_periods=24).median()
    roll_std = p.rolling(720, min_periods=24).std()
    ax2.plot(p.index, roll_med, color="steelblue", linewidth=1, label="30-day rolling median")
    ax2.fill_between(p.index, roll_med - roll_std, roll_med + roll_std,
                     alpha=0.2, color="steelblue", label="±1 SD")
    ax2.set_title("30-Day Rolling Median ± 1 SD"); ax2.set_ylabel("CAD/MWh"); ax2.legend(fontsize=9)

    plt.tight_layout()
    fig.savefig(report_dir / "plots" / "price_series.png", dpi=150)
    plt.close(fig)
    logger.info("  price_series.png saved")


def plot_distribution(df, report_dir):
    p = df["pool_price"].dropna()
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    ax = axes[0]
    ax.hist(p, bins=200, color="steelblue", edgecolor="none", alpha=0.8)
    ax.set_yscale("log")
    ax.axvline(p.mean(),   color="red",   linestyle="--", label=f"Mean ${p.mean():.0f}")
    ax.axvline(p.median(), color="green", linestyle="--", label=f"Median ${p.median():.0f}")
    ax.set_title("Distribution (log y-scale)"); ax.set_xlabel("CAD/MWh"); ax.legend(fontsize=8)

    ax = axes[1]
    hourly = [df[df.index.hour == h]["pool_price"].dropna().values for h in range(24)]
    ax.boxplot(hourly, showfliers=False, medianprops={"color": "red"})
    ax.set_title("Distribution by Hour-of-Day"); ax.set_xlabel("Hour (MPT)"); ax.set_ylabel("CAD/MWh")
    ax.set_xticklabels([str(h) if h % 3 == 0 else "" for h in range(24)])

    ax = axes[2]
    p_sorted = np.sort(p.values)
    theoretical = stats.norm.ppf(np.linspace(0.001, 0.999, len(p_sorted)), p.mean(), p.std())
    ax.scatter(theoretical, p_sorted, s=0.5, alpha=0.3, color="steelblue")
    mn = min(theoretical.min(), p_sorted.min()); mx = max(theoretical.max(), p_sorted.max())
    ax.plot([mn, mx], [mn, mx], "r-", linewidth=1)
    ax.set_title("QQ Plot vs Normal"); ax.set_xlabel("Theoretical"); ax.set_ylabel("Observed")

    plt.tight_layout()
    fig.savefig(report_dir / "plots" / "distribution_hist.png", dpi=150)
    plt.close(fig)
    logger.info("  distribution_hist.png saved")


def plot_acf_pacf(df, report_dir):
    p = df["pool_price"].dropna()
    nlags = 48
    acf_vals  = acf(p,  nlags=nlags, fft=True)
    pacf_vals = pacf(p, nlags=nlags, method="yw")
    ci = 1.96 / np.sqrt(len(p))
    lags = np.arange(nlags + 1)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8))
    for ax, vals, title, color in [
        (ax1, acf_vals,  "ACF",  "steelblue"),
        (ax2, pacf_vals, "PACF", "darkorange"),
    ]:
        ax.bar(lags, vals, color=color, alpha=0.8)
        ax.axhline(ci,  color="red", linestyle="--", linewidth=0.8)
        ax.axhline(-ci, color="red", linestyle="--", linewidth=0.8)
        ax.set_title(f"{title} — Pool Price (lags 0–{nlags})")
        ax.set_xlabel("Lag (hours)"); ax.set_xticks(range(0, nlags + 1, 4))

    plt.tight_layout()
    fig.savefig(report_dir / "plots" / "acf_pacf.png", dpi=150)
    plt.close(fig)
    logger.info("  acf_pacf.png saved")


def plot_spike_heatmap(df, report_dir):
    d = df.copy()
    d["hour"]  = d.index.hour
    d["month"] = d.index.month
    pivot = d.groupby(["month", "hour"])["pool_price"].mean().unstack()

    fig, ax = plt.subplots(figsize=(16, 6))
    sns.heatmap(pivot, cmap="YlOrRd", ax=ax, linewidths=0,
                cbar_kws={"label": "Avg CAD/MWh"})
    ax.set_title("Average Pool Price by Month × Hour-of-Day")
    ax.set_xlabel("Hour (MPT)"); ax.set_ylabel("Month")
    ax.set_yticklabels(["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                        "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], rotation=0)
    plt.tight_layout()
    fig.savefig(report_dir / "plots" / "spike_heatmap.png", dpi=150)
    plt.close(fig)
    logger.info("  spike_heatmap.png saved")


def main():
    parser = argparse.ArgumentParser(description="Phase 0: Data Characterization")
    parser.add_argument("--config", default="config/st_forecast.yaml")
    args = parser.parse_args()

    cfg        = load_config(args.config)
    db         = get_db_path(cfg, args.config)
    report_dir = get_report_dir(args.config)
    conn       = sqlite3.connect(db)

    logger.info("Phase 0: Data Characterization")
    logger.info(f"  DB:      {db}")
    logger.info(f"  Reports: {report_dir}")

    try:
        df = load_price_series(conn, cfg)
        logger.info(f"  Loaded {len(df):,} rows  {df.index.min()} to {df.index.max()}")

        descriptive_stats(df, report_dir)
        stationarity_tests(df, report_dir)
        distribution_tests(df, report_dir)
        autocorrelation_tests(df, report_dir)
        structural_breaks(df, report_dir)
        spike_analysis(df, report_dir)
        plot_price_series(df, report_dir)
        plot_distribution(df, report_dir)
        plot_acf_pacf(df, report_dir)
        plot_spike_heatmap(df, report_dir)

        logger.info(f"Phase 0 complete. All outputs in {report_dir}")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
