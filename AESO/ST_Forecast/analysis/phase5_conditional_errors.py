"""
analysis/phase5_conditional_errors.py — Conditional Error Analysis

Breaks down XGBoost P50 MAE along operationally meaningful dimensions.
All tests are non-parametric unless stated.

Dimensions:
  Hour-of-day       Kruskal-Wallis across 24 groups
  Price regime      Mann-Whitney U: spike vs base
  Season            Kruskal-Wallis: Winter/Spring/Summer/Fall
  Supply cushion    Spearman correlation: error vs cushion (tight = worse?)
  Wind penetration  Spearman correlation
  Forecast error    Spearman: our error vs AESO's error

Outputs saved to reports/phase5/:
  error_by_hour.csv         — MAE, Win%, median error by hour (0-23)
  error_by_regime.csv       — base vs spike: MAE, median error, Mann-Whitney
  error_by_season.csv       — MAE by season + Kruskal-Wallis
  spearman_correlations.csv — Spearman r between |error| and feature values
  kruskal_wallis.csv        — KW test per grouping
  vs_aeso_pub.csv           — head-to-head: our MAE vs AESO published per horizon
  conditional_mae_heatmap.png  — hour × price regime heatmap of MAE
  error_by_cushion.png      — binned scatter: |error| vs supply_cushion

Usage:
    python analysis/phase5_conditional_errors.py --config config/st_forecast.yaml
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

warnings.filterwarnings("ignore")

SPIKE_THRESHOLD = 200.0
SEASONS = {12: "Winter", 1: "Winter", 2: "Winter",
           3:  "Spring", 4: "Spring", 5: "Spring",
           6:  "Summer", 7: "Summer", 8: "Summer",
           9:  "Fall",   10: "Fall",  11: "Fall"}


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def get_db_path(cfg, config_path):
    raw = cfg.get("db_path", "../data/sqlite/cache.db")
    base = Path(config_path).parent.parent
    return (base / raw).resolve()


def get_report_dir(config_path):
    base = Path(config_path).parent.parent
    d = base / "reports" / "phase5"
    d.mkdir(parents=True, exist_ok=True)
    return d


def get_phase1_path(config_path):
    return Path(config_path).parent.parent / "reports" / "phase1" / "predictions_wf.csv"


def enrich_df(df, conn, cfg):
    """Merge supply_cushion and wind_penetration from features table."""
    start = cfg["training"]["start_date"]
    feat = pd.read_sql(
        """SELECT interval_ts, supply_cushion, wind_penetration, gas_share, ail
           FROM features WHERE interval_ts >= ?""",
        conn, params=(start,),
        index_col="interval_ts", parse_dates=["interval_ts"],
    )
    df2 = df.copy()
    df2["interval_ts"] = pd.to_datetime(df2["interval_ts"])
    df2 = df2.merge(
        feat.reset_index().rename(columns={"interval_ts": "interval_ts"}),
        on="interval_ts", how="left"
    )
    return df2


def error_by_hour(df, report_dir):
    df2 = df.copy()
    df2["interval_ts"] = pd.to_datetime(df2["interval_ts"])
    df2["hour"] = df2["interval_ts"].dt.hour
    df2["abs_err"] = np.abs(df2["actual"] - df2["xgb_p50"])
    df2["signed_err"] = df2["actual"] - df2["xgb_p50"]

    records = []
    for h in sorted(df2["horizon_h"].unique()):
        sub = df2[df2["horizon_h"] == h].dropna(subset=["actual", "xgb_p50"])

        groups = [sub[sub["hour"] == hr]["abs_err"].dropna().values for hr in range(24)]
        kw_stat, kw_p = scipy_stats.kruskal(*[g for g in groups if len(g) > 0])

        for hr in range(24):
            g = sub[sub["hour"] == hr]
            if len(g) < 5:
                continue
            records.append({
                "horizon_h":     h,
                "hour":          hr,
                "mae":           round(float(g["abs_err"].mean()), 3),
                "median_ae":     round(float(g["abs_err"].median()), 3),
                "median_err":    round(float(g["signed_err"].median()), 3),
                "n":             len(g),
                "spike_rate":    round(float((g["actual"] > SPIKE_THRESHOLD).mean()), 4),
                "kw_stat":       round(float(kw_stat), 4),
                "kw_pvalue":     round(float(kw_p), 4),
            })

    pd.DataFrame(records).to_csv(report_dir / "error_by_hour.csv", index=False)
    logger.info("  error_by_hour.csv saved")


def error_by_regime(df, report_dir):
    records = []
    for h in sorted(df["horizon_h"].unique()):
        sub = df[df["horizon_h"] == h].dropna(subset=["actual", "xgb_p50"])
        abs_err  = np.abs(sub["actual"].values - sub["xgb_p50"].values)
        is_spike = sub["actual"].values > SPIKE_THRESHOLD

        ae_base  = abs_err[~is_spike]
        ae_spike = abs_err[is_spike]

        stat, p = scipy_stats.mannwhitneyu(ae_spike, ae_base, alternative="greater")
        records.append({
            "horizon_h":          h,
            "n_base":             int((~is_spike).sum()),
            "n_spike":            int(is_spike.sum()),
            "mae_base":           round(float(ae_base.mean()),     3),
            "mae_spike":          round(float(ae_spike.mean()),    3),
            "median_ae_base":     round(float(np.median(ae_base)), 3),
            "median_ae_spike":    round(float(np.median(ae_spike)),3),
            "spike_base_ratio":   round(float(ae_spike.mean() / ae_base.mean()), 2),
            "mw_stat":            round(float(stat), 2),
            "mw_pvalue":          round(float(p),    4),
            "sig":                "***" if p < 0.01 else ("**" if p < 0.05 else ("*" if p < 0.10 else "")),
            "spike_errors_larger":"YES" if p < 0.05 else "NO",
        })

    pd.DataFrame(records).to_csv(report_dir / "error_by_regime.csv", index=False)
    logger.info("  error_by_regime.csv saved")


def error_by_season(df, report_dir):
    df2 = df.copy()
    df2["interval_ts"] = pd.to_datetime(df2["interval_ts"])
    df2["season"] = df2["interval_ts"].dt.month.map(SEASONS)
    df2["abs_err"] = np.abs(df2["actual"] - df2["xgb_p50"])

    records = []
    season_order = ["Winter", "Spring", "Summer", "Fall"]

    for h in sorted(df2["horizon_h"].unique()):
        sub = df2[df2["horizon_h"] == h].dropna(subset=["actual", "xgb_p50"])
        groups = [sub[sub["season"] == s]["abs_err"].dropna().values for s in season_order if len(sub[sub["season"] == s]) > 0]
        kw_stat, kw_p = scipy_stats.kruskal(*groups) if len(groups) >= 2 else (np.nan, np.nan)

        for season in season_order:
            g = sub[sub["season"] == season]["abs_err"].dropna()
            if len(g) < 10:
                continue
            records.append({
                "horizon_h": h,
                "season":    season,
                "mae":       round(float(g.mean()),   3),
                "median_ae": round(float(g.median()), 3),
                "n":         len(g),
                "kw_stat":   round(float(kw_stat), 4) if not np.isnan(kw_stat) else np.nan,
                "kw_pvalue": round(float(kw_p),    4) if not np.isnan(kw_p)    else np.nan,
                "seasons_differ": "YES" if (not np.isnan(kw_p) and kw_p < 0.05) else "NO",
            })

    pd.DataFrame(records).to_csv(report_dir / "error_by_season.csv", index=False)
    logger.info("  error_by_season.csv saved")


def spearman_correlations(df, report_dir):
    """
    Spearman rank correlation between |error| and feature values.
    Spearman used (not Pearson) because |error| is non-Gaussian and
    feature-error relationship is likely monotone but nonlinear.
    """
    feat_cols = ["supply_cushion", "wind_penetration", "gas_share", "ail"]
    records = []

    for h in sorted(df["horizon_h"].unique()):
        sub = df[df["horizon_h"] == h].dropna(subset=["actual", "xgb_p50"])
        abs_err = np.abs(sub["actual"].values - sub["xgb_p50"].values)

        for col in feat_cols:
            if col not in sub.columns:
                continue
            vals = sub[col].values
            mask = ~np.isnan(vals)
            if mask.sum() < 20:
                continue
            r, p = scipy_stats.spearmanr(abs_err[mask], vals[mask])
            records.append({
                "horizon_h":  h,
                "feature":    col,
                "spearman_r": round(float(r), 4),
                "p_value":    round(float(p), 4),
                "sig":        "***" if p < 0.01 else ("**" if p < 0.05 else ("*" if p < 0.10 else "")),
                "direction":  ("neg (tighter grid → larger errors)" if r < -0.05
                               else ("pos (looser grid → larger errors)" if r > 0.05 else "neutral")),
                "n":          int(mask.sum()),
            })

    pd.DataFrame(records).to_csv(report_dir / "spearman_correlations.csv", index=False)
    logger.info("  spearman_correlations.csv saved")


def kruskal_wallis_summary(df, report_dir):
    """Aggregate KW p-values for hour, regime, season in one table."""
    df2 = df.copy()
    df2["interval_ts"] = pd.to_datetime(df2["interval_ts"])
    df2["hour"]   = df2["interval_ts"].dt.hour
    df2["month"]  = df2["interval_ts"].dt.month
    df2["season"] = df2["month"].map(SEASONS)
    df2["regime"] = np.where(df2["actual"] > SPIKE_THRESHOLD, "spike", "base")
    df2["abs_err"] = np.abs(df2["actual"] - df2["xgb_p50"])

    records = []
    for h in sorted(df2["horizon_h"].unique()):
        sub = df2[df2["horizon_h"] == h].dropna(subset=["abs_err"])
        for dim, col in [("hour", "hour"), ("season", "season"), ("regime", "regime")]:
            groups = [sub[sub[col] == v]["abs_err"].dropna().values
                      for v in sub[col].unique()]
            groups = [g for g in groups if len(g) >= 5]
            if len(groups) < 2:
                continue
            stat, p = scipy_stats.kruskal(*groups)
            records.append({
                "horizon_h": h,
                "dimension": dim,
                "n_groups":  len(groups),
                "kw_stat":   round(float(stat), 4),
                "kw_pvalue": round(float(p),    4),
                "sig":       "***" if p < 0.01 else ("**" if p < 0.05 else ("*" if p < 0.10 else "")),
                "groups_differ": "YES" if p < 0.05 else "NO",
            })

    pd.DataFrame(records).to_csv(report_dir / "kruskal_wallis.csv", index=False)
    logger.info("  kruskal_wallis.csv saved")


def vs_aeso_pub(df, report_dir):
    """Head-to-head: XGBoost vs AESO published forecast per horizon."""
    records = []
    for h in sorted(df["horizon_h"].unique()):
        sub = df[df["horizon_h"] == h].dropna(subset=["actual", "xgb_p50", "aeso_pub"])
        y   = sub["actual"].values
        e_xgb  = np.abs(y - sub["xgb_p50"].values)
        e_aeso = np.abs(y - sub["aeso_pub"].values)
        diff   = e_aeso - e_xgb   # positive = XGBoost wins

        stat, p = scipy_stats.wilcoxon(diff, alternative="greater")
        records.append({
            "horizon_h":        h,
            "n":                len(y),
            "mae_xgb":          round(float(e_xgb.mean()),  3),
            "mae_aeso_pub":     round(float(e_aeso.mean()), 3),
            "xgb_improvement":  round(float(e_aeso.mean() - e_xgb.mean()), 3),
            "pct_hours_xgb_wins": round(float((e_xgb < e_aeso).mean() * 100), 2),
            "wx_stat":          round(float(stat), 2),
            "wx_pvalue":        round(float(p),    4),
            "sig":              "***" if p < 0.01 else ("**" if p < 0.05 else ("*" if p < 0.10 else "")),
            "xgb_beats_aeso":   "YES" if p < 0.05 else "NO",
        })

    pd.DataFrame(records).to_csv(report_dir / "vs_aeso_pub.csv", index=False)
    logger.info("  vs_aeso_pub.csv saved")


def plot_conditional_heatmap(df, report_dir):
    df2 = df.copy()
    df2["interval_ts"] = pd.to_datetime(df2["interval_ts"])
    df2["hour"]   = df2["interval_ts"].dt.hour
    df2["month"]  = df2["interval_ts"].dt.month
    df2["abs_err"] = np.abs(df2["actual"] - df2["xgb_p50"])

    import seaborn as sns
    horizons = sorted(df2["horizon_h"].unique())
    fig, axes = plt.subplots(1, len(horizons), figsize=(8 * len(horizons), 6))
    if len(horizons) == 1:
        axes = [axes]

    for ax, h in zip(axes, horizons):
        sub = df2[df2["horizon_h"] == h].dropna(subset=["abs_err"])
        pivot = sub.groupby(["month", "hour"])["abs_err"].mean().unstack()
        sns.heatmap(pivot, cmap="YlOrRd", ax=ax, linewidths=0,
                    cbar_kws={"label": "MAE (CAD/MWh)"})
        ax.set_title(f"MAE by Month × Hour — {h}h Ahead")
        ax.set_xlabel("Hour (MPT)"); ax.set_ylabel("Month")
        ax.set_yticklabels(
            ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"],
            rotation=0
        )

    plt.tight_layout()
    fig.savefig(report_dir / "conditional_mae_heatmap.png", dpi=150)
    plt.close(fig)
    logger.info("  conditional_mae_heatmap.png saved")


def plot_error_by_cushion(df, report_dir):
    feat_cols = ["supply_cushion", "wind_penetration"]
    horizons = sorted(df["horizon_h"].unique())
    fig, axes = plt.subplots(len(horizons), len(feat_cols),
                             figsize=(7 * len(feat_cols), 5 * len(horizons)))
    if len(horizons) == 1:
        axes = [axes]

    for ri, h in enumerate(horizons):
        sub = df[df["horizon_h"] == h].dropna(subset=["actual", "xgb_p50"])
        abs_err = np.abs(sub["actual"].values - sub["xgb_p50"].values)

        for ci, col in enumerate(feat_cols):
            ax = axes[ri][ci] if len(feat_cols) > 1 else axes[ri]
            if col not in sub.columns:
                ax.set_title(f"{col} — not available")
                continue
            vals = sub[col].values
            mask = ~np.isnan(vals)

            # Bin into 10 deciles
            pctiles = np.percentile(vals[mask], np.linspace(10, 100, 10))
            bin_mae = []
            bin_centers = []
            for i in range(len(pctiles)):
                lo = pctiles[i - 1] if i > 0 else vals[mask].min()
                hi = pctiles[i]
                m  = mask & (vals >= lo) & (vals <= hi)
                if m.sum() > 0:
                    bin_mae.append(np.mean(abs_err[m]))
                    bin_centers.append((lo + hi) / 2)

            r, p = scipy_stats.spearmanr(abs_err[mask], vals[mask])
            ax.plot(bin_centers, bin_mae, "o-", color="steelblue", markersize=7)
            ax.set_xlabel(col)
            ax.set_ylabel("Mean |Error| (CAD/MWh)")
            ax.set_title(f"|Error| vs {col} — {h}h\nSpearman r={r:.3f}, p={p:.4f}")
            ax.grid(alpha=0.3)

    plt.tight_layout()
    fig.savefig(report_dir / "error_by_cushion.png", dpi=150)
    plt.close(fig)
    logger.info("  error_by_cushion.png saved")


def main():
    parser = argparse.ArgumentParser(description="Phase 5: Conditional Error Analysis")
    parser.add_argument("--config", default="config/st_forecast.yaml")
    args = parser.parse_args()

    cfg         = load_config(args.config)
    db          = get_db_path(cfg, args.config)
    report_dir  = get_report_dir(args.config)
    phase1_path = get_phase1_path(args.config)

    if not phase1_path.exists():
        logger.error(f"Phase 1 predictions not found: {phase1_path}")
        return

    logger.info("Phase 5: Conditional Error Analysis")
    df = pd.read_csv(phase1_path)
    conn = sqlite3.connect(db)

    try:
        df = enrich_df(df, conn, cfg)
        logger.info(f"  Loaded {len(df):,} predictions (enriched with features)")

        error_by_hour(df, report_dir)
        error_by_regime(df, report_dir)
        error_by_season(df, report_dir)
        spearman_correlations(df, report_dir)
        kruskal_wallis_summary(df, report_dir)
        vs_aeso_pub(df, report_dir)
        plot_conditional_heatmap(df, report_dir)
        plot_error_by_cushion(df, report_dir)

        logger.info(f"Phase 5 complete. Outputs in {report_dir}")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
