"""
analysis/phase2_point_accuracy.py — Point Forecast Accuracy & Statistical Tests

Reads predictions_wf.csv from Phase 1.

All statistical tests (DM, HLN, Wilcoxon, MCS) operate on FOLD-LEVEL MAEs
(one observation per monthly fold), not on individual hourly predictions.
This is required because:
  1. Hourly forecast errors are serially correlated (Ljung-Box significant
     at lags 1,4,8,24 — confirmed in Phase 4). Wilcoxon assumes independence.
  2. DM test normality breaks down under fat-tailed error distributions
     (AESO kurtosis ~12). Fold-level MAEs are approximately normal by CLT.
  3. NW bandwidth of h-1 is inadequate for autocorrelated loss differentials.
     Andrews (1991) automatic selection applied to fold-level series.

Parametric:     Diebold-Mariano (DM), Harvey-Leybourne-Newbold (HLN)
Non-parametric: Wilcoxon signed-rank on fold MAE pairs
Model set:      Model Confidence Set via sequential Wilcoxon elimination

Outputs saved to reports/phase2/:
  accuracy_metrics.csv    — MAE, RMSE, MdAPE, rMAE per model × horizon
                            (full OOS, for reporting — not used in tests)
  fold_mae_table.csv      — per-fold MAE for every model × horizon
                            (the actual input to all statistical tests)
  dm_hln_tests.csv        — DM + HLN on fold MAEs, Andrews NW bandwidth
  wilcoxon_tests.csv      — Wilcoxon signed-rank on fold MAE pairs
  mcs_result.txt          — Model Confidence Set
  accuracy_plot.png       — horizontal bar chart (MAE by model)
  monthly_mae.png         — monthly MAE over time

Usage:
    python analysis/phase2_point_accuracy.py --config config/st_forecast.yaml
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

MODELS = ["naive_rw", "hourly_mean", "ar3", "ar24", "lear", "aeso_pub", "xgb_p50"]
LABELS = {
    "naive_rw":    "Naive RW",
    "hourly_mean": "Hourly Mean",
    "ar3":         "AR(3)",
    "ar24":        "AR(24)",
    "lear":        "LEAR",
    "aeso_pub":    "AESO Published",
    "xgb_p50":     "XGBoost P50",
}


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def get_report_dir(config_path):
    base = Path(config_path).parent.parent
    d = base / "reports" / "phase2"
    d.mkdir(parents=True, exist_ok=True)
    return d


def get_phase1_path(config_path):
    return Path(config_path).parent.parent / "reports" / "phase1" / "predictions_wf.csv"


def build_fold_mae_table(df, report_dir):
    """
    Aggregate hourly predictions to one MAE per (fold, horizon, model).
    This is the primary input to all statistical tests.

    Monthly fold MAEs are approximately independent — serial correlation in
    hourly errors averages out at the monthly level, satisfying the
    independence assumption of Wilcoxon and the asymptotic theory of DM.
    """
    records = []
    for h in sorted(df["horizon_h"].unique()):
        sub = df[df["horizon_h"] == h].dropna(subset=["actual"])
        for fold in sorted(sub["fold"].unique()):
            fold_df = sub[sub["fold"] == fold]
            y = fold_df["actual"].values
            row = {"fold": fold, "horizon_h": h, "n_hours": len(fold_df)}
            for model in MODELS:
                if model not in fold_df.columns:
                    continue
                pv = fold_df[model].values
                mask = ~np.isnan(pv)
                if mask.sum() < 5:
                    continue
                row[f"mae_{model}"] = float(np.mean(np.abs(y[mask] - pv[mask])))
            records.append(row)

    fold_mae = pd.DataFrame(records)
    fold_mae.to_csv(report_dir / "fold_mae_table.csv", index=False)
    logger.info(f"  fold_mae_table.csv saved: {len(fold_mae)} fold×horizon rows")
    return fold_mae


def accuracy_metrics(df, report_dir):
    """Full OOS aggregate metrics — for reporting only, not statistical tests."""
    records = []
    for h in sorted(df["horizon_h"].unique()):
        sub = df[df["horizon_h"] == h].dropna(subset=["actual"])
        y = sub["actual"].values
        naive_mae = np.mean(np.abs(y - sub["naive_rw"].values)) if "naive_rw" in sub.columns else 1.0

        for model in MODELS:
            if model not in sub.columns:
                continue
            pv = sub[model].values
            mask = ~np.isnan(pv)
            if mask.sum() < 10:
                continue
            yv, pv = y[mask], pv[mask]

            mae   = np.mean(np.abs(yv - pv))
            rmse  = np.sqrt(np.mean((yv - pv) ** 2))
            nz    = yv > 1
            mdape = np.median(np.abs((yv[nz] - pv[nz]) / yv[nz])) * 100 if nz.sum() else np.nan
            rmae  = mae / naive_mae if naive_mae > 0 else np.nan

            records.append({
                "horizon_h":  h,
                "model":      model,
                "n_hours":    int(mask.sum()),
                "mae":        round(mae, 3),
                "rmse":       round(rmse, 3),
                "mdape_pct":  round(float(mdape), 3) if not np.isnan(mdape) else np.nan,
                "rmae":       round(float(rmae), 4) if not np.isnan(rmae) else np.nan,
            })

    result = pd.DataFrame(records)
    result.to_csv(report_dir / "accuracy_metrics.csv", index=False)
    logger.info(f"  accuracy_metrics.csv saved ({len(result)} rows)")
    return result


def _andrews_bandwidth(d):
    """
    Andrews (1991) automatic bandwidth selection for Newey-West HAC estimator.
    Uses AR(1) plug-in formula:
        m* = 1.1447 * (alpha_hat * T)^(1/3)
    where alpha_hat = 2*rho/(1-rho)^2 from an AR(1) fit to d.

    For T=37 folds, this typically gives bandwidth 2-5, which is appropriate.
    For T~27000 hours, this would give ~30, which is why hourly-level DM was wrong.
    """
    T = len(d)
    if T < 4:
        return 1

    # Fit AR(1) to loss differential
    d_c = d - d.mean()
    if np.std(d_c) == 0:
        return 1
    rho = float(np.corrcoef(d_c[:-1], d_c[1:])[0, 1])
    rho = np.clip(rho, -0.999, 0.999)

    alpha_hat = 2 * rho / (1 - rho) ** 2
    bw = 1.1447 * (abs(alpha_hat) * T) ** (1 / 3)
    return max(1, min(int(np.ceil(bw)), T // 4))


def _nw_variance(d, bandwidth):
    """
    Newey-West HAC variance of mean(d) with given bandwidth.
    V = (1/T) * [gamma_0 + 2 * sum_{k=1}^{m} w_k * gamma_k]
    Bartlett kernel: w_k = 1 - k/(m+1)
    """
    T = len(d)
    d_c = d - d.mean()
    gamma0 = float(np.dot(d_c, d_c) / T)
    nw = gamma0
    for k in range(1, bandwidth + 1):
        w = 1 - k / (bandwidth + 1)
        gamma_k = float(np.dot(d_c[k:], d_c[:-k]) / T)
        nw += 2 * w * gamma_k
    return max(nw / T, 1e-12)


def _dm_hln_folds(mae_xgb, mae_bench):
    """
    Diebold-Mariano (1995) + Harvey-Leybourne-Newbold (1997) tests.

    Input: fold-level MAE arrays (one value per monthly fold).
    Tests H0: equal predictive accuracy.
    Positive DM → benchmark has higher MAE → XGBoost wins.

    Variance estimated with Andrews (1991) automatic NW bandwidth.
    DM uses normal distribution (valid for fold-level by CLT).
    HLN uses t(T-1) for small-sample correction (T=37 folds is small).
    """
    d = mae_bench - mae_xgb   # positive = XGBoost wins this fold
    T = len(d)
    if T < 4:
        return np.nan, np.nan, np.nan, np.nan

    d_bar = d.mean()
    bw    = _andrews_bandwidth(d)
    var_d = _nw_variance(d, bw)

    DM   = d_bar / np.sqrt(var_d)
    p_dm = float(2 * (1 - scipy_stats.norm.cdf(abs(DM))))

    # HLN small-sample correction: rescales DM, uses t(T-1)
    hln_corr = np.sqrt((T + 1 - 2 * 1 + 1 * (1 - 1) / T) / T)
    HLN  = DM * hln_corr
    p_hln = float(2 * (1 - scipy_stats.t.cdf(abs(HLN), df=T - 1)))

    return float(DM), p_dm, float(HLN), p_hln, int(bw), int(T)


def dm_hln_tests(fold_mae, report_dir):
    """
    Run DM + HLN on fold-level MAEs.
    fold_mae: DataFrame with columns fold, horizon_h, mae_<model>
    """
    records = []

    def sig(p):
        if np.isnan(p):
            return ""
        return "***" if p < 0.01 else ("**" if p < 0.05 else ("*" if p < 0.10 else ""))

    for h in sorted(fold_mae["horizon_h"].unique()):
        sub = fold_mae[fold_mae["horizon_h"] == h].dropna(subset=["mae_xgb_p50"])
        mae_xgb = sub["mae_xgb_p50"].values

        for model in [m for m in MODELS if m != "xgb_p50"]:
            col = f"mae_{model}"
            if col not in sub.columns:
                continue
            sub_m = sub.dropna(subset=[col])
            if len(sub_m) < 4:
                continue

            # Align on same folds
            common = sub.dropna(subset=[col, "mae_xgb_p50"])
            mae_b   = common[col].values
            mae_xgb_m = common["mae_xgb_p50"].values

            result = _dm_hln_folds(mae_xgb_m, mae_b)
            DM, p_dm, HLN, p_hln, bw, T = result

            records.append({
                "horizon_h":   h,
                "benchmark":   model,
                "n_folds":     T,
                "nw_bandwidth": bw,
                "dm_stat":     round(DM,    4) if not np.isnan(DM)    else np.nan,
                "dm_pvalue":   round(p_dm,  4) if not np.isnan(p_dm)  else np.nan,
                "dm_sig":      sig(p_dm),
                "hln_stat":    round(HLN,   4) if not np.isnan(HLN)   else np.nan,
                "hln_pvalue":  round(p_hln, 4) if not np.isnan(p_hln) else np.nan,
                "hln_sig":     sig(p_hln),
                "xgb_wins":    "YES" if (not np.isnan(p_hln) and DM > 0 and p_hln < 0.05) else "NO",
                "note": (
                    f"Fold-level MAEs (T={T}). "
                    f"Andrews NW bandwidth={bw}. "
                    "HLN t-distribution used for small T."
                ),
            })

    pd.DataFrame(records).to_csv(report_dir / "dm_hln_tests.csv", index=False)
    logger.info("  dm_hln_tests.csv saved")


def wilcoxon_tests(fold_mae, report_dir):
    """
    Wilcoxon signed-rank test on fold-level MAE differences.
    H0: XGBoost and benchmark have the same median fold MAE.
    H1: benchmark MAE > XGBoost MAE (one-sided, XGBoost wins).

    Operating on fold MAEs (T≈37) satisfies independence assumption.
    Serial correlation in hourly errors averages out at monthly level.
    """
    records = []

    for h in sorted(fold_mae["horizon_h"].unique()):
        sub = fold_mae[fold_mae["horizon_h"] == h].dropna(subset=["mae_xgb_p50"])

        for model in [m for m in MODELS if m != "xgb_p50"]:
            col = f"mae_{model}"
            if col not in sub.columns:
                continue
            common = sub.dropna(subset=[col, "mae_xgb_p50"])
            if len(common) < 4:
                continue

            diff = common[col].values - common["mae_xgb_p50"].values  # positive = XGBoost wins

            try:
                stat, p = scipy_stats.wilcoxon(diff, alternative="greater")
                records.append({
                    "horizon_h":  h,
                    "benchmark":  model,
                    "n_folds":    len(common),
                    "median_diff_mae": round(float(np.median(diff)), 3),
                    "wx_stat":    round(float(stat), 2),
                    "wx_pvalue":  round(float(p),    4),
                    "wx_sig":     "***" if p < 0.01 else ("**" if p < 0.05 else ("*" if p < 0.10 else "")),
                    "xgb_wins":   "YES" if p < 0.05 else "NO",
                    "note":       "Fold-level MAEs — independence assumption satisfied",
                })
            except Exception as e:
                logger.warning(f"    Wilcoxon {model} h{h}: {e}")

    pd.DataFrame(records).to_csv(report_dir / "wilcoxon_tests.csv", index=False)
    logger.info("  wilcoxon_tests.csv saved")


def simplified_mcs(fold_mae, report_dir, alpha=0.10):
    """
    Model Confidence Set via sequential Wilcoxon elimination on fold MAEs.
    At each step: eliminate the model with the highest median fold MAE if
    it is significantly worse than the current best (p < alpha).
    """
    lines = [
        "=" * 70,
        f"MODEL CONFIDENCE SET (alpha={alpha})",
        "=" * 70,
        "Method:  Sequential Wilcoxon elimination on fold-level MAEs",
        "Input:   Monthly fold MAEs — independence assumption satisfied",
        "",
    ]

    for h in sorted(fold_mae["horizon_h"].unique()):
        sub = fold_mae[fold_mae["horizon_h"] == h]
        remaining = [m for m in MODELS if f"mae_{m}" in sub.columns]
        n_folds   = len(sub)
        lines.append(f"Horizon {h}h ahead  (n_folds={n_folds}):")

        iteration = 0
        while len(remaining) > 1:
            iteration += 1
            median_maes = {}
            for m in remaining:
                col = f"mae_{m}"
                vals = sub[col].dropna().values
                if len(vals) > 0:
                    median_maes[m] = np.median(vals)

            if not median_maes:
                break

            worst = max(median_maes, key=median_maes.get)
            best  = min(median_maes, key=median_maes.get)

            common = sub.dropna(subset=[f"mae_{worst}", f"mae_{best}"])
            diff   = common[f"mae_{worst}"].values - common[f"mae_{best}"].values

            try:
                _, p = scipy_stats.wilcoxon(diff, alternative="greater")
            except Exception:
                p = 1.0

            if p < alpha:
                lines.append(
                    f"  Iter {iteration}: ELIMINATE {worst:<14}  "
                    f"median_MAE={median_maes[worst]:.2f}  p={p:.4f}"
                )
                remaining.remove(worst)
            else:
                lines.append(
                    f"  Iter {iteration}: STOP — cannot eliminate {worst}  "
                    f"p={p:.4f} >= {alpha}"
                )
                break

        lines.append(f"  MCS ({int(alpha*100)}%): {remaining}")
        lines.append("")

    (report_dir / "mcs_result.txt").write_text("\n".join(lines), encoding="utf-8")
    logger.info("  mcs_result.txt saved")


def plot_accuracy(metrics_df, report_dir):
    horizons = sorted(metrics_df["horizon_h"].unique())
    fig, axes = plt.subplots(1, len(horizons), figsize=(7 * len(horizons), 5))
    if len(horizons) == 1:
        axes = [axes]

    for ax, h in zip(axes, horizons):
        sub = metrics_df[metrics_df["horizon_h"] == h].sort_values("mae")
        colors = ["#e74c3c" if m == "xgb_p50" else "#3498db" for m in sub["model"]]
        bars = ax.barh(
            sub["model"].map(lambda x: LABELS.get(x, x)),
            sub["mae"], color=colors, alpha=0.85
        )
        for bar, (_, row) in zip(bars, sub.iterrows()):
            ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height() / 2,
                    f"{row['mae']:.1f}", va="center", fontsize=8)
        ax.set_xlabel("MAE (CAD/MWh)")
        ax.set_title(f"Point Forecast MAE — {h}h Ahead\n(red = XGBoost)")

    plt.tight_layout()
    fig.savefig(report_dir / "accuracy_plot.png", dpi=150)
    plt.close(fig)
    logger.info("  accuracy_plot.png saved")


def plot_monthly_mae(df, report_dir):
    df2 = df.copy()
    df2["interval_ts"] = pd.to_datetime(df2["interval_ts"])
    df2["month"] = df2["interval_ts"].dt.to_period("M")

    horizons = sorted(df["horizon_h"].unique())
    fig, axes = plt.subplots(len(horizons), 1, figsize=(16, 5 * len(horizons)))
    if len(horizons) == 1:
        axes = [axes]

    plot_models = ["naive_rw", "ar24", "lear", "aeso_pub", "xgb_p50"]
    for ax, h in zip(axes, horizons):
        sub = df2[df2["horizon_h"] == h]
        for model in plot_models:
            if model not in sub.columns:
                continue
            monthly = sub.groupby("month").apply(
                lambda g: np.mean(np.abs(g["actual"] - g[model]))
            )
            lw = 2.5 if model == "xgb_p50" else 1.2
            ls = "-"  if model == "xgb_p50" else "--"
            ax.plot(monthly.index.to_timestamp(), monthly.values,
                    label=LABELS.get(model, model), linewidth=lw, linestyle=ls)
        ax.set_title(f"Monthly MAE — {h}h Ahead")
        ax.set_ylabel("MAE (CAD/MWh)")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)

    plt.tight_layout()
    fig.savefig(report_dir / "monthly_mae.png", dpi=150)
    plt.close(fig)
    logger.info("  monthly_mae.png saved")


def plot_fold_mae_boxplot(fold_mae, report_dir):
    """Boxplot of fold MAE distribution per model — shows variability across folds."""
    horizons = sorted(fold_mae["horizon_h"].unique())
    fig, axes = plt.subplots(1, len(horizons), figsize=(10 * len(horizons), 5))
    if len(horizons) == 1:
        axes = [axes]

    plot_models = ["naive_rw", "ar24", "lear", "aeso_pub", "xgb_p50"]
    for ax, h in zip(axes, horizons):
        sub  = fold_mae[fold_mae["horizon_h"] == h]
        data = [sub[f"mae_{m}"].dropna().values for m in plot_models if f"mae_{m}" in sub.columns]
        lbls = [LABELS.get(m, m) for m in plot_models if f"mae_{m}" in sub.columns]
        bp = ax.boxplot(data, labels=lbls, patch_artist=True, medianprops={"color": "red"})
        for i, (patch, m) in enumerate(zip(bp["boxes"], plot_models)):
            patch.set_facecolor("#e74c3c" if m == "xgb_p50" else "#3498db")
            patch.set_alpha(0.7)
        ax.set_title(f"Fold MAE Distribution — {h}h Ahead\n(each box = {len(sub)} monthly folds)")
        ax.set_ylabel("MAE (CAD/MWh)")
        ax.tick_params(axis="x", rotation=20)

    plt.tight_layout()
    fig.savefig(report_dir / "fold_mae_boxplot.png", dpi=150)
    plt.close(fig)
    logger.info("  fold_mae_boxplot.png saved")


def main():
    parser = argparse.ArgumentParser(description="Phase 2: Point Forecast Accuracy")
    parser.add_argument("--config", default="config/st_forecast.yaml")
    args = parser.parse_args()

    report_dir  = get_report_dir(args.config)
    phase1_path = get_phase1_path(args.config)

    if not phase1_path.exists():
        logger.error(f"Phase 1 predictions not found: {phase1_path}")
        logger.error("Run phase1_walk_forward.py first.")
        return

    logger.info("Phase 2: Point Forecast Accuracy")
    logger.info("  Statistical tests use FOLD-LEVEL MAEs (not hourly predictions)")
    logger.info("  Reason: hourly errors are serially correlated (Ljung-Box significant)")
    logger.info("  Andrews (1991) automatic NW bandwidth applied to DM/HLN")

    df = pd.read_csv(phase1_path)
    logger.info(f"  Loaded {len(df):,} hourly predictions")

    fold_mae = build_fold_mae_table(df, report_dir)
    n_folds  = fold_mae["fold"].nunique()
    logger.info(f"  Aggregated to {n_folds} monthly folds for statistical tests")

    metrics = accuracy_metrics(df, report_dir)
    dm_hln_tests(fold_mae, report_dir)
    wilcoxon_tests(fold_mae, report_dir)
    simplified_mcs(fold_mae, report_dir)
    plot_accuracy(metrics, report_dir)
    plot_monthly_mae(df, report_dir)
    plot_fold_mae_boxplot(fold_mae, report_dir)

    logger.info(f"Phase 2 complete. Outputs in {report_dir}")


if __name__ == "__main__":
    main()
