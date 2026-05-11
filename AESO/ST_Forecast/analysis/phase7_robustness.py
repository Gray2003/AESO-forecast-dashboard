"""
analysis/phase7_robustness.py — Robustness Checks

Tests whether XGBoost performance holds under regime changes and data subsets.

Checks:
  1. Sub-period stability   — split OOS into pre/post 2024-01-01, compare MAE
  2. Spike-only evaluation  — MAE/RMSE restricted to hours with actual > $200
  3. Horizon degradation    — quantify accuracy loss from 1h to 2h ahead
  4. XGBoost vs AESO pub    — head-to-head on spike hours specifically
  5. Optional feature ablation — MAE without optional features (outage, load_outage)
  6. Walk-forward stability  — coefficient of variation across monthly fold MAEs

Outputs saved to reports/phase7/:
  subperiod_stability.csv    — MAE split by time period
  spike_only_eval.csv        — accuracy on hours > $200 only
  horizon_degradation.csv    — 1h vs 2h MAE gap
  spike_vs_aeso.csv          — XGBoost vs AESO on spikes
  feature_ablation.csv       — MAE with vs without optional features
  fold_stability.csv         — CV of MAE across folds
  subperiod_plot.png         — monthly MAE split before/after break
  spike_eval_plot.png        — spike-hour accuracy comparison

Usage:
    python analysis/phase7_robustness.py --config config/st_forecast.yaml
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
import scipy.stats as scipy_stats
import yaml
from loguru import logger
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).parent.parent))
from pipeline.build_features_rt import build_features_st

SPIKE_THRESHOLD  = 200.0
SUBPERIOD_BREAK  = "2024-01-01"


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def get_db_path(cfg, config_path):
    raw = cfg.get("db_path", "../data/sqlite/cache.db")
    base = Path(config_path).parent.parent
    return (base / raw).resolve()


def get_report_dir(config_path):
    base = Path(config_path).parent.parent
    d = base / "reports" / "phase7"
    d.mkdir(parents=True, exist_ok=True)
    return d


def get_phase1_path(config_path):
    return Path(config_path).parent.parent / "reports" / "phase1" / "predictions_wf.csv"


def subperiod_stability(df, report_dir):
    df2 = df.copy()
    df2["interval_ts"] = pd.to_datetime(df2["interval_ts"])
    break_ts = pd.Timestamp(SUBPERIOD_BREAK)

    records = []
    models = ["naive_rw", "ar24", "lear", "aeso_pub", "xgb_p50"]

    for h in sorted(df2["horizon_h"].unique()):
        sub = df2[df2["horizon_h"] == h].dropna(subset=["actual"])

        for label, mask in [
            ("pre_break",  sub["interval_ts"] < break_ts),
            ("post_break", sub["interval_ts"] >= break_ts),
            ("full",       pd.Series([True] * len(sub), index=sub.index)),
        ]:
            g = sub[mask]
            if len(g) < 50:
                continue
            y = g["actual"].values
            row = {"horizon_h": h, "period": label, "n": len(g),
                   "date_start": str(g["interval_ts"].min())[:10],
                   "date_end":   str(g["interval_ts"].max())[:10]}
            for m in models:
                if m in g.columns:
                    row[f"mae_{m}"] = round(float(np.mean(np.abs(y - g[m].values))), 3)
            records.append(row)

    for h in sorted(df2["horizon_h"].unique()):
        sub = df2[df2["horizon_h"] == h].dropna(subset=["actual", "xgb_p50"])
        pre  = sub[sub["interval_ts"] < break_ts]
        post = sub[sub["interval_ts"] >= break_ts]
        if len(pre) < 50 or len(post) < 50:
            continue
        ae_pre  = np.abs(pre["actual"].values  - pre["xgb_p50"].values)
        ae_post = np.abs(post["actual"].values - post["xgb_p50"].values)
        stat, p = scipy_stats.mannwhitneyu(ae_pre, ae_post, alternative="two-sided")
        records.append({
            "horizon_h": h,
            "period": "mw_test_pre_vs_post",
            "n": len(sub),
            "mw_stat": round(float(stat), 2),
            "mw_pvalue": round(float(p), 4),
            "sig": "***" if p < 0.01 else ("**" if p < 0.05 else ("*" if p < 0.10 else "")),
            "performance_changed": "YES" if p < 0.05 else "NO",
        })

    pd.DataFrame(records).to_csv(report_dir / "subperiod_stability.csv", index=False)
    logger.info("  subperiod_stability.csv saved")


def spike_only_eval(df, report_dir):
    models = ["naive_rw", "ar24", "lear", "aeso_pub", "xgb_p50", "xgb_p90"]
    records = []

    for h in sorted(df["horizon_h"].unique()):
        sub = df[df["horizon_h"] == h].dropna(subset=["actual"])
        is_spike = sub["actual"].values > SPIKE_THRESHOLD
        spike_df = sub[is_spike]

        if len(spike_df) < 10:
            logger.warning(f"  h{h}: only {len(spike_df)} spike rows — skipping spike eval")
            continue

        y = spike_df["actual"].values
        row = {
            "horizon_h":      h,
            "n_spike":        len(spike_df),
            "pct_of_oos":     round(float(is_spike.mean() * 100), 2),
            "mean_spike_price": round(float(y.mean()), 2),
        }
        for m in models:
            if m not in spike_df.columns:
                continue
            pv = spike_df[m].values
            row[f"mae_{m}"]  = round(float(np.mean(np.abs(y - pv))), 3)
            row[f"rmse_{m}"] = round(float(np.sqrt(np.mean((y - pv) ** 2))), 3)
            row[f"bias_{m}"] = round(float(np.mean(y - pv)), 3)
        records.append(row)

    pd.DataFrame(records).to_csv(report_dir / "spike_only_eval.csv", index=False)
    logger.info("  spike_only_eval.csv saved")


def horizon_degradation(df, report_dir):
    records = []
    models = ["naive_rw", "ar24", "lear", "aeso_pub", "xgb_p50"]

    for m in models:
        maes = {}
        for h in sorted(df["horizon_h"].unique()):
            sub = df[df["horizon_h"] == h].dropna(subset=["actual"])
            if m not in sub.columns:
                continue
            y  = sub["actual"].values
            pv = sub[m].values
            maes[h] = float(np.mean(np.abs(y - pv)))

        if len(maes) >= 2:
            h_list = sorted(maes.keys())
            for i in range(1, len(h_list)):
                h0, h1 = h_list[i-1], h_list[i]
                records.append({
                    "model":         m,
                    "h_from":        h0,
                    "h_to":          h1,
                    "mae_h_from":    round(maes[h0], 3),
                    "mae_h_to":      round(maes[h1], 3),
                    "abs_degradation": round(maes[h1] - maes[h0], 3),
                    "pct_degradation": round((maes[h1] - maes[h0]) / maes[h0] * 100, 2),
                })

    pd.DataFrame(records).to_csv(report_dir / "horizon_degradation.csv", index=False)
    logger.info("  horizon_degradation.csv saved")


def feature_ablation(conn, cfg, config_path, report_dir):
    """
    Re-run walk-forward without optional features.
    Compare MAE: full model vs ablated model.
    Quantifies the value of outage_count_mw and load_outage_mw.
    """
    tables = {r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'"
    ).fetchall()}
    if "features_st" not in tables:
        build_features_st(conn, cfg)

    start = cfg["training"]["start_date"]
    df = pd.read_sql(
        "SELECT * FROM features_st WHERE interval_ts >= ? ORDER BY interval_ts",
        conn, params=(start,), index_col="interval_ts", parse_dates=["interval_ts"],
    )

    optional = cfg["features"].get("optional", [])
    horizons  = cfg.get("horizons", [1, 2])
    xgb_params = {k: v for k, v in cfg.get("xgb_params", {}).items() if k != "random_state"}
    seed = cfg.get("xgb_params", {}).get("random_state", 42)
    oos_start = pd.Timestamp("2023-01-01")
    min_rows  = cfg["training"].get("min_train_rows", 2000)

    def get_feat_cols(exclude_optional=False):
        cols = []
        for g, v in cfg.get("features", {}).items():
            if isinstance(v, list):
                if exclude_optional and g == "optional":
                    continue
                cols.extend(v)
        return cols

    fold_starts = pd.date_range(oos_start, df.index.max(), freq="MS")
    records = []

    for h in horizons:
        target_col = f"price_{horizon}h_ahead" if False else f"price_{h}h_ahead"
        mae_full = []
        mae_ablated = []

        for fold_start in fold_starts:
            fold_end = fold_start + pd.DateOffset(months=1)
            train = df[df.index < fold_start]
            test  = df[(df.index >= fold_start) & (df.index < fold_end)]
            if len(train) < min_rows or len(test) == 0:
                continue

            for exclude_opt in [False, True]:
                feat_cols = get_feat_cols(exclude_optional=exclude_opt)
                avail = [c for c in feat_cols if c in train.columns]
                d_tr  = train.copy()
                d_te  = test.copy()
                for col in (optional if not exclude_opt else []):
                    if col in d_tr.columns:
                        med = d_tr[col].median()
                        med = med if pd.notna(med) else 0.0
                        d_tr[col] = d_tr[col].fillna(med)
                        d_te[col] = d_te[col].fillna(med)

                sub_tr = d_tr[avail + [target_col]].dropna()
                sub_te = d_te[avail + [target_col]].dropna()
                if len(sub_tr) < min_rows or len(sub_te) == 0:
                    continue

                m = XGBRegressor(objective="reg:quantileerror", quantile_alpha=0.5,
                                 tree_method="hist", random_state=seed, **xgb_params)
                m.fit(sub_tr[avail].values, sub_tr[target_col].values, verbose=False)
                preds = m.predict(sub_te[avail].values)
                mae   = float(np.mean(np.abs(sub_te[target_col].values - preds)))

                if exclude_opt:
                    mae_ablated.append(mae)
                else:
                    mae_full.append(mae)

        n = min(len(mae_full), len(mae_ablated))
        if n == 0:
            continue
        mae_full    = mae_full[:n]
        mae_ablated = mae_ablated[:n]
        stat, p = scipy_stats.wilcoxon(mae_ablated, mae_full, alternative="greater") if n > 1 else (np.nan, np.nan)

        records.append({
            "horizon_h":          h,
            "n_folds":            n,
            "mae_full_model":     round(float(np.mean(mae_full)),    3),
            "mae_no_optional":    round(float(np.mean(mae_ablated)), 3),
            "delta_mae":          round(float(np.mean(mae_ablated) - np.mean(mae_full)), 3),
            "pct_degradation":    round(float((np.mean(mae_ablated) - np.mean(mae_full)) / np.mean(mae_full) * 100), 2),
            "wx_stat":            round(float(stat), 2) if not np.isnan(stat) else np.nan,
            "wx_pvalue":          round(float(p),    4) if not np.isnan(p)    else np.nan,
            "optional_adds_value":"YES" if (not np.isnan(p) and p < 0.05) else "NO",
        })

    pd.DataFrame(records).to_csv(report_dir / "feature_ablation.csv", index=False)
    logger.info("  feature_ablation.csv saved")


def fold_stability(config_path, report_dir):
    """CV (std/mean) of monthly MAE across folds — low CV = stable performance."""
    fold_path = Path(config_path).parent.parent / "reports" / "phase1" / "fold_summary.csv"
    if not fold_path.exists():
        logger.warning("  fold_summary.csv not found — skipping fold stability")
        return

    folds = pd.read_csv(fold_path)
    records = []
    for h in [1, 2]:
        col = f"xgb_p50_h{h}"
        if col not in folds.columns:
            continue
        vals = folds[col].dropna().values
        if len(vals) < 3:
            continue
        cv = float(np.std(vals) / np.mean(vals)) if np.mean(vals) > 0 else np.nan
        records.append({
            "horizon_h":  h,
            "n_folds":    len(vals),
            "mean_mae":   round(float(np.mean(vals)), 3),
            "std_mae":    round(float(np.std(vals)),  3),
            "cv":         round(cv, 4) if not np.isnan(cv) else np.nan,
            "min_mae":    round(float(np.min(vals)), 3),
            "max_mae":    round(float(np.max(vals)), 3),
            "pct_positive_months": round(float((vals < np.mean(vals)).mean() * 100), 1),
            "interpretation": "Low CV = stable; high CV = regime-sensitive performance",
        })

    pd.DataFrame(records).to_csv(report_dir / "fold_stability.csv", index=False)
    logger.info("  fold_stability.csv saved")


def plot_subperiod(df, report_dir):
    df2 = df.copy()
    df2["interval_ts"] = pd.to_datetime(df2["interval_ts"])
    df2["month"]   = df2["interval_ts"].dt.to_period("M")
    df2["abs_err_xgb"] = np.abs(df2["actual"] - df2["xgb_p50"])

    horizons = sorted(df2["horizon_h"].unique())
    fig, axes = plt.subplots(len(horizons), 1, figsize=(16, 5 * len(horizons)))
    if len(horizons) == 1:
        axes = [axes]

    for ax, h in zip(axes, horizons):
        sub    = df2[df2["horizon_h"] == h].dropna(subset=["abs_err_xgb"])
        monthly = sub.groupby("month")["abs_err_xgb"].mean()
        ts      = monthly.index.to_timestamp()
        break_ts = pd.Timestamp(SUBPERIOD_BREAK)

        pre_mask  = ts < break_ts
        post_mask = ts >= break_ts
        ax.bar(ts[pre_mask],  monthly.values[pre_mask],  width=25, color="steelblue",
               alpha=0.7, label=f"Pre {SUBPERIOD_BREAK}")
        ax.bar(ts[post_mask], monthly.values[post_mask], width=25, color="darkorange",
               alpha=0.7, label=f"Post {SUBPERIOD_BREAK}")
        ax.axvline(break_ts, color="red", linestyle="--", linewidth=1.5)
        ax.set_title(f"Monthly XGBoost MAE — {h}h Ahead")
        ax.set_ylabel("MAE (CAD/MWh)"); ax.legend(fontsize=8); ax.grid(alpha=0.3)

    plt.tight_layout()
    fig.savefig(report_dir / "subperiod_plot.png", dpi=150)
    plt.close(fig)
    logger.info("  subperiod_plot.png saved")


def plot_spike_eval(spike_path, report_dir):
    if not spike_path.exists():
        return
    df = pd.read_csv(spike_path)
    models = ["naive_rw", "ar24", "lear", "aeso_pub", "xgb_p50"]
    horizons = sorted(df["horizon_h"].unique())

    fig, axes = plt.subplots(1, len(horizons), figsize=(7 * len(horizons), 5))
    if len(horizons) == 1:
        axes = [axes]

    for ax, h in zip(axes, horizons):
        row = df[df["horizon_h"] == h].iloc[0] if len(df[df["horizon_h"] == h]) else None
        if row is None:
            continue
        mae_vals  = [row.get(f"mae_{m}", np.nan) for m in models]
        labels    = ["Naive RW", "AR(24)", "LEAR", "AESO Pub", "XGBoost"]
        colors    = ["#e74c3c" if m == "xgb_p50" else "#3498db" for m in models]
        valid     = [(l, v, c) for l, v, c in zip(labels, mae_vals, colors) if not np.isnan(v)]
        if valid:
            lbls, vals, cols = zip(*valid)
            ax.barh(lbls, vals, color=cols, alpha=0.85)
            ax.set_title(f"Spike-Hour MAE (actual>$200) — {h}h Ahead\n(n={int(row.get('n_spike', 0))})")
            ax.set_xlabel("MAE (CAD/MWh)")

    plt.tight_layout()
    fig.savefig(report_dir / "spike_eval_plot.png", dpi=150)
    plt.close(fig)
    logger.info("  spike_eval_plot.png saved")


def main():
    parser = argparse.ArgumentParser(description="Phase 7: Robustness Checks")
    parser.add_argument("--config", default="config/st_forecast.yaml")
    args = parser.parse_args()

    cfg         = load_config(args.config)
    db          = get_db_path(cfg, args.config)
    report_dir  = get_report_dir(args.config)
    phase1_path = get_phase1_path(args.config)

    if not phase1_path.exists():
        logger.error(f"Phase 1 predictions not found: {phase1_path}")
        return

    logger.info("Phase 7: Robustness Checks")
    df   = pd.read_csv(phase1_path)
    conn = sqlite3.connect(db)

    try:
        subperiod_stability(df, report_dir)
        spike_only_eval(df, report_dir)
        horizon_degradation(df, report_dir)
        feature_ablation(conn, cfg, args.config, report_dir)
        fold_stability(args.config, report_dir)
        plot_subperiod(df, report_dir)
        plot_spike_eval(report_dir / "spike_only_eval.csv", report_dir)

        logger.info(f"Phase 7 complete. Outputs in {report_dir}")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
