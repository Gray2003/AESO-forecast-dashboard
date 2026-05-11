"""
analysis/phase6_feature_attribution.py — Feature Attribution

Establishes which features drive XGBoost predictions and by how much.
Uses four complementary methods to cross-validate importance rankings.

Methods:
  1. SHAP (TreeExplainer)        — marginal contribution per feature per sample
  2. XGBoost native importance   — gain, weight, cover
  3. Permutation importance      — model-agnostic: MAE increase when feature shuffled
  4. Spearman rank correlation   — feature vs actual price (non-parametric)
  5. Granger causality           — does feature lag Granger-cause price? (parametric)

Outputs saved to reports/phase6/:
  shap_summary.csv              — mean |SHAP| per feature × horizon
  shap_spike_vs_base.csv        — mean |SHAP| in spike hours vs base hours
  xgb_native_importance.csv     — gain/weight/cover from trained models
  permutation_importance.csv    — MAE delta when feature permuted
  spearman_feature_price.csv    — Spearman r: feature vs pool_price
  granger_causality.csv         — Granger-F and p-value per feature
  shap_beeswarm.png             — SHAP summary plot (beeswarm) per horizon
  shap_interaction.png          — top interaction pairs
  permutation_bar.png           — permutation importance bar chart
  feature_rank_comparison.png   — rank correlation across methods

Usage:
    python analysis/phase6_feature_attribution.py --config config/st_forecast.yaml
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
from sklearn.linear_model import ElasticNetCV
from statsmodels.tsa.stattools import grangercausalitytests

try:
    import shap
    _SHAP_OK = True
except ImportError:
    _SHAP_OK = False
    logger.warning("shap not installed — pip install shap. SHAP steps will be skipped.")

from xgboost import XGBRegressor

warnings.filterwarnings("ignore")


import json


def _patch_booster_base_score(booster):
    """
    XGBoost 3.x serialises base_score as '[4.957E1]' (bracket-wrapped).
    Strip brackets so float() can parse it, then rewrite the config for SHAP 0.49.
    """
    cfg = json.loads(booster.save_config())
    lmp = cfg.get("learner", {}).get("learner_model_param", {})
    if "base_score" in lmp:
        lmp["base_score"] = str(float(str(lmp["base_score"]).strip("[]")))
    booster.load_config(json.dumps(cfg))
    return booster

sys.path.insert(0, str(Path(__file__).parent.parent))
from pipeline.build_features_rt import build_features_st


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def get_db_path(cfg, config_path):
    raw = cfg.get("db_path", "../data/sqlite/cache.db")
    base = Path(config_path).parent.parent
    return (base / raw).resolve()


def get_model_dir(cfg, config_path):
    raw = cfg.get("model_dir", "models/saved")
    return (Path(config_path).parent / raw).resolve()


def get_report_dir(config_path):
    base = Path(config_path).parent.parent
    d = base / "reports" / "phase6"
    d.mkdir(parents=True, exist_ok=True)
    return d


def get_feature_cols(cfg):
    cols = []
    for group in cfg.get("features", {}).values():
        if isinstance(group, list):
            cols.extend(group)
    return list(dict.fromkeys(cols))  # deduplicate, preserve order


def load_full_train(conn, cfg):
    start = cfg["training"]["start_date"]
    tables = {r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'"
    ).fetchall()}
    if "features_st" not in tables:
        build_features_st(conn, cfg)

    df = pd.read_sql(
        "SELECT * FROM features_st WHERE interval_ts >= ? ORDER BY interval_ts",
        conn, params=(start,),
        index_col="interval_ts", parse_dates=["interval_ts"],
    )
    return df


def train_single_model(df, cfg, horizon, quantile=0.5):
    """Train one XGBRegressor on the full dataset for attribution analysis."""
    target_col   = f"price_{horizon}h_ahead"
    feature_cols = get_feature_cols(cfg)
    optional     = cfg["features"].get("optional", [])

    d = df.copy()
    for col in optional:
        if col in d.columns:
            med = d[col].median()
            d[col] = d[col].fillna(med if pd.notna(med) else 0.0)
        else:
            d[col] = 0.0

    available = [c for c in feature_cols if c in d.columns]
    sub = d[available + [target_col]].dropna()

    xgb_params = {k: v for k, v in cfg.get("xgb_params", {}).items()
                  if k != "random_state"}
    seed = cfg.get("xgb_params", {}).get("random_state", 42)

    model = XGBRegressor(
        objective="reg:quantileerror",
        quantile_alpha=quantile,
        tree_method="hist",
        random_state=seed,
        **xgb_params,
    )
    model.fit(sub[available].values, sub[target_col].values, verbose=False)
    return model, available, sub


def shap_analysis(conn, cfg, config_path, report_dir):
    if not _SHAP_OK:
        logger.warning("SHAP skipped — not installed")
        return

    df    = load_full_train(conn, cfg)
    horizons = cfg.get("horizons", [1, 2])
    spike_threshold = 200.0

    summary_records = []
    spike_records   = []

    for horizon in horizons:
        logger.info(f"  SHAP: horizon {horizon}h ...")
        model, feat_cols, sub = train_single_model(df, cfg, horizon)
        X = sub[feat_cols].values

        booster     = _patch_booster_base_score(model.get_booster())
        explainer   = shap.TreeExplainer(booster)
        shap_values = explainer.shap_values(X)

        mean_shap = np.mean(np.abs(shap_values), axis=0)
        for i, col in enumerate(feat_cols):
            summary_records.append({
                "horizon_h":   horizon,
                "feature":     col,
                "mean_abs_shap": round(float(mean_shap[i]), 4),
                "rank":         int(np.argsort(-mean_shap)[i]) + 1,
            })

        # Spike vs base SHAP
        is_spike = sub[f"price_{horizon}h_ahead"].values > spike_threshold
        for i, col in enumerate(feat_cols):
            base_shap  = float(np.mean(np.abs(shap_values[~is_spike, i])))
            spike_shap = float(np.mean(np.abs(shap_values[is_spike,  i])))
            spike_records.append({
                "horizon_h":       horizon,
                "feature":         col,
                "mean_abs_base":   round(base_shap,  4),
                "mean_abs_spike":  round(spike_shap, 4),
                "spike_base_ratio": round(spike_shap / base_shap, 3) if base_shap > 0 else np.nan,
            })

        # Beeswarm plot
        try:
            shap_df = pd.DataFrame(shap_values, columns=feat_cols)
            mean_abs = shap_df.abs().mean().sort_values(ascending=False)
            top_n = min(15, len(feat_cols))
            top_feats = mean_abs.head(top_n).index.tolist()

            shap.summary_plot(
                shap_values[:, [feat_cols.index(f) for f in top_feats]],
                X[:, [feat_cols.index(f) for f in top_feats]],
                feature_names=top_feats,
                plot_type="violin",
                show=False,
            )
            plt.title(f"SHAP Summary — {horizon}h Ahead")
            plt.tight_layout()
            plt.savefig(report_dir / f"shap_beeswarm_h{horizon}.png", dpi=150)
            plt.close()
            logger.info(f"  shap_beeswarm_h{horizon}.png saved")
        except Exception as e:
            logger.warning(f"  SHAP beeswarm h{horizon}: {e}")

    pd.DataFrame(summary_records).to_csv(report_dir / "shap_summary.csv", index=False)
    pd.DataFrame(spike_records).to_csv(report_dir / "shap_spike_vs_base.csv", index=False)
    logger.info("  shap_summary.csv, shap_spike_vs_base.csv saved")


def xgb_native_importance(conn, cfg, config_path, report_dir):
    df       = load_full_train(conn, cfg)
    horizons = cfg.get("horizons", [1, 2])
    records  = []

    for horizon in horizons:
        model, feat_cols, _ = train_single_model(df, cfg, horizon)
        booster  = model.get_booster()

        for imp_type in ["gain", "weight", "cover"]:
            scores = booster.get_score(importance_type=imp_type)
            total  = sum(scores.values()) if scores else 1.0
            for feat_key, score in scores.items():
                # Map f0, f1... to actual column names
                idx = int(feat_key[1:]) if feat_key.startswith("f") else -1
                col = feat_cols[idx] if 0 <= idx < len(feat_cols) else feat_key
                records.append({
                    "horizon_h":    horizon,
                    "feature":      col,
                    "importance_type": imp_type,
                    "score":        round(float(score), 4),
                    "pct":          round(float(score / total * 100), 3),
                })

    pd.DataFrame(records).to_csv(report_dir / "xgb_native_importance.csv", index=False)
    logger.info("  xgb_native_importance.csv saved")


def permutation_importance(conn, cfg, config_path, report_dir, n_repeats=5):
    """
    Shuffle each feature column, measure MAE increase.
    Larger increase = feature more important.
    """
    df       = load_full_train(conn, cfg)
    horizons = cfg.get("horizons", [1, 2])
    records  = []

    for horizon in horizons:
        logger.info(f"  Permutation: horizon {horizon}h ...")
        target_col   = f"price_{horizon}h_ahead"
        model, feat_cols, sub = train_single_model(df, cfg, horizon)
        X_base = sub[feat_cols].values
        y      = sub[target_col].values

        base_mae = float(np.mean(np.abs(y - model.predict(X_base))))

        for i, col in enumerate(feat_cols):
            delta_maes = []
            for _ in range(n_repeats):
                X_perm = X_base.copy()
                np.random.shuffle(X_perm[:, i])
                perm_mae = float(np.mean(np.abs(y - model.predict(X_perm))))
                delta_maes.append(perm_mae - base_mae)

            mean_delta = float(np.mean(delta_maes))
            std_delta  = float(np.std(delta_maes))
            records.append({
                "horizon_h":    horizon,
                "feature":      col,
                "base_mae":     round(base_mae, 4),
                "mean_delta_mae": round(mean_delta, 4),
                "std_delta_mae":  round(std_delta,  4),
                "pct_increase":   round(mean_delta / base_mae * 100, 3) if base_mae > 0 else np.nan,
            })

    perm_df = pd.DataFrame(records)
    perm_df.to_csv(report_dir / "permutation_importance.csv", index=False)
    logger.info("  permutation_importance.csv saved")
    return perm_df


def spearman_feature_price(conn, cfg, config_path, report_dir):
    """Spearman rank correlation between each feature and pool_price."""
    df       = load_full_train(conn, cfg)
    feat_cols = get_feature_cols(cfg)
    available = [c for c in feat_cols if c in df.columns]
    records  = []

    price = df["pool_price"].dropna()
    for col in available:
        vals = df[col].dropna()
        common = price.index.intersection(vals.index)
        if len(common) < 50:
            continue
        r, p = scipy_stats.spearmanr(price[common], vals[common])
        records.append({
            "feature":    col,
            "spearman_r": round(float(r), 4),
            "p_value":    round(float(p), 4),
            "sig":        "***" if p < 0.01 else ("**" if p < 0.05 else ("*" if p < 0.10 else "")),
            "direction":  "pos" if r > 0 else "neg",
            "n":          len(common),
        })

    pd.DataFrame(records).sort_values("spearman_r", key=abs, ascending=False).to_csv(
        report_dir / "spearman_feature_price.csv", index=False
    )
    logger.info("  spearman_feature_price.csv saved")


def granger_causality(conn, cfg, config_path, report_dir, max_lag=4):
    """
    Pairwise Granger causality: does feature X Granger-cause pool_price?
    Tests lags 1..max_lag. Reports the most significant lag.
    """
    df        = load_full_train(conn, cfg)
    feat_cols = [c for c in get_feature_cols(cfg)
                 if c in df.columns and not c.startswith("pool_price_lag")]
    records   = []

    price = df["pool_price"].dropna()

    for col in feat_cols:
        feat = df[col].dropna()
        common = price.index.intersection(feat.index)
        if len(common) < 200:
            continue
        data = pd.DataFrame({"price": price[common], col: feat[common]}).dropna()
        if len(data) < 100:
            continue
        try:
            res = grangercausalitytests(data[["price", col]], maxlag=max_lag, verbose=False)
            # Pick lag with minimum p-value
            best_lag = min(res, key=lambda k: res[k][0]["ssr_ftest"][1])
            F   = float(res[best_lag][0]["ssr_ftest"][0])
            p   = float(res[best_lag][0]["ssr_ftest"][1])
            records.append({
                "feature":        col,
                "best_lag":       best_lag,
                "F_stat":         round(F, 4),
                "p_value":        round(p, 4),
                "sig":            "***" if p < 0.01 else ("**" if p < 0.05 else ("*" if p < 0.10 else "")),
                "granger_causes": "YES" if p < 0.05 else "NO",
                "n":              len(data),
            })
        except Exception as e:
            logger.warning(f"  Granger {col}: {e}")

    pd.DataFrame(records).sort_values("p_value").to_csv(
        report_dir / "granger_causality.csv", index=False
    )
    logger.info("  granger_causality.csv saved")


def plot_permutation_bar(perm_df, report_dir):
    horizons = sorted(perm_df["horizon_h"].unique())
    fig, axes = plt.subplots(1, len(horizons), figsize=(8 * len(horizons), 7))
    if len(horizons) == 1:
        axes = [axes]

    for ax, h in zip(axes, horizons):
        sub = perm_df[perm_df["horizon_h"] == h].sort_values("mean_delta_mae", ascending=True)
        colors = ["#e74c3c" if v > 0 else "#3498db" for v in sub["mean_delta_mae"]]
        ax.barh(sub["feature"], sub["mean_delta_mae"], color=colors, alpha=0.85)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_xlabel("MAE Increase (CAD/MWh) when permuted")
        ax.set_title(f"Permutation Importance — {h}h Ahead\n(larger = more important)")

    plt.tight_layout()
    fig.savefig(report_dir / "permutation_bar.png", dpi=150)
    plt.close(fig)
    logger.info("  permutation_bar.png saved")


def plot_rank_comparison(report_dir):
    """Compare feature ranks across SHAP, permutation, XGBoost gain."""
    shap_path = report_dir / "shap_summary.csv"
    perm_path = report_dir / "permutation_importance.csv"
    gain_path = report_dir / "xgb_native_importance.csv"

    if not (shap_path.exists() and perm_path.exists() and gain_path.exists()):
        logger.warning("  Rank comparison skipped — missing source CSVs")
        return

    horizons_done = set()
    shap_df = pd.read_csv(shap_path)
    perm_df = pd.read_csv(perm_path)
    gain_df = pd.read_csv(gain_path)[lambda d: d["importance_type"] == "gain"]

    for h in sorted(shap_df["horizon_h"].unique()):
        shap_h = shap_df[shap_df["horizon_h"] == h].groupby("feature")["mean_abs_shap"].mean()
        perm_h = perm_df[perm_df["horizon_h"] == h].groupby("feature")["mean_delta_mae"].mean()
        gain_h = gain_df[gain_df["horizon_h"] == h].groupby("feature")["score"].mean()

        common = list(set(shap_h.index) & set(perm_h.index) & set(gain_h.index))
        if len(common) < 3:
            continue

        ranks = pd.DataFrame({
            "SHAP":        shap_h[common].rank(ascending=False),
            "Permutation": perm_h[common].rank(ascending=False),
            "XGB Gain":    gain_h[common].rank(ascending=False),
        })
        ranks["mean_rank"] = ranks.mean(axis=1)
        ranks = ranks.sort_values("mean_rank")

        fig, ax = plt.subplots(figsize=(10, max(5, len(common) * 0.35)))
        x = np.arange(len(common))
        width = 0.25
        ax.barh(x - width, ranks["SHAP"],        width, label="SHAP",        color="#3498db", alpha=0.8)
        ax.barh(x,         ranks["Permutation"], width, label="Permutation", color="#e74c3c", alpha=0.8)
        ax.barh(x + width, ranks["XGB Gain"],    width, label="XGB Gain",    color="#2ecc71", alpha=0.8)
        ax.set_yticks(x)
        ax.set_yticklabels(ranks.index, fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel("Rank (lower = more important)")
        ax.set_title(f"Feature Rank Comparison — {h}h Ahead")
        ax.legend(fontsize=8)

        plt.tight_layout()
        fig.savefig(report_dir / f"feature_rank_comparison_h{h}.png", dpi=150)
        plt.close(fig)
        logger.info(f"  feature_rank_comparison_h{h}.png saved")


def main():
    parser = argparse.ArgumentParser(description="Phase 6: Feature Attribution")
    parser.add_argument("--config", default="config/st_forecast.yaml")
    args = parser.parse_args()

    cfg        = load_config(args.config)
    db         = get_db_path(cfg, args.config)
    report_dir = get_report_dir(args.config)
    conn       = sqlite3.connect(db)

    logger.info("Phase 6: Feature Attribution")
    logger.info(f"  DB: {db}")

    try:
        shap_analysis(conn, cfg, args.config, report_dir)
        xgb_native_importance(conn, cfg, args.config, report_dir)
        perm_df = permutation_importance(conn, cfg, args.config, report_dir)
        spearman_feature_price(conn, cfg, args.config, report_dir)
        granger_causality(conn, cfg, args.config, report_dir)
        plot_permutation_bar(perm_df, report_dir)
        plot_rank_comparison(report_dir)

        logger.info(f"Phase 6 complete. Outputs in {report_dir}")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
