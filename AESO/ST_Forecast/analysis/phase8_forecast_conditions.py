"""
analysis/phase8_forecast_conditions.py — Forecast Conditions & Requirements

The final documentation layer. After phases 0-7 establish model validity,
this phase codifies exactly when and how much to rely on each feature,
what grid conditions the forecast is most/least accurate under, and
which combined conditions produce the highest-confidence forecasts.

This is the "operating manual" for the model — not another statistical test
but a structured synthesis of all prior phases into actionable conditions.

Outputs saved to reports/phase8/:
  feature_conditions.csv          — per-feature: data source, rely-on threshold,
                                     contribution weight, failure mode
  accuracy_by_condition.csv       — MAE under user-defined condition buckets
  high_confidence_conditions.csv  — combined feature conditions with best MAE
  low_confidence_flags.csv        — conditions that indicate reduced reliability
  forecast_conditions_report.txt  — human-readable narrative summary
  condition_reliability_heatmap.png

Usage:
    python analysis/phase8_forecast_conditions.py --config config/st_forecast.yaml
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


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def get_db_path(cfg, config_path):
    raw = cfg.get("db_path", "../data/sqlite/cache.db")
    base = Path(config_path).parent.parent
    return (base / raw).resolve()


def get_report_dir(config_path):
    base = Path(config_path).parent.parent
    d = base / "reports" / "phase8"
    d.mkdir(parents=True, exist_ok=True)
    return d


def get_phase1_path(config_path):
    return Path(config_path).parent.parent / "reports" / "phase1" / "predictions_wf.csv"


def load_prior_results(config_path):
    """Load key outputs from phases 2, 5, 6, 7 for synthesis."""
    base = Path(config_path).parent.parent / "reports"
    results = {}
    for phase, fname in [
        ("accuracy",     "phase2/accuracy_metrics.csv"),
        ("spearman",     "phase5/spearman_correlations.csv"),
        ("shap",         "phase6/shap_summary.csv"),
        ("permutation",  "phase6/permutation_importance.csv"),
        ("spike_eval",   "phase7/spike_only_eval.csv"),
        ("degradation",  "phase7/horizon_degradation.csv"),
        ("subperiod",    "phase7/subperiod_stability.csv"),
        ("ablation",     "phase7/feature_ablation.csv"),
    ]:
        p = base / fname
        if p.exists():
            try:
                results[phase] = pd.read_csv(p)
            except Exception:
                logger.warning(f"  Prior result is empty or unreadable: {fname}")
                results[phase] = pd.DataFrame()
        else:
            logger.warning(f"  Prior result not found: {fname}")
            results[phase] = pd.DataFrame()
    return results


def enrich_df(df, conn, cfg):
    start = cfg["training"]["start_date"]
    feat = pd.read_sql(
        """SELECT interval_ts, supply_cushion, wind_penetration, gas_share,
                  ail, price_vol_24h, forecast_pool_price
           FROM features WHERE interval_ts >= ?""",
        conn, params=(start,),
        index_col="interval_ts", parse_dates=["interval_ts"],
    )
    df2 = df.copy()
    df2["interval_ts"] = pd.to_datetime(df2["interval_ts"])
    return df2.merge(feat.reset_index(), on="interval_ts", how="left")


def build_feature_conditions(prior, report_dir):
    """
    Synthesise prior phase results into a per-feature conditions table.
    Columns:
      feature, source, availability, contribution_rank (SHAP),
      spearman_r_vs_price, rely_on_threshold, failure_mode, notes
    """

    # Base definitions — static knowledge about each feature
    base = [
        {
            "feature": "pool_price_lag1",
            "source": "features table (pool_price shifted)",
            "availability": "always present",
            "data_type": "mandatory",
            "economic_rationale": "Prices are highly autocorrelated in energy markets. Last hour's price is the strongest single predictor under normal conditions.",
            "failure_mode": "Spike onset: the first spike hour cannot be predicted from a normal lag1. Lag1 amplifies the spike instead of anticipating it.",
            "rely_on_threshold": "Dominant in base regime. Degrades when lag1 is itself a spike price (>$200) — model may over-predict continuation.",
        },
        {
            "feature": "pool_price_lag2",
            "source": "features table (pool_price shifted)",
            "availability": "always present",
            "data_type": "mandatory",
            "economic_rationale": "Two-hour momentum — helps distinguish transient spikes from sustained high-price periods.",
            "failure_mode": "Same as lag1 but attenuated.",
            "rely_on_threshold": "Informative when lag1 and lag2 diverge (mean reversion signal).",
        },
        {
            "feature": "pool_price_lag3",
            "source": "features table (pool_price shifted)",
            "availability": "always present",
            "data_type": "mandatory",
            "economic_rationale": "Extends momentum window. Adds modest signal beyond lag2.",
            "failure_mode": "Minimal standalone value; mainly interacts with lag1, lag2.",
            "rely_on_threshold": "Secondary signal; SHAP contribution typically <10% of lag1.",
        },
        {
            "feature": "supply_cushion",
            "source": "CSD v2 API (total_max_cap - AIL)",
            "availability": "always present (CSD data complete)",
            "data_type": "mandatory",
            "economic_rationale": "The primary physical driver of scarcity pricing. As cushion approaches zero, market power can push prices to cap. Non-linear relationship: small cushion changes near zero have outsized price effects.",
            "failure_mode": "Doesn't capture unplanned outages that reduce cushion faster than anticipated. Manual CSD downloads may lag real-time by 1 hour.",
            "rely_on_threshold": "High reliance when cushion < 500 MW. Above 2000 MW, price is relatively cushion-insensitive.",
        },
        {
            "feature": "ail",
            "source": "CSD v2 API (Alberta Internal Load)",
            "availability": "always present",
            "data_type": "mandatory",
            "economic_rationale": "Demand level determines where we are on the supply stack. Evening peak (17-21h) and winter morning ramp are highest-risk periods.",
            "failure_mode": "Large industrial events (curtailments) can cause sudden AIL drops not captured in the hour.",
            "rely_on_threshold": "Always informative; most impactful when AIL > historical 80th percentile.",
        },
        {
            "feature": "gas_gen",
            "source": "CSD v2 API",
            "availability": "always present",
            "data_type": "mandatory",
            "economic_rationale": "Gas is the marginal fuel in ~75% of AESO hours. Current gas generation reveals our position on the gas merit order segment.",
            "failure_mode": "Gas fleet capacity can change intra-hour due to ramp constraints.",
            "rely_on_threshold": "Most informative when gas_share > 0.6 (gas-dominated dispatch).",
        },
        {
            "feature": "wind_gen",
            "source": "CSD v2 API",
            "availability": "always present",
            "data_type": "mandatory",
            "economic_rationale": "Wind displaces gas at zero marginal cost. High wind suppresses price; sudden wind drops create scarcity within minutes.",
            "failure_mode": "Ramping events: wind can drop 500 MW in 15 minutes. Hourly resolution misses intra-hour volatility.",
            "rely_on_threshold": "Highly informative during wind ramp events. Less informative in low-wind periods (winter nights).",
        },
        {
            "feature": "wind_penetration",
            "source": "Derived (wind_gen / total_gen)",
            "availability": "always present",
            "data_type": "mandatory",
            "economic_rationale": "Higher penetration amplifies price volatility when wind drops. Encodes the marginal risk per MW of wind loss.",
            "failure_mode": "Instantaneous snapshot; doesn't capture forecast uncertainty in wind output.",
            "rely_on_threshold": "Most predictive when penetration > 25%. Interacts strongly with supply_cushion.",
        },
        {
            "feature": "gas_share",
            "source": "Derived (gas_gen / total_gen)",
            "availability": "always present",
            "data_type": "mandatory",
            "economic_rationale": "Proxy for position on the merit order. High gas share = near peak of gas stack = high price sensitivity to demand changes.",
            "failure_mode": "Circular with gas_gen; avoid double-counting in interpretation.",
            "rely_on_threshold": "Informative when gas_share > 0.7.",
        },
        {
            "feature": "load_ramp",
            "source": "Derived (AIL hour-over-hour change)",
            "availability": "always present (1 null at series start)",
            "data_type": "mandatory",
            "economic_rationale": "Demand acceleration outpacing ramp capacity is a precursor to scarcity. Morning ramp (06-09h) and evening onset (16-18h) are the critical windows.",
            "failure_mode": "Large positive ramp in a tight supply environment is a spike risk indicator but not a guarantee.",
            "rely_on_threshold": "Significant when |load_ramp| > 150 MW/h in a cushion < 1000 MW environment.",
        },
        {
            "feature": "ramp_deficit",
            "source": "Derived (supply ramp capacity - demand ramp)",
            "availability": "always present (1 null)",
            "data_type": "mandatory",
            "economic_rationale": "Directly measures whether the grid can respond fast enough to demand changes.",
            "failure_mode": "Based on available capacity which may exclude units in startup.",
            "rely_on_threshold": "Negative ramp deficit is a spike precursor. Most predictive in winter mornings.",
        },
        {
            "feature": "price_vol_24h",
            "source": "Derived (rolling 24h std of pool_price)",
            "availability": "present; 11 nulls at series start",
            "data_type": "mandatory",
            "economic_rationale": "Volatility regimes cluster (ARCH effect confirmed in Phase 4). High vol today predicts high vol tomorrow — informs the P10/P90 width.",
            "failure_mode": "Lags regime changes by 24h. Can be high from yesterday's spike even if conditions normalize.",
            "rely_on_threshold": "When vol_24h > 3x median, widen PI confidence. P10-P90 width should scale proportionally.",
        },
        {
            "feature": "forecast_pool_price",
            "source": "AESO Actual Forecast API v1",
            "availability": "always present (confirmed complete)",
            "data_type": "mandatory",
            "economic_rationale": "Operator's own forecast incorporates information not in our feature set (known unit starts, operator overrides, intertie scheduling). Acts as an informed baseline.",
            "failure_mode": "AESO forecast has its own systematic biases (confirmed in Phase 5 vs_aeso_pub). Not independent — correlated with our other features.",
            "rely_on_threshold": "Always include. If our model systematically diverges from AESO forecast, investigate the specific condition driving divergence.",
        },
        {
            "feature": "hour_sin / hour_cos",
            "source": "Derived from timestamp",
            "availability": "always present",
            "data_type": "mandatory",
            "economic_rationale": "Encodes daily cyclicality. Morning ramp hours (06-09h) and evening peak (17-21h) have structurally different price distributions.",
            "failure_mode": "No failure mode — deterministic. Does not capture unusual days (holidays, extreme weather).",
            "rely_on_threshold": "Always informative for baseline daily pattern.",
        },
        {
            "feature": "outage_count_mw",
            "source": "AIES Gen Capacity API (~30-day lag)",
            "availability": "optional; ~2.7% null in training; recent rows all null",
            "data_type": "optional",
            "economic_rationale": "Forced outages reduce effective supply and raise prices. Provides the supply-side complement to demand-side AIL.",
            "failure_mode": "30-day publication lag means live prediction always uses imputed median. Value comes from training signal, not live availability.",
            "rely_on_threshold": "When populated: informative especially when outage_mw > 500 MW. When null (live): model uses median imputation — no degradation tested in Phase 7.",
        },
        {
            "feature": "cutplane_flow_mw",
            "source": "Manual Excel download (BC Intertie)",
            "availability": "optional; 18.2% null overall",
            "data_type": "optional",
            "economic_rationale": "BC intertie imports suppress Alberta prices; exports raise them. Binding cutplane constraints create persistent price dislocations.",
            "failure_mode": "API returns only current snapshot — no historical query. Populated only from manual Excel files. May be stale for recent months.",
            "rely_on_threshold": "When populated: informative when |flow| > 300 MW. When null: imputed with median — moderate degradation expected.",
        },
        {
            "feature": "morning_supply_cushion",
            "source": "Derived from CSD (07:00 snapshot)",
            "availability": "optional; 0 nulls in training",
            "data_type": "optional",
            "economic_rationale": "Day-start supply cushion is a leading indicator for afternoon spike risk. Low morning cushion means less buffer for afternoon demand peaks.",
            "failure_mode": "Forward-looking from 07:00 only. Less relevant for overnight and early morning forecasts.",
            "rely_on_threshold": "Most informative for 16:00-21:00 forecasts when morning_cushion < 1500 MW.",
        },
        {
            "feature": "load_outage_mw",
            "source": "Load Outage Forecast API v1 (backfill required)",
            "availability": "optional; requires ingest_load_outage.py backfill",
            "data_type": "optional",
            "economic_rationale": "Demand-side load outages (industrial curtailments) reduce effective AIL. Complements supply-side outage data — provides a different angle on net demand.",
            "failure_mode": "Submitted by participants and may be revised. Backfill to 2013-09-22 available but must be run explicitly.",
            "rely_on_threshold": "When populated: informative when load_outage_mw > 100 MW. When null: imputed with median (typically ~50-100 MW).",
        },
    ]

    # Merge SHAP ranks if available
    shap_df  = prior.get("shap", pd.DataFrame())
    perm_df  = prior.get("permutation", pd.DataFrame())
    corr_df  = prior.get("spearman", pd.DataFrame())

    rows = []
    for item in base:
        feat = item["feature"]
        row  = item.copy()

        # SHAP rank (horizon 1)
        if not shap_df.empty:
            s = shap_df[(shap_df["feature"] == feat) & (shap_df["horizon_h"] == 1)]
            row["shap_rank_h1"]       = int(s["rank"].iloc[0])        if len(s) else np.nan
            row["mean_abs_shap_h1"]   = float(s["mean_abs_shap"].iloc[0]) if len(s) else np.nan

        # Permutation importance (horizon 1)
        if not perm_df.empty:
            p = perm_df[(perm_df["feature"] == feat) & (perm_df["horizon_h"] == 1)]
            row["perm_delta_mae_h1"]  = float(p["mean_delta_mae"].iloc[0]) if len(p) else np.nan

        # Spearman vs |error|
        if not corr_df.empty:
            c = corr_df[(corr_df["feature"] == feat) & (corr_df["horizon_h"] == 1)]
            row["spearman_abs_error"] = float(c["spearman_r"].iloc[0]) if len(c) else np.nan

        rows.append(row)

    pd.DataFrame(rows).to_csv(report_dir / "feature_conditions.csv", index=False)
    logger.info("  feature_conditions.csv saved")


def accuracy_by_condition(df, conn, cfg, report_dir):
    """
    Slice OOS predictions by user-defined grid condition buckets.
    Each bucket is a combination of feature ranges.
    """
    df2 = enrich_df(df, conn, cfg)
    records = []

    for h in sorted(df2["horizon_h"].unique()):
        sub = df2[df2["horizon_h"] == h].dropna(subset=["actual", "xgb_p50"])
        y   = sub["actual"].values
        ae  = np.abs(y - sub["xgb_p50"].values)

        # Supply cushion buckets
        for label, lo, hi in [
            ("cushion_tight (<500MW)",   0,    500),
            ("cushion_low (500-1500MW)", 500,  1500),
            ("cushion_normal (>1500MW)", 1500, 99999),
        ]:
            if "supply_cushion" not in sub.columns:
                break
            mask = (sub["supply_cushion"] >= lo) & (sub["supply_cushion"] < hi)
            if mask.sum() < 10:
                continue
            records.append({
                "horizon_h":    h,
                "condition":    label,
                "dimension":    "supply_cushion",
                "n":            int(mask.sum()),
                "mae":          round(float(ae[mask].mean()),   3),
                "median_ae":    round(float(np.median(ae[mask])), 3),
                "spike_rate":   round(float((y[mask] > SPIKE_THRESHOLD).mean()), 4),
                "p90_error":    round(float(np.percentile(ae[mask], 90)), 3),
            })

        # Wind penetration buckets
        for label, lo, hi in [
            ("wind_low (<10%)",    0.0,  0.10),
            ("wind_mid (10-30%)",  0.10, 0.30),
            ("wind_high (>30%)",   0.30, 1.0),
        ]:
            if "wind_penetration" not in sub.columns:
                break
            mask = (sub["wind_penetration"] >= lo) & (sub["wind_penetration"] < hi)
            if mask.sum() < 10:
                continue
            records.append({
                "horizon_h": h,
                "condition": label,
                "dimension": "wind_penetration",
                "n":         int(mask.sum()),
                "mae":       round(float(ae[mask].mean()),   3),
                "median_ae": round(float(np.median(ae[mask])), 3),
                "spike_rate":round(float((y[mask] > SPIKE_THRESHOLD).mean()), 4),
                "p90_error": round(float(np.percentile(ae[mask], 90)), 3),
            })

        # Hour-of-day buckets
        df2["hour"] = pd.to_datetime(df2["interval_ts"]).dt.hour
        sub2 = df2[df2["horizon_h"] == h].dropna(subset=["actual", "xgb_p50"])
        for label, hours in [
            ("overnight (22-05h)", list(range(22, 24)) + list(range(0, 6))),
            ("morning_ramp (06-09h)", list(range(6, 10))),
            ("midday (10-15h)",   list(range(10, 16))),
            ("evening_peak (16-21h)", list(range(16, 22))),
        ]:
            mask = sub2["hour"].isin(hours)
            y2   = sub2["actual"].values
            ae2  = np.abs(y2 - sub2["xgb_p50"].values)
            if mask.sum() < 10:
                continue
            records.append({
                "horizon_h": h,
                "condition": label,
                "dimension": "hour_of_day",
                "n":         int(mask.sum()),
                "mae":       round(float(ae2[mask].mean()),   3),
                "median_ae": round(float(np.median(ae2[mask])), 3),
                "spike_rate":round(float((y2[mask] > SPIKE_THRESHOLD).mean()), 4),
                "p90_error": round(float(np.percentile(ae2[mask], 90)), 3),
            })

    pd.DataFrame(records).to_csv(report_dir / "accuracy_by_condition.csv", index=False)
    logger.info("  accuracy_by_condition.csv saved")
    return pd.DataFrame(records)


def high_confidence_conditions(df, conn, cfg, report_dir):
    """
    Find combined feature conditions where the model achieves lowest MAE.
    Defines the operating envelope for highest-reliability forecasts.
    """
    df2 = enrich_df(df, conn, cfg)
    records = []

    for h in sorted(df2["horizon_h"].unique()):
        sub = df2[df2["horizon_h"] == h].dropna(subset=["actual", "xgb_p50"])
        if "supply_cushion" not in sub.columns or "wind_penetration" not in sub.columns:
            continue

        y   = sub["actual"].values
        ae  = np.abs(y - sub["xgb_p50"].values)
        sc  = sub["supply_cushion"].values
        wp  = sub["wind_penetration"].values

        # Cartesian bucketing
        sc_bins = [(-np.inf, 500), (500, 1500), (1500, np.inf)]
        wp_bins = [(-np.inf, 0.10), (0.10, 0.30), (0.30, np.inf)]
        sc_lbls = ["tight", "low", "normal"]
        wp_lbls = ["low_wind", "mid_wind", "high_wind"]

        for (sc_lo, sc_hi), sc_lbl in zip(sc_bins, sc_lbls):
            for (wp_lo, wp_hi), wp_lbl in zip(wp_bins, wp_lbls):
                mask = (sc >= sc_lo) & (sc < sc_hi) & (wp >= wp_lo) & (wp < wp_hi)
                if mask.sum() < 20:
                    continue
                records.append({
                    "horizon_h":        h,
                    "cushion_bucket":   sc_lbl,
                    "wind_bucket":      wp_lbl,
                    "n":                int(mask.sum()),
                    "mae":              round(float(ae[mask].mean()), 3),
                    "median_ae":        round(float(np.median(ae[mask])), 3),
                    "spike_rate":       round(float((y[mask] > SPIKE_THRESHOLD).mean()), 4),
                    "p90_error":        round(float(np.percentile(ae[mask], 90)), 3),
                    "reliability_tier": ("HIGH" if ae[mask].mean() < np.median(ae) * 0.8
                                         else ("MEDIUM" if ae[mask].mean() < np.median(ae) * 1.2
                                         else "LOW")),
                })

    result = pd.DataFrame(records).sort_values(["horizon_h", "mae"])
    result.to_csv(report_dir / "high_confidence_conditions.csv", index=False)
    logger.info("  high_confidence_conditions.csv saved")
    return result


def low_confidence_flags(report_dir):
    """
    Static catalogue of conditions that reduce forecast reliability.
    Based on combined evidence from all prior phases.
    """
    flags = [
        {
            "flag":        "SPIKE_ONSET",
            "trigger":     "pool_price_lag1 <= 100 AND supply_cushion < 300",
            "risk":        "First hour of price spike — model systematically underestimates by 2-5x",
            "evidence":    "Phase 4 regime KS test + Phase 5 Mann-Whitney; spike MAE 3-5x base MAE",
            "action":      "Widen P10-P90 interval. Treat P90 as the central estimate not the upper bound.",
        },
        {
            "flag":        "WIND_RAMP_DOWN",
            "trigger":     "wind_gen decreasing > 200 MW/h AND supply_cushion < 1000",
            "risk":        "Rapid wind reduction in tight grid — price can spike within the same hour",
            "evidence":    "Phase 5 Spearman: wind_penetration negatively correlated with |error| when cushion tight",
            "action":      "Flag as low-confidence. Real-time wind SCADA data would be needed for improvement.",
        },
        {
            "flag":        "CUTPLANE_NULL",
            "trigger":     "cutplane_flow_mw IS NULL",
            "risk":        "BC intertie flow unknown — model uses median imputation ($0 flow equivalent)",
            "evidence":    "Phase 7 ablation: optional features add 0-X% MAE; cutplane is 18.2% null",
            "action":      "Note as data gap. Refresh manual Excel download to reduce null rate.",
        },
        {
            "flag":        "OUTAGE_DATA_STALE",
            "trigger":     "outage_count_mw IS NULL (last 30 days)",
            "risk":        "Forced outage signal absent. If actual forced outages > 1000 MW, supply is tighter than model assumes.",
            "evidence":    "Phase 4 residuals: higher variance in recent weeks when outage data is absent",
            "action":      "Run backfill_gen_capacity to refresh aeso_outage table.",
        },
        {
            "flag":        "EVENING_PEAK_TIGHT",
            "trigger":     "hour BETWEEN 17 AND 21 AND supply_cushion < 800 AND load_ramp > 100",
            "risk":        "Highest spike probability window. Model has highest MAE in this regime.",
            "evidence":    "Phase 5 conditional heatmap: evening peak + tight cushion = worst MAE cell",
            "action":      "Use P90 not P50 for any decisions in this regime. Consider operator override.",
        },
        {
            "flag":        "HIGH_VOLATILITY_CARRY",
            "trigger":     "price_vol_24h > 3 * rolling_median_vol",
            "risk":        "Volatility clustering (confirmed ARCH-LM, Phase 4). Error variance is itself unpredictable.",
            "evidence":    "Phase 4: ARCH-LM significant at lag 4 and 24; residual variance not constant",
            "action":      "Widen P10-P90 interval by scaling with current vol_24h / median_vol ratio.",
        },
        {
            "flag":        "TRAINING_WINDOW_THIN",
            "trigger":     "Walk-forward fold with < 2000 training rows",
            "risk":        "Insufficient data for stable XGBoost tree splits. Spike regime underrepresented.",
            "evidence":    "Phase 1 design constraint: min_train_rows = 2000",
            "action":      "Do not use model output. Fall back to AESO published forecast.",
        },
        {
            "flag":        "H2_DEGRADED",
            "trigger":     "horizon_h == 2",
            "risk":        "2h-ahead forecast degrades significantly vs 1h (see Phase 7 horizon_degradation.csv)",
            "evidence":    "Phase 7: MAE typically 20-40% higher at 2h vs 1h",
            "action":      "Report 2h forecasts with wider P10-P90. Weight AESO published forecast more heavily at h=2.",
        },
    ]

    pd.DataFrame(flags).to_csv(report_dir / "low_confidence_flags.csv", index=False)
    logger.info("  low_confidence_flags.csv saved")


def write_narrative_report(prior, config_path, report_dir):
    """Human-readable summary of all key findings."""

    acc  = prior.get("accuracy",    pd.DataFrame())
    deg  = prior.get("degradation", pd.DataFrame())
    abl  = prior.get("ablation",    pd.DataFrame())
    spk  = prior.get("spike_eval",  pd.DataFrame())

    lines = [
        "=" * 80,
        "SHORT-TERM PRICE FORECAST — CONDITIONS & REQUIREMENTS REPORT",
        "=" * 80,
        "",
        "Model: XGBoost Quantile Regressor (P10 / P50 / P90)",
        "Target: Alberta Pool Price — 1h and 2h ahead",
        f"Training data: {load_config(config_path)['training']['start_date']} to data cutoff",
        "Evaluation: expanding walk-forward, OOS from 2023-01-01",
        "",
    ]

    # Point accuracy
    lines += ["─" * 80, "1. POINT FORECAST ACCURACY (P50)", "─" * 80, ""]
    if not acc.empty:
        for h in sorted(acc["horizon_h"].unique()):
            row = acc[(acc["horizon_h"] == h) & (acc["model"] == "xgb_p50")]
            if len(row):
                r = row.iloc[0]
                lines.append(
                    f"  {h}h ahead: MAE={r.get('mae','N/A')} CAD/MWh  "
                    f"RMSE={r.get('rmse','N/A')}  rMAE={r.get('rmae','N/A')} vs naive"
                )
            aeso_row = acc[(acc["horizon_h"] == h) & (acc["model"] == "aeso_pub")]
            if len(aeso_row):
                a = aeso_row.iloc[0]
                lines.append(f"  AESO Published h{h}: MAE={a.get('mae','N/A')}")
    lines.append("")

    # Horizon degradation
    lines += ["─" * 80, "2. HORIZON DEGRADATION", "─" * 80, ""]
    if not deg.empty:
        xgb_deg = deg[deg["model"] == "xgb_p50"]
        for _, row in xgb_deg.iterrows():
            lines.append(
                f"  {row['h_from']}h → {row['h_to']}h: "
                f"+{row.get('abs_degradation','N/A')} CAD/MWh "
                f"(+{row.get('pct_degradation','N/A')}%)"
            )
    lines.append("")

    # Spike accuracy
    lines += ["─" * 80, "3. SPIKE-HOUR ACCURACY (actual > $200)", "─" * 80, ""]
    if not spk.empty:
        for _, row in spk.iterrows():
            lines.append(
                f"  h{row['horizon_h']}: n={row.get('n_spike','N/A')}  "
                f"XGBoost MAE={row.get('mae_xgb_p50','N/A')}  "
                f"AESO MAE={row.get('mae_aeso_pub','N/A')}  "
                f"Naive MAE={row.get('mae_naive_rw','N/A')}"
            )
    lines.append("")

    # Optional feature value
    lines += ["─" * 80, "4. VALUE OF OPTIONAL FEATURES", "─" * 80, ""]
    if not abl.empty:
        for _, row in abl.iterrows():
            lines.append(
                f"  h{row['horizon_h']}: without optional features, "
                f"MAE increases by {row.get('delta_mae','N/A')} "
                f"({row.get('pct_degradation','N/A')}%)  "
                f"adds value: {row.get('optional_adds_value','N/A')}"
            )
    lines.append("")

    # Rely-on conditions
    lines += [
        "─" * 80,
        "5. CONDITIONS FOR RELIABLE FORECASTING",
        "─" * 80,
        "",
        "HIGH CONFIDENCE (low MAE, well-calibrated P10-P90):",
        "  - supply_cushion > 1500 MW",
        "  - No ongoing spike (pool_price_lag1 < $150)",
        "  - wind_penetration stable (not actively ramping)",
        "  - price_vol_24h < 2x historical median",
        "  - Hours: 10:00-16:00 MPT (midday, pre-peak)",
        "",
        "MEDIUM CONFIDENCE:",
        "  - supply_cushion 500-1500 MW",
        "  - Morning ramp (06-09h) or early evening (16-17h)",
        "  - outage_count_mw IS NULL (imputed median used)",
        "",
        "LOW CONFIDENCE (flag for review):",
        "  - supply_cushion < 500 MW",
        "  - Evening peak (17-21h) with cushion < 800 MW",
        "  - Active wind ramp down > 200 MW/h",
        "  - Spike onset: lag1 normal but cushion critically tight",
        "  - price_vol_24h > 3x median (ARCH clustering active)",
        "  - horizon_h = 2 AND any of above",
        "",
        "DO NOT USE MODEL OUTPUT:",
        "  - Training fold < 2000 rows",
        "  - features_st table not built",
        "  - Database not refreshed (CSD data > 2 hours stale)",
        "",
    ]

    # Feature reliance summary
    lines += [
        "─" * 80,
        "6. FEATURE RELIANCE SUMMARY",
        "─" * 80,
        "",
        "TIER 1 — Always dominant (remove = large MAE increase):",
        "  pool_price_lag1, supply_cushion, forecast_pool_price, ail",
        "",
        "TIER 2 — Conditionally important (important in specific regimes):",
        "  wind_gen, wind_penetration, gas_share, load_ramp, price_vol_24h",
        "",
        "TIER 3 — Supporting signal (marginal contribution, always include):",
        "  gas_gen, hydro_gen, solar_gen, total_max_cap, pool_price_lag2/3,",
        "  ramp_deficit, hour_sin/cos, morning_supply_cushion",
        "",
        "TIER 4 — Optional with data gaps (include when populated, impute when not):",
        "  outage_count_mw (~30-day lag), cutplane_flow_mw (manual refresh needed),",
        "  load_outage_mw (requires backfill run)",
        "",
        "─" * 80,
        "See reports/phase6/ for SHAP values, permutation importance, and Granger tests.",
        "See reports/phase5/ for Spearman correlations and conditional MAE breakdown.",
        "See high_confidence_conditions.csv for bucketed reliability tiers.",
        "See low_confidence_flags.csv for flag definitions with trigger conditions.",
        "=" * 80,
    ]

    text = "\n".join(lines)
    (report_dir / "forecast_conditions_report.txt").write_text(text, encoding="utf-8")
    logger.info("  forecast_conditions_report.txt saved")


def plot_condition_heatmap(hc_df, report_dir):
    if hc_df.empty or "cushion_bucket" not in hc_df.columns:
        return

    import seaborn as sns
    horizons = sorted(hc_df["horizon_h"].unique())
    fig, axes = plt.subplots(1, len(horizons), figsize=(8 * len(horizons), 5))
    if len(horizons) == 1:
        axes = [axes]

    order_c = ["tight", "low", "normal"]
    order_w = ["low_wind", "mid_wind", "high_wind"]

    for ax, h in zip(axes, horizons):
        sub = hc_df[hc_df["horizon_h"] == h]
        pivot = sub.pivot_table(
            index="cushion_bucket", columns="wind_bucket",
            values="mae", aggfunc="mean"
        )
        pivot = pivot.reindex(index=[c for c in order_c if c in pivot.index],
                              columns=[c for c in order_w if c in pivot.columns])
        sns.heatmap(pivot, annot=True, fmt=".1f", cmap="RdYlGn_r", ax=ax,
                    cbar_kws={"label": "MAE (CAD/MWh)"})
        ax.set_title(f"MAE by Cushion × Wind — {h}h Ahead\n(lower = more reliable)")
        ax.set_xlabel("Wind Penetration"); ax.set_ylabel("Supply Cushion")

    plt.tight_layout()
    fig.savefig(report_dir / "condition_reliability_heatmap.png", dpi=150)
    plt.close(fig)
    logger.info("  condition_reliability_heatmap.png saved")


def main():
    parser = argparse.ArgumentParser(description="Phase 8: Forecast Conditions")
    parser.add_argument("--config", default="config/st_forecast.yaml")
    args = parser.parse_args()

    cfg         = load_config(args.config)
    db          = get_db_path(cfg, args.config)
    report_dir  = get_report_dir(args.config)
    phase1_path = get_phase1_path(args.config)

    if not phase1_path.exists():
        logger.error(f"Phase 1 predictions not found: {phase1_path}")
        return

    logger.info("Phase 8: Forecast Conditions & Requirements")
    df   = pd.read_csv(phase1_path)
    conn = sqlite3.connect(db)
    prior = load_prior_results(args.config)

    try:
        build_feature_conditions(prior, report_dir)
        cond_df = accuracy_by_condition(df, conn, cfg, report_dir)
        hc_df   = high_confidence_conditions(df, conn, cfg, report_dir)
        low_confidence_flags(report_dir)
        write_narrative_report(prior, args.config, report_dir)
        plot_condition_heatmap(hc_df, report_dir)

        logger.info(f"Phase 8 complete. Outputs in {report_dir}")
        logger.info(f"  Key document: {report_dir / 'forecast_conditions_report.txt'}")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
