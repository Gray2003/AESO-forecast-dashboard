"""
models/decision.py — Decision Engine

Regime-conditional quantile forecasts + Kelly criterion position sizing.
DA-1: GPD quantiles in spike, log-normal in pre-spike, normal in base.

Issue 8:  GARCH cond_vol and HAR-RV rv_vol_forecast now used for sigma
          in base (Normal) and pre-spike (Log-Normal) regimes.
          Replaces hardcoded sigma_ln=0.5 and sigma_n=30.0.
Issue 12: STRONG_HEDGE checked before HEDGE in signal ordering.
Issue 4:  This is the LIVE signal engine. It is NOT part of the backtest.
          See walk_forward_retail_v2.py for backtested strategies.

Ref: G3 Kelly (1956), F1 Pickands (1975), DA-1 regime quantiles

Usage:
    python models/decision.py --config config/aeso_current.yaml --run
"""

import argparse
import json
import sqlite3
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from loguru import logger
from scipy.stats import genpareto, lognorm, norm

DB_PATH = Path("data/sqlite/cache.db")


def _table_exists(conn, name):
    return conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name=?", (name,)
    ).fetchone() is not None


def load_state(conn):
    """Load latest ensemble + regime state."""
    ensemble = pd.read_sql(
        "SELECT * FROM ensemble_output ORDER BY interval_ts",
        conn, index_col="interval_ts", parse_dates=["interval_ts"]
    )

    regime = pd.read_sql(
        "SELECT * FROM regime_output ORDER BY interval_ts",
        conn, index_col="interval_ts", parse_dates=["interval_ts"]
    )

    features = pd.read_sql(
        "SELECT interval_ts, pool_price, spike_threshold FROM features ORDER BY interval_ts",
        conn, index_col="interval_ts", parse_dates=["interval_ts"]
    )

    return ensemble, regime, features


def _get_vol_estimate(conn, ts):
    """
    Issue 8: Fetch latest GARCH and HAR-RV volatility estimates.
    Returns (garch_vol, harv_vol) — either may be None if table missing.
    """
    garch_vol = None
    harv_vol = None

    if _table_exists(conn, "garch_output"):
        try:
            row = conn.execute(
                "SELECT cond_vol FROM garch_output WHERE interval_ts <= ? "
                "ORDER BY interval_ts DESC LIMIT 1", (str(ts),)
            ).fetchone()
            if row and row[0] is not None:
                garch_vol = float(row[0])
        except Exception:
            pass

    if _table_exists(conn, "har_rv_output"):
        try:
            row = conn.execute(
                "SELECT rv_vol_forecast FROM har_rv_output WHERE interval_ts <= ? "
                "ORDER BY interval_ts DESC LIMIT 1", (str(ts),)
            ).fetchone()
            if row and row[0] is not None:
                harv_vol = float(row[0])
        except Exception:
            pass

    return garch_vol, harv_vol


def regime_conditional_quantiles(price, regime_id, spike_prob, cfg, conn, ts=None):
    """
    DA-1: Different distributions per regime.
    Issue 8: Uses GARCH/HAR-RV for sigma when available.

    Spike:     GPD tail (from evt_pot params)
    Pre-spike: Log-normal with sigma from HAR-RV forecast
    Base:      Normal with sigma from GARCH conditional vol
    """
    quantiles = [0.10, 0.50, 0.90]

    # Issue 8: fetch model-based volatility estimates
    garch_vol, harv_vol = _get_vol_estimate(conn, ts) if ts else (None, None)

    if regime_id == 2:  # Spike
        try:
            row = conn.execute(
                "SELECT xi, sigma FROM evt_evaluation ORDER BY evaluated_at DESC LIMIT 1"
            ).fetchone()
            xi, sigma = row[0], row[1]
        except Exception:
            xi, sigma = 0.05, 189.0

        threshold = float(cfg.get("spike_threshold_default", 580.0))
        q_vals = []
        for q in quantiles:
            gpd_q = genpareto.ppf(q, xi, loc=0, scale=sigma)
            q_vals.append(threshold + gpd_q)
        return dict(zip(["P10", "P50", "P90"], q_vals))

    elif regime_id == 1:  # Pre-spike
        mu = np.log(max(price, 1.0))
        # Issue 8: use HAR-RV forecast for sigma, fall back to GARCH, then default
        if harv_vol is not None and harv_vol > 0:
            sigma_ln = max(0.1, np.log1p(harv_vol / max(price, 1.0)))
        elif garch_vol is not None and garch_vol > 0:
            sigma_ln = max(0.1, np.log1p(garch_vol / max(price, 1.0)))
        else:
            sigma_ln = 0.5  # default fallback
        q_vals = lognorm.ppf(quantiles, s=sigma_ln, scale=np.exp(mu))
        return dict(zip(["P10", "P50", "P90"], [float(v) for v in q_vals]))

    else:  # Base
        mu = price
        # Issue 8: use GARCH conditional vol for sigma, fall back to HAR-RV, then default
        if garch_vol is not None and garch_vol > 0:
            # GARCH vol is in log-return units; convert to price units
            sigma_n = max(5.0, garch_vol * max(price, 1.0))
        elif harv_vol is not None and harv_vol > 0:
            sigma_n = max(5.0, harv_vol * max(price, 1.0))
        else:
            sigma_n = 30.0  # default fallback
        # Cap sigma to prevent absurd quantiles
        sigma_n = min(sigma_n, 500.0)
        q_vals = norm.ppf(quantiles, loc=mu, scale=sigma_n)
        return dict(zip(["P10", "P50", "P90"], [float(v) for v in q_vals]))


def kelly_fraction(spike_prob, expected_payoff, expected_loss, cfg):
    """
    Half-Kelly position sizing.
    f* = (p*b - q) / b where p=win_prob, b=win/loss ratio, q=1-p
    Half-Kelly: f = f*/2
    """
    if expected_loss <= 0 or expected_payoff <= 0:
        return 0.0

    b = expected_payoff / expected_loss
    p = spike_prob
    q = 1.0 - p

    f_star = (p * b - q) / b
    f_star = max(0.0, f_star)

    half_kelly = float(cfg.get("kelly_fraction", 0.5))
    f = f_star * half_kelly

    max_position = float(cfg.get("max_kelly_fraction", 0.10))
    f = min(f, max_position)

    return f


def compute_decisions(ensemble, regime, features, cfg, conn):
    """Compute trading decisions for each interval."""
    aligned = features.join(ensemble[["ensemble_spike_prob"]], how="inner")
    aligned = aligned.join(regime[["current_regime", "spike_prob"]], how="inner", rsuffix="_regime")

    decisions = []
    for ts, row in aligned.iterrows():
        price = row["pool_price"]
        regime_id = int(row["current_regime"])
        spike_prob = row["ensemble_spike_prob"]

        # Issue 8: pass timestamp so vol estimates are point-in-time
        quants = regime_conditional_quantiles(price, regime_id, spike_prob, cfg, conn, ts=ts)

        p90 = quants["P90"]
        p50 = quants["P50"]
        expected_payoff = max(p90 - p50, 0)
        expected_loss = max(p50 - quants["P10"], 1.0)

        position = kelly_fraction(spike_prob, expected_payoff, expected_loss, cfg)

        # Issue 12: check STRONG_HEDGE before HEDGE
        if spike_prob > 0.30 and regime_id >= 1:
            signal = "STRONG_HEDGE"
        elif spike_prob > 0.15 and regime_id >= 1:
            signal = "HEDGE"
        elif spike_prob > 0.30:
            signal = "HEDGE"
        else:
            signal = "HOLD"

        decisions.append({
            "interval_ts": str(ts),
            "regime": regime_id,
            "spike_prob": float(spike_prob),
            "P10": float(quants["P10"]),
            "P50": float(quants["P50"]),
            "P90": float(quants["P90"]),
            "kelly_fraction": float(position),
            "signal": signal,
            "price": float(price),
        })

    return pd.DataFrame(decisions)


def write_decisions(conn, decisions):
    conn.execute("""
        CREATE TABLE IF NOT EXISTS decisions (
            interval_ts TEXT PRIMARY KEY,
            regime INTEGER,
            spike_prob REAL,
            P10 REAL, P50 REAL, P90 REAL,
            kelly_fraction REAL,
            signal TEXT,
            price REAL
        )
    """)
    conn.execute("DELETE FROM decisions")

    for _, row in decisions.iterrows():
        conn.execute(
            "INSERT OR REPLACE INTO decisions VALUES (?,?,?,?,?,?,?,?,?)",
            (row["interval_ts"], int(row["regime"]), row["spike_prob"],
             row["P10"], row["P50"], row["P90"], row["kelly_fraction"],
             row["signal"], row["price"])
        )
    conn.commit()
    logger.info(f"Written {len(decisions)} decisions")

    signals = decisions["signal"].value_counts()
    logger.info(f"Signal distribution:")
    for sig, count in signals.items():
        logger.info(f"  {sig}: {count} ({count/len(decisions)*100:.1f}%)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--start-date", default="2021-01-01")
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.unsafe_load(f)

    conn = sqlite3.connect(str(DB_PATH))
    ensemble, regime, features = load_state(conn)
    logger.info(f"Loaded: {len(ensemble)} ensemble, {len(regime)} regime, {len(features)} features")

    # Issue 8: log which volatility sources are available
    has_garch = _table_exists(conn, "garch_output")
    has_harv = _table_exists(conn, "har_rv_output")
    logger.info(f"Volatility sources: GARCH={'✓' if has_garch else '✗'}, "
                f"HAR-RV={'✓' if has_harv else '✗'}")

    if args.run:
        decisions = compute_decisions(ensemble, regime, features, cfg, conn)
        write_decisions(conn, decisions)

    conn.close()


if __name__ == "__main__":
    main()
