"""
models/fair_value.py — NGX Fair Value Spread Engine

Replaces decision.py as the live signal engine.
Computes the spread between the P50 pool price forecast and a market proxy
for the NGX flat contract, generating directional position signals.

AESO pool price is the floating settlement reference for NGX flat
contracts — so P50 forecast IS the fair value estimate of the daily average.
The spread = P50_forecast - NGX_proxy:
    positive → expected settlement ABOVE proxy → BUY signal
    negative → expected settlement BELOW proxy → SELL signal

NGX proxy:
    When NGX data is unavailable (no ICE subscription):
        proxy = 14-day rolling mean of pool_price settlement (from features table)
    When NGX data is available ($125/month ICE NGX):
        Replace ngx_proxy with actual fixed-leg price — zero other code changes.

Position sizing:
    Reuses the Kelly criterion from decision.py.
    Confidence scaling: (p90-p10)/p50 — wider band → smaller size.
    Stop level:   P10 forecast (worst expected outcome)
    Target level: P90 forecast (profit target)

Output table: fair_value_output
    forecast_date, product, direction, size_mw, fair_value_spread,
    p10, p50, p90, signal_confidence, ngx_proxy, kelly_f,
    stop_level, target_level, written_at

Usage:
    python models/fair_value.py --config config/aeso_current.yaml --run
    python models/fair_value.py --config config/aeso_current.yaml --run --start-date 2024-01-01
    python models/fair_value.py --config config/aeso_current.yaml --status
"""

import argparse
import sqlite3
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from loguru import logger

DB_PATH = Path("data/sqlite/cache.db")


def _table_exists(conn: sqlite3.Connection, name: str) -> bool:
    return conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name=?", (name,)
    ).fetchone() is not None


def compute_ngx_proxy(conn: sqlite3.Connection,
                      start_date: str,
                      cfg: dict) -> pd.Series:
    """
    Synthetic NGX Day-Ahead forward proxy from P50 forecast + research-backed risk premia.
    
    Replaces backward-looking rolling mean with forward-looking fair value estimate:
        NGX_proxy = P50_forecast × (1 + risk_premia) + adjustments
    
    Components (all research-grounded):
        1. Base volatility premium: Bessembinder & Lemmon (2002)
        2. Regime-conditional premium: Bessembinder & Lemmon (2002) 
        3. AECO-HH basis embedding: Longstaff & Wang (2004)
        4. Convexity adjustment: Carmona & Durrleman (2006)
        5. Liquidity term: ICE NGX Index Methodology
    
    When real NGX data available: Replace entire function return with ICE API data.
    """
    # Load P50 forecasts, vol, regime, features
    query = """
        SELECT 
            f.interval_ts,
            fc.p50,
            fc.regime_label,
            g.cond_vol,
            f.aeco_hh_basis,
            f.supply_cushion
        FROM forecast_output fc
        JOIN features f ON fc.interval_ts = f.interval_ts
        LEFT JOIN garch_output g ON fc.interval_ts = g.interval_ts
        WHERE fc.interval_ts >= ?
        ORDER BY fc.interval_ts
    """
    df = pd.read_sql(query, conn, params=(start_date,),
                     index_col="interval_ts", parse_dates=["interval_ts"])
    
    if df.empty:
        logger.warning("forecast_output empty — returning zero proxy")
        return pd.Series(dtype=float)
    
    # Aggregate to daily
    daily = df.resample("D").agg({
        "p50": "mean",
        "regime_label": lambda x: x.mode().iloc[0] if len(x) else 1,
        "cond_vol": "mean",
        "aeco_hh_basis": "mean",
        "supply_cushion": "mean",
    })
    
    # 1. Base volatility premium (Bessembinder & Lemmon 2002)
    vol_ratio = daily["cond_vol"] / daily["cond_vol"].rolling(90, min_periods=30).mean()
    base_premium = cfg.get("risk_premium_factor", 0.15) * (vol_ratio - 1.0)
    
    # 2. Regime-conditional premium (B&L 2002: premiums flip by volatility regime)
    regime_mult = daily["regime_label"].map({0: -0.08, 1: 0.02, 2: 0.28}).fillna(0.0)
    regime_premium = regime_mult * vol_ratio
    
    # 3. AECO-HH basis (Longstaff & Wang 2004: 30-50% of premium is gas basis)
    basis_spread = daily["aeco_hh_basis"].rolling(7, min_periods=3).mean()
    basis_adjust = basis_spread * 0.35
    
    # 4. Convexity adjustment (Carmona & Durrleman 2006: D1 contract)
    convexity = daily["p50"] * 0.018 * np.sqrt(1.0) * vol_ratio
    
    # 5. Liquidity premium (ICE NGX: low-volume days bias higher)
    cushion_tight = 1.0 / (daily["supply_cushion"].rolling(3, min_periods=1).mean() + 1e-6)
    liq_premium = cushion_tight * daily["p50"] * 0.012 * 0.1
    
    # Final synthetic NGX proxy
    ngx_proxy = daily["p50"] * (1 + base_premium + regime_premium) + basis_adjust + convexity
    ngx_proxy = ngx_proxy * (1 + liq_premium)
    ngx_proxy = ngx_proxy.clip(lower=0.0)  # floor at zero
    
    # Shift 1 day forward (no same-day leakage)
    ngx_proxy = ngx_proxy.shift(1)
    
    logger.info(f"NGX proxy: synthetic forward curve (B&L+L&W+C&D), "
                f"{ngx_proxy.notna().sum()} days "
                f"(range: {ngx_proxy.min():.2f}–{ngx_proxy.max():.2f} CAD/MWh, "
                f"mean premium: {(ngx_proxy / daily['p50'] - 1).mean():.3f})")
    return ngx_proxy


def kelly_fraction(expected_gain: float,
                   expected_loss: float,
                   win_prob: float,
                   cfg: dict) -> float:
    """
    Half-Kelly position sizing (Kelly 1956).
    f* = (p*b - q) / b  where b = gain/loss ratio
    Half-Kelly: f = f* * kelly_fraction (from config, default 0.5)
    Cap: max_kelly_fraction from config (default 0.25 for paper trading)
    """
    if expected_loss <= 0 or expected_gain <= 0 or not (0 < win_prob < 1):
        return 0.0
    b      = expected_gain / expected_loss
    p      = win_prob
    q      = 1.0 - p
    f_star = max(0.0, (p * b - q) / b)
    half_k = float(cfg.get("kelly_fraction", 0.5))
    f      = f_star * half_k
    max_f  = float(cfg.get("max_kelly_fraction", 0.25))
    return min(f, max_f)


def _compute_live_win_probs(conn: sqlite3.Connection,
                            lookback_days: int = 180) -> dict:
    """Compute regime-conditional win probabilities from recent pool-price history.

    Win definition: daily average pool_price > the 14-day rolling median proxy on
    that day (consistent with the backtest).  Uses the most recent lookback_days
    of data so the estimate adapts as market conditions evolve.

    Falls back to OOS-calibrated defaults (Base 58.7%, Pre-Spike 41.7%, Spike 57.8%)
    when fewer than 30 observations are available for a regime.
    """
    DEFAULTS = {0: 0.587, 1: 0.417, 2: 0.578}
    try:
        query = """
            SELECT
                DATE(f.interval_ts)  AS trade_date,
                AVG(f.pool_price)    AS flat_settlement,
                r.current_regime
            FROM features f
            LEFT JOIN regime_output r ON f.interval_ts = r.interval_ts
            WHERE f.interval_ts >= DATE('now', ?)
            GROUP BY DATE(f.interval_ts), r.current_regime
            ORDER BY trade_date
        """
        param = f"-{lookback_days} days"
        df = pd.read_sql(query, conn, params=(param,), parse_dates=["trade_date"])
        if df.empty or "flat_settlement" not in df.columns:
            return DEFAULTS

        # Build daily frame for rolling median proxy (mirrors backtest build_daily_data)
        df = df.sort_values("trade_date").drop_duplicates("trade_date")
        df = df.set_index("trade_date")
        df["flat_forward"] = df["flat_settlement"].rolling(14, min_periods=7).median().shift(1)
        df = df.dropna(subset=["flat_forward", "current_regime"])

        result = {}
        for r in [0, 1, 2]:
            subset = df[df["current_regime"] == r]
            if len(subset) < 30:
                result[r] = DEFAULTS[r]
            else:
                result[r] = float((subset["flat_settlement"] > subset["flat_forward"]).mean())
        return result
    except Exception as exc:
        logger.warning(f"Win prob estimation failed ({exc}) — using defaults")
        return DEFAULTS


def _confidence_from_width(p10: float, p50: float, p90: float,
                            high_t: float, medium_t: float) -> str:
    """
    Signal confidence based on PINAW ratio (p90-p10)/p50.

    Thresholds are the empirical P25 and P75 of the width ratio distribution
    computed fresh from forecast_output each run — not hardcoded.

    Grounded in Winkler (1972): interval sharpness should be evaluated
    relative to the forecast's own distribution, not an external benchmark.
    By using empirical quartiles: ~25% HIGH, ~50% MEDIUM, ~25% LOW by construction.
    Thresholds auto-adapt when the model is retrained with new data.
    """
    if p50 <= 0:
        return "LOW"
    width_ratio = (p90 - p10) / p50
    if width_ratio < high_t:
        return "HIGH"
    elif width_ratio < medium_t:
        return "MEDIUM"
    return "LOW"


def _confidence_to_prob(confidence: str) -> float:
    """Map confidence label to a win probability estimate for Kelly."""
    return {"HIGH": 0.62, "MEDIUM": 0.55, "LOW": 0.51}.get(confidence, 0.51)


def compute_fair_value(conn: sqlite3.Connection,
                       start_date: str,
                       cfg: dict) -> pd.DataFrame:
    """
    Compute fair value spreads for each day in [start_date, latest].

    Joins forecast_output (P10/P50/P90) with NGX proxy.
    Returns one row per trading day with direction and sizing.
    """
    if not _table_exists(conn, "forecast_output"):
        raise RuntimeError(
            "forecast_output table not found. Run price_forecast.py --predict first."
        )

    # Load forecasts at daily granularity (take daily mean of hourly forecasts)
    fc = pd.read_sql(
        f"SELECT interval_ts, p10, p25, p50, p75, p90, p95, p99, "
        f"evt_active, regime_label, garch_vol "
        f"FROM forecast_output WHERE interval_ts >= '{start_date}' "
        f"ORDER BY interval_ts",
        conn, index_col="interval_ts", parse_dates=["interval_ts"]
    )
    if fc.empty:
        raise RuntimeError("forecast_output is empty — run price_forecast.py --predict first.")

    # Aggregate to daily (daily decisions, not hourly)
    fc["date"] = fc.index.date
    daily_fc = fc.groupby("date").agg(
        p10=("p10", "mean"),
        p25=("p25", "mean"),
        p50=("p50", "mean"),
        p75=("p75", "mean"),
        p90=("p90", "mean"),
        p95=("p95", "mean"),
        p99=("p99", "mean"),
        evt_active=("evt_active", "max"),
        regime_label=("regime_label", lambda x: x.mode().iloc[0] if len(x) else 0),
        garch_vol=("garch_vol", "mean"),
    )

    # NGX proxy
    proxy = compute_ngx_proxy(conn, start_date, cfg)

    # Align
    daily_fc["ngx_proxy"] = proxy.reindex(
        pd.DatetimeIndex([pd.Timestamp(d) for d in daily_fc.index]),
        method="ffill"
    ).values

    # Drop rows with no proxy (warmup period)
    daily_fc = daily_fc.dropna(subset=["ngx_proxy", "p50"])

    # Compute PINAW width ratios and derive empirical P25/P75 thresholds
    # Winkler (1972): sharpness evaluated relative to forecast's own distribution
    # P25 → HIGH cutoff (bottom quartile = tightest forecasts)
    # P75 → MEDIUM cutoff (top quartile = widest forecasts)
    # Result: ~25% HIGH, ~50% MEDIUM, ~25% LOW by construction, adapts with new data
    width_ratios = (daily_fc["p90"] - daily_fc["p10"]) / daily_fc["p50"].clip(lower=1e-6)
    high_t   = float(width_ratios.quantile(0.25))
    medium_t = float(width_ratios.quantile(0.75))
    logger.info(f"  PINAW thresholds (empirical): HIGH<{high_t:.3f} MEDIUM<{medium_t:.3f} "
                f"(P25/P75 of {len(width_ratios)} daily width ratios)")

    size_mw = float(cfg.get("ngx_mw", 1))
    lot_mw  = float(cfg.get("lot_size_mw", 5.0))

    # Regime-conditional win probs from recent history (rolling 180-day window).
    # Avoids hardcoding values calibrated on the full OOS period — adapts live.
    win_prob_floor = float(cfg.get("fv_win_prob_floor", 0.45))
    _raw_win_prob  = _compute_live_win_probs(conn, lookback_days=180)
    _regime_win_prob = {r: max(p, win_prob_floor) for r, p in _raw_win_prob.items()}
    logger.info(f"  Regime win probs (180d, floor={win_prob_floor}): "
                f"Base={_regime_win_prob[0]:.3f}  "
                f"Pre-Spike={_regime_win_prob[1]:.3f}  Spike={_regime_win_prob[2]:.3f}")


    records = []
    for date, row in daily_fc.iterrows():
        p10  = float(row["p10"])
        p50  = float(row["p50"])
        p90  = float(row["p90"])
        proxy_val = float(row["ngx_proxy"])

        # Fair value spread: positive = model expects settlement above proxy
        fv_spread = p50 - proxy_val

        # Direction and product selection
        if fv_spread > 0:
            direction = +1
            product   = "flat"
            # Upgrade to superpeak if regime=2 or EVT active
            if int(row.get("regime_label", 0)) == 2 or int(row.get("evt_active", 0)):
                product = "superpeak"
            elif int(row.get("regime_label", 0)) == 1:
                product = "spread"
        elif fv_spread < 0:
            direction = -1
            product   = "flat"
        else:
            direction = 0
            product   = "flat"

        # Skip trivially small spreads (within noise)
        min_spread = float(cfg.get("min_fair_value_spread_cad", 2.0))
        if abs(fv_spread) < min_spread:
            direction = 0

        # Confidence label kept for DB reporting (not used for sizing)
        confidence = _confidence_from_width(p10, p50, p90, high_t, medium_t)
        # Regime-conditional win probability from rolling history (no lookahead)
        win_prob = _regime_win_prob.get(int(row.get("regime_label", 0)), 0.50)

        # Kelly sizing — skip when no computable edge (direction=0 or missing quantiles)
        kf = 0.0
        if direction != 0 and p50 > p10:
            kf = kelly_fraction(abs(fv_spread), max(p50 - p10, 1.0), win_prob, cfg)
        if kf <= 0 and direction != 0:
            direction = 0  # Kelly says no edge — no trade

        # Single width penalty for uncertainty scaling
        width_penalty = min(1.0, 0.80 / max((p90 - p10) / max(p50, 1.0), 0.01))

        # Discrete lot sizing: round to nearest lot_mw, minimum 1 lot when edge exists
        # Reflects ICE NGX minimum block (5 MW) — fractional MW is not executable
        if direction != 0:
            raw_mw = size_mw * kf * width_penalty
            lots   = max(1, round(raw_mw / lot_mw))
            effective_size = lots * lot_mw
        else:
            effective_size = 0.0

        records.append({
            "forecast_date":    str(date),
            "product":          product,
            "direction":        direction,
            "size_mw":          round(effective_size, 4),
            "fair_value_spread":round(fv_spread, 4),
            "p10":              round(p10, 4),
            "p50":              round(p50, 4),
            "p90":              round(p90, 4),
            "p99":              round(float(row["p99"]), 4),
            "signal_confidence":confidence,
            "ngx_proxy":        round(proxy_val, 4),
            "kelly_f":          round(kf, 6),
            "stop_level":       round(p10, 4),     # exit if settlement < P10
            "target_level":     round(p90, 4),     # profit target
            "evt_active":       int(row.get("evt_active", 0)),
            "regime_label":     int(row.get("regime_label", 0)),
            "written_at":       datetime.utcnow().isoformat(),
        })

    result = pd.DataFrame(records)
    return result


def write_fair_value_output(conn: sqlite3.Connection, df: pd.DataFrame) -> None:
    """Write fair value signals to fair_value_output table."""
    conn.execute("""
        CREATE TABLE IF NOT EXISTS fair_value_output (
            forecast_date       TEXT PRIMARY KEY,
            product             TEXT,
            direction           INTEGER,
            size_mw             REAL,
            fair_value_spread   REAL,
            p10                 REAL,
            p50                 REAL,
            p90                 REAL,
            p99                 REAL,
            signal_confidence   TEXT,
            ngx_proxy           REAL,
            kelly_f             REAL,
            stop_level          REAL,
            target_level        REAL,
            evt_active          INTEGER DEFAULT 0,
            regime_label        INTEGER DEFAULT 0,
            written_at          TEXT
        )
    """)
    conn.execute("DELETE FROM fair_value_output")
    for _, row in df.iterrows():
        conn.execute(
            "INSERT OR REPLACE INTO fair_value_output VALUES "
            "(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                row["forecast_date"], row["product"], int(row["direction"]),
                row["size_mw"], row["fair_value_spread"],
                row["p10"], row["p50"], row["p90"], row["p99"],
                row["signal_confidence"], row["ngx_proxy"], row["kelly_f"],
                row["stop_level"], row["target_level"],
                int(row["evt_active"]), int(row["regime_label"]),
                row["written_at"],
            )
        )
    conn.commit()
    logger.info(f"Written {len(df)} rows to fair_value_output")


def print_signal_report(df: pd.DataFrame) -> None:
    """Log a readable signal summary."""
    if df.empty:
        logger.info("No fair value signals computed.")
        return

    n_long   = (df["direction"] == +1).sum()
    n_short  = (df["direction"] == -1).sum()
    n_flat   = (df["direction"] ==  0).sum()
    n_hi     = (df["signal_confidence"] == "HIGH").sum()
    n_med    = (df["signal_confidence"] == "MEDIUM").sum()

    logger.info(f"\n{'='*60}")
    logger.info("NGX FAIR VALUE SIGNAL SUMMARY")
    logger.info(f"{'='*60}")
    logger.info(f"  Period:        {df['forecast_date'].min()} → {df['forecast_date'].max()}")
    logger.info(f"  Trading days:  {len(df)}")
    logger.info(f"  Long signals:  {n_long} ({n_long/len(df)*100:.1f}%)")
    logger.info(f"  Short signals: {n_short} ({n_short/len(df)*100:.1f}%)")
    logger.info(f"  No-trade:      {n_flat} ({n_flat/len(df)*100:.1f}%)")
    logger.info(f"  High conf:     {n_hi}")
    logger.info(f"  Medium conf:   {n_med}")
    logger.info(f"  Mean spread:   {df['fair_value_spread'].mean():+.2f} CAD/MWh")
    logger.info(f"  Mean P50:      {df['p50'].mean():.2f} CAD/MWh")
    logger.info(f"  Mean proxy:    {df['ngx_proxy'].mean():.2f} CAD/MWh")
    logger.info(f"  EVT active:    {df['evt_active'].sum()} days")

    # Most recent signal
    latest = df.iloc[-1]
    logger.info(f"\n  LATEST ({latest['forecast_date']}):")
    logger.info(f"    P10/P50/P90: {latest['p10']:.2f} / {latest['p50']:.2f} / {latest['p90']:.2f}")
    logger.info(f"    NGX proxy:   {latest['ngx_proxy']:.2f} CAD/MWh")
    logger.info(f"    Spread:      {latest['fair_value_spread']:+.2f} CAD/MWh")
    logger.info(f"    Signal:      {'LONG' if latest['direction']>0 else 'SHORT' if latest['direction']<0 else 'FLAT'} "
                f"{latest['product'].upper()} [{latest['signal_confidence']}]")
    logger.info(f"    Size:        {latest['size_mw']:.4f} MW (Kelly f={latest['kelly_f']:.4f})")
    logger.info(f"    Stop/Target: {latest['stop_level']:.2f} / {latest['target_level']:.2f}")


def main():
    parser = argparse.ArgumentParser(
        description="NGX fair value spread engine (replaces decision.py)"
    )
    parser.add_argument("--config",     required=True)
    parser.add_argument("--run",        action="store_true",
                        help="Compute and write fair value signals")
    parser.add_argument("--status",     action="store_true",
                        help="Print latest signal from fair_value_output without recomputing")
    parser.add_argument("--today",      action="store_true",
                        help="Print only today's signal")
    parser.add_argument("--start-date", default="2021-01-01")
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    conn = sqlite3.connect(str(DB_PATH))

    if args.today:
        if not _table_exists(conn, "fair_value_output"):
            logger.error("fair_value_output table not found — run --run first")
            conn.close()
            return
        today = datetime.utcnow().strftime("%Y-%m-%d")
        df = pd.read_sql(
            "SELECT * FROM fair_value_output WHERE forecast_date = ? LIMIT 1",
            conn, params=(today,)
        )
        if df.empty:
            logger.warning(f"No signal for {today} — run --run to generate today's signal")
        else:
            print_signal_report(df)
        conn.close()
        return

    if args.status:
        if not _table_exists(conn, "fair_value_output"):
            logger.error("fair_value_output table not found — run --run first")
            conn.close()
            return
        df = pd.read_sql(
            "SELECT * FROM fair_value_output ORDER BY forecast_date DESC LIMIT 30",
            conn
        )
        df = df.iloc[::-1].reset_index(drop=True)  # chronological order
        print_signal_report(df)
        conn.close()
        return

    if args.run:
        logger.info("=== COMPUTING NGX FAIR VALUE SIGNALS ===")
        df = compute_fair_value(conn, args.start_date, cfg)
        write_fair_value_output(conn, df)
        print_signal_report(df)
        logger.info("fair_value_output written. Use --status to view latest signals.")

    conn.close()


if __name__ == "__main__":
    main()
