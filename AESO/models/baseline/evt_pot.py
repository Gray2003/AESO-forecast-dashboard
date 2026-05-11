"""
models/baseline/evt_pot.py — EVT Peaks-Over-Threshold Baseline

Fits Generalised Pareto Distribution (GPD) to price tail exceedances.
This is the benchmark every other model must beat — if the ensemble
doesn't significantly outperform EVT-PoT, the added complexity isn't justified.

Key specs (from plan + tech ref + audit):
    - genpareto.fit(excesses, floc=0) — floc=0 MANDATORY for PoT
    - Threshold: 98th percentile rolling 90-day, cross-check with 95th
    - Mean Excess Function (MEF) plot for threshold validation
    - Hill estimator cross-check on tail index ξ
    - Brier score for spike probability (NOT crps_gaussian)
    - Walk-forward evaluation on 2021-present window

References:
    F1: Pickands (1975) — GPD derivation
    F2: Embrechts et al. (1997) — PoT methodology, MEF threshold selection
    F3: Weron (2006) — EVT applied to electricity prices

Usage:
    python models/baseline/evt_pot.py --config config/aeso_current.yaml --fit
    python models/baseline/evt_pot.py --config config/aeso_current.yaml --evaluate
    python models/baseline/evt_pot.py --config config/aeso_current.yaml --count-exceedances
    python models/baseline/evt_pot.py --config config/aeso_current.yaml --mef-plot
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
from scipy.stats import genpareto

DB_PATH = Path("data/sqlite/cache.db")


def load_prices(conn: sqlite3.Connection,
                start_date: str = "2021-01-01") -> pd.Series:
    """Load pool prices from SQLite historical data."""
    rows = conn.execute(
        "SELECT interval_ts, payload FROM raw_api "
        "WHERE source='pool_price_hist' AND interval_ts >= ? "
        "ORDER BY interval_ts",
        (start_date,)
    ).fetchall()

    data = {}
    for ts, payload_str in rows:
        try:
            p = json.loads(payload_str)
            data[pd.to_datetime(ts)] = float(p.get("pool_price", np.nan))
        except (json.JSONDecodeError, ValueError):
            continue

    prices = pd.Series(data, name="pool_price").sort_index().dropna()
    logger.info(f"Loaded {len(prices)} prices from {prices.index.min().date()} "
                f"to {prices.index.max().date()}")
    return prices


def compute_threshold(prices: pd.Series,
                      percentile: float = 98.0,
                      rolling_window_days: int = 90) -> pd.Series:
    """
    Compute rolling percentile threshold for PoT.

    Uses rolling 90-day window per plan spec. Falls back to global
    percentile where rolling window not yet available.
    """
    window = rolling_window_days * 24
    rolling_thresh = prices.rolling(window, min_periods=window // 2).quantile(
        percentile / 100.0
    )
    global_thresh = np.percentile(prices.dropna(), percentile)
    threshold = rolling_thresh.fillna(global_thresh)

    logger.info(f"Threshold p{percentile:.0f}: global={global_thresh:.2f}, "
                f"rolling mean={threshold.mean():.2f}")
    return threshold


def count_exceedances(prices: pd.Series, threshold: pd.Series) -> dict:
    """Count exceedances for threshold adequacy check."""
    exceedances = prices[prices > threshold]
    return {
        "total_hours": len(prices),
        "exceedance_hours": len(exceedances),
        "exceedance_pct": len(exceedances) / len(prices) * 100,
        "threshold_mean": float(threshold.mean()),
        "threshold_p50": float(threshold.median()),
        "max_exceedance": float((prices - threshold).clip(lower=0).max()),
    }


def mean_excess_function(prices: pd.Series,
                         n_thresholds: int = 100) -> tuple:
    """
    Compute Mean Excess Function for threshold validation.

    If MEF is approximately linear above the chosen threshold,
    GPD assumption holds. Non-linearity indicates misspecification.

    Ref: Embrechts et al. (1997) Chapter 6.

    Returns (thresholds_array, mean_excess_array).
    """
    sorted_prices = np.sort(prices.dropna().values)
    # Test thresholds from p50 to p99.5
    lower = np.percentile(sorted_prices, 50)
    upper = np.percentile(sorted_prices, 99.5)
    thresholds = np.linspace(lower, upper, n_thresholds)

    mean_excess = []
    for u in thresholds:
        excesses = sorted_prices[sorted_prices > u] - u
        if len(excesses) >= 10:
            mean_excess.append(np.mean(excesses))
        else:
            mean_excess.append(np.nan)

    return thresholds, np.array(mean_excess)


def assess_mef_linearity(thresholds: np.ndarray,
                         mean_excess: np.ndarray,
                         test_threshold: float) -> dict:
    """
    Assess whether MEF is approximately linear above test_threshold.

    Fits linear regression to MEF above the threshold and reports R².
    R² > 0.85 suggests GPD is appropriate; lower values indicate
    threshold misspecification.
    """
    mask = (thresholds >= test_threshold) & ~np.isnan(mean_excess)
    if mask.sum() < 5:
        return {"r_squared": 0.0, "linear": False, "n_points": int(mask.sum())}

    x = thresholds[mask]
    y = mean_excess[mask]

    # Simple linear regression
    x_mean = np.mean(x)
    y_mean = np.mean(y)
    ss_xy = np.sum((x - x_mean) * (y - y_mean))
    ss_xx = np.sum((x - x_mean) ** 2)
    ss_yy = np.sum((y - y_mean) ** 2)

    if ss_xx == 0 or ss_yy == 0:
        return {"r_squared": 0.0, "linear": False, "n_points": int(mask.sum())}

    r_squared = (ss_xy ** 2) / (ss_xx * ss_yy)
    slope = ss_xy / ss_xx

    return {
        "r_squared": round(float(r_squared), 4),
        "slope": round(float(slope), 4),
        "linear": r_squared > 0.85,
        "n_points": int(mask.sum()),
    }


def hill_estimator(prices: pd.Series, k: int = None) -> float:
    """
    Hill estimator for tail index ξ (shape parameter).

    Uses top k order statistics. Default k = sqrt(n).
    Positive ξ = fat tail (Fréchet), ξ ≈ 0 = exponential tail (Gumbel).

    Cross-check: Hill ξ should be close to GPD shape parameter c.
    """
    sorted_desc = np.sort(prices.dropna().values)[::-1]
    n = len(sorted_desc)

    if k is None:
        k = int(np.sqrt(n))
    k = min(k, n - 1)

    if k < 10:
        logger.warning(f"Hill estimator: k={k} too small for reliable estimate")
        return 0.0

    # Hill estimator: (1/k) * sum(log(X_(i)) - log(X_(k+1))) for i=1..k
    log_top_k = np.log(sorted_desc[:k])
    log_k_plus_1 = np.log(sorted_desc[k])
    xi_hill = np.mean(log_top_k - log_k_plus_1)

    return xi_hill


def fit_gpd(prices: pd.Series,
            threshold: pd.Series) -> dict:
    """
    Fit Generalised Pareto Distribution to threshold exceedances.

    CRITICAL: floc=0 is mandatory for PoT. Without it, scipy estimates
    a non-zero location parameter, which is physically impossible for
    threshold exceedances (they must start at 0).

    Ref: Pickands (1975) F1.
    """
    # Align threshold to prices
    aligned_thresh = threshold.reindex(prices.index, method='ffill')

    # Extract exceedances
    mask = prices > aligned_thresh
    excesses = (prices[mask] - aligned_thresh[mask]).values

    if len(excesses) < 50:
        raise ValueError(f"Only {len(excesses)} exceedances — need at least 50 "
                         f"for stable GPD fit. Lower the threshold percentile.")

    # Fit GPD with floc=0 (MANDATORY)
    c, loc, scale = genpareto.fit(excesses, floc=0)
    assert loc == 0.0, f"GPD location must be 0, got {loc}"

    # Hill cross-check
    xi_hill = hill_estimator(prices)

    logger.info(f"GPD fit: ξ (shape)={c:.4f}, σ (scale)={scale:.2f}, "
                f"loc={loc} (forced)")
    logger.info(f"  Exceedances: {len(excesses)}")
    logger.info(f"  Hill estimator ξ={xi_hill:.4f} (cross-check)")
    logger.info(f"  ξ agreement: {'GOOD' if abs(c - xi_hill) < 0.2 else 'DIVERGENT'}")

    # Goodness of fit: Kolmogorov-Smirnov test
    from scipy.stats import kstest
    ks_stat, ks_p = kstest(excesses, 'genpareto', args=(c, 0, scale))

    logger.info(f"  KS test: stat={ks_stat:.4f}, p={ks_p:.4f} "
                f"({'PASS' if ks_p > 0.05 else 'FAIL — consider different threshold'})")

    return {
        "xi": round(float(c), 6),
        "sigma": round(float(scale), 4),
        "loc": 0.0,
        "n_exceedances": int(len(excesses)),
        "threshold_mean": round(float(aligned_thresh.mean()), 2),
        "xi_hill": round(float(xi_hill), 4),
        "xi_agreement": abs(c - xi_hill) < 0.2,
        "ks_stat": round(float(ks_stat), 4),
        "ks_pvalue": round(float(ks_p), 4),
        "ks_pass": ks_p > 0.05,
    }


def predict_spike_probability(price: float,
                              threshold: float,
                              xi: float,
                              sigma: float,
                              exceedance_rate: float) -> float:
    """
    Predict probability that next price exceeds threshold.

    P(X > x) = P(X > u) * P(X > x | X > u)
             = exceedance_rate * (1 - GPD_cdf(x - u))

    For prices already above threshold, returns the conditional
    exceedance probability for the next interval.
    """
    if price <= threshold:
        # Below threshold — use unconditional exceedance rate
        return exceedance_rate

    # Above threshold — GPD tail probability
    excess = price - threshold
    gpd_survival = 1.0 - genpareto.cdf(excess, xi, loc=0, scale=sigma)
    return exceedance_rate * gpd_survival


def walk_forward_evaluate(prices: pd.Series,
                          percentile: float = 98.0,
                          train_window_days: int = 365,
                          step_hours: int = 24 * 7) -> dict:
    """
    Walk-forward evaluation of EVT-PoT spike predictions.

    Train on rolling window, predict next step, score with Brier score.
    Uses properscoring.brier_score() per plan spec (NOT crps_gaussian).
    """
    try:
        from properscoring import brier_score
    except ImportError:
        logger.warning("properscoring not installed, using manual Brier score")
        brier_score = None

    train_window = train_window_days * 24
    n = len(prices)

    if n < train_window + step_hours:
        raise ValueError(f"Not enough data: {n} hours, need {train_window + step_hours}")

    actuals = []
    forecasts = []
    timestamps = []
    gpd_params_history = []

    eval_start = train_window
    eval_points = list(range(eval_start, n - step_hours, step_hours))

    logger.info(f"Walk-forward: {len(eval_points)} evaluation points, "
                f"train_window={train_window_days}d, step={step_hours}h")

    for i, t in enumerate(eval_points):
        # Training window
        train_prices = prices.iloc[t - train_window:t]

        # Threshold on training data only (no leakage)
        threshold = np.percentile(train_prices, percentile)
        excesses = train_prices[train_prices > threshold] - threshold

        if len(excesses) < 30:
            continue

        # Fit GPD
        try:
            c, loc, scale = genpareto.fit(excesses.values, floc=0)
        except Exception:
            continue

        exceedance_rate = len(excesses) / len(train_prices)

        # Predict next step
        test_prices = prices.iloc[t:t + step_hours]
        test_threshold = threshold  # Use training threshold

        for j, (ts, price) in enumerate(test_prices.items()):
            prob = predict_spike_probability(
                price=prices.iloc[t - 1 + j] if t - 1 + j >= 0 else price,
                threshold=test_threshold,
                xi=c,
                sigma=scale,
                exceedance_rate=exceedance_rate,
            )
            actual = 1.0 if price > test_threshold else 0.0
            forecasts.append(prob)
            actuals.append(actual)
            timestamps.append(ts)

        if (i + 1) % 50 == 0:
            logger.info(f"  Eval point {i+1}/{len(eval_points)}")

    actuals = np.array(actuals)
    forecasts = np.array(forecasts)

    # Brier score (lower is better, 0 = perfect)
    if brier_score is not None:
        # properscoring convention: brier_score(obs, forecast)
        # Returns negative value (higher=better), so negate for standard convention
        bs = -np.mean(brier_score(actuals, forecasts))
    else:
        # Manual: mean((forecast - actual)^2)
        bs = np.mean((forecasts - actuals) ** 2)

    # Reliability metrics
    spike_rate = np.mean(actuals)
    forecast_mean = np.mean(forecasts)
    n_eval = len(actuals)

    # Calibration: bin forecasts and check actual rates
    calibration = compute_calibration(actuals, forecasts)

    logger.info(f"Walk-forward results:")
    logger.info(f"  Brier score: {bs:.6f} (lower=better)")
    logger.info(f"  Evaluation hours: {n_eval}")
    logger.info(f"  Actual spike rate: {spike_rate:.4f}")
    logger.info(f"  Mean forecast: {forecast_mean:.4f}")
    logger.info(f"  Calibration error: {calibration['mean_cal_error']:.4f}")

    return {
        "brier_score": round(float(bs), 6),
        "n_eval_hours": int(n_eval),
        "actual_spike_rate": round(float(spike_rate), 4),
        "mean_forecast": round(float(forecast_mean), 4),
        "calibration": calibration,
        "percentile": percentile,
        "train_window_days": train_window_days,
    }


def compute_calibration(actuals: np.ndarray,
                        forecasts: np.ndarray,
                        n_bins: int = 10) -> dict:
    """
    Compute calibration (reliability) of probability forecasts.

    Bins forecasts and compares mean forecast vs actual rate per bin.
    """
    bin_edges = np.linspace(0, 1, n_bins + 1)
    bin_errors = []

    for i in range(n_bins):
        mask = (forecasts >= bin_edges[i]) & (forecasts < bin_edges[i + 1])
        if mask.sum() > 0:
            bin_forecast = np.mean(forecasts[mask])
            bin_actual = np.mean(actuals[mask])
            bin_errors.append(abs(bin_forecast - bin_actual))

    mean_cal_error = np.mean(bin_errors) if bin_errors else 1.0

    return {
        "mean_cal_error": round(float(mean_cal_error), 4),
        "n_bins_populated": len(bin_errors),
    }


def store_results(conn: sqlite3.Connection,
                  gpd_params: dict,
                  eval_results: dict,
                  percentile: float) -> None:
    """Store EVT-PoT results for downstream model comparison."""
    conn.execute("""
        CREATE TABLE IF NOT EXISTS evt_evaluation (
            evaluated_at    TEXT PRIMARY KEY,
            percentile      REAL,
            xi              REAL,
            sigma           REAL,
            n_exceedances   INTEGER,
            ks_pvalue       REAL,
            brier_score     REAL,
            n_eval_hours    INTEGER,
            actual_spike_rate REAL,
            calibration_error REAL,
            params_json     TEXT
        )
    """)

    now = datetime.utcnow().isoformat()
    conn.execute(
        "INSERT OR REPLACE INTO evt_evaluation VALUES (?,?,?,?,?,?,?,?,?,?,?)",
        (
            now,
            percentile,
            gpd_params["xi"],
            gpd_params["sigma"],
            gpd_params["n_exceedances"],
            gpd_params["ks_pvalue"],
            eval_results.get("brier_score", None),
            eval_results.get("n_eval_hours", 0),
            eval_results.get("actual_spike_rate", 0),
            eval_results.get("calibration", {}).get("mean_cal_error", 0),
            json.dumps({**gpd_params, **eval_results}, default=str),
        )
    )
    conn.commit()
    logger.info(f"Results stored in evt_evaluation table")


def print_summary(gpd_params: dict, eval_results: dict = None,
                  mef_assessment: dict = None) -> None:
    """Print formatted EVT-PoT summary."""
    try:
        from rich.console import Console
        from rich.table import Table
        from rich.panel import Panel
        console = Console()
    except ImportError:
        print(f"\n=== EVT-PoT Results ===")
        print(f"GPD: ξ={gpd_params['xi']}, σ={gpd_params['sigma']}")
        if eval_results:
            print(f"Brier: {eval_results['brier_score']}")
        return

    console.print("\n")
    console.print(Panel.fit(
        "[bold cyan]EVT Peaks-Over-Threshold Baseline[/bold cyan]\n"
        "Benchmark for ensemble model comparison",
        border_style="cyan"
    ))

    # GPD parameters
    t = Table(title="GPD Fit Parameters", show_lines=True)
    t.add_column("Parameter", style="bold")
    t.add_column("Value", justify="right")
    t.add_column("Status")

    xi = gpd_params["xi"]
    tail_type = "Fat tail (Fréchet)" if xi > 0 else "Thin tail (Weibull)" if xi < 0 else "Exponential (Gumbel)"
    xi_color = "green" if xi > 0 else "yellow"

    t.add_row("ξ (shape)", f"{xi:.4f}", f"[{xi_color}]{tail_type}[/{xi_color}]")
    t.add_row("σ (scale)", f"{gpd_params['sigma']:.2f}", "")
    t.add_row("Exceedances", str(gpd_params["n_exceedances"]),
              f"[green]OK[/green]" if gpd_params["n_exceedances"] >= 1500 else "[yellow]LOW[/yellow]")
    t.add_row("Threshold (mean)", f"${gpd_params['threshold_mean']:.2f}/MWh", "")

    # Hill cross-check
    hill_ok = gpd_params.get("xi_agreement", False)
    t.add_row("Hill ξ (cross-check)", f"{gpd_params.get('xi_hill', 0):.4f}",
              f"[green]AGREES[/green]" if hill_ok else "[red]DIVERGENT[/red]")

    # KS test
    ks_ok = gpd_params.get("ks_pass", False)
    t.add_row("KS test p-value", f"{gpd_params.get('ks_pvalue', 0):.4f}",
              f"[green]PASS[/green]" if ks_ok else "[red]FAIL[/red]")

    console.print(t)

    # MEF assessment
    if mef_assessment:
        mef_ok = mef_assessment.get("linear", False)
        console.print(f"\n[bold]MEF Linearity Check[/bold]")
        console.print(f"  R² = {mef_assessment.get('r_squared', 0):.4f} "
                      f"({'[green]LINEAR — GPD valid[/green]' if mef_ok else '[red]NON-LINEAR — threshold may need adjustment[/red]'})")

    # Walk-forward evaluation
    if eval_results:
        console.print(f"\n[bold]Walk-Forward Evaluation[/bold]")

        t2 = Table(show_lines=True)
        t2.add_column("Metric", style="bold")
        t2.add_column("Value", justify="right")
        t2.add_column("Interpretation")

        bs = eval_results["brier_score"]
        bs_color = "green" if bs < 0.02 else "yellow" if bs < 0.05 else "red"
        t2.add_row("Brier Score", f"{bs:.6f}",
                   f"[{bs_color}]{'GOOD' if bs < 0.02 else 'OK' if bs < 0.05 else 'POOR'}[/{bs_color}]")
        t2.add_row("Eval Hours", str(eval_results["n_eval_hours"]), "")
        t2.add_row("Actual Spike Rate", f"{eval_results['actual_spike_rate']:.4f}", "")
        t2.add_row("Mean Forecast", f"{eval_results['mean_forecast']:.4f}", "")

        cal = eval_results.get("calibration", {})
        cal_err = cal.get("mean_cal_error", 1.0)
        cal_color = "green" if cal_err < 0.05 else "yellow" if cal_err < 0.1 else "red"
        t2.add_row("Calibration Error", f"{cal_err:.4f}",
                   f"[{cal_color}]{'WELL-CALIBRATED' if cal_err < 0.05 else 'ACCEPTABLE' if cal_err < 0.1 else 'MISCALIBRATED'}[/{cal_color}]")

        console.print(t2)

    console.print("\n[dim]This is the baseline — ensemble must beat this Brier score.[/dim]\n")


def main():
    parser = argparse.ArgumentParser(description="EVT-PoT Baseline Model")
    parser.add_argument("--config", required=True, help="Path to market config YAML")
    parser.add_argument("--fit", action="store_true", help="Fit GPD and show parameters")
    parser.add_argument("--evaluate", action="store_true", help="Walk-forward Brier score evaluation")
    parser.add_argument("--count-exceedances", action="store_true", help="Count exceedances at threshold")
    parser.add_argument("--mef-plot", action="store_true", help="MEF linearity assessment")
    parser.add_argument("--percentile", type=float, default=98.0,
                        help="Threshold percentile (default: 98)")
    parser.add_argument("--start-date", type=str, default="2021-01-01",
                        help="Training start date (default: 2021)")
    parser.add_argument("--compare-thresholds", action="store_true",
                        help="Compare p95 vs p98 thresholds")

    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.unsafe_load(f)

    conn = sqlite3.connect(str(DB_PATH))
    prices = load_prices(conn, start_date=args.start_date)

    if args.count_exceedances:
        for pct in [95.0, 98.0]:
            thresh = compute_threshold(prices, percentile=pct)
            info = count_exceedances(prices, thresh)
            print(f"\np{pct:.0f} threshold:")
            for k, v in info.items():
                print(f"  {k}: {v}")
        conn.close()
        return

    if args.mef_plot:
        thresholds, mean_excess = mean_excess_function(prices)
        for pct in [95.0, 98.0]:
            test_thresh = np.percentile(prices.dropna(), pct)
            assessment = assess_mef_linearity(thresholds, mean_excess, test_thresh)
            print(f"\nMEF linearity at p{pct:.0f} (${test_thresh:.2f}/MWh):")
            for k, v in assessment.items():
                print(f"  {k}: {v}")
        conn.close()
        return

    if args.compare_thresholds:
        for pct in [95.0, 98.0]:
            print(f"\n{'='*60}")
            print(f"THRESHOLD: p{pct:.0f}")
            print(f"{'='*60}")
            thresh = compute_threshold(prices, percentile=pct)
            gpd_params = fit_gpd(prices, thresh)
            eval_results = walk_forward_evaluate(prices, percentile=pct)
            print_summary(gpd_params, eval_results)
            store_results(conn, gpd_params, eval_results, pct)
        conn.close()
        return

    # Default: fit + optional evaluate
    threshold = compute_threshold(prices, percentile=args.percentile)

    # MEF assessment
    thresholds_arr, mean_excess = mean_excess_function(prices)
    test_thresh = np.percentile(prices.dropna(), args.percentile)
    mef_assessment = assess_mef_linearity(thresholds_arr, mean_excess, test_thresh)

    # Fit GPD
    gpd_params = fit_gpd(prices, threshold)

    eval_results = None
    if args.evaluate or args.fit:
        eval_results = walk_forward_evaluate(prices, percentile=args.percentile)
        store_results(conn, gpd_params, eval_results, args.percentile)

    print_summary(gpd_params, eval_results, mef_assessment)
    conn.close()


if __name__ == "__main__":
    main()
