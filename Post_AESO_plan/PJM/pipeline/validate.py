"""
pipeline/validate.py — Pre-Estimation Validation Suite

One-time script run during setup (Week 2). Performs all non-negotiable
pre-estimation checks before any model estimation. Skipping these causes
silent errors downstream.

Tests:
    1. ADF/KPSS stationarity tests on all input series
    2. Fractional differencing order estimation (fracdiff)
    3. Bai-Perron structural break test (validates 2017/2018/2021 breaks)
    4. Feature leakage audit (available_at > bid_deadline check)
    5. Data coverage report per source
    6. Spike regime sample size check (data sufficiency for RPCMCI)

References:
    B1: Dickey & Fuller (1979) — ADF test
    B2: Kwiatkowski et al. (1992) — KPSS test
    B3: Granger & Joyeux (1980) — Fractional differencing
    B4: Bai & Perron (1998) — Structural break detection
    B5: Bai & Perron (2003) — Computational procedures

Usage:
    python pipeline/validate.py --config config/aeso_current.yaml
    python pipeline/validate.py --config config/aeso_current.yaml --check-leakage
    python pipeline/validate.py --config config/aeso_current.yaml --coverage-only
"""

import argparse
import json
import sqlite3
import warnings
from collections import OrderedDict
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from loguru import logger

# Suppress KPSS interpolation warnings (we handle them explicitly)
warnings.filterwarnings("ignore", message=".*p-value is smaller than.*")
warnings.filterwarnings("ignore", message=".*p-value is greater than.*")

DB_PATH = Path("data/sqlite/cache.db")


def load_pool_price_series(conn: sqlite3.Connection) -> pd.Series:
    """
    Load hourly pool prices as a datetime-indexed pandas Series.
    Source: pool_price_hist from backfill_aeso.py.
    """
    rows = conn.execute(
        "SELECT interval_ts, payload FROM raw_api "
        "WHERE source='pool_price_hist' ORDER BY interval_ts"
    ).fetchall()

    if not rows:
        logger.warning("No pool_price_hist data found in SQLite")
        return pd.Series(dtype=float)

    timestamps = []
    prices = []
    for ts, payload_str in rows:
        try:
            payload = json.loads(payload_str)
            price = float(payload.get("pool_price", np.nan))
            timestamps.append(pd.to_datetime(ts))
            prices.append(price)
        except (json.JSONDecodeError, ValueError, TypeError):
            continue

    series = pd.Series(prices, index=pd.DatetimeIndex(timestamps), name="pool_price")
    series = series[~series.index.duplicated(keep='last')]
    series = series.sort_index()
    return series


def load_ail_series(conn: sqlite3.Connection) -> pd.Series:
    """Load hourly Alberta Internal Load as datetime-indexed Series."""
    rows = conn.execute(
        "SELECT interval_ts, payload FROM raw_api "
        "WHERE source='ail_hist' ORDER BY interval_ts"
    ).fetchall()

    if not rows:
        logger.warning("No ail_hist data found in SQLite")
        return pd.Series(dtype=float)

    timestamps = []
    loads = []
    for ts, payload_str in rows:
        try:
            payload = json.loads(payload_str)
            load_val = float(payload.get("alberta_internal_load", np.nan))
            timestamps.append(pd.to_datetime(ts))
            loads.append(load_val)
        except (json.JSONDecodeError, ValueError, TypeError):
            continue

    series = pd.Series(loads, index=pd.DatetimeIndex(timestamps), name="ail")
    series = series[~series.index.duplicated(keep='last')]
    series = series.sort_index()
    return series


def load_gas_generation_series(conn: sqlite3.Connection) -> pd.Series:
    """Load hourly total gas generation from CSD historical data."""
    rows = conn.execute(
        "SELECT interval_ts, payload FROM raw_api "
        "WHERE source='csd_hist' ORDER BY interval_ts"
    ).fetchall()

    if not rows:
        logger.warning("No csd_hist data found in SQLite")
        return pd.Series(dtype=float)

    timestamps = []
    gas_vols = []
    for ts, payload_str in rows:
        try:
            payload = json.loads(payload_str)
            fuel_types = payload.get("fuel_types", {})
            gas_vol = fuel_types.get("GAS", {}).get("volume", 0.0)
            timestamps.append(pd.to_datetime(ts))
            gas_vols.append(gas_vol)
        except (json.JSONDecodeError, ValueError, TypeError):
            continue

    series = pd.Series(gas_vols, index=pd.DatetimeIndex(timestamps), name="gas_gen")
    series = series[~series.index.duplicated(keep='last')]
    series = series.sort_index()
    return series


def load_wind_generation_series(conn: sqlite3.Connection) -> pd.Series:
    """Load hourly total wind generation from CSD historical data."""
    rows = conn.execute(
        "SELECT interval_ts, payload FROM raw_api "
        "WHERE source='csd_hist' ORDER BY interval_ts"
    ).fetchall()

    if not rows:
        return pd.Series(dtype=float)

    timestamps = []
    wind_vols = []
    for ts, payload_str in rows:
        try:
            payload = json.loads(payload_str)
            fuel_types = payload.get("fuel_types", {})
            wind_vol = fuel_types.get("WIND", {}).get("volume", 0.0)
            timestamps.append(pd.to_datetime(ts))
            wind_vols.append(wind_vol)
        except (json.JSONDecodeError, ValueError, TypeError):
            continue

    series = pd.Series(wind_vols, index=pd.DatetimeIndex(timestamps), name="wind_gen")
    series = series[~series.index.duplicated(keep='last')]
    series = series.sort_index()
    return series


def load_total_generation_series(conn: sqlite3.Connection) -> pd.Series:
    """Load hourly total generation from CSD historical data."""
    rows = conn.execute(
        "SELECT interval_ts, payload FROM raw_api "
        "WHERE source='csd_hist' ORDER BY interval_ts"
    ).fetchall()

    if not rows:
        return pd.Series(dtype=float)

    timestamps = []
    totals = []
    for ts, payload_str in rows:
        try:
            payload = json.loads(payload_str)
            total = float(payload.get("total_generation", 0.0))
            timestamps.append(pd.to_datetime(ts))
            totals.append(total)
        except (json.JSONDecodeError, ValueError, TypeError):
            continue

    series = pd.Series(totals, index=pd.DatetimeIndex(timestamps), name="total_gen")
    series = series[~series.index.duplicated(keep='last')]
    series = series.sort_index()
    return series


def run_stationarity_tests(series_dict: dict, alpha: float = 0.05) -> pd.DataFrame:
    """
    Run ADF and KPSS on each series. Require BOTH to agree.

    Decision matrix:
        ADF reject + KPSS fail-to-reject → Stationary (PASS)
        ADF fail    + KPSS reject        → Non-stationary (FAIL)
        ADF reject  + KPSS reject        → Trend-stationary (INVESTIGATE)
        ADF fail    + KPSS fail-to-reject → Near unit root (INVESTIGATE)

    Per plan Section 5.1: autolag="AIC" is critical for electricity data.
    Ref: B1 (Dickey & Fuller 1979), B2 (Kwiatkowski et al. 1992).
    """
    from statsmodels.tsa.stattools import adfuller, kpss

    results = []
    for name, series in series_dict.items():
        s = series.dropna()
        if len(s) < 100:
            results.append({
                "series": name, "n_obs": len(s),
                "adf_stat": np.nan, "adf_p": np.nan, "adf_lags": np.nan,
                "kpss_stat": np.nan, "kpss_p": np.nan,
                "verdict": "INSUFFICIENT DATA"
            })
            continue

        # ADF: H0 = unit root. Reject → stationary.
        # autolag="AIC" — critical for electricity data with seasonal lags (Issue #19)
        try:
            adf_stat, adf_p, adf_lags, adf_nobs, *_ = adfuller(s, autolag="AIC")
        except Exception as e:
            logger.warning(f"ADF failed for {name}: {e}")
            adf_stat, adf_p, adf_lags = np.nan, np.nan, np.nan

        # KPSS: H0 = stationary. Reject → non-stationary.
        try:
            kpss_stat, kpss_p, kpss_lags, kpss_crit = kpss(s, nlags="auto")
        except Exception as e:
            logger.warning(f"KPSS failed for {name}: {e}")
            kpss_stat, kpss_p = np.nan, np.nan

        # Decision matrix
        adf_reject = (adf_p < alpha) if not np.isnan(adf_p) else False
        kpss_reject = (kpss_p < alpha) if not np.isnan(kpss_p) else False

        if adf_reject and not kpss_reject:
            verdict = "STATIONARY"
        elif not adf_reject and kpss_reject:
            verdict = "NON-STATIONARY"
        elif adf_reject and kpss_reject:
            verdict = "TREND-STATIONARY"
        else:
            verdict = "NEAR-UNIT-ROOT"

        results.append({
            "series": name,
            "n_obs": len(s),
            "adf_stat": round(adf_stat, 4) if not np.isnan(adf_stat) else np.nan,
            "adf_p": round(adf_p, 6) if not np.isnan(adf_p) else np.nan,
            "adf_lags": int(adf_lags) if not np.isnan(adf_lags) else np.nan,
            "kpss_stat": round(kpss_stat, 4) if not np.isnan(kpss_stat) else np.nan,
            "kpss_p": round(kpss_p, 4) if not np.isnan(kpss_p) else np.nan,
            "verdict": verdict,
        })

    return pd.DataFrame(results)


def _gph_estimator(series: np.ndarray, bandwidth: float = 0.5) -> float:
    """
    Geweke-Porter-Hudak (GPH) log-periodogram estimator for d.

    This is the standard semiparametric estimator for the long-memory
    parameter d. Uses the lowest-frequency ordinates of the periodogram.

    bandwidth: fraction of frequencies to use (0.5 = sqrt(n) ordinates).
    Ref: Geweke & Porter-Hudak (1983), validated by B3 (Granger & Joyeux 1980).
    """
    n = len(series)
    # Compute periodogram
    fft_vals = np.fft.rfft(series - np.mean(series))
    periodogram = (np.abs(fft_vals) ** 2) / n

    # Use m = n^bandwidth lowest frequencies (exclude DC component)
    m = int(n ** bandwidth)
    m = max(m, 10)  # minimum 10 ordinates
    m = min(m, len(periodogram) - 1)

    # Frequencies
    j = np.arange(1, m + 1)
    freq = 2.0 * np.pi * j / n

    # Log-periodogram regression: log(I(wj)) = c - 2d * log|2*sin(wj/2)| + error
    y = np.log(periodogram[1:m + 1] + 1e-12)  # avoid log(0)
    x = -2.0 * np.log(np.abs(2.0 * np.sin(freq / 2.0)))

    # OLS regression
    x_mean = np.mean(x)
    y_mean = np.mean(y)
    d_hat = np.sum((x - x_mean) * (y - y_mean)) / np.sum((x - x_mean) ** 2)

    return d_hat


def estimate_fractional_d(series_dict: dict) -> pd.DataFrame:
    """
    Estimate fractional differencing order d for each series using the
    GPH log-periodogram estimator.

    d < 0.0: Anti-persistent (mean-reverting faster than white noise)
    d ∈ [0, 0.5): Long-memory but stationary — apply fractional differencing
    d ∈ [0.5, 1.0): Borderline — fractional diff recommended
    d >= 1.0: Non-stationary — hard first-differencing required

    Falls back to GPH estimator since fracdiff requires Python <3.10.
    Ref: B3 (Granger & Joyeux 1980).
    """
    results = []
    for name, series in series_dict.items():
        s = series.dropna()
        if len(s) < 500:
            results.append({
                "series": name, "d_opt": np.nan,
                "interpretation": "INSUFFICIENT DATA"
            })
            continue

        try:
            d_opt = _gph_estimator(s.values, bandwidth=0.5)

            if d_opt < 0.0:
                interp = "ANTI-PERSISTENT (d<0) — no differencing needed"
            elif d_opt < 0.5:
                interp = "LONG-MEMORY STATIONARY — use fractional diff"
            elif d_opt < 1.0:
                interp = "BORDERLINE — fractional diff recommended"
            else:
                interp = "NON-STATIONARY — hard diff required"

            results.append({
                "series": name,
                "d_opt": round(d_opt, 4),
                "interpretation": interp,
            })

        except Exception as e:
            logger.warning(f"GPH estimator failed for {name}: {e}")
            results.append({
                "series": name, "d_opt": np.nan,
                "interpretation": f"ERROR: {e}"
            })

    return pd.DataFrame(results)


def detect_structural_breaks(price_series: pd.Series,
                             known_breaks: list = None,
                             window_hours: int = 2160) -> dict:
    """
    Detect structural breaks in the pool price series.

    Uses a CUSUM-based approach as a practical proxy for the full Bai-Perron
    dynamic programming algorithm. Tests for mean shifts in rolling windows,
    then cross-references against known regulatory dates.

    Known AESO break dates (from plan Section 5.1):
        - 2017-01-01: Carbon Levy introduction (C5, H4)
        - 2018-11-01: Carbon Tax repeal / market rule changes
        - 2021-01-01: Post-COVID demand recovery + gas price surge

    Ref: B4 (Bai & Perron 1998), B5 (Bai & Perron 2003).

    Parameters:
        price_series: Hourly pool prices
        known_breaks: List of date strings to validate
        window_hours: Rolling window size (default ~90 days)
    """
    if known_breaks is None:
        known_breaks = ["2017-01-01", "2018-11-01", "2021-01-01"]

    s = price_series.dropna()
    if len(s) < window_hours * 2:
        logger.warning("Insufficient data for structural break detection")
        return {"detected": [], "known_validated": {}}

    # Compute rolling mean and variance
    rolling_mean = s.rolling(window=window_hours, min_periods=window_hours // 2).mean()
    rolling_std = s.rolling(window=window_hours, min_periods=window_hours // 2).std()

    # CUSUM statistic: cumulative sum of deviations from overall mean
    overall_mean = s.mean()
    cusum = (s - overall_mean).cumsum()
    cusum_normalized = cusum / s.std()

    # Detect break candidates: points where CUSUM slope changes sign significantly
    # Use gradient of CUSUM with smoothing
    cusum_smooth = cusum_normalized.rolling(window=720, min_periods=360).mean()
    cusum_grad = cusum_smooth.diff(periods=720)

    # Find zero-crossings of CUSUM gradient (sign changes)
    detected_breaks = []
    if len(cusum_grad.dropna()) > 0:
        sign_changes = np.diff(np.sign(cusum_grad.dropna().values))
        change_indices = np.where(np.abs(sign_changes) > 1)[0]

        # Convert to dates and cluster nearby breaks (within 90 days)
        grad_clean = cusum_grad.dropna()
        for idx in change_indices:
            if idx < len(grad_clean):
                break_date = grad_clean.index[idx]
                # Check if this break is far enough from existing ones
                is_new = True
                for existing in detected_breaks:
                    if abs((break_date - existing).total_seconds()) < 90 * 86400:
                        is_new = False
                        break
                if is_new:
                    detected_breaks.append(break_date)

    # Validate known breaks: check if rolling mean differs significantly
    # before and after each known break date
    known_validated = {}
    for break_str in known_breaks:
        break_date = pd.Timestamp(break_str)
        if break_date < s.index.min() or break_date > s.index.max():
            known_validated[break_str] = {
                "status": "OUT OF RANGE",
                "mean_before": np.nan,
                "mean_after": np.nan,
                "t_stat": np.nan,
            }
            continue

        # Compare 90-day windows before and after
        before = s[(s.index >= break_date - pd.Timedelta(days=90)) &
                   (s.index < break_date)]
        after = s[(s.index >= break_date) &
                  (s.index < break_date + pd.Timedelta(days=90))]

        if len(before) < 100 or len(after) < 100:
            known_validated[break_str] = {
                "status": "INSUFFICIENT DATA",
                "mean_before": np.nan,
                "mean_after": np.nan,
                "t_stat": np.nan,
            }
            continue

        # Welch's t-test for difference in means
        from scipy import stats
        t_stat, p_value = stats.ttest_ind(before.values, after.values,
                                          equal_var=False)

        mean_before = before.mean()
        mean_after = after.mean()
        pct_change = ((mean_after - mean_before) / mean_before) * 100

        validated = p_value < 0.01  # Strict significance
        known_validated[break_str] = {
            "status": "CONFIRMED" if validated else "NOT SIGNIFICANT",
            "mean_before": round(mean_before, 2),
            "mean_after": round(mean_after, 2),
            "pct_change": round(pct_change, 1),
            "t_stat": round(t_stat, 3),
            "p_value": round(p_value, 6),
        }

    return {
        "detected_count": len(detected_breaks),
        "detected_dates": [str(d.date()) for d in detected_breaks[:10]],
        "known_validated": known_validated,
        "cusum_range": (round(float(cusum_normalized.min()), 2),
                        round(float(cusum_normalized.max()), 2)),
    }


def data_coverage_report(conn: sqlite3.Connection) -> pd.DataFrame:
    """
    Report data availability per source in SQLite cache.
    Checks row counts, date ranges, and gaps.
    """
    sources = conn.execute(
        "SELECT DISTINCT source FROM raw_api ORDER BY source"
    ).fetchall()

    results = []
    for (source,) in sources:
        row = conn.execute(
            "SELECT COUNT(*), MIN(interval_ts), MAX(interval_ts) "
            "FROM raw_api WHERE source=?", (source,)
        ).fetchone()
        count, min_ts, max_ts = row

        results.append({
            "source": source,
            "rows": count,
            "min_date": min_ts,
            "max_date": max_ts,
        })

    return pd.DataFrame(results)


def spike_sample_check(price_series: pd.Series,
                       spike_percentile: float = 98.0,
                       min_spikes: int = 3000) -> dict:
    """
    Count spike-regime intervals in training data.

    Per plan Section 10 (Week 2): At ~2% spike rate in 2021-present data,
    expect ~4,000-5,000 spike intervals. If <5,000: extend RPCMCI window
    to 2018 with structural break dummy. If <3,000: reduce tau_max and
    switch to PCMCI+.

    Also computes negative regime count (bottom 2%).
    """
    s = price_series.dropna()
    if len(s) == 0:
        return {"error": "No data"}

    # Rolling 90-day spike threshold (top 2%)
    # For overall check, use fixed percentile
    spike_threshold = np.percentile(s, spike_percentile)
    negative_threshold = np.percentile(s, 100 - spike_percentile)

    n_spikes = int((s > spike_threshold).sum())
    n_negative = int((s < negative_threshold).sum())
    n_normal = len(s) - n_spikes - n_negative

    spike_rate = n_spikes / len(s) * 100

    # Sufficiency assessment
    if n_spikes >= 5000:
        sufficiency = "SUFFICIENT — proceed with full RPCMCI"
    elif n_spikes >= min_spikes:
        sufficiency = "MARGINAL — extend RPCMCI window to 2018 with break dummy"
    else:
        sufficiency = "INSUFFICIENT — reduce tau_max, switch to PCMCI+"

    return {
        "total_hours": len(s),
        "spike_threshold": round(spike_threshold, 2),
        "negative_threshold": round(negative_threshold, 2),
        "n_spikes": n_spikes,
        "n_negative": n_negative,
        "n_normal": n_normal,
        "spike_rate_pct": round(spike_rate, 2),
        "sufficiency": sufficiency,
    }


def check_feature_leakage(conn: sqlite3.Connection) -> dict:
    """
    Check that no feature was available after the bid deadline.
    This is the most common silent error in electricity backtests.

    Per implementation guide: assert available_at <= bid_deadline for all rows.
    Leakage inflates backtest Sharpe by 2-5x.
    """
    # Check if features table exists
    tables = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='features'"
    ).fetchall()

    if not tables:
        return {
            "status": "SKIPPED",
            "message": "Features table not yet created. Run after feature engineering.",
            "violations": 0,
        }

    # Check for leakage
    try:
        violations = conn.execute(
            "SELECT COUNT(*) FROM features WHERE available_at > bid_deadline"
        ).fetchone()[0]
    except Exception as e:
        return {
            "status": "SKIPPED",
            "message": f"Features table missing required columns: {e}",
            "violations": 0,
        }

    return {
        "status": "PASS" if violations == 0 else "FAIL",
        "violations": violations,
        "message": f"LEAKAGE CHECK: {violations} violations"
                   + (" — CRITICAL: fix before backtesting!" if violations > 0 else ""),
    }


def print_report(stationarity_df: pd.DataFrame,
                 fracdiff_df: pd.DataFrame,
                 breaks_result: dict,
                 coverage_df: pd.DataFrame,
                 spike_result: dict,
                 leakage_result: dict) -> None:
    """Print formatted validation report."""
    try:
        from rich.console import Console
        from rich.table import Table
        from rich.panel import Panel
        console = Console()
        use_rich = True
    except ImportError:
        use_rich = False

    if use_rich:
        _print_rich(console, stationarity_df, fracdiff_df, breaks_result,
                    coverage_df, spike_result, leakage_result)
    else:
        _print_plain(stationarity_df, fracdiff_df, breaks_result,
                     coverage_df, spike_result, leakage_result)


def _print_rich(console, stationarity_df, fracdiff_df, breaks_result,
                coverage_df, spike_result, leakage_result):
    """Rich-formatted console output."""
    from rich.table import Table
    from rich.panel import Panel

    console.print("\n")
    console.print(Panel.fit(
        "[bold cyan]AESO Pre-Estimation Validation Report[/bold cyan]\n"
        "All checks must pass before model estimation (Plan §5.1)",
        border_style="cyan"
    ))

    if len(stationarity_df) > 0:
        t = Table(title="1. Stationarity Tests (ADF + KPSS)", show_lines=True)
        t.add_column("Series", style="bold")
        t.add_column("N", justify="right")
        t.add_column("ADF stat", justify="right")
        t.add_column("ADF p", justify="right")
        t.add_column("Lags", justify="right")
        t.add_column("KPSS stat", justify="right")
        t.add_column("KPSS p", justify="right")
        t.add_column("Verdict", justify="center")

        for _, row in stationarity_df.iterrows():
            verdict = row["verdict"]
            if verdict == "STATIONARY":
                v_style = "[green]STATIONARY[/green]"
            elif verdict == "NON-STATIONARY":
                v_style = "[red]NON-STATIONARY[/red]"
            else:
                v_style = f"[yellow]{verdict}[/yellow]"

            t.add_row(
                row["series"],
                f"{row['n_obs']:,}" if not pd.isna(row["n_obs"]) else "—",
                f"{row['adf_stat']:.4f}" if not pd.isna(row["adf_stat"]) else "—",
                f"{row['adf_p']:.6f}" if not pd.isna(row["adf_p"]) else "—",
                f"{row['adf_lags']}" if not pd.isna(row["adf_lags"]) else "—",
                f"{row['kpss_stat']:.4f}" if not pd.isna(row["kpss_stat"]) else "—",
                f"{row['kpss_p']:.4f}" if not pd.isna(row["kpss_p"]) else "—",
                v_style,
            )

        console.print(t)

    if len(fracdiff_df) > 0:
        t = Table(title="2. Fractional Differencing Order (d)", show_lines=True)
        t.add_column("Series", style="bold")
        t.add_column("d_opt", justify="right")
        t.add_column("Interpretation")

        for _, row in fracdiff_df.iterrows():
            d_val = row["d_opt"]
            interp = row["interpretation"]
            if "LONG-MEMORY" in str(interp):
                style = "[green]"
            elif "BORDERLINE" in str(interp):
                style = "[yellow]"
            elif "NON-STATIONARY" in str(interp):
                style = "[red]"
            else:
                style = ""

            t.add_row(
                row["series"],
                f"{d_val:.4f}" if not pd.isna(d_val) else "—",
                f"{style}{interp}{'[/]' if style else ''}",
            )

        console.print(t)

    console.print(Panel.fit(
        "[bold]3. Structural Break Validation[/bold]",
        border_style="yellow"
    ))
    console.print(f"  CUSUM range: {breaks_result.get('cusum_range', 'N/A')}")
    console.print(f"  Detected break candidates: {breaks_result.get('detected_count', 0)}")
    if breaks_result.get("detected_dates"):
        console.print(f"  Detected dates: {', '.join(breaks_result['detected_dates'][:5])}")

    known = breaks_result.get("known_validated", {})
    if known:
        t = Table(title="Known Break Date Validation", show_lines=True)
        t.add_column("Date", style="bold")
        t.add_column("Status")
        t.add_column("Mean Before", justify="right")
        t.add_column("Mean After", justify="right")
        t.add_column("% Change", justify="right")
        t.add_column("t-stat", justify="right")
        t.add_column("p-value", justify="right")

        for date_str, info in known.items():
            status = info["status"]
            if status == "CONFIRMED":
                s_style = "[green]CONFIRMED[/green]"
            elif status == "NOT SIGNIFICANT":
                s_style = "[yellow]NOT SIGNIFICANT[/yellow]"
            else:
                s_style = f"[dim]{status}[/dim]"

            t.add_row(
                date_str, s_style,
                f"${info.get('mean_before', 0):.2f}" if info.get('mean_before') else "—",
                f"${info.get('mean_after', 0):.2f}" if info.get('mean_after') else "—",
                f"{info.get('pct_change', 0):.1f}%" if info.get('pct_change') else "—",
                f"{info.get('t_stat', 0):.3f}" if info.get('t_stat') else "—",
                f"{info.get('p_value', 0):.6f}" if info.get('p_value') else "—",
            )

        console.print(t)

    if len(coverage_df) > 0:
        t = Table(title="4. Data Coverage", show_lines=True)
        t.add_column("Source", style="bold")
        t.add_column("Rows", justify="right")
        t.add_column("Min Date")
        t.add_column("Max Date")

        for _, row in coverage_df.iterrows():
            t.add_row(
                row["source"],
                f"{row['rows']:,}",
                str(row["min_date"])[:19],
                str(row["max_date"])[:19],
            )

        console.print(t)

    console.print(Panel.fit(
        "[bold]5. Spike Regime Data Sufficiency[/bold]",
        border_style="magenta"
    ))
    console.print(f"  Total hours: {spike_result.get('total_hours', 0):,}")
    console.print(f"  Spike threshold (p98): ${spike_result.get('spike_threshold', 0):.2f}/MWh")
    console.print(f"  Negative threshold (p2): ${spike_result.get('negative_threshold', 0):.2f}/MWh")
    console.print(f"  Spike hours: {spike_result.get('n_spikes', 0):,} "
                  f"({spike_result.get('spike_rate_pct', 0):.1f}%)")
    console.print(f"  Negative hours: {spike_result.get('n_negative', 0):,}")
    console.print(f"  Normal hours: {spike_result.get('n_normal', 0):,}")

    suff = spike_result.get("sufficiency", "UNKNOWN")
    if "SUFFICIENT" in suff and "IN" not in suff:
        console.print(f"  [green bold]{suff}[/green bold]")
    elif "MARGINAL" in suff:
        console.print(f"  [yellow bold]{suff}[/yellow bold]")
    else:
        console.print(f"  [red bold]{suff}[/red bold]")

    console.print(Panel.fit(
        "[bold]6. Feature Leakage Audit[/bold]",
        border_style="red"
    ))
    leakage_status = leakage_result.get("status", "UNKNOWN")
    if leakage_status == "PASS":
        console.print(f"  [green bold]{leakage_result['message']}[/green bold]")
    elif leakage_status == "SKIPPED":
        console.print(f"  [dim]{leakage_result['message']}[/dim]")
    else:
        console.print(f"  [red bold]{leakage_result['message']}[/red bold]")

    console.print("\n")


def _print_plain(stationarity_df, fracdiff_df, breaks_result,
                 coverage_df, spike_result, leakage_result):
    """Plain text fallback when rich is not available."""
    print("\n" + "=" * 70)
    print("AESO PRE-ESTIMATION VALIDATION REPORT")
    print("=" * 70)

    print("\n--- 1. Stationarity Tests (ADF + KPSS) ---")
    if len(stationarity_df) > 0:
        print(stationarity_df.to_string(index=False))

    print("\n--- 2. Fractional Differencing Order ---")
    if len(fracdiff_df) > 0:
        print(fracdiff_df.to_string(index=False))

    print("\n--- 3. Structural Break Validation ---")
    print(f"  Detected candidates: {breaks_result.get('detected_count', 0)}")
    for date_str, info in breaks_result.get("known_validated", {}).items():
        print(f"  {date_str}: {info.get('status', 'N/A')} "
              f"(before=${info.get('mean_before', 0):.2f}, "
              f"after=${info.get('mean_after', 0):.2f}, "
              f"p={info.get('p_value', 'N/A')})")

    print("\n--- 4. Data Coverage ---")
    if len(coverage_df) > 0:
        print(coverage_df.to_string(index=False))

    print("\n--- 5. Spike Regime Data Sufficiency ---")
    for k, v in spike_result.items():
        print(f"  {k}: {v}")

    print("\n--- 6. Feature Leakage Audit ---")
    print(f"  {leakage_result.get('message', 'N/A')}")

    print("\n" + "=" * 70)


def save_validation_results(conn: sqlite3.Connection,
                            stationarity_df: pd.DataFrame,
                            fracdiff_df: pd.DataFrame,
                            breaks_result: dict,
                            spike_result: dict) -> None:
    """Persist validation results to SQLite for downstream pipeline use."""
    conn.execute("""
        CREATE TABLE IF NOT EXISTS validation_results (
            test_name   TEXT PRIMARY KEY,
            run_at      TEXT NOT NULL,
            result_json TEXT NOT NULL
        )
    """)

    now = datetime.utcnow().isoformat()

    results = {
        "stationarity": stationarity_df.to_dict(orient="records") if len(stationarity_df) > 0 else [],
        "fractional_d": fracdiff_df.to_dict(orient="records") if len(fracdiff_df) > 0 else [],
        "structural_breaks": breaks_result,
        "spike_sufficiency": spike_result,
    }

    for test_name, result in results.items():
        conn.execute(
            "INSERT OR REPLACE INTO validation_results (test_name, run_at, result_json) "
            "VALUES (?, ?, ?)",
            (test_name, now, json.dumps(result, default=str))
        )

    conn.commit()
    logger.info("Validation results saved to SQLite (validation_results table)")


def main():
    parser = argparse.ArgumentParser(description="Pre-Estimation Validation Suite")
    parser.add_argument("--config", required=True, help="Path to market config YAML")
    parser.add_argument("--check-leakage", action="store_true",
                        help="Only run feature leakage audit")
    parser.add_argument("--coverage-only", action="store_true",
                        help="Only run data coverage report")

    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    conn = sqlite3.connect(str(DB_PATH))
    logger.info(f"Config: {cfg['market_name']} | DB: {DB_PATH}")

    # Quick modes
    if args.check_leakage:
        result = check_feature_leakage(conn)
        print(result["message"])
        conn.close()
        return

    if args.coverage_only:
        df = data_coverage_report(conn)
        print(df.to_string(index=False))
        conn.close()
        return

    # Full validation suite
    logger.info("Loading series from SQLite...")
    price = load_pool_price_series(conn)
    ail = load_ail_series(conn)
    gas_gen = load_gas_generation_series(conn)
    wind_gen = load_wind_generation_series(conn)
    total_gen = load_total_generation_series(conn)

    # Derived series
    series_dict = OrderedDict()
    series_dict["pool_price"] = price
    series_dict["ail"] = ail
    series_dict["gas_gen"] = gas_gen
    series_dict["wind_gen"] = wind_gen
    series_dict["total_gen"] = total_gen

    # Supply cushion proxy: total_capability - ail
    # (We'll use total_gen - ail as a rough net generation imbalance)
    if len(total_gen) > 0 and len(ail) > 0:
        aligned = pd.DataFrame({"gen": total_gen, "load": ail}).dropna()
        if len(aligned) > 100:
            imbalance = aligned["gen"] - aligned["load"]
            imbalance.name = "net_gen_imbalance"
            series_dict["net_gen_imbalance"] = imbalance

    # Price returns (for volatility analysis)
    if len(price) > 1:
        price_diff = price.diff().dropna()
        price_diff.name = "price_diff"
        series_dict["price_diff"] = price_diff

    logger.info(f"Loaded {len(series_dict)} series for testing")

    # Run all tests
    logger.info("Running ADF/KPSS stationarity tests...")
    stationarity_df = run_stationarity_tests(series_dict)

    logger.info("Estimating fractional differencing orders...")
    fracdiff_df = estimate_fractional_d(series_dict)

    logger.info("Detecting structural breaks...")
    known_breaks = cfg.get("structural_breaks", ["2017-01-01", "2018-11-01", "2021-01-01"])
    breaks_result = detect_structural_breaks(price, known_breaks=known_breaks)

    logger.info("Generating data coverage report...")
    coverage_df = data_coverage_report(conn)

    logger.info("Checking spike regime data sufficiency...")
    spike_result = spike_sample_check(price)

    logger.info("Running feature leakage audit...")
    leakage_result = check_feature_leakage(conn)

    # Print report
    print_report(stationarity_df, fracdiff_df, breaks_result,
                 coverage_df, spike_result, leakage_result)

    # Save to SQLite
    save_validation_results(conn, stationarity_df, fracdiff_df,
                            breaks_result, spike_result)

    conn.close()
    logger.info("Validation complete.")


if __name__ == "__main__":
    main()
