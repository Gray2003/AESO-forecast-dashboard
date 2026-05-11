"""
models/causal/rpcmci.py — Causal Discovery Engine

Two-stage causal discovery per DA-3 correction:
    Stage 1: PCMCI+ on full variable set (alpha=0.01) for confound-aware
             variable selection. Retains 8-10 causally relevant features.
    Stage 2: Regime-segmented PCMCI (RPCMCI) on selected variables.
             Runs separately on Base, Pre-Spike, and Spike regimes.

Outputs:
    - Causal DAG serialised to market config YAML (causal_dag key)
    - causal_dag_estimated timestamp for DA-8 drift monitoring
    - Per-regime parent sets for downstream model consumption

References:
    A2: Runge et al. (2019) — PCMCI / Tigramite
    A3: Runge (2020) — PCMCI+ for contemporaneous links
    B3: Granger & Joyeux (1980) — Fractional differencing pre-treatment
    L5: Runge (2018) — Why Granger pre-screening fails

Usage:
    python models/causal/rpcmci.py --config config/aeso_current.yaml --run
    python models/causal/rpcmci.py --config config/aeso_current.yaml --run --summarise
    python models/causal/rpcmci.py --config config/aeso_current.yaml --show-parents pool_price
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

warnings.filterwarnings("ignore", category=FutureWarning)

DB_PATH = Path("data/sqlite/cache.db")
TARGET_VAR = "pool_price"


def load_feature_matrix(conn: sqlite3.Connection,
                        start_date: str = "2018-01-01",
                        structural_break_date: str = "2021-01-01") -> pd.DataFrame:
    """
    Build aligned feature matrix from historical data sources.

    Uses pool_price_hist, ail_hist, csd_hist. Aligns on hourly timestamps.
    Adds structural break dummy for pre-2021 data when using extended window.
    """
    logger.info(f"Loading features from {start_date} onward...")

    rows = conn.execute(
        "SELECT interval_ts, payload FROM raw_api "
        "WHERE source='pool_price_hist' AND interval_ts >= ? ORDER BY interval_ts",
        (start_date,)
    ).fetchall()
    price_data = {}
    for ts, payload_str in rows:
        try:
            p = json.loads(payload_str)
            price_data[pd.to_datetime(ts)] = float(p.get("pool_price", np.nan))
        except (json.JSONDecodeError, ValueError):
            continue

    rows = conn.execute(
        "SELECT interval_ts, payload FROM raw_api "
        "WHERE source='ail_hist' AND interval_ts >= ? ORDER BY interval_ts",
        (start_date,)
    ).fetchall()
    ail_data = {}
    for ts, payload_str in rows:
        try:
            p = json.loads(payload_str)
            ail_data[pd.to_datetime(ts)] = float(p.get("alberta_internal_load", np.nan))
        except (json.JSONDecodeError, ValueError):
            continue

    rows = conn.execute(
        "SELECT interval_ts, payload FROM raw_api "
        "WHERE source='csd_hist' ORDER BY interval_ts"
    ).fetchall()
    csd_data = {}
    for ts, payload_str in rows:
        try:
            p = json.loads(payload_str)
            ts_parsed = pd.to_datetime(p.get("timestamp_mpt", ts))
            if ts_parsed < pd.to_datetime(start_date):
                continue
            ft = p.get("fuel_types", {})
            csd_data[ts_parsed] = {
                "gas_gen": ft.get("GAS", {}).get("volume", 0.0),
                "wind_gen": ft.get("WIND", {}).get("volume", 0.0),
                "solar_gen": ft.get("SOLAR", {}).get("volume", 0.0),
                "hydro_gen": ft.get("HYDRO", {}).get("volume", 0.0),
                "total_gen": float(p.get("total_generation", 0.0)),
                "total_max_cap": float(p.get("total_max_capability", 0.0)),
                "gas_max_cap": ft.get("GAS", {}).get("max_capability", 0.0),
            }
        except (json.JSONDecodeError, ValueError):
            continue

    price_s = pd.Series(price_data, name="pool_price")
    ail_s = pd.Series(ail_data, name="ail")
    csd_df = pd.DataFrame.from_dict(csd_data, orient="index")

    df = pd.DataFrame({"pool_price": price_s, "ail": ail_s})
    df = df.join(csd_df, how="inner")
    df = df.sort_index()
    df = df.dropna(subset=["pool_price", "ail"])

    # Supply cushion: total max capability minus load
    df["supply_cushion"] = df["total_max_cap"] - df["ail"]

    # Wind penetration ratio
    df["wind_penetration"] = np.where(
        df["total_gen"] > 0,
        df["wind_gen"] / df["total_gen"],
        0.0
    )

    # Gas share of generation
    df["gas_share"] = np.where(
        df["total_gen"] > 0,
        df["gas_gen"] / df["total_gen"],
        0.0
    )

    # Net generation imbalance (generation - load)
    df["net_gen_imbalance"] = df["total_gen"] - df["ail"]

    # Ramp deficit proxy: 1-hour change in load minus 1-hour change in generation
    df["ramp_deficit"] = df["ail"].diff() - df["total_gen"].diff()

    # Price volatility: rolling 24h standard deviation
    df["price_vol_24h"] = df["pool_price"].rolling(24, min_periods=12).std()

    # Load ramp: hourly change in AIL
    df["load_ramp"] = df["ail"].diff()

    # Hour of day (cyclical encoding)
    df["hour_sin"] = np.sin(2 * np.pi * df.index.hour / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df.index.hour / 24)

    # Structural break dummy (for extended window including pre-2021 data)
    df["post_2021"] = (df.index >= pd.Timestamp(structural_break_date)).astype(float)

    # Drop first rows with NaN from differencing/rolling
    df = df.dropna()

    logger.info(f"Feature matrix: {len(df)} rows × {len(df.columns)} columns "
                f"({df.index.min().date()} to {df.index.max().date()})")

    return df


def fractional_diff_transform(series: np.ndarray, d: float,
                              window: int = 100) -> np.ndarray:
    """
    Apply fractional differencing of order d to a series.

    Uses truncated binomial weights: w_k = (-1)^k * Gamma(d+1) / (Gamma(k+1) * Gamma(d-k+1))
    Simplified recurrence: w_k = -w_{k-1} * (d - k + 1) / k

    Ref: B3 (Granger & Joyeux 1980), Hosking (1981).
    """
    n = len(series)
    weights = np.zeros(window)
    weights[0] = 1.0
    for k in range(1, window):
        weights[k] = -weights[k - 1] * (d - k + 1) / k

    result = np.full(n, np.nan)
    for t in range(window - 1, n):
        result[t] = np.dot(weights, series[t - window + 1:t + 1][::-1])

    return result


def gph_estimator(series: np.ndarray, bandwidth: float = 0.5) -> float:
    """GPH log-periodogram estimator for fractional differencing order d."""
    n = len(series)
    fft_vals = np.fft.rfft(series - np.mean(series))
    periodogram = (np.abs(fft_vals) ** 2) / n

    m = int(n ** bandwidth)
    m = max(m, 10)
    m = min(m, len(periodogram) - 1)

    j = np.arange(1, m + 1)
    freq = 2.0 * np.pi * j / n

    y = np.log(periodogram[1:m + 1] + 1e-12)
    x = -2.0 * np.log(np.abs(2.0 * np.sin(freq / 2.0)))

    x_mean = np.mean(x)
    y_mean = np.mean(y)
    d_hat = np.sum((x - x_mean) * (y - y_mean)) / np.sum((x - x_mean) ** 2)

    return d_hat


def prepare_stationary_features(df: pd.DataFrame,
                                target: str = "pool_price") -> tuple:
    """
    Apply fractional differencing to features that need it.

    Returns (transformed_df, d_values_dict) where d_values_dict records
    the d used for each feature (for reproducibility).
    """
    from statsmodels.tsa.stattools import adfuller, kpss

    # Features to test (exclude cyclical encodings and dummies)
    skip_cols = {"hour_sin", "hour_cos", "post_2021"}
    test_cols = [c for c in df.columns if c not in skip_cols]

    d_values = {}
    transformed = df.copy()

    for col in test_cols:
        s = df[col].dropna()
        if len(s) < 500:
            d_values[col] = 0.0
            continue

        # Quick ADF check
        try:
            adf_stat, adf_p, *_ = adfuller(s, autolag="AIC", maxlag=48)
        except Exception:
            adf_p = 1.0

        try:
            kpss_stat, kpss_p, *_ = kpss(s, nlags="auto")
        except Exception:
            kpss_p = 0.0

        adf_pass = adf_p < 0.05
        kpss_pass = kpss_p > 0.05

        if adf_pass and kpss_pass:
            # Already stationary
            d_values[col] = 0.0
            continue

        # Estimate d
        d = gph_estimator(s.values)
        d = max(0.0, min(d, 1.0))  # Clamp to [0, 1]

        if d < 0.05:
            d_values[col] = 0.0
            continue

        if d >= 0.9:
            # Hard first-differencing
            transformed[col] = df[col].diff()
            d_values[col] = 1.0
            logger.info(f"  {col}: d={d:.3f} → hard first-diff")
        else:
            # Fractional differencing
            vals = fractional_diff_transform(s.values, d, window=min(100, len(s) // 10))
            transformed.loc[s.index, col] = vals
            d_values[col] = round(d, 4)
            logger.info(f"  {col}: d={d:.3f} → fractional diff applied")

    transformed = transformed.dropna()
    logger.info(f"After stationarity transforms: {len(transformed)} rows, "
                f"{sum(1 for v in d_values.values() if v > 0)} series transformed")

    return transformed, d_values


def segment_by_regime(df: pd.DataFrame, target: str = "pool_price",
                      spike_pctile: float = 95.0) -> dict:
    """
    Segment data into Base, Pre-Spike, and Spike regimes.

    Uses rolling 90-day percentile thresholds per plan specification.
    Pre-Spike = price above median but below spike threshold AND
                supply_cushion declining (1h diff < 0).

    Spike threshold lowered to p95 (~$200/MWh) per validate.py finding
    that p98 gives insufficient spike samples for RPCMCI.
    """
    # Rolling 90-day spike threshold
    window = 90 * 24  # 90 days in hours
    rolling_spike = df[target].rolling(window, min_periods=window // 2).quantile(
        spike_pctile / 100.0
    )
    rolling_median = df[target].rolling(window, min_periods=window // 2).median()

    # Where rolling thresholds not yet available, use global
    global_spike = np.percentile(df[target].dropna(), spike_pctile)
    global_median = np.median(df[target].dropna())

    spike_thresh = rolling_spike.fillna(global_spike)
    median_thresh = rolling_median.fillna(global_median)

    # Regime labels
    is_spike = df[target] > spike_thresh
    is_pre_spike = (
        (df[target] > median_thresh) &
        (~is_spike) &
        (df.get("supply_cushion", pd.Series(dtype=float)).diff() < 0)
    )
    is_base = ~is_spike & ~is_pre_spike

    regimes = {
        "base": df[is_base],
        "pre_spike": df[is_pre_spike],
        "spike": df[is_spike],
    }

    for name, regime_df in regimes.items():
        logger.info(f"  Regime '{name}': {len(regime_df)} hours "
                    f"({len(regime_df) / len(df) * 100:.1f}%)")

    return regimes


def run_pcmci_plus_selection(df: pd.DataFrame,
                             target: str = "pool_price",
                             alpha: float = 0.01,
                             tau_max: int = 4,
                             max_vars: int = 10) -> list:
    """
    Stage 1: PCMCI+ on full variable set for confound-aware selection.

    Per DA-3: Use PCMCI+ (not Granger) because it handles confounders
    through iterative conditioning. Alpha=0.01 (stricter to compensate
    for more variables). Returns list of 8-10 causally relevant features.

    Ref: Runge (2020) A3 — PCMCIplus for contemporaneous + lagged links.
    """
    from tigramite.pcmci import PCMCI
    from tigramite import data_processing as pp
    from tigramite.independence_tests.parcorr import ParCorr

    # Select numeric features only, exclude dummies and cyclical
    skip_cols = {"hour_sin", "hour_cos", "post_2021"}
    feature_cols = [c for c in df.columns if c not in skip_cols and df[c].dtype in [np.float64, np.float32, float, int]]

    # Ensure target is first variable (tigramite convention)
    if target in feature_cols:
        feature_cols.remove(target)
    feature_cols = [target] + feature_cols

    logger.info(f"PCMCI+ Stage 1: {len(feature_cols)} variables, "
                f"tau_max={tau_max}, alpha={alpha}")

    # Subsample if >30k rows (PCMCI+ is O(n) but condition sets are expensive)
    data = df[feature_cols].values
    if len(data) > 30000:
        step = len(data) // 30000
        data = data[::step]
        logger.info(f"  Subsampled to {len(data)} rows (step={step})")

    # Build tigramite DataFrame
    dataframe = pp.DataFrame(
        data=data,
        var_names=feature_cols,
    )

    # ParCorr is faster than CMIknn for Stage 1 screening
    # CMIknn reserved for Stage 2 (nonlinear regime-specific analysis)
    pcmci_plus = PCMCI(
        dataframe=dataframe,
        cond_ind_test=ParCorr(significance='analytic'),
    )

    results = pcmci_plus.run_pcmciplus(
        tau_max=tau_max,
        pc_alpha=alpha,
    )

    # Extract significant parents of target variable (index 0)
    graph = results['graph']
    val_matrix = results['val_matrix']
    p_matrix = results['p_matrix']

    target_idx = 0
    significant_parents = {}

    for j in range(len(feature_cols)):
        for tau in range(0, tau_max + 1):
            # Check if there's a significant link j -> target at lag tau
            link_type = graph[j, target_idx, tau]
            if link_type != '' and link_type != '':  # Non-empty = significant link
                # Some tigramite versions use '-->' or 'o->' etc.
                if str(link_type).strip() not in ['', '   ']:
                    var_name = feature_cols[j]
                    if var_name == target and tau == 0:
                        continue  # Skip self-contemporaneous
                    strength = abs(val_matrix[j, target_idx, tau])
                    p_val = p_matrix[j, target_idx, tau]
                    if var_name not in significant_parents:
                        significant_parents[var_name] = {
                            "max_strength": strength,
                            "best_lag": tau,
                            "p_value": p_val,
                        }
                    elif strength > significant_parents[var_name]["max_strength"]:
                        significant_parents[var_name]["max_strength"] = strength
                        significant_parents[var_name]["best_lag"] = tau
                        significant_parents[var_name]["p_value"] = p_val

    # Sort by strength, take top max_vars
    sorted_parents = sorted(
        significant_parents.items(),
        key=lambda x: x[1]["max_strength"],
        reverse=True
    )[:max_vars]

    retained = [name for name, _ in sorted_parents]

    # Always include target
    if target not in retained:
        retained = [target] + retained
    elif retained[0] != target:
        retained.remove(target)
        retained = [target] + retained

    logger.info(f"PCMCI+ retained {len(retained)} variables:")
    for name, info in sorted_parents:
        logger.info(f"  {name}: strength={info['max_strength']:.4f}, "
                    f"lag={info['best_lag']}, p={info['p_value']:.6f}")

    return retained


def run_regime_pcmci(df: pd.DataFrame,
                     retained_features: list,
                     regimes: dict,
                     tau_max: int = 4,
                     alpha: float = 0.05) -> dict:
    """
    Stage 2: Run PCMCI separately on each regime segment.

    This is the manual RPCMCI implementation — regime segmentation followed
    by standard PCMCI within each regime. Handles the regime heterogeneity
    that makes pooled PCMCI produce spurious links.

    Falls back to PCMCI (not PCMCI+) since within-regime data is smaller
    and we want lagged-only links for causal interpretation.

    Uses CMIknn for nonlinear conditional independence (electricity prices
    are highly nonlinear within spike regimes).

    Ref: A2 (Runge et al. 2019).
    """
    try:
        from tigramite.pcmci import PCMCI
        from tigramite import data_processing as pp
        from tigramite.independence_tests.cmiknn import CMIknn
    except ImportError:
        # Fallback to ParCorr if CMIknn not available
        from tigramite.pcmci import PCMCI
        from tigramite import data_processing as pp
        from tigramite.independence_tests.parcorr import ParCorr
        logger.warning("CMIknn not available, falling back to ParCorr")
        use_parcorr = True
    else:
        use_parcorr = False

    all_results = {}

    for regime_name, regime_df in regimes.items():
        if len(regime_df) < 200:
            logger.warning(f"  Regime '{regime_name}': only {len(regime_df)} rows, "
                           f"skipping (need >= 200)")
            all_results[regime_name] = {
                "status": "SKIPPED",
                "reason": f"Only {len(regime_df)} rows",
                "parents": {},
            }
            continue

        # Align features
        available_features = [f for f in retained_features if f in regime_df.columns]
        data = regime_df[available_features].dropna().values

        if len(data) < 200:
            all_results[regime_name] = {
                "status": "SKIPPED",
                "reason": f"Only {len(data)} clean rows after dropna",
                "parents": {},
            }
            continue

        # Subsample large regimes for computational tractability
        if len(data) > 15000:
            step = len(data) // 15000
            data = data[::step]

        logger.info(f"  Regime '{regime_name}': running PCMCI on {len(data)} rows × "
                    f"{len(available_features)} vars, tau_max={tau_max}")

        dataframe = pp.DataFrame(
            data=data,
            var_names=available_features,
        )

        if use_parcorr:
            cond_ind = ParCorr(significance='analytic')
        else:
            # CMIknn: k-nearest-neighbor based conditional mutual information
            # knn=0.1 means use 10% of data as neighbours (adaptive)
            cond_ind = CMIknn(knn=0.1, significance='shuffle_test', sig_samples=200)

        pcmci = PCMCI(
            dataframe=dataframe,
            cond_ind_test=cond_ind,
        )

        try:
            results = pcmci.run_pcmci(
                tau_max=tau_max,
                pc_alpha=alpha,
                alpha_level=alpha,
            )
        except Exception as e:
            logger.error(f"  PCMCI failed for regime '{regime_name}': {e}")
            # Fallback to ParCorr
            try:
                from tigramite.independence_tests.parcorr import ParCorr as ParCorrFallback
                pcmci_fallback = PCMCI(
                    dataframe=dataframe,
                    cond_ind_test=ParCorrFallback(significance='analytic'),
                )
                results = pcmci_fallback.run_pcmci(
                    tau_max=tau_max,
                    pc_alpha=alpha,
                    alpha_level=alpha,
                )
                logger.info(f"  Fallback to ParCorr succeeded for '{regime_name}'")
            except Exception as e2:
                logger.error(f"  ParCorr fallback also failed: {e2}")
                all_results[regime_name] = {
                    "status": "FAILED",
                    "reason": str(e2),
                    "parents": {},
                }
                continue

        # Extract parent sets for each variable
        p_matrix = results['p_matrix']
        val_matrix = results['val_matrix']

        target_idx = 0  # pool_price is always first
        regime_parents = {}

        for j in range(len(available_features)):
            if j == target_idx:
                continue
            var_name = available_features[j]

            # Find best (most significant) lag
            best_lag = None
            best_p = 1.0
            best_val = 0.0

            for tau in range(1, tau_max + 1):
                p_val = p_matrix[j, target_idx, tau]
                val = val_matrix[j, target_idx, tau]
                if p_val < best_p:
                    best_p = p_val
                    best_lag = tau
                    best_val = val

            if best_p < alpha:
                regime_parents[var_name] = {
                    "lag": int(best_lag),
                    "p_value": round(float(best_p), 6),
                    "strength": round(float(best_val), 4),
                }

        all_results[regime_name] = {
            "status": "OK",
            "n_rows": len(data),
            "n_parents": len(regime_parents),
            "parents": regime_parents,
        }

        logger.info(f"  Regime '{regime_name}': {len(regime_parents)} significant parents")
        for var, info in sorted(regime_parents.items(),
                                key=lambda x: abs(x[1]["strength"]), reverse=True):
            logger.info(f"    {var}: lag={info['lag']}, "
                        f"strength={info['strength']:.4f}, p={info['p_value']:.6f}")

    return all_results


def build_causal_dag(pcmci_plus_retained: list,
                     regime_results: dict,
                     d_values: dict) -> dict:
    """
    Build unified causal DAG from PCMCI+ and regime-PCMCI results.

    The DAG structure stored in YAML:
        causal_dag:
            pool_price:
                parents:
                    supply_cushion: {lag: 1, regime: "all", strength: 0.35}
                    ramp_deficit: {lag: 1, regime: "spike", strength: 0.42}
                    ...
            pcmci_plus_retained: [list of variables from Stage 1]
            fractional_d: {feature: d_value, ...}
    """
    dag = {
        "pcmci_plus_retained": pcmci_plus_retained,
        "fractional_d": {k: round(v, 4) for k, v in d_values.items() if v > 0},
        "regime_parents": {},
    }

    # Merge parent sets across regimes
    all_parents = {}
    for regime_name, result in regime_results.items():
        if result.get("status") != "OK":
            continue
        for var_name, info in result.get("parents", {}).items():
            if var_name not in all_parents:
                all_parents[var_name] = {
                    "regimes": [],
                    "best_lag": info["lag"],
                    "max_strength": abs(info["strength"]),
                    "min_p_value": info["p_value"],
                }
            all_parents[var_name]["regimes"].append(regime_name)
            if abs(info["strength"]) > all_parents[var_name]["max_strength"]:
                all_parents[var_name]["max_strength"] = abs(info["strength"])
                all_parents[var_name]["best_lag"] = info["lag"]
            if info["p_value"] < all_parents[var_name]["min_p_value"]:
                all_parents[var_name]["min_p_value"] = info["p_value"]

    # Sort by number of regimes (universal parents first) then strength
    sorted_parents = sorted(
        all_parents.items(),
        key=lambda x: (-len(x[1]["regimes"]), -x[1]["max_strength"])
    )

    dag["parents"] = {}
    for var_name, info in sorted_parents:
        regime_str = "all" if len(info["regimes"]) == 3 else ",".join(info["regimes"])
        dag["parents"][var_name] = {
            "lag": info["best_lag"],
            "regime": regime_str,
            "strength": round(info["max_strength"], 4),
            "p_value": round(info["min_p_value"], 6),
        }

    # Per-regime breakdown
    for regime_name, result in regime_results.items():
        dag["regime_parents"][regime_name] = {
            "status": result.get("status", "UNKNOWN"),
            "n_rows": result.get("n_rows", 0),
            "parents": list(result.get("parents", {}).keys()),
        }

    return dag


def write_dag_to_yaml(config_path: str, dag: dict) -> None:
    """
    Write causal DAG to market config YAML.
    Issue 11: Uses ruamel.yaml to preserve comments on round-trip.
    Per DA-8: includes causal_dag_estimated timestamp for drift monitoring.
    """
    try:
        from ruamel.yaml import YAML as RuamelYAML
        yaml_rt = RuamelYAML()
        yaml_rt.preserve_quotes = True
        with open(config_path, encoding='utf-8') as f:
            cfg = yaml_rt.load(f)
        cfg["causal_dag"] = dag
        cfg["causal_dag_estimated"] = datetime.utcnow().isoformat()
        with open(config_path, 'w') as f:
            yaml_rt.dump(cfg, f)
        logger.info(f"Causal DAG written to {config_path} (ruamel.yaml — comments preserved)")
    except ImportError:
        # Fallback to PyYAML if ruamel not installed
        logger.warning("ruamel.yaml not installed — falling back to PyYAML (comments will be lost)")
        with open(config_path, encoding='utf-8') as f:
            cfg = yaml.unsafe_load(f)
        cfg["causal_dag"] = dag
        cfg["causal_dag_estimated"] = datetime.utcnow().isoformat()
        # Clean numpy types before writing
        import json as _json
        cfg = _json.loads(_json.dumps(cfg, default=str))
        with open(config_path, 'w') as f:
            yaml.dump(cfg, f, default_flow_style=False, sort_keys=False)
        logger.info(f"Causal DAG written to {config_path} (PyYAML fallback)")

    logger.info(f"  Parents: {list(dag.get('parents', {}).keys())}")
    logger.info(f"  Timestamp: {cfg['causal_dag_estimated']}")


def print_dag_summary(dag: dict, regime_results: dict) -> None:
    """Print formatted DAG summary."""
    try:
        from rich.console import Console
        from rich.table import Table
        from rich.panel import Panel
        console = Console()
    except ImportError:
        # Plain text fallback
        print("\n=== CAUSAL DAG SUMMARY ===")
        print(f"PCMCI+ retained: {dag.get('pcmci_plus_retained', [])}")
        for var, info in dag.get("parents", {}).items():
            print(f"  {var}: lag={info['lag']}, regime={info['regime']}, "
                  f"strength={info['strength']}")
        return

    console.print("\n")
    console.print(Panel.fit(
        "[bold cyan]Causal DAG Discovery Results[/bold cyan]\n"
        "Two-stage: PCMCI+ selection → Regime-segmented PCMCI",
        border_style="cyan"
    ))

    # Stage 1 results
    retained = dag.get("pcmci_plus_retained", [])
    console.print(f"\n[bold]Stage 1 — PCMCI+ Variable Selection[/bold]")
    console.print(f"  Retained {len(retained)} variables: {', '.join(retained)}")

    # Fractional d values
    frac_d = dag.get("fractional_d", {})
    if frac_d:
        console.print(f"\n[bold]Fractional Differencing Applied[/bold]")
        for var, d in frac_d.items():
            console.print(f"  {var}: d={d}")

    # Stage 2: Per-regime results
    console.print(f"\n[bold]Stage 2 — Regime-Segmented PCMCI[/bold]")

    for regime_name, result in regime_results.items():
        status = result.get("status", "UNKNOWN")
        n_rows = result.get("n_rows", 0)
        parents = result.get("parents", {})

        if status == "OK":
            console.print(f"\n  [green]{regime_name}[/green] ({n_rows} rows, "
                          f"{len(parents)} parents):")
            for var, info in sorted(parents.items(),
                                    key=lambda x: abs(x[1]["strength"]), reverse=True):
                console.print(f"    {var}: lag={info['lag']}, "
                              f"strength={info['strength']:.4f}, "
                              f"p={info['p_value']:.6f}")
        elif status == "SKIPPED":
            console.print(f"\n  [yellow]{regime_name}[/yellow]: SKIPPED "
                          f"({result.get('reason', '')})")
        else:
            console.print(f"\n  [red]{regime_name}[/red]: {status}")

    # Unified DAG
    parents = dag.get("parents", {})
    if parents:
        t = Table(title="\nUnified Causal DAG → pool_price", show_lines=True)
        t.add_column("Parent Variable", style="bold")
        t.add_column("Best Lag", justify="right")
        t.add_column("Regime(s)")
        t.add_column("Max Strength", justify="right")
        t.add_column("Min p-value", justify="right")

        for var, info in parents.items():
            regime = info.get("regime", "?")
            if regime == "all":
                r_style = f"[green]{regime}[/green]"
            else:
                r_style = f"[yellow]{regime}[/yellow]"

            t.add_row(
                var,
                str(info["lag"]),
                r_style,
                f"{info['strength']:.4f}",
                f"{info['p_value']:.6f}",
            )

        console.print(t)

    # Domain validation check
    console.print("\n[bold]Domain Validation[/bold]")
    expected_parents = {"supply_cushion", "ramp_deficit", "gas_gen",
                        "wind_gen", "net_gen_imbalance", "gas_share"}
    found = set(parents.keys())
    overlap = found & expected_parents

    if len(overlap) >= 2:
        console.print(f"  [green]PASS[/green]: {len(overlap)} expected grid-state "
                      f"variables found ({', '.join(overlap)})")
    elif len(overlap) >= 1:
        console.print(f"  [yellow]MARGINAL[/yellow]: Only {len(overlap)} expected "
                      f"variable(s) found ({', '.join(overlap)})")
    else:
        console.print(f"  [red]WARNING[/red]: No expected grid-state variables found. "
                      f"Review data quality.")

    console.print("\n")


def show_parents(config_path: str, variable: str) -> None:
    """Show parent set for a specific variable from stored DAG."""
    with open(config_path, encoding='utf-8') as f:
        cfg = yaml.safe_load(f)

    dag = cfg.get("causal_dag")
    if not dag:
        print("No causal_dag found in config. Run --run first.")
        return

    parents = dag.get("parents", {})
    print(f"\nParents of '{variable}' in causal DAG:")
    print(f"  Estimated: {cfg.get('causal_dag_estimated', 'unknown')}")
    print(f"  Total parents: {len(parents)}")
    for var, info in parents.items():
        print(f"    {var}: lag={info['lag']}, regime={info['regime']}, "
              f"strength={info['strength']}")


def main():
    parser = argparse.ArgumentParser(description="RPCMCI Causal Discovery Engine")
    parser.add_argument("--config", required=True, help="Path to market config YAML")
    parser.add_argument("--run", action="store_true", help="Run full causal discovery")
    parser.add_argument("--summarise", action="store_true",
                        help="Print DAG summary after run")
    parser.add_argument("--show-parents", type=str, default=None,
                        help="Show parents for a specific variable")
    parser.add_argument("--tau-max", type=int, default=4,
                        help="Maximum causal lag (default: 4, reduced from 6 per spike insufficiency)")
    parser.add_argument("--start-date", type=str, default="2018-01-01",
                        help="Training start date (default: 2018, extended window with break dummy)")
    parser.add_argument("--spike-pctile", type=float, default=95.0,
                        help="Spike percentile threshold (default: 95, lowered from 98)")

    args = parser.parse_args()

    # Show parents mode
    if args.show_parents:
        show_parents(args.config, args.show_parents)
        return

    if not args.run:
        parser.print_help()
        return

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.unsafe_load(f)

    # Issue 22: Read tau_max from YAML config, CLI overrides if explicitly set
    tau_max = args.tau_max
    if tau_max == 4:  # default — check if YAML has a different value
        tau_max = int(cfg.get("rpcmci_tau_max", 4))
    logger.info(f"tau_max resolved to {tau_max} "
                f"(CLI={'explicit' if args.tau_max != 4 else 'default'}, "
                f"YAML={cfg.get('rpcmci_tau_max', 'not set')})")

    # Issue 17: Read spike percentile from YAML config
    spike_pctile = args.spike_pctile
    if spike_pctile == 95.0:  # default — check YAML
        spike_pctile = float(cfg.get("spike_pct_threshold", 95))
    logger.info(f"spike_pctile resolved to {spike_pctile} "
                f"(CLI={'explicit' if args.spike_pctile != 95.0 else 'default'}, "
                f"YAML={cfg.get('spike_pct_threshold', 'not set')})")

    conn = sqlite3.connect(str(DB_PATH))
    logger.info(f"Config: {cfg['market_name']} | tau_max={tau_max} | "
                f"spike_pctile={spike_pctile} | start={args.start_date}")

    # Load and build feature matrix
    df = load_feature_matrix(conn, start_date=args.start_date)

    # Apply stationarity transforms
    logger.info("Applying stationarity transforms...")
    df_stationary, d_values = prepare_stationary_features(df)

    # Segment by regime
    logger.info("Segmenting by regime...")
    regimes = segment_by_regime(df_stationary, spike_pctile=spike_pctile)

    # Stage 1: PCMCI+ variable selection
    logger.info("=" * 60)
    logger.info("STAGE 1: PCMCI+ Variable Selection (DA-3)")
    logger.info("=" * 60)
    retained = run_pcmci_plus_selection(
        df_stationary,
        alpha=0.01,
        tau_max=tau_max,
        max_vars=10,
    )

    # Stage 2: Regime-segmented PCMCI
    logger.info("=" * 60)
    logger.info("STAGE 2: Regime-Segmented PCMCI (RPCMCI)")
    logger.info("=" * 60)
    regime_results = run_regime_pcmci(
        df_stationary,
        retained_features=retained,
        regimes=regimes,
        tau_max=tau_max,
        alpha=0.05,
    )

    # Build and write DAG
    dag = build_causal_dag(retained, regime_results, d_values)
    write_dag_to_yaml(args.config, dag)

    # Save to SQLite too
    conn.execute("""
        CREATE TABLE IF NOT EXISTS causal_dag_history (
            estimated_at TEXT PRIMARY KEY,
            config_name  TEXT,
            dag_json     TEXT
        )
    """)
    conn.execute(
        "INSERT OR REPLACE INTO causal_dag_history VALUES (?, ?, ?)",
        (datetime.utcnow().isoformat(), cfg["market_name"], json.dumps(dag, default=str))
    )
    conn.commit()

    if args.summarise:
        print_dag_summary(dag, regime_results)

    conn.close()
    logger.info("Causal discovery complete.")


if __name__ == "__main__":
    main()
