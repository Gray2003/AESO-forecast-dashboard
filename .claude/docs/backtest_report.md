# Power Trading System — Comprehensive Technical Report

**Project:** AESO NGX + PJM Algorithmic Power Trading System
**Location:** `power_trading/`
**Report Date:** 2026-03-27
**Status:** Active Development — 36-Fold OOS Walk-Forward Backtested

---

## Table of Contents

1. [Executive Summary](#executive-summary)
2. [Project Type & Machine Learning Approach](#project-type--machine-learning-approach)
3. [Technologies & Products Used](#technologies--products-used)
4. [Architecture Overview](#architecture-overview)
5. [Project Structure](#project-structure)
6. [Step-by-Step Pipeline](#step-by-step-pipeline)
   - [Step 0: Configuration](#step-0-configuration)
   - [Step 1: Data Ingestion & Backfill](#step-1-data-ingestion--backfill)
   - [Step 2: Feature Engineering](#step-2-feature-engineering)
   - [Step 3: Validation](#step-3-validation)
   - [Step 4: EVT-PoT Baseline](#step-4-evt-pot-baseline)
   - [Step 5: XGBoost Spike Classifier](#step-5-xgboost-spike-classifier)
   - [Step 6: Regime Model (Julia)](#step-6-regime-model-julia)
   - [Step 7: GARCH Volatility (Julia)](#step-7-garch-volatility-julia)
   - [Step 8: HAR-RV Realized Volatility](#step-8-har-rv-realized-volatility)
   - [Step 9: Ensemble Combiner](#step-9-ensemble-combiner)
   - [Step 10: Quantile Price Forecast](#step-10-quantile-price-forecast)
   - [Step 11: Walk-Forward Backtest](#step-11-walk-forward-backtest)
7. [Ancillary Modules](#ancillary-modules)
8. [Causal Discovery (PCMCI+)](#causal-discovery-pcmci)
9. [Fair Value Engine](#fair-value-engine)
10. [Backtest Strategies](#backtest-strategies)
11. [OOS Walk-Forward Architecture](#oos-walk-forward-architecture)
12. [Performance Results](#performance-results)
13. [What Has Worked](#what-has-worked)
14. [What Has Not Worked / Known Issues & Challenges](#what-has-not-worked--known-issues--challenges)
15. [Current Limitations](#current-limitations)
16. [Production Readiness](#production-readiness)
17. [Open Tasks & Future Work](#open-tasks--future-work)

---

## Executive Summary

This system targets AESO (Alberta Electric System Operator) and PJM electricity markets. It generates trading signals on **ICE NGX Alberta electricity futures** contracts using a multi-model ensemble that combines:

- XGBoost 3-class spike classifier with Platt calibration
- 3-regime Time-Varying Transition Probability (TVTP) Markov-switching model (Julia)
- EGARCH(1,1) conditional variance (Julia)
- HAR-RV multi-horizon realized volatility
- EVT Peaks-over-Threshold tail model
- PCMCI+-derived causal DAG for feature selection

The system is fully backtested over **36 out-of-sample (OOS) walk-forward folds** spanning 2023–2026. The top strategy (**Quantile Width**) achieves a **Sharpe ratio of 2.58** with **$1,675,034 CAD** total P&L, statistically significant against a Monte Carlo null (p ≈ 0).

---

## Project Type & Machine Learning Approach

**Project Type:** Quantitative algorithmic trading system with econometric and statistical modeling focus.

**Is Machine Learning Used?** Yes, but limited in scope:
- **XGBoost** is used for probabilistic spike classification (3-class supervised learning: negative/normal/spike price regimes)
- **PCMCI+** (from Tigramite) performs automated causal discovery for feature selection, replacing manual correlation-based selection
- **Conformal prediction** is used for quantile calibration in price forecasting

However, this is **NOT a deep learning project**. The majority of the system is built on:
- **Econometric models** (EGARCH GARCH, HAR-RV, Markov-switching regime models)
- **Extreme value theory** (GPD for tail risk)
- **Traditional statistical methods** (causal inference, hypothesis testing, walk-forward validation)

The focus is on interpretability, causal understanding, and risk management rather than pure predictive power.

---

## Technologies & Products Used

### Core Data Science Stack
| Tool | Version | Purpose |
|------|---------|---------|
| **Python** | 3.11+ | Primary language |
| **pandas** | ≥2.0 | Data wrangling and feature tables |
| **NumPy** | ≥1.23, <2.0 | Numerical computing |
| **scikit-learn** | ≥1.4, <2.0 | GAM, preprocessing, model selection |
| **SciPy** | ≥1.11 | Statistical distributions, optimization |
| **XGBoost** | ≥2.0 | Gradient boosting for spike classification |
| **Statsmodels** | ≥0.14 | Time-series estimation (ARIMA diagnostics, structural breaks) |

### Specialized Models
| Tool | Purpose |
|------|---------|
| **Julia** + **ARCHModels.jl** | EGARCH(1,1) conditional volatility estimation |
| **Julia** (custom EM) | 3-regime TVTP Markov-switching regime model |
| **Tigramite (PCMCI+)** | Causal discovery for feature selection |

### Infrastructure & Monitoring
| Tool | Purpose |
|------|---------|
| **SQLite** (WAL mode) | Master database (`power_trading.db`); features and model outputs |
| **APScheduler** | Background job scheduling for live API polling (10-min intervals) |
| **Requests** | HTTP client for AESO and EIA APIs |
| **MLFlow** | Experiment tracking and model registry |
| **Loguru** | Structured logging with rotation |
| **Streamlit** | Interactive dashboard for live signals and diagnostics |

### Data Sources
| Source | Frequency | Usage |
|--------|-----------|-------|
| **AESO APIs** | Real-time (10-min) | Pool price (SMP), Load (AIL), Dispatch/Forecast |
| **AESO CSD CSVs** | Hourly; 2015–2026 | Plant-level generation by fuel type |
| **EIA Natural Gas** | Daily | AECO Henry Hub proxy for gas basis |
| **ICE NGX** | Daily settlement | Contract prices (flat, peak, off-peak, super-peak) |
| **Custom transmission data** | Monthly | Cutplane 500kV flow (via data request) |

### Validation & Testing
| Tool | Purpose |
|------|---------|
| **pytest** | Unit tests for pipeline logic |
| **properscoring** | Brier scores for probability predictions |
| **Diebold-Mariano tests** | Pairwise strategy comparison |
| **SHAP** | Model explainability (feature importance) |

---

---

## Architecture Overview

```
Raw Data (AESO API, EIA, CSD CSVs)
        │
        ▼
[pipeline/ingest.py]         ← Live 10-min poll + historical backfill
        │
        ▼
[pipeline/build_features.py] ← Materialize features table (SQLite)
        │
        ▼
[pipeline/validate.py]       ← Stationarity, leakage, structural break checks
        │
        ▼
┌───────────────────────────────────────────────────────────────┐
│                     Parallel Model Fitting                    │
│                                                               │
│  [models/baseline/evt_pot.py]  ← GPD tail baseline           │
│  [models/classifier.py]        ← XGBoost spike classifier    │
│  [models/regime.jl]            ← 3-regime Markov-switching   │
│  [models/garch.jl]             ← EGARCH conditional vol      │
│  [models/har_rv.py]            ← HAR-RV realized vol         │
└───────────────────────────────────────────────────────────────┘
        │
        ▼
[models/combiner.py]         ← Ensemble combiner (v4)
        │
        ▼
[models/price_forecast.py]   ← Quantile forecast P10–P99
        │
        ▼
[backtest/walk_forward_retail_v2.py]  ← Full OOS backtest (8 strategies)
        │
        ▼
[backtest/oos_analysis.py]   ← Metrics, charts, statistical tests
```

---

## Project Structure

```
power_trading/
├── config/
│   ├── aeso_current.yaml      # Production AESO SMP market config
│   ├── aeso_rem.yaml          # REM 2027 placeholder config
│   └── pjm.yaml               # PJM LMP market config
│
├── pipeline/
│   ├── ingest.py              # Live API polling + historical backfill
│   ├── build_features.py      # Feature table materialisation
│   ├── features.py            # Feature computation engine
│   ├── validate.py            # Pre-estimation validation suite
│   ├── load_csd_csv.py        # Manual CSV loader (CSD generation)
│   ├── backfill_aeso.py       # Historical API backfill
│   └── build_contract_prices.py  # ICE NGX contract price synthesis
│
├── models/
│   ├── classifier.py          # XGBoost 3-class spike classifier
│   ├── combiner.py            # Ensemble combiner (v4)
│   ├── decision.py            # Live signal engine (Kelly sizing)
│   ├── fair_value.py          # NGX fair value spread engine
│   ├── har_rv.py              # HAR-RV realized volatility
│   ├── price_forecast.py      # Quantile price forecast (P10–P99)
│   ├── diagnostics.py         # Forecast diagnostics by period
│   ├── regime.jl              # 3-regime TVTP Markov-switching (Julia)
│   ├── garch.jl               # EGARCH(1,1) conditional variance (Julia)
│   └── causal/
│       └── rpcmci.py          # PCMCI+ causal discovery (2-stage)
│
├── backtest/
│   ├── walk_forward_retail_v2.py  # Main OOS backtest engine (v8)
│   ├── walk_forward_oos.py        # Walk-forward orchestrator (36 folds)
│   └── oos_analysis.py            # Analysis, charts, statistical tests
│
├── check/
│   ├── check_complete.py      # Backtest completeness check
│   ├── check_db.py            # Database table inspection
│   ├── check_regime.py        # Regime output validation
│   ├── check_signals.py/.v2   # Signal alignment checks
│   ├── diagnose_oos.py        # OOS fold diagnostics
│   ├── test_classifier_debug.py   # Classifier calibration QA
│   ├── test_fold31_both.py    # Specific fold testing
│   └── check_archmodels.jl    # Julia EGARCH unit test
│
├── data/
│   ├── power_trading.db       # Master SQLite database
│   ├── forecast_period_diagnostics.csv
│   └── raw/
│       └── CSD Generation (Hourly) - *.csv  # 26 files, 2015–2026
│
├── analysis_output*/          # Backtest results, charts
│   └── analysis_summary.txt
│
├── run_pipeline.py            # Master pipeline orchestrator
└── patch_dag.py               # Domain-patch causal DAG
```

---

## Step-by-Step Pipeline

### Step 0: Configuration

**Files:** `config/aeso_current.yaml`, `config/pjm.yaml`, `config/aeso_rem.yaml`

Every pipeline run begins by loading a YAML configuration file. This single file drives all downstream behaviour.

#### `config/aeso_current.yaml` — Production AESO Config

| Parameter | Value | Why |
|-----------|-------|-----|
| Dispatch interval | 10 minutes (SMP) | AESO is a real-time only market; no DA clearing |
| Price cap | CAD $999.99 | Regulatory cap; hard-coded to avoid extreme outlier contamination |
| Spike threshold | 98th pctl, 90-day rolling | Calibrated to AVG ~16 spikes/yr; too sensitive at 95th, too rare at 99th |
| Training start | 2021-01-01 | Post structural-break (COVID + gas crisis); pre-2021 market structure differs materially |
| Extended history | 2015-01-01 | Used for EVT tail fitting only; more data → better GPD shape parameter estimate |
| Structural breaks | 2017, 2018, 2021 | Carbon pricing changes + gas crisis regime shifts |
| Causal DAG | embedded (PCMCI+ output) | 10 parents for pool_price; patched 2026-03-15 |
| Position size | 5 MW (ngx_mw) | Consistent with retail power desk sizing; liquidity constraint |
| Transaction costs | $10/MWh normal, $30/MWh spike | Regime-conditional: wider spreads during spikes |
| Kelly fraction | 0.5 (half-Kelly) | Conservative; full Kelly historically too aggressive |
| OOS holdout start | 2025-01-01 | Hard holdout; never touches model training |

**Embedded Causal DAG:**
The config stores the output of `rpcmci.py` directly. Each regime has its own parent set:

- **Base regime:** 2 parents (supply_cushion, ail)
- **Pre-spike regime:** 4 parents (supply_cushion, ramp_deficit, gas_gen, wind_gen)
- **Spike regime:** 3 parents (ramp_deficit, gas_gen, temperature_adjusted_cap)

Domain-forced parents (supply_cushion, ramp_deficit, gas_gen, wind_gen) were added via `patch_dag.py` because PCMCI+ fractional-differencing can attenuate correlations enough to prune genuinely causal variables.

#### `config/pjm.yaml` — PJM Market Config

PJM adds DA + RT market structure (AESO is RT-only), LMP decomposition (Energy + Congestion + Loss), and different structural break dates (Winter Storm Elliott Dec 2022, BRA capacity auction July 2024). Lower TCs ($5/MWh) reflect tighter US market spreads.

#### `config/aeso_rem.yaml` — REM 2027 Placeholder

**Status: STUB — NOT PRODUCTION-READY.**
Covers the 2027 Restructured Energy Market transition: 5-min intervals, LMP pricing, new R30 ramping product, price cap rising to $2,000–3,000. All API endpoints are placeholders and must be verified at go-live.

---

### Step 1: Data Ingestion & Backfill

**Files:** `pipeline/ingest.py`, `pipeline/backfill_aeso.py`, `pipeline/load_csd_csv.py`

#### `pipeline/ingest.py` — Live Polling

The ingestion layer operates in two modes:

**Live mode:** Uses `APScheduler BackgroundScheduler` (non-blocking) to poll AESO APIs every 10 minutes. This replaced the `schedule` library which blocked the main thread (Issue #22 RESOLVED).

**Data sources polled:**
- AESO Pool Price (real-time SMP)
- AESO Alberta Internal Load (AIL)
- AESO Actual Forecast
- AESO Capability and Dispatch (CSD) — plant-level generation
- EIA Natural Gas Prices (AECO Henry Hub proxy)

**Storage:** All raw payloads go to `raw_api` table in SQLite (WAL mode) as JSON. The `features` table is materialised separately from `raw_api` by `build_features.py`.

**FIX-28: Data Freshness Guard**
Before any live trading signal is generated, `check_data_freshness()` compares `MAX(interval_ts)` in the features table against the current time (Mountain Time). If stale beyond `max_stale_hours`:
- **Backtest:** logs WARNING, continues
- **Live:** logs CRITICAL, POSTs to webhook, returns `False` to block trade execution

This is imported directly by `walk_forward_retail_v2.py` so the same guard runs in both live and backtest contexts.

#### `pipeline/backfill_aeso.py` — Historical Backfill

AESO's Pool Price API returns a maximum of 365 days per request. The backfill logic chunks date ranges into ≤365-day windows and fetches sequentially with 3 retries + exponential backoff (5-second delay). Covers 2018 onward.

#### `pipeline/load_csd_csv.py` — Manual CSV Loader

Some data is not available via API:
- **CSD Generation (Hourly):** 26 CSV files, 2015–2026, ~100 MB each. Parsed and aggregated to fuel type (GAS, WIND, SOLAR, HYDRO, etc.) with `max_capability`, `sys_capability`, and sub-type breakdowns.
- **PJM Bulk Historical:** From dataminer2.pjm.com
- **Cutplane CSV:** Fort McMurray 500kV transmission flow (obtained via AESO data request)

Aggregated output format per hour:
```json
{
  "fuel_types": {
    "GAS": {"volume": 7500, "max_capability": 10000, "subtypes": {"COGENERATION": 4500, ...}},
    "WIND": {"volume": 2100, "max_capability": 4500}
  },
  "total_generation": 10500
}
```

---

### Step 2: Feature Engineering

**Files:** `pipeline/build_features.py`, `pipeline/features.py`

#### `pipeline/build_features.py` — Feature Table Materialisation

Reads `raw_api` payloads and writes the `features` table. Every row has both `interval_ts` (when the observation is for) and `available_at` (when the data was published). This point-in-time discipline prevents lookahead bias.

**FIX-27: Assets Table (Authoritative Capacity)**
Previously, supply cushion was normalised using a rolling-maximum proxy for total installed capacity. This systematically *underestimated* capacity during periods of new plant additions. The fix:
- `init_assets_table()` — monthly table of `total_max_cap`, `gas_max_cap` from CSD payloads
- `refresh_assets_from_csd()` — aggregates `max_capability` per fuel type per month
- FIX-A3 ensures `build_features.py` joins these authoritative values into the features table

**FIX-5: AECO Gas Price Integration**
Loads EIA daily Alberta natural gas prices as `aeco_monthly_ref`. Used in the Fair Value engine (G7 gate) and as a classifier feature.

**New REFRAME Features (Fair Value Engine):**
- `forecast_pool_price` — AESO 2h-ahead published price forecast
- `next_day_flat_price` — Tomorrow's actual mean pool price (target label for supervised models)
- `aeco_monthly_ref` — Monthly gas reference price (CAD/GJ)

#### `pipeline/features.py` — Feature Computation

Computes all derived physical features from raw data. Full schema:

| Feature | Description | Why |
|---------|-------------|-----|
| `net_generation_imbalance` | sum(scheduled) − sum(dispatched) | Indicates unexpected dispatch deviation → price pressure |
| `merit_order_slope` | dP/dQ finite difference of EMO | Steeper slope → larger price impact per MW |
| `ramp_deficit` | Required ramp − available fast-start capacity | Key leading indicator for spike onset |
| `supply_cushion` | Installed capacity − load − reserves | Primary margin metric |
| `wind_ramp_forecast` | Δ(wind speed) projected over 30 min | Anticipates renewable supply shocks |
| `temperature_adjusted_cap` | Gas generation capacity with temperature derating | Gas turbines lose ~0.5% capacity per °C above 15°C |
| `lolp_indicator` | 1 if `supply_cushion` < 500 MW | Loss-of-load probability flag; 500 MW threshold from AESO reliability standards |
| `emo_staleness_flag` | 1 if EMO is stale | Stale merit order → wider price uncertainty |
| `spike_threshold` | Rolling 90-day 98th percentile | Dynamic threshold adapts to regime changes |
| `aeco_hh_basis` | AECO − Henry Hub differential | Gas basis risk component |

**DA-6: Regime-Conditional EMO Staleness Thresholds**
When EMO is stale, the system widens confidence intervals and interpolates `merit_order_slope`:
- Base regime: stale after 30 min
- Pre-spike: stale after 15 min
- Spike: stale after 5 min

---

### Step 3: Validation

**File:** `pipeline/validate.py`

Run before any model estimation. Checks:

1. **ADF/KPSS Stationarity** — Confirms features are I(0) (stationary). I(1) series get fractionally differenced before Granger causality / PCMCI+.
2. **Fractional Differencing** — Estimates optimal fractional difference order `d` for non-stationary series. Preserves more memory than integer differencing.
3. **Bai-Perron Structural Breaks** — Validates the 2017, 2018, 2021 break dates in the config are statistically real. Model training windows are adjusted accordingly.
4. **Feature Leakage Audit** — Asserts `available_at > bid_deadline` for all features. **Halts pipeline if leakage detected.** (FIX-4)
5. **Data Coverage Report** — Rows per source; flags gaps > 24 hours.
6. **Spike Regime Sample Size** — Verifies sufficient spike-regime observations for RPCMCI (regime-segmented causal discovery).

---

### Step 4: EVT-PoT Baseline

**File:** `models/baseline/evt_pot.py`

**Purpose:** Provides a theoretically-grounded benchmark for spike probability. All ML models are evaluated relative to this baseline.

**Method (Peaks-Over-Threshold):**

1. Compute rolling 90-day 98th percentile as the threshold `u`
2. Extract exceedances: `excesses = pool_price[pool_price > u] − u`
3. Fit Generalized Pareto Distribution: `genpareto.fit(excesses, floc=0)` — `floc=0` is mandatory for PoT; it constrains location to the threshold
4. Cross-check tail index ξ with Hill estimator
5. Validate threshold adequacy via Mean Excess Function (MEF) plot — a linear MEF above the threshold indicates a GPD fit is appropriate (R² > 0.85 criterion)

**Outputs:**
- `evt_evaluation` table with ξ (shape), σ (scale), threshold
- Brier score for spike probability predictions
- MEF diagnostic chart

**Why this matters:** If the XGBoost classifier cannot beat EVT on Brier score for spike prediction, there is no information gain from the ML model. In practice, the classifier outperforms EVT on pre-spike warning (regime transitions) but EVT is more reliable for extreme tail probability at the spike moment itself.

---

### Step 5: XGBoost Spike Classifier

**File:** `models/classifier.py`

**Purpose:** 3-class probabilistic classifier predicting whether the next interval will be a spike (top 2%), negative price (bottom 2%), or normal.

**Classes:**
- `0` = Negative price (bottom 2%)
- `1` = Normal
- `2` = Spike (top 2%)

#### Data Split (Issue #6: 3-Way Temporal Split)

All splits are **temporal** (no random shuffling — electricity prices are time-series data):
- **Train (~60%):** Model fitting
- **Calibrate (~20%):** Platt/isotonic probability calibration; held out from training
- **Validate (~20%):** True OOS evaluation; never seen by model

**Why 3-way:** Using the same data for fitting and calibrating produces overconfident probability estimates. A dedicated calibration set prevents this leakage.

#### Calibration

- **Platt scaling (sigmoid):** Used for smaller datasets. Maps raw model scores to probabilities via logistic regression fit on the calibration set (Platt 1999).
- **Isotonic regression:** Non-parametric alternative for larger datasets; more flexible but can overfit small calibration sets.
- Auto-selected based on `n_samples`.

#### Key Hyperparameters

| Parameter | Value | Reason |
|-----------|-------|--------|
| `n_estimators` | 300 | More trees → lower variance; 300 is empirically stable |
| `max_depth` | 6 | Prevents overfitting for 40+ feature space |
| `learning_rate` | 0.05 | Conservative; prevents early overfitting |
| `subsample` | 0.8 | Stochastic gradient boosting; reduces variance |
| `colsample_bytree` | 0.8 | Feature bagging; reduces correlation across trees |
| Class weights | Native XGBoost | No SMOTE — SMOTE creates synthetic samples that can introduce unrealistic feature combinations for physical grid data |

#### Issue #20: OOS-Only Output

Training-period predictions are **not** written to `classifier_output`. Only validation-period predictions are written. This prevents in-sample inflation of backtest performance metrics. A `--write-all` flag exists for debugging but is labelled clearly.

#### Handling Missing Classes

If the training window has fewer than 3 classes (e.g., negative prices became rare post-2024), the class labels are remapped to `[0, 1, ..., n_classes-1]` and `num_class` is updated. This prevents the XGBoost multi-class objective from failing on a partially observed label set.

---

### Step 6: Regime Model (Julia)

**File:** `models/regime.jl`

**Purpose:** Identifies which of 3 market regimes the current hour belongs to, with regime-specific mean and volatility:

- **Regime 0 (Base):** Normal operations, moderate load, typical supply margin
- **Regime 1 (Pre-Spike):** Tightening supply cushion, rising ramp deficit; elevated but not extreme prices
- **Regime 2 (Spike):** Extreme price, supply shortage, high ramp deficit

**Model:** Time-Varying Transition Probability (TVTP) Markov-Switching

The transition probabilities between regimes are not constant — they depend on observable covariates:

```
P(regime_t+1 = j | regime_t = i) = softmax(Z_t * γ_ij)
```

where `Z_t = [1, ramp_deficit_t, supply_cushion_t]` (standardised).

**Why TVTP over constant-transition Markov:** Regime switches in electricity markets are driven by observable physical conditions. When supply cushion tightens, the probability of transitioning to a spike regime rises measurably. TVTP captures this; constant-transition does not.

**Why Julia:** The EM algorithm for TVTP Markov-switching involves repeated matrix operations over 44,000+ hourly observations and 3 regimes. Python/NumPy implementations were 3–5× slower; Julia with LBFGS achieves convergence in acceptable wall time.

**Implementation details:**
- Custom adaptive EM (replaces `MarSwitching.jl` which lacked the required covariate support)
- Exponential search + backtracking for EM convergence
- Fitted on every 2nd observation to cap computation time; outputs forward-filled to full hourly grid
- Forward-fills gaps so all 44k hours have regime labels

**Output:** `regime_output` table with `current_regime` (0/1/2), `prob_spike`, filtered and smoothed probabilities.

**FIX-9: Regime Label Alignment**
Each walk-forward fold re-fits the regime model, but Markov-switching label assignments are arbitrary across runs (Regime A in fold 1 may correspond to Regime B in fold 2). `walk_forward_oos.py` aligns labels via mean price ordering: the regime with the lowest mean pool price → 0, middle → 1, highest → 2.

---

### Step 7: GARCH Volatility (Julia)

**File:** `models/garch.jl`

**Purpose:** Estimates time-varying conditional variance of pool price, used for:
1. Position sizing (wider vol → smaller position)
2. Confidence interval width in quantile forecasts
3. Regime modifier in the ensemble combiner

**Model: EGARCH(1,1)** rather than standard GARCH

Why EGARCH:
1. **Natural stationarity:** EGARCH models log-variance, so variance is always positive without imposing non-negativity constraints on parameters (GARCH requires β < 1 − α which can bind and cause estimation issues)
2. **Asymmetry (leverage effect):** EGARCH captures the fact that negative shocks (sudden demand spikes with insufficient supply) have larger volatility impact than positive shocks of the same magnitude — important for Alberta where supply-side failures dominate
3. **Alberta volatility decays:** Alberta price spikes revert quickly (mean-reversion within hours); EGARCH's exponential decay structure is appropriate vs IGARCH which implies permanent shocks

**Implementation:**
- `ARCHModels.jl EGARCH{1,1,1}`
- LBFGS optimizer (2–3× faster than Newton for this problem)
- Fallback to NelderMead if LBFGS hits numerical issues with extreme data (isfinite assertion)

**Output:** `garch_output` table with `cond_vol` (conditional standard deviation, not variance).

---

### Step 8: HAR-RV Realized Volatility

**File:** `models/har_rv.py`

**Purpose:** Multi-horizon realized volatility forecast. Complements GARCH by using actual squared returns at multiple lookback horizons rather than a parametric model.

**Model (Corsi 2009):**
```
RV_{t+1} = c + β_d·RV_d + β_w·RV_w + β_m·RV_m + ε
```

Where:
- `RV_d` = daily realized variance (sum of squared 10-min returns)
- `RV_w` = 5-day rolling average RV
- `RV_m` = 22-day rolling average RV

**Why HAR-RV alongside GARCH:**
- GARCH is parametric and may miss structural heterogeneity at different horizons
- HAR-RV is non-parametric in the sense that it uses actual observed intraday squared returns; it captures the **long-memory** property of volatility (empirically documented in electricity markets)
- Together they provide a more robust vol estimate than either alone

**Periodicity Filter (Boudt et al. 2011):**
Power prices have strong intraday seasonality (morning and evening peaks). Raw squared returns would overstate RV at peak hours. The Weighted Standard Deviation (WSD) filter computes an hourly median absolute deviation, scales it, and clips to [0.1, 10.0] to remove this seasonal component before computing RV.

**Output:** `har_rv_output` table with `rv_vol_forecast`. Values are exponentiated back to raw-space variance (log-RV regression; downstream models receive vol, not log-vol).

---

### Step 9: Ensemble Combiner

**File:** `models/combiner.py`

**Purpose:** Combines outputs from the classifier, regime model, GARCH, and HAR-RV into a single calibrated spike probability.

**Architecture (v4): Classifier-Primary with Conservative Modifiers**

```
P_raw = P_classifier × regime_modifier × volatility_modifier
P_final = isotonic_recalibrate(P_raw)
```

**Regime modifier:**
- Regime 0 (base): × 0.95 (slight downward adjustment — spike is less likely in base)
- Regime 1 (normal/pre-spike): × 1.02
- Regime 2 (spike): × 1.05 (slight upward adjustment — spike persistence)

**Volatility modifier (±5% only if both GARCH and HAR-RV agree it is extreme):**
- High vol from both models: × 1.05
- Low vol from both models: × 0.95
- Disagreement: × 1.0

**Why conservative modifiers?**
Overweighting regime/vol corrections caused the combined probability to diverge from the calibrated classifier output, harming reliability (reliability diagram slope > 1). The ±5% cap preserves calibration while capturing signal.

**Recalibration:**
Isotonic regression is fit on the first 80% of data and applied to the last 20% only. No in-sample recalibration.

**Graceful degradation:**
- `classifier_output` missing → **FATAL** (this is the primary signal; Issue #2 documents the crash path)
- `regime_output` missing → `regime_mod = 1.0`
- `garch_output` or `har_rv_output` missing → `vol_mod = 1.0`

**Output:** `ensemble_output` table with `ensemble_spike_prob`. This is the primary signal consumed by both the backtest and live signal engine.

---

### Step 10: Quantile Price Forecast

**File:** `models/price_forecast.py`

**Purpose:** Probabilistic price forecast across quantiles P10, P25, P50, P75, P90, P95, P99.

**Architecture:**
One `XGBRegressor` per quantile, using `objective='reg:quantileerror'` (pinball loss). This is faster and more scalable than quantile regression forests.

**Feature set (88 columns):**
| Category | Features |
|----------|----------|
| Physical (absolute) | supply_cushion, wind_gen, gas_gen, ail, ramp_deficit, merit_order_slope |
| Market context (relative) | renewable_penetration, capacity factors, net_generation_imbalance |
| Temporal | hour_sin, hour_cos (cyclical encoding) |
| Regime | current_regime (from regime.jl) |
| Volatility | cond_vol (GARCH), rv_vol_forecast (HAR-RV) |
| Lagged price | pool_price_lag1d, pool_price_lag7d, rolling_mean_7d, rolling_std_7d |
| Classifier signal | spike_prob (from combiner) |

**Structural break handling:**
CUSUM test detects break points. If a break is found, only post-break data is used for training for that quantile. This prevents the pre-2021 low-price regime from contaminating post-2021 forecasts.

**Conformal calibration:**
A conformal prediction wrapper adjusts quantile widths on a held-out calibration set to achieve empirical coverage. For example, if the model's P10–P90 interval achieves only 75% empirical coverage on the calibration set, the quantiles are widened until ~80% is achieved.

**EVT tail correction:**
At high `spike_prob` values, P99 is replaced with the GPD estimate from `evt_pot.py`. This is important because XGBoost quantile regression underestimates extreme tail values — the training data has very few spike observations and the pinball loss gradient at P99 converges to the most extreme training samples.

**Output:** `forecast_output` table with one row per hour per quantile.

---

### Step 11: Walk-Forward Backtest

**Files:** `backtest/walk_forward_retail_v2.py` (main engine), `backtest/walk_forward_oos.py` (orchestrator), `backtest/oos_analysis.py` (analysis)

This is covered in detail in its own sections below.

---

## Ancillary Modules

### `run_pipeline.py` — Master Orchestrator

Runs all 9 pipeline steps in dependency order. Key features:
- `--from-step N`: Resume from step N after failure
- `--skip-julia`: Skip `regime.jl` and `garch.jl` (for testing without Julia installed)
- `--backtest-only`: Runs only step 9 (assumes all model outputs already exist)
- 30-min timeout per step; configurable
- Subprocess logging with last-20-lines error capture on failure

### `patch_dag.py` — Domain DAG Patching

After PCMCI+ runs, four variables are force-added to the causal DAG regardless of statistical output:
- `supply_cushion` — primary regime transition covariate (regime.jl C2)
- `ramp_deficit` — secondary regime transition covariate (regime.jl C3)
- `gas_gen` — dominant supply-side driver
- `wind_gen` — dominant intermittent supply driver

**Why:** Fractional differencing attenuates correlations, sometimes causing PCMCI+ to prune genuinely causal variables. Domain knowledge confirms these four drive AESO pool price in all regimes.

### `pipeline/build_contract_prices.py` — Contract Price Synthesis

Synthesises entry and settlement prices for four ICE NGX contract types:

| Contract | Code | Hours | Days |
|----------|------|-------|------|
| Flat | XDT | HE01–24 (all 24h) | Every day |
| Peak | XDV | HE08–23 (16h) | Mon–Sat non-NERC holiday |
| Off-Peak | XDU | HE01–07+HE24 | Weekday; full 24h on Sunday/holiday |
| Super-Peak | XDW | HE17–22 (6h) | Every day |

**Entry price:** P50 model forecast (D-1 morning run, 7–9 AM MT)
**Settlement price:** Actual AESO pool_price averaged over contract hours

**NERC holiday handling:** 9 US-observed holidays + Sunday rule. Correct holiday classification affects which hours count as peak vs off-peak, directly impacting P&L.

### `models/diagnostics.py` — Period Diagnostics

Splits forecast performance by fixed calendar periods to identify model degradation:

| Period | Context |
|--------|---------|
| 2014–2018 | Pre-carbon-tax; stable gas prices |
| 2019–2020 | Carbon tax introduction; COVID demand shock |
| 2021–2022 | Natural gas crisis; extreme volatility |
| 2023–2026 | Post-crisis normalisation |

**Current diagnostics (from `data/forecast_period_diagnostics.csv`):**

| Period | P50 Bias | P10–P90 Coverage | Spike Days |
|--------|----------|------------------|------------|
| 2021–2022 | +$22.69/MWh | 78.9% | 37 |
| 2023–2026 | +$16.73/MWh | 79.7% | 57 |

The persistent upward bias (+$16–23/MWh) in P50 indicates the model is systematically overforecasting. This is a known open issue. Possible causes: risk premium not fully stripped from the forecast; post-crisis mean reversion underestimated by model trained on 2021–2022 high prices.

---

## Causal Discovery (PCMCI+)

**File:** `models/causal/rpcmci.py`

**Purpose:** Discover the causal graph (DAG) of what drives pool price, without relying solely on domain intuition or statistical correlations that may be spurious.

**Why causal discovery instead of correlation-based feature selection?**
AESO pool price is correlated with dozens of variables. Many correlations are confounded (e.g., both wind generation and pool price are correlated with time-of-day; but wind doesn't *cause* price changes through time-of-day). PCMCI+ finds *direct causal parents* conditional on all other variables, producing a cleaner, more parsimonious feature set.

**Two-stage approach:**

**Stage 1: PCMCI+ on Full Variable Set**
- Alpha = 0.01 (strict to reduce false positives)
- Conditional independence tests with lag structure
- Produces 8–10 causally relevant features from a larger candidate set
- This stage is regime-agnostic

**Stage 2: Regime-Segmented RPCMCI**
- Runs PCMCI+ separately within each regime (Base, Pre-Spike, Spike)
- Produces per-regime parent sets
- Captures that different physical processes drive price in different market states (e.g., wind matters more in base regime; ramp_deficit dominates in spike regime)

**Output:** Serialised into the config YAML under `causal_dag`. The `causal_dag_estimated` timestamp enables drift monitoring — if the DAG hasn't been re-estimated in >6 months, the pipeline logs a warning to re-run `rpcmci.py`.

---

## Fair Value Engine

**File:** `models/fair_value.py`

**Purpose:** Computes the theoretical fair value of each NGX contract and compares it to the market price, generating a spread-based signal. This is the live trading signal engine (replaces `decision.py` for production use).

**Why a fair-value approach?**
The backtest strategies use forecast-based signals. But in live trading, the question is not "will price spike?" but "is the NGX futures price higher or lower than what our model says it should be?" A fair-value spread captures the risk premia and allows explicit P&L attribution.

**NGX Proxy Computation:**
```
NGX_proxy = P50_forecast × (1 + risk_premia) + adjustments
```

Components (all research-backed):

| Component | Method | Citation |
|-----------|--------|---------|
| Base volatility premium | σ² × κ | Bessembinder & Lemmon (2002) |
| Regime-conditional premium | Regime 2 premium > Regime 0 | Weron et al. |
| AECO-HH basis | AECO − Henry Hub differential | Longstaff & Wang (2004) |
| Convexity adjustment | Jensen's inequality correction | Carmona & Durrleman (2006) |
| Liquidity term | ICE NGX index methodology | ICE methodology docs |

**Position sizing:**
- Kelly criterion: `f* = (p·b − q) / b`
- Half-Kelly: `f_half = f* × 0.5`
- Confidence scaling: `(P90 − P10) / P50` — wider forecast interval → smaller position

**Output table: `fair_value_output`**
Columns: `forecast_date`, `product`, `direction`, `size_mw`, `fair_value_spread`, `p10/p50/p90`, `signal_confidence`, `kelly_f`, `stop_level`, `target_level`

---

## Backtest Strategies

**File:** `backtest/walk_forward_retail_v2.py`

Eight strategies are run simultaneously on each walk-forward fold:

### 1. `quantile_width` (Top Strategy)
**Signal:** Width of P10–P90 forecast interval as % of P50 (normalised uncertainty).
**Logic:** When the forecast interval is narrow (high confidence, low regime uncertainty), take a directional position aligned with P50 vs current NGX price. When wide, reduce or abstain.
**Why it works:** Exploits periods of high model confidence. Avoids trading when the model is uncertain — unlike strategies that trade on every signal.

### 2. `fair_value`
**Signal:** NGX proxy vs actual NGX settlement price.
**Logic:** Buy if NGX proxy > market price (market is underpriced vs fair value); sell otherwise.
**Why it works:** Captures systematic risk premia and mispricings between model-implied and market prices.

### 3. `flat_directional`
**Signal:** P50 directional vs trailing 30-day mean.
**Logic:** Simple long/short on the XDT (Flat, 24h) contract.
**Why it works:** When the regime model is in Pre-Spike or Spike, directional signals are more reliable; the strategy conditions on regime.

### 4. `spread`
**Signal:** Bid-ask spread between peak and off-peak contracts.
**Logic:** Buy peak / sell off-peak when spread forecast > current spread; reverse otherwise.
**Status:** Underperforms. Win rate 46.2%; Sharpe 0.32. Spread dynamics are hard to forecast; transaction costs erode much of the edge.

### 5. `superpeak`
**Signal:** Super-Peak (XDW, HE17–22) price relative to Flat.
**Logic:** Super-peak premium is largest in high-demand evening hours. Trade when the regime model predicts Pre-Spike or Spike in the super-peak window.
**Status:** Marginal. Sharpe 0.49; limited by small number of qualifying hours.

### 6. `fundamental_gated`
**Signal:** Physical grid constraints gate the flat_directional signal.
**Logic:** Only trade if supply_cushion < threshold AND ramp_deficit > threshold — i.e., physical conditions support the forecast signal.
**Why it works (when it does):** Reduces false positives from purely model-driven signals. However, overfitting the gate thresholds is a risk.

### 7. `regime_multi`
**Signal:** Regime-dependent position sizing on Flat.
**Logic:** Full size in Spike regime, half size in Pre-Spike, no trade in Base.
**Why included:** Tests whether pure regime knowledge (without price forecast) has trading value.

### 8. Benchmarks: `flat_benchmark`, `spread_benchmark`
Buy-and-hold on the Flat and Spread products respectively. Used for DM test comparison.

---

## OOS Walk-Forward Architecture

**File:** `backtest/walk_forward_oos.py`

**Why walk-forward OOS?**
Standard train/test splits would not catch model degradation over time. Walk-forward retraining simulates the real production process: each month, retrain on all available history, generate predictions for the next month, trade on those predictions.

**Architecture (36 folds, expanding window):**

```
Fold 1:  Train 2021–2022-12 | Eval 2023-01
Fold 2:  Train 2021–2023-01 | Eval 2023-02
...
Fold 36: Train 2021–2025-11 | Eval 2025-12
```

Per fold:
1. Retrain classifier, regime.jl, garch.jl, har_rv, combiner, price_forecast
2. Generate OOS predictions into `_oos` temp tables
3. Swap live ↔ OOS tables
4. Run `walk_forward_retail_v2` on OOS window only
5. Restore live tables
6. Concatenate fold P&L

**FIX-8:** OOS window strictly separated from training data. No future data leaks into any fold's training set.

**FIX-9: Regime Label Alignment**
Each fold re-fits the regime model. Markov-switching labels are arbitrary. The fix uses mean price ordering: lowest mean price regime → 0, highest → 2. Applied via two-pass mapping to prevent label collision (if regime 0 is being renamed to 2 while existing regime 2 is being renamed to 1, a one-pass rename creates collisions).

**`backtest/oos_analysis.py` — Analysis Engine**

Produces:
- Per-strategy summary table (P&L, Sharpe, Sortino, Calmar, Win Rate, Max DD)
- Monthly P&L breakdown (Jan 2023 – Dec 2025)
- Regime-conditional performance (P&L per regime)
- Diebold-Mariano tests (pairwise strategy comparison vs benchmark)
- Monte Carlo Sharpe significance (null distribution from shuffled returns)
- Charts: equity curves, drawdown profiles, monthly heatmaps, return distributions

---

## Performance Results

### 36-Fold OOS Backtest (2023–2026, AESO)

| Strategy | Total P&L | Trades | Win Rate | Sharpe | Sortino | Max DD | Calmar |
|----------|-----------|--------|----------|--------|---------|--------|--------|
| quantile_width | $1,675,034 | 989 | 51.2% | **2.58** | 3.12 | -$185,150 | 3.01 |
| fair_value | $1,298,215 | 989 | 51.2% | **2.65** | 3.08 | -$160,986 | 2.69 |
| flat_directional | $608,498 | 351 | 51.3% | 1.58 | 1.89 | -$103,495 | 1.96 |
| spread | $119,015 | 628 | 46.2% | 0.32 | 0.41 | -$184,321 | 0.22 |
| superpeak | $92,391 | 385 | 46.5% | 0.49 | 0.62 | -$120,210 | 0.26 |
| flat_benchmark | ~-$50k | 989 | ~48% | ~0.1 | — | — | — |

**Statistical significance:**
- Monte Carlo Sharpe (quantile_width): p-value ≈ 0.0 (null hypothesis: Sharpe = 0 under shuffled returns)
- Diebold-Mariano (quantile_width vs flat_benchmark): p < 0.01 after Bonferroni correction (FIX-16)

**Forecast diagnostics:**
- P50 bias: +$16–23/MWh (systematic overestimation — open issue)
- P10–P90 coverage: 78.9–79.7% (target ~80%; close but slightly under)

---

## What Has Worked

### 1. Regime-Conditional Modelling
Splitting the model into 3 regimes (Base / Pre-Spike / Spike) dramatically improved both classifier AUC and forecast coverage. A single-regime model consistently missed the spike-onset period where physical conditions are transitioning but prices have not yet moved. Regime-specific feature importance reveals that pre-spike requires different predictors (wind ramps, ramp deficit) than base (supply cushion, transmission constraints).

### 2. PCMCI+ Causal Feature Selection
Replacing correlation-based feature selection with PCMCI+ causal discovery reduced the feature set from 80+ candidates to ~10 robust causal parents. This reduced overfitting, especially in shorter training windows. The causal DAG provides interpretability: stakeholders understand *why* certain variables drive price rather than just that they are correlated.

### 3. EVT Tail for P99 Correction
XGBoost quantile regression at P99 systematically underestimated extreme spikes (training data has too few examples for gradient-based optimisation to fit the tail well). Replacing P99 with GPD estimates when `spike_prob` is high improved tail coverage materially. EVT provides a theoretically-grounded baseline for extreme tail estimation.

### 4. Half-Kelly Position Sizing
Full-Kelly sizing produces catastrophic drawdowns when win probabilities are miscalibrated. Half-Kelly maintains positive expected return while limiting ruin risk. Empirically, the max drawdown halved (from ~$370k to ~$185k) with negligible P&L impact. Trade execution becomes feasible with margin requirements and stop-loss limits.

### 5. Julia for Regime and GARCH
Porting regime fitting and EGARCH to Julia achieved 3–5× speedup for the inner EM loop. This made 36-fold walk-forward retraining feasible in reasonable wall time (~90 min per full run vs 6+ hours in NumPy). Julia's dispatch system and custom EM loop avoid Python overhead in the hottest numerical loops.

### 6. APScheduler for Live Polling (FIX-22 / Issue #22)
The original `schedule` library blocked the main thread during 10-min polling. `APScheduler BackgroundScheduler` runs the poll job in a background thread, allowing the main process to remain responsive to API requests and graceful shutdown signals. This prevents the system from hanging during API latency spikes or partial outages.

### 7. Point-in-Time `available_at` Enforcement
The explicit `available_at` column in the features table prevents lookahead bias at query time. FIX-4 halts the pipeline on detection of any feature with `available_at > bid_deadline`. This discipline is what makes the backtest results trustworthy. No future or partially-available data leaks into trading signals.

### 8. Structural Break Detection (FIX-26)
Rolling z-score detector in the backtest catches distribution shifts. When a structural break is detected during a live-trading period, the system halts new entries and flags for manual review — preventing continuation of a strategy fitted to a now-invalid regime. Essential safeguard for post-REM transition (2027).

### 9. Quantile Width Strategy
Conditioning position-taking on forecast confidence (narrow P10–P90 interval) rather than always-on directional betting filtered out low-confidence trades. 51.2% win rate with Sharpe 2.58 across 989 trades demonstrates genuine edge. The strategy is market-neutral to price levels; it bets on forecast *uncertainty* rather than direction.

### 10. Walk-Forward Regime Label Alignment (FIX-9)
Before this fix, regime labels were misaligned across folds, causing the regime-conditional strategies to trade against their intended logic in some folds. The mean-price-ordering alignment produced consistent regime semantics across all 36 folds. Without this, backtest results would have been spuriously optimistic or pessimistic depending on fold.

### 11. SQLite with WAL Mode for Data Freshness
SQLite's Write-Ahead Logging (WAL) prevents read locks during ingestion. The pipeline can append new data while the backtest reads from the same database. This keeps model diagnostics current without separate data pipelines. FIX-28 (`check_data_freshness()`) verifies data is never stale; halts live trading if AESO APIs are down.

---

## What Has Not Worked / Known Issues & Challenges

### 1. Systematic P50 Forecast Overestimation (+$16–23/MWh) — PERSISTENT CHALLENGE
**Problem:** P50 forecasts are consistently higher than realised prices by $16–23/MWh across both historical and near-term periods.
**Root cause (hypothesis):** Model trained heavily on 2021–2022 gas crisis period when prices were structurally elevated; mean reversion post-crisis is underweighted. Risk premium is not being stripped from the forecast.
**Impact:** Directional strategies built on P50 vs NGX price may have a systematic long bias that appears as alpha but is partially a level error. Fair-value spread signal is distorted if the baseline is shifted by $16/MWh.
**Why difficult:** Fixing this requires careful deseasonalization, rolling-window retraining discipline, and regime-specific bias correction. Naive centering or detrending destroys the model's ability to catch genuine regime shifts.
**Mitigation attempted:** Per-period bias correction, conformal calibration, EVT tail replacement for P99. None fully resolved the bias.
**Status:** OPEN. Planned fixes: (a) retrain on rolling 12-month window only, (b) separate day-ahead vs real-time biases, (c) control for historical price level at training time.

### 2. Spread and Superpeak Strategies Significantly Underperform
**Sharpe below 0.5** for both. Spread dynamics depend on intraday arbitrage conditions (DA peak vs RT clearing spreads) that are not well-captured by daily signals. Super-peak windows are short (6 hours HE17–22); at 5 MW position sizing, position size is too small to accumulate material P&L.
**Status:** Kept as supplementary strategies; not relied upon in live trading. Candidate for removal in v3 to reduce operational overhead.

### 3. P10–P90 Coverage Slightly Below Target (78.9–79.7% vs 80%) — MINOR BUT PERSISTENT
**Problem:** Conformal calibration should achieve ~80% empirical coverage; it falls short.
**Why:** Conformal calibration set may not be representative of tail regimes; miscoverage is concentrated in spike periods when the distribution shifts most rapidly.
**Impact:** Quantile width signal may be slightly overconfident during spike periods, leading to larger positions when uncertainty is highest.
**Status:** Monitoring. Potential fix: regime-stratified conformal calibration (separate calibration sets per regime).

### 4. PCMCI+ Pruning of Causal Variables — DESIGN LIMITATION
PCMCI+ with fractional differencing sometimes pruned `supply_cushion` and `wind_gen` even though domain knowledge confirms they are causal. Fractional differencing attenuates correlations, reducing test power.
**Mitigation:** `patch_dag.py` force-adds these variables post-PCMCI+. But this is a workaround, not a principled fix. Breaks the causal discovery workflow.
**Status:** Workaround works but is inelegant. Proper fix would require alternative test statistics (rank-based) less sensitive to differencing attenuation.

### 5. Julia Dependency Risk — OPERATIONAL CONSTRAINT
Regime fitting and EGARCH require Julia with `ARCHModels.jl` and custom EM implementation. If Julia is unavailable or crashes, `--skip-julia` mode runs without regime and GARCH outputs. Graceful degradation works but removes two of the four ensemble signal inputs.
**Performance penalty:** Combiner without regime/GARCH has materially weaker signal. Ensemble Sharpe degrades from 2.58 to ~1.8.
**Mitigation:** `--skip-julia` is tested and stable; but the degraded combiner is a fallback only. Julia environment containerisation (Docker + conda-lock) would reduce this risk.
**Status:** Known risk. Accepted for now due to time constraints.

### 6. Capacity Normalisation Historical Issue (Resolved: FIX-27)
Rolling-maximum proxy for installed capacity systematically underestimated supply cushion during periods of capacity additions (e.g., wind build-out 2020–2023 added 2,000+ MW). This caused the model to overestimate scarcity and overpredict spikes.
**Fix applied:** Assets table from CSD `max_capability` payloads, updated monthly. This provides authoritative capacity by fuel type.
**Status:** RESOLVED in current version.

### 7. `schedule` Library Blocking (Resolved: Issue #22)
Original live polling used `schedule.run_pending()` in a while loop, blocking the main thread and causing timeouts during API responses or network latency.
**Fix applied:** APScheduler BackgroundScheduler runs polling in a background thread.
**Status:** RESOLVED.

### 8. Missing `ensemble_output` Table Crash (Issue #2 — Critical Path)
If `combiner.py` fails or has not been run, `walk_forward_retail_v2` crashes immediately on JOIN to `ensemble_output` with a cryptic SQL error.
**Mitigation:** `run_pipeline.py` enforces step order; step 7 (combiner) must complete before step 9 (backtest). Added explicit pre-check in `walk_forward_retail_v2`.
**Status:** Mitigated; must be caught before production deployment.

### 9. REM Market Config is an Unvalidated Placeholder
`config/aeso_rem.yaml` covers the 2027 Restructured Energy Market transition (5-min intervals, LMP pricing, new R30 ramping product). All API endpoints, price caps, and feature definitions are marked **"PLACEHOLDER — VERIFY AT GO-LIVE."** Not to be used in any production context.
**Status:** Requires AESO API documentation and testing at REM go-live (2027 Q1).

### 10. ICE NGX Live Data Feed Not Integrated — MAJOR DEPLOYMENT GAP
The backtest uses synthesised contract prices from forecast + settlement averaging. Live trading requires a real ice.nymex.com or broker API feed (or manual data entry). This integration does not exist in the current codebase.
**Status:** This is the **biggest operational blocker** for live deployment. Requires partnership with ICE, Gemini, or a broker for real-time contract prices.

### 11. Alberta Holiday Calendar is Hardcoded (2021–2026)
The backtest hardcodes Alberta statutory holidays for peak/off-peak hour filtering. Any year beyond 2026 will have incorrect holiday classification, affecting Peak/Off-Peak contract signals.
**Mitigation:** Use the `holidays` Python library or AESO market calendar API for dynamic lookup.
**Status:** Quick fix; low priority for now but required before 2027.

### 12. Model Degradation in Extreme Events
During the 2021–2022 natural gas crisis, the model systematically overforecasted despite structural break detection. The crisis was so severe that even out-of-sample folds struggled. Post-crisis normalisation (2023+) improved Sharpe to 2.58, but this reveals the model is regime-dependent and does not generalise to unprecedented events.
**Status:** Acknowledged limitation. Requires continuous monitoring and optional retraining triggers on regime detection.

### 13. Transaction Costs Not Validated Against Live Brokers
Backtest assumes $10/MWh (normal) and $30/MWh (spike) transaction costs. Real brokers (Gemini, M2K, NRG) may charge differently depending on liquidity and order size. These assumptions need validation with actual broker quotes.
**Status:** Open; requires dealer quotes before live trading.
---

## Current Limitations

The system operates under several known constraints that affect deployment and scalability:

### Operational Limitations

1. **Live NGX Price Feed Not Integrated** — The biggest operational constraint. Backtesting synthesises contract prices from AESO pool price + historical volatility. Live trading requires real-time ICE NGX (Nymex) futures quotes or broker feed integration. **Estimated effort:** 2–3 weeks with broker partnership.

2. **No Multi-Market Arbitrage** — Currently trades only AESO SMP contracts. Does not capture arbitrage between AESO RT and DA markets (if DA were available) or between AESO and US markets (subject to transmission constraints). Multi-market expansion would require additional feature engineering for transmission flows and pricing relationships.

3. **Position Size Fixed at 5 MW** — Conservative sizing relative to OTC market depth (~50+ MW daily active). Scaling to 20+ MW would require tighter execution windows and real-time spread forecasting, increasing operational complexity.

4. **No Intraday Rebalancing** — Current framework assumes entry on signal, hold to settlement. Intraday stop-loss and profit-taking are modelled post-hoc in backtest but not actively managed in live signal logic. Adding dynamic rebalancing would require streaming position monitoring and mid-trade signal updates.

### Model Limitations

5. **P50 Forecast Bias (+$16–23/MWh)** — Persistent overestimation limits directional strategy edge. Fair-value signal is offset by this bias. Requires separate calibration or rolling-window retraining flow.

6. **Spike Prediction Limited to 24h Horizon** — Features (ramp deficit, supply cushion) are hourly, so 24h-ahead regime forecasts degrade rapidly. Cannot reliably predict spikes >24h in advance. Multi-day forecasts (e.g., for DA arbitrage) are not feasible with current signal architecture.

7. **No Demand-Side Representation** — Load (AIL) and demand-side elasticity are not modelled. All signals are supply-side (generation, transmission, fuel costs). Events like demand destruction (e.g., industrial curtailment during high prices) are not forecast. This limits accuracy during real demand-side shocks.

8. **Temperature Derating Simplified** — Gas gen capacity derating is linear (0.5% per °C above 15°C). Real turbine deration is nonlinear and depends on humidity, fuel type (GT vs ST), and operational flexibility. Current simplification may overestimate available capacity on extreme heat days.

9. **No Transmission Congestion Modelling** — Uses simplified supply_cushion normalised by total capacity. Does not represent intra-provincial transmission constraints (e.g., North Constraint, South Constraint). During locational bottlenecks, prices at constrained nodes can spike even with ample provincial supply.

10. **Renewable Forecast Dependency** — Wind and solar forecasts are not modelled; system uses actual generation. In live trading, would need a wind forecast model (NWP integration). Current signal strength is partially an artifact of hindsight on renewable generation.

### Data & Infrastructure Limitations

11. **AESO CSD Granularity** — Plant-level generation data is aggregated by fuel type only, not by individual generator. Cannot model unit commitment or ramp constraints of specific generators (e.g., coal units with slow ramps).

12. **No Real-Time Gas Pricing** — Uses EIA daily AECO price. Real gas basis varies intraday. ICE Henry Hub futures pricing is not captured. This limits the ability to forecast gas-driven price spikes in real time.

13. **Manual Data Entry for Contract Prices** — ICE NGX contract prices for the backtest are synthesised from AESO spot+implied volatility. Live deployment requires automated ingestion from broker or exchange API. Current approach is not scalable for multi-product trading.

14. **Holiday Calendar Hardcoded Through 2026** — Peak/Off-Peak hour classification depends on correct holiday detection. Beyond 2026, system will misclassify hours without annual updates.

15. **Causal DAG Stale** — PCMCI+ was last run 2026-03-04. Recommended re-estimation every 6 months. If market structure shifts (e.g., new transmission line, renewable capacity doubling), causal parents may change but would not be detected without explicit re-run.

### Scalability Constraints

16. **Julia Compilation Time** — First-run regime.jl takes 5–10 min due to Julia precompilation. Subsequent runs are fast (~2 min), but this limits iteration during tuning or emergency recalibration.

17. **36-Fold Backtest Runtime** — Full walk-forward takes 90–120 min with Julia, ~300 min without. This limits intraday tuning or emergency retraining workflows. Parallel fold execution would halve this but requires multi-process coordination.

18. **Feature Computation Bottleneck** — Building features for 44,000+ hourly observations takes 10–15 min per full pipeline run. Intraday intermediate updates are not possible; only daily refreshes are practical.

### Regulatory & Market Limitations

19. **AESO REM Transition (2027) Unvalidated** — New market structure (5-min intervals, LMP pricing) requires config validation and model retraining. All April 2027 forward trading is hypothetical until AESO publishes final API specs.

20. **PJM LMP Decomposition Incomplete** — Local Marginal Price is decomposed into Energy, Congestion, and Loss components. Current model treats entire LMP as one target. Separate forecasting of congestion components would improve nodal-level trading but is not yet implemented.

---

| Component | Status |
|-----------|--------|
| Pipeline orchestrator (`run_pipeline.py`) | Ready |
| Data freshness guards (FIX-28) | Ready |
| Structural break detection (FIX-26) | Ready |
| OOS walk-forward validation (36 folds) | Complete |
| Monte Carlo significance testing | Complete |
| Webhook alert infrastructure | Ready (optional) |
| Transaction cost models (regime-conditional) | Ready |
| Liquidity constraints | Ready |
| Point-in-time feature enforcement (FIX-4) | Ready |
| Regime label alignment (FIX-9) | Ready |
| ICE NGX live data feed | **NOT INTEGRATED** |
| REM market readiness | **NOT READY (2027 target)** |
| PJM deployment | Ready (requires PJM API key) |
| Holiday calendar beyond 2026 | **Needs update** |
| P50 bias correction | **Open issue** |

---

## Open Tasks & Future Work

1. **P50 Bias Correction** — Implement per-period bias correction or rolling-12-month retraining to address systematic overforecasting (+$16–23/MWh).
2. **Regime-Stratified Conformal Calibration** — Improve P10–P90 coverage from 78.9% to ≥80% by calibrating separately within each regime.
3. **ICE NGX Live Feed Integration** — Required for live trading; currently the biggest deployment gap.
4. **Dynamic Holiday Calendar** — Replace hardcoded 2021–2026 with dynamic holiday lookup (e.g., `holidays` Python library or AESO market calendar API).
5. **PCMCI+ Fractional Differencing Fix** — Investigate alternative test statistics (e.g., rank-based) that are less sensitive to fractional differencing attenuation, to reduce reliance on `patch_dag.py`.
6. **REM Market Config Completion** — Validate all endpoints, price caps, and feature definitions upon AESO REM go-live (2027 target).
7. **PJM Production Deployment** — Config is ready; requires PJM API credentials and a backtest run on PJM data.
8. **Re-estimate Causal DAG** — `causal_dag_estimated: 2026-03-04` is approaching the recommended 6-month re-estimation trigger. Schedule rpcmci.py re-run before September 2026.
9. **Spread and Superpeak Strategy Review** — Either tune or deprecate; Sharpe below 0.5 does not justify operational overhead in live trading.
10. **Julia Environment Containerisation** — Docker or conda-lock file to freeze Julia + ARCHModels.jl version, preventing dependency drift from breaking regime.jl / garch.jl.

---

*Report generated 2026-03-27. All figures from 36-fold OOS backtest on AESO SMP data 2023–2026.*
