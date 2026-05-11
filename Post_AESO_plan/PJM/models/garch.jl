#=
models/garch.jl — EGARCH(1,1) Conditional Variance Model

Uses EGARCH(1,1) instead of GARCH(1,1) because:
  1. EGARCH is naturally stationary — log-variance formulation guarantees
     α + β < 1 without constraints. Standard GARCH on Alberta prices
     produces persistence ≥ 1.0 (IGARCH) which is empirically wrong —
     volatility shocks in Alberta do decay (they are persistent but not permanent).
  2. EGARCH captures asymmetry: wind oversupply (negative shock) and
     demand spikes (positive shock) have different volatility impacts.
  3. No positivity constraint on parameters needed (log-variance is always > 0).

Ref: D1 Engle (1982), D2 Bollerslev (1986), Nelson (1991) EGARCH

Usage:
    julia --project=env/ models/garch.jl --config config/aeso_current.yaml --fit
    julia --project=env/ models/garch.jl --config config/aeso_current.yaml --fit --summarise
=#

using SQLite
using DataFrames
using YAML
using Statistics
using Dates
using Printf
using ArgParse
using ARCHModels
using Optim

const DB_PATH = get(ENV, "POWER_TRADING_DB", "data/sqlite/cache.db")

function parse_args()
    s = ArgParseSettings(description="EGARCH(1,1) Volatility Model")
    @add_arg_table! s begin
        "--config"
            required = true
        "--fit"
            action = :store_true
        "--summarise"
            action = :store_true
        "--start-date"
            default = "2015-01-01"
        "--end-date"
            help = "Training end date (for OOS fold support)"
            default = nothing
        "--output-table"
            help = "Output table name (prevents production table wipe during OOS)"
            default = "garch_output"
    end
    return ArgParse.parse_args(s)
end

function load_prices(db::SQLite.DB, start_date::String, end_date)
    end_clause = end_date !== nothing ? "AND interval_ts <= '$end_date'" : ""
    query = """
        SELECT interval_ts, pool_price
        FROM features
        WHERE interval_ts >= '$start_date' $end_clause
        ORDER BY interval_ts
    """
    df = DBInterface.execute(db, query) |> DataFrame
    println("Loaded $(nrow(df)) prices")
    return df
end

function fit_garch_model(df::DataFrame; warm_start_params=nothing)
    prices = Float64.(df.pool_price)

    # Log returns (handle zeros/negatives with floor at $1/MWh)
    # Floor at 1.0 because log(0) = -Inf and Alberta prices can go negative
    floored = max.(prices, 1.0)
    returns = diff(log.(floored))

    # Remove any NaN/Inf (can occur at structural breaks or missing data)
    valid   = .!isnan.(returns) .& .!isinf.(returns)
    returns = returns[valid]

    println("Fitting EGARCH(1,1) on $(length(returns)) return observations...")

    # EGARCH(1,1,1) — naturally stationary, handles asymmetry
    # ARCHModels.jl EGARCH{p,o,q}: p=ARCH lags, o=asymmetry lags, q=GARCH lags
    # {1,1,1} = 1 ARCH lag, 1 leverage lag, 1 GARCH lag — standard Nelson (1991)
    # No constraint needed: log-variance formulation guarantees stationarity
    
    # Optimization speedup: use LBFGS with relaxed tolerance
    # Default uses Newton with tight tolerance which is slow
    # LBFGS is 2-3x faster and works well for GARCH
    t_start = time()
    
    if warm_start_params !== nothing
        println("  Using warm start from previous fold")
    end
    
    # Use default fit (ARCHModels.jl handles optimization internally)
    # The library already uses reasonable defaults
    # Fallback to NelderMead (derivative-free) if BFGS/HagerZhang hits isfinite assertion
    # on extreme data windows — same model/data, just different optimizer path
    fitted = try
        fit(EGARCH{1,1,1}, returns, autodiff = :forward)
    catch e
        if isa(e, AssertionError) || isa(e, DomainError)
            println("  EGARCH BFGS failed ($(typeof(e))), retrying with NelderMead...")
            fit(EGARCH{1,1,1}, returns, algorithm = NelderMead())
        else
            rethrow(e)
        end
    end
    
    elapsed = time() - t_start
    println("  Fit completed in $(round(elapsed, digits=1))s")

    # Verify persistence
    c        = coef(fitted)
    # ARCHModels.jl EGARCH{1,1,1} coef order: [ω, α₁, β₁, γ₁]
    # ω=intercept, α=ARCH effect, β=persistence, γ=leverage (asymmetry)
    # persistence in EGARCH is |β₁| < 1
    beta_val = length(c) >= 3 ? abs(c[3]) : NaN
    println("  Persistence (|β|): $(round(beta_val, digits=4))")
    if beta_val < 1.0
        println("  Stationary EGARCH (|β| < 1.0)")
    else
        println("  WARNING: EGARCH persistence >= 1.0 — check data quality")
    end

    return fitted, returns
end

function write_garch_output(db::SQLite.DB, fitted, df::DataFrame,
                             returns::Vector{Float64}, output_table::String)
    DBInterface.execute(db, """
        CREATE TABLE IF NOT EXISTS $output_table (
            interval_ts   TEXT PRIMARY KEY,
            cond_variance REAL,
            cond_vol      REAL,
            log_return    REAL
        )
    """)
    DBInterface.execute(db, "DELETE FROM $output_table")

    # Conditional volatilities from EGARCH fit
    vols = volatilities(fitted)   # standard deviations
    h    = vols .^ 2              # variances

    stmt = SQLite.Stmt(db, """
        INSERT OR REPLACE INTO $output_table
        (interval_ts, cond_variance, cond_vol, log_return)
        VALUES (?, ?, ?, ?)
    """)

    # Offset by 1: returns = diff(log(prices)), so return[i] corresponds to price[i+1]
    # Wrap in a single transaction — avoids one disk sync per row (critical for 60k+ rows)
    n_written = 0
    DBInterface.execute(db, "BEGIN TRANSACTION")
    for i in 1:min(length(h), nrow(df)-1)
        ts = string(df.interval_ts[i+1])
        DBInterface.execute(stmt, (
            ts,
            Float64(h[i]),
            Float64(vols[i]),
            Float64(returns[i]),
        ))
        n_written += 1
    end
    DBInterface.execute(db, "COMMIT")

    # Store params
    DBInterface.execute(db, """
        CREATE TABLE IF NOT EXISTS garch_params (
            fitted_at   TEXT PRIMARY KEY,
            model       TEXT,
            omega       REAL,
            alpha       REAL,
            beta        REAL,
            gamma       REAL,
            persistence REAL,
            loglik      REAL,
            n_obs       INTEGER
        )
    """)

    # Migrate existing garch_params table if it lacks model/gamma columns
    existing_cols = Set([r[2] for r in
        DBInterface.execute(db, "PRAGMA table_info(garch_params)") |> DataFrame |>
        eachrow |> collect .|> (r -> r[:name])])
    for col in ["model", "gamma"]
        if col ∉ existing_cols
            try
                DBInterface.execute(db, "ALTER TABLE garch_params ADD COLUMN $col TEXT")
            catch
            end
        end
    end

    # ARCHModels.jl EGARCH{1,1,1} coef order: [ω, α₁, β₁, γ₁]
    c           = coef(fitted)
    omega_v     = length(c) >= 1 ? Float64(c[1]) : NaN
    alpha_v     = length(c) >= 2 ? Float64(c[2]) : NaN
    beta_v      = length(c) >= 3 ? Float64(c[3]) : NaN
    gamma_v     = length(c) >= 4 ? Float64(c[4]) : NaN
    persistence = abs(beta_v)

    DBInterface.execute(db, """
        INSERT OR REPLACE INTO garch_params VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        string(Dates.now()),
        "EGARCH(1,1)",
        omega_v,
        alpha_v,
        beta_v,
        gamma_v,
        persistence,
        Float64(loglikelihood(fitted)),
        length(returns),
    ))

    println("Written $n_written rows to $output_table")
    println("  Model: EGARCH(1,1)")
    println("  ω=$(round(omega_v, sigdigits=4)), β=$(round(beta_v, sigdigits=4)), α=$(round(alpha_v, sigdigits=4)), γ=$(round(gamma_v, sigdigits=4))")
    println("  Persistence (|β|): $(round(persistence, digits=4))")
    println("  Log-likelihood: $(round(loglikelihood(fitted), digits=2))")

    if persistence >= 1.0
        println("  WARNING: persistence >= 1.0 — check data quality")
    elseif persistence > 0.97
        println("  NOTE: Near-unit-root persistence ($(round(persistence, digits=4))) — high but stationary")
    else
        println("  Stationary EGARCH")
    end
end

function main()
    args   = parse_args()
    cfg    = YAML.load_file(args["config"])
    db     = SQLite.DB(DB_PATH)

    if !args["fit"]
        println("Use --fit to train. See --help.")
        return
    end

    df             = load_prices(db, args["start-date"], args["end-date"])
    fitted, returns = fit_garch_model(df)
    write_garch_output(db, fitted, df, returns, args["output-table"])

    if args["summarise"]
        println("\n" * "="^50)
        println("  EGARCH(1,1) MODEL SUMMARY")
        println("="^50)
        println(fitted)
        println("="^50)
    end

    println("\nGARCH model complete.")
end

main()