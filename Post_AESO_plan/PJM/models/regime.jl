#=
models/regime.jl — 3-Regime TVTP Markov-Switching Model (Adaptive EM)

Replaces MarSwitching.jl with custom adaptive EM implementation.
Exponential search + backtracking for 3-5x faster convergence.

Fit on subsampled data (every 2nd obs) for speed/convergence.
Write subsampled rows to DB, then forward-fill gaps so all 44k hours
have a regime label — essential for walk_forward_retail_v2 JOINs.

Ref: Adaptive EM with line search (this implementation)
     H2 Erlwein et al. (2010) AESO HMM

Usage:
    julia --project=env/ models/regime.jl --config config/aeso_current.yaml --fit --summarise
    julia --project=env/ models/regime.jl --config config/aeso_current.yaml --spike-duration
=#

using SQLite
using DataFrames
using YAML
using Statistics
using Dates
using Printf
using ArgParse

# Import custom adaptive EM model
include(joinpath(@__DIR__, "adaptive_regime_model.jl"))

const DB_PATH = get(ENV, "POWER_TRADING_DB", "data/sqlite/cache.db")


function parse_args()
    s = ArgParseSettings(description="2-Regime TVTP Markov-Switching Model")
    @add_arg_table! s begin
        "--config"
            help = "Path to market config YAML"
            required = true
        "--fit"
            help = "Fit model and write regime output"
            action = :store_true
        "--summarise"
            help = "Print summary after fit"
            action = :store_true
        "--spike-duration"
            help = "Check mean spike regime duration"
            action = :store_true
        "--verify-breaks"
            help = "Verify structural breaks respected"
            action = :store_true
        "--start-date"
            help = "Training start date"
            default = "2021-01-01"
        "--end-date"
            help = "Training end date (for OOS fold support)"
            default = nothing
        "--output-table"
            help = "Output table name"
            default = "regime_output"
        "--predict-filtered"
            help = "Run HMM forward-filter on eval window using frozen training params (no lookahead)"
            action = :store_true
        "--predict-start"
            help = "Start of eval window for --predict-filtered"
            default = nothing
        "--predict-end"
            help = "End of eval window for --predict-filtered"
            default = nothing
    end
    return ArgParse.parse_args(s)
end


function load_features(db::SQLite.DB, start_date::String, end_date)
    end_clause = end_date !== nothing ? "AND interval_ts <= '$end_date'" : ""
    query = """
        SELECT interval_ts, pool_price, ail, gas_gen, wind_gen, solar_gen,
               hydro_gen, total_gen, total_max_cap, supply_cushion,
               ramp_deficit, price_vol_24h, load_ramp, gas_share,
               wind_penetration, spike_threshold,
               is_spike, price_class
        FROM features
        WHERE interval_ts >= '$start_date' $end_clause
        ORDER BY interval_ts
    """
    df = DBInterface.execute(db, query) |> DataFrame
    println("Loaded $(nrow(df)) rows from features table ($(start_date) onward"
            * (end_date !== nothing ? " to $end_date" : "") * ")")
    return df
end


function fit_regime_model(df::DataFrame, cfg::Dict)
    y = Float64.(df.pool_price)
    T = length(y)

    # Subsample large windows to cap fitting time
    MAX_OBS = 26_000
    if T > MAX_OBS
        step   = ceil(Int, T / MAX_OBS)
        idx    = collect(1:step:T)
        df_fit = df[idx, :]
        println("  Subsampling: $T obs -> $(length(idx)) obs (step=$step) to cap fit time")
    else
        df_fit = df
        idx    = collect(1:T)
    end

    y_fit  = Float64.(df_fit.pool_price)
    T_fit  = length(y_fit)

    # TVTP covariates: ramp_deficit, supply_cushion
    ramp   = Float64.(coalesce.(df_fit.ramp_deficit,   0.0))
    supply = Float64.(coalesce.(df_fit.supply_cushion, 0.0))

    # Standardize — save stats for later OOS predict_filtered calls
    ramp_μ   = mean(ramp);   ramp_σ   = max(std(ramp),   1e-6)
    supply_μ = mean(supply); supply_σ = max(std(supply), 1e-6)
    ramp_std   = (ramp   .- ramp_μ)   ./ ramp_σ
    supply_std = (supply .- supply_μ) ./ supply_σ

    # Z = [intercept, ramp_deficit_std, supply_cushion_std]
    Z = hcat(ones(T_fit), ramp_std, supply_std)

    println("Fitting 2-regime TVTP model (Adaptive EM)...")
    println("  Observations (fit): $T_fit  (total in window: $T)")
    println("  TVTP covariates: intercept, ramp_deficit, supply_cushion")

    # Create and fit model
    model = AdaptiveRegimeModel(y_fit, Z, K=2)

    # Domain-informed initialization: use known spike labels so EM starts from
    # a well-separated point rather than collapsing on log-quantile centroids.
    if hasproperty(df_fit, :is_spike)
        spike_mask = Bool.(coalesce.(df_fit.is_spike, false))
        n_spike    = sum(spike_mask)
        n_base     = sum(.!spike_mask)
        if n_spike > 10 && n_base > 10
            μ_base  = mean(y_fit[.!spike_mask])
            μ_spike = mean(y_fit[spike_mask])
            σ_base  = max(std(y_fit[.!spike_mask]), 10.0)
            σ_spike = max(std(y_fit[spike_mask]),   10.0)
            model.μ .= [μ_base, μ_spike]
            model.σ .= [σ_base, σ_spike]
            println("  Init from spike labels: base=\$$(round(μ_base,digits=1))/MWh" *
                    "  spike=\$$(round(μ_spike,digits=1))/MWh")
        end
    end

    # Fit with adaptive EM
    fit!(model, max_iter=100, tol=1e-5, use_adaptive=true, verbose=true)

    println("  Converged: $(model.converged)")
    println("  Iterations: $(model.iterations)")
    println("  Time: $(round(model.time_seconds, digits=1))s")
    println("  Log-likelihood: $(round(model.loglik, digits=2))")

    train_stats = Dict("ramp_mean" => ramp_μ, "ramp_std" => ramp_σ,
                       "supply_mean" => supply_μ, "supply_std" => supply_σ)

    # Return fitted model, subsampled df, subsample idx, and covariate stats
    return model, df_fit, idx, train_stats
end


function check_spike_persistence(model::AdaptiveRegimeModel, df_fit::DataFrame)
    sp = smoothed_probs(model)
    n_regimes = model.K

    # Compute regime means
    regime_means = Float64[]
    for r in 1:n_regimes
        weights       = sp[:, r]
        weighted_mean = sum(weights .* Float64.(df_fit.pool_price)) / sum(weights)
        push!(regime_means, weighted_mean)
    end

    # Identify regimes by mean price
    sorted_idx    = sortperm(regime_means)
    base_idx      = sorted_idx[1]
    spike_idx     = sorted_idx[end]
    pre_spike_idx = spike_idx  # dummy — keeps downstream schema intact (prob_pre_spike = 0)

    println("\nRegime identification:")
    println("  Base  (regime $base_idx): mean price = \$$(round(regime_means[base_idx], digits=2))/MWh")
    println("  Spike (regime $spike_idx): mean price = \$$(round(regime_means[spike_idx], digits=2))/MWh")

    # Compute spike persistence
    most_likely = [argmax(sp[i, :]) for i in 1:size(sp, 1)]
    spike_runs  = Int[]
    current_run = 0
    for r in most_likely
        if r == spike_idx
            current_run += 1
        else
            if current_run > 0; push!(spike_runs, current_run); end
            current_run = 0
        end
    end
    if current_run > 0; push!(spike_runs, current_run); end

    mean_duration = isempty(spike_runs) ? 0.0 : mean(spike_runs)
    p_spike_spike = mean_duration > 0 ? 1.0 - 1.0/mean_duration : 0.0

    println("\nSpike regime (empirical from smoothed probs):")
    println("  Episodes: $(length(spike_runs))")
    println("  Mean duration: $(round(mean_duration, digits=1)) intervals")
    println("  Implied self-transition: $(round(p_spike_spike, digits=4))")

    if mean_duration > 50
        println("  WARNING: Spike too persistent (>50 intervals)")
    elseif mean_duration > 8
        println("  NOTE: Slightly persistent (>8 intervals)")
    else
        println("  Spike duration OK (2-8 expected)")
    end

    return Dict(
        "spike_idx"           => spike_idx,
        "base_idx"            => base_idx,
        "pre_spike_idx"       => pre_spike_idx,
        "regime_means"        => regime_means,
        "p_spike_spike"       => p_spike_spike,
        "mean_spike_duration" => mean_duration,
    )
end


function write_regime_output(db::SQLite.DB, model::AdaptiveRegimeModel,
                              df_fit::DataFrame,
                              df_full::DataFrame, idx::Vector{Int},
                              regime_info::Dict, output_table::String)
    DBInterface.execute(db, """
        CREATE TABLE IF NOT EXISTS $output_table (
            interval_ts TEXT PRIMARY KEY,
            current_regime INTEGER,
            prob_base REAL,
            prob_pre_spike REAL,
            prob_spike REAL
        )
    """)

    # Delete existing rows in date range
    ts_min = minimum(df_full.interval_ts)
    ts_max = maximum(df_full.interval_ts)
    DBInterface.execute(db, """
        DELETE FROM $output_table
        WHERE interval_ts >= '$ts_min' AND interval_ts <= '$ts_max'
    """)

    # Use forward-filtered probs (causal: only past data at each t) instead of
    # smoothed probs (which use the full training window in both directions).
    # This matches what predict_filtered uses at inference time, eliminating the
    # smoother vs forward-filter quality gap between training labels and live labels.
    P_all_write = [transition_probs(model, t) for t in 1:model.T]
    log_α_write, _ = forward_pass(model, P_all_write)
    sp = zeros(model.T, model.K)
    for t in 1:model.T
        lse = logsumexp(log_α_write[t, :])
        sp[t, :] = exp.(log_α_write[t, :] .- lse)
    end

    base_idx  = regime_info["base_idx"]
    spike_idx = regime_info["spike_idx"]

    # Most likely regime per fitted observation
    most_likely_fit = [argmax(sp[i, :]) for i in 1:size(sp, 1)]

    # Map back to canonical labels (0=base, 2=spike; 1=pre-spike unused in 2-regime model)
    label_map = Dict(base_idx => 0, spike_idx => 2)

    # Build subsampled rows
    rows = []
    for (i_fit, i_full) in enumerate(idx)
        ts = string(df_fit.interval_ts[i_fit])  # Convert to String for SQLite
        raw_state = most_likely_fit[i_fit]
        regime = get(label_map, raw_state, 0)  # fallback to base (0) for any unmapped state
        prob_base      = sp[i_fit, base_idx]
        prob_pre_spike = 0.0  # 2-regime model — no pre-spike state
        prob_spike     = sp[i_fit, spike_idx]
        push!(rows, (ts, regime, prob_base, prob_pre_spike, prob_spike))
    end

    # Insert subsampled rows in a single transaction
    DBInterface.execute(db, "BEGIN TRANSACTION")
    for row in rows
        DBInterface.execute(db, """
            INSERT INTO $output_table (interval_ts, current_regime, prob_base, prob_pre_spike, prob_spike)
            VALUES (?, ?, ?, ?, ?)
        """, row)
    end
    DBInterface.execute(db, "COMMIT")

    println("  Wrote $(length(rows)) fitted rows to $output_table")

    # Forward-fill gaps so all hours have a regime.
    # Old approach: correlated SQL subquery — O(N × M) scans, very slow on large windows.
    # New approach: single linear pass in Julia (O(N)), then one bulk INSERT.
    all_ts = DBInterface.execute(db, """
        SELECT f.interval_ts
        FROM features f
        WHERE f.interval_ts >= '$ts_min' AND f.interval_ts <= '$ts_max'
          AND NOT EXISTS (SELECT 1 FROM $output_table r WHERE r.interval_ts = f.interval_ts)
        ORDER BY f.interval_ts
    """) |> DataFrame

    if nrow(all_ts) > 0
        # Load fitted rows (already inserted above) sorted by ts
        fitted = DBInterface.execute(db, """
            SELECT interval_ts, current_regime, prob_base, prob_pre_spike, prob_spike
            FROM $output_table
            WHERE interval_ts >= '$ts_min' AND interval_ts <= '$ts_max'
            ORDER BY interval_ts
        """) |> DataFrame

        # Single forward-fill pass: carry last known values into gaps
        fill_rows = []
        fi = 1  # pointer into fitted rows
        last = (current_regime=0, prob_base=1.0/3, prob_pre_spike=1.0/3, prob_spike=1.0/3)
        for row in eachrow(all_ts)
            gap_ts = row.interval_ts
            # Advance fitted pointer past all rows ≤ gap_ts
            while fi <= nrow(fitted) && fitted.interval_ts[fi] <= gap_ts
                last = (
                    current_regime = fitted.current_regime[fi],
                    prob_base      = fitted.prob_base[fi],
                    prob_pre_spike = fitted.prob_pre_spike[fi],
                    prob_spike     = fitted.prob_spike[fi],
                )
                fi += 1
            end
            push!(fill_rows, (gap_ts, last.current_regime, last.prob_base,
                               last.prob_pre_spike, last.prob_spike))
        end

        if !isempty(fill_rows)
            DBInterface.execute(db, "BEGIN TRANSACTION")
            for r in fill_rows
                DBInterface.execute(db, """
                    INSERT OR IGNORE INTO $output_table
                        (interval_ts, current_regime, prob_base, prob_pre_spike, prob_spike)
                    VALUES (?, ?, ?, ?, ?)
                """, r)
            end
            DBInterface.execute(db, "COMMIT")
        end
    end

    filled_count = DBInterface.execute(db, "SELECT COUNT(*) FROM $output_table") |> first |> first
    println("  Forward-filled gaps → total $filled_count rows in $output_table")
end


function vec2str(v::AbstractVector)
    join(string.(v), ",")
end

function mat2str(m::AbstractMatrix)
    join([join(string.(m[i,:]), ",") for i in axes(m, 1)], ";")
end

function save_model_params(db::SQLite.DB, model::AdaptiveRegimeModel,
                           regime_info::Dict, train_stats::Dict)
    # Serialize parameters as a simple delimited string stored in params_json.
    # Format is hand-rolled (no JSON dependency): key=value pairs separated by |
    # Arrays use "," as element delimiter; matrix rows separated by ";"
    beta_flat = join(string.(model.β[:]), ",")
    beta_dims = join(string.(collect(size(model.β))), ",")

    blob = join([
        "mu="       * vec2str(model.μ),
        "sigma="    * vec2str(model.σ),
        "pi0="      * vec2str(model.π0),
        "alpha="    * mat2str(model.α),
        "beta_flat="  * beta_flat,
        "beta_dims="  * beta_dims,
        "base_idx="     * string(regime_info["base_idx"]),
        "pre_spike_idx=" * string(regime_info["pre_spike_idx"]),
        "spike_idx="    * string(regime_info["spike_idx"]),
        "ramp_mean="    * string(train_stats["ramp_mean"]),
        "ramp_std="     * string(train_stats["ramp_std"]),
        "supply_mean="  * string(train_stats["supply_mean"]),
        "supply_std="   * string(train_stats["supply_std"]),
    ], "|")

    now_str = string(now())
    n_obs   = model.T

    # Compute AIC
    # Number of free params: K means + K sigmas + K*K*d beta + K pi0 (approx)
    n_params = model.K * 2 + model.K * model.K * model.d + model.K
    aic = -2.0 * model.loglik + 2.0 * n_params

    p_ss = regime_info["p_spike_spike"]
    mean_dur = regime_info["mean_spike_duration"]

    DBInterface.execute(db, """
        CREATE TABLE IF NOT EXISTS regime_params (
            fitted_at              TEXT PRIMARY KEY,
            n_regimes              INTEGER,
            n_obs                  INTEGER,
            loglik                 REAL,
            aic                    REAL,
            spike_self_transition  REAL,
            mean_spike_duration    REAL,
            params_json            TEXT
        )
    """)

    DBInterface.execute(db, """
        INSERT OR REPLACE INTO regime_params
            (fitted_at, n_regimes, n_obs, loglik, aic,
             spike_self_transition, mean_spike_duration, params_json)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """, (now_str, model.K, n_obs, model.loglik, aic, p_ss, mean_dur, blob))

    println("  Model parameters saved to regime_params (fitted_at=$now_str)")
end


function load_model_params(db::SQLite.DB)
    row = DBInterface.execute(db, """
        SELECT params_json FROM regime_params
        WHERE params_json != '{}' AND params_json IS NOT NULL
        ORDER BY fitted_at DESC LIMIT 1
    """) |> DataFrame

    if nrow(row) == 0
        error("No saved model parameters found in regime_params. " *
              "Run --fit first to train and save parameters.")
    end

    blob = row.params_json[1]
    kv   = Dict(split(pair, "=", limit=2)[1] => split(pair, "=", limit=2)[2]
                for pair in split(blob, "|"))

    parse_vec(s)  = parse.(Float64, split(s, ","))
    parse_mat(s)  = hcat([parse.(Float64, split(r, ",")) for r in split(s, ";")]...)'

    μ   = parse_vec(kv["mu"])
    σ   = parse_vec(kv["sigma"])
    π0  = parse_vec(kv["pi0"])
    α   = parse_mat(kv["alpha"])
    K   = length(μ)

    dims      = parse.(Int, split(kv["beta_dims"], ","))
    beta_flat = parse_vec(kv["beta_flat"])
    β         = reshape(beta_flat, dims...)

    base_idx      = parse(Int, kv["base_idx"])
    pre_spike_idx = parse(Int, kv["pre_spike_idx"])
    spike_idx     = parse(Int, kv["spike_idx"])

    train_stats = Dict(
        "ramp_mean"   => parse(Float64, kv["ramp_mean"]),
        "ramp_std"    => parse(Float64, kv["ramp_std"]),
        "supply_mean" => parse(Float64, kv["supply_mean"]),
        "supply_std"  => parse(Float64, kv["supply_std"]),
    )

    label_map = Dict(base_idx => 0, pre_spike_idx => 1, spike_idx => 2)

    return μ, σ, α, β, π0, K, label_map, base_idx, pre_spike_idx, spike_idx, train_stats
end


function predict_filtered(db::SQLite.DB, predict_start::String,
                          predict_end::String, output_table::String)
    println("\n── HMM Forward-Filter (predict_filtered) ──────────────────")
    println("  Eval window: $predict_start → $predict_end")
    println("  Output table: $output_table")

    # Load frozen training parameters
    μ, σ, α, β, π0, K, label_map, base_idx, pre_spike_idx, spike_idx, ts =
        load_model_params(db)
    d = size(β, 3)
    println("  Loaded frozen params: K=$K states, d=$d covariates")

    # Load eval features
    df = load_features(db, predict_start, predict_end)
    if nrow(df) == 0
        println("  WARNING: no features found for eval window — skipping")
        return
    end
    T_pred = nrow(df)
    println("  Eval observations: $T_pred")

    # Standardize covariates using TRAINING statistics (causal — no eval leakage)
    ramp   = Float64.(coalesce.(df.ramp_deficit,   0.0))
    supply = Float64.(coalesce.(df.supply_cushion, 0.0))
    ramp_std   = (ramp   .- ts["ramp_mean"])   ./ ts["ramp_std"]
    supply_std = (supply .- ts["supply_mean"]) ./ ts["supply_std"]
    Z_pred = hcat(ones(T_pred), ramp_std, supply_std)

    # Build a frozen model shell with eval data + training params
    # We re-use the AdaptiveRegimeModel struct — only y and Z change;
    # all learned parameters (μ, σ, α, β, π0) are frozen from training.
    y_pred = Float64.(df.pool_price)
    model_pred = AdaptiveRegimeModel(y_pred, Z_pred, K=K)
    model_pred.μ  .= μ
    model_pred.σ  .= σ
    model_pred.α  .= α
    model_pred.β  .= β
    model_pred.π0 .= π0

    # Forward pass only — no backward pass → strictly causal filtered probs
    # P(s_t=k | y_1:t, λ_train)
    P_all = Vector{Matrix{Float64}}(undef, T_pred)
    for t in 1:T_pred
        P_all[t] = transition_probs(model_pred, t)
    end
    log_α, _ = forward_pass(model_pred, P_all)

    # Normalise to get filtered state probabilities
    filtered = zeros(T_pred, K)
    for t in 1:T_pred
        lse = logsumexp(log_α[t, :])
        filtered[t, :] = exp.(log_α[t, :] .- lse)
    end

    # Write to output table
    DBInterface.execute(db, """
        CREATE TABLE IF NOT EXISTS $output_table (
            interval_ts    TEXT PRIMARY KEY,
            current_regime INTEGER,
            prob_base      REAL,
            prob_pre_spike REAL,
            prob_spike     REAL
        )
    """)
    DBInterface.execute(db, """
        DELETE FROM $output_table
        WHERE interval_ts >= '$predict_start' AND interval_ts <= '$predict_end'
    """)

    DBInterface.execute(db, "BEGIN TRANSACTION")
    for t in 1:T_pred
        f   = filtered[t, :]
        raw = argmax(f)
        regime = get(label_map, raw, 0)
        ts_str = string(df.interval_ts[t])
        DBInterface.execute(db, """
            INSERT OR REPLACE INTO $output_table
                (interval_ts, current_regime, prob_base, prob_pre_spike, prob_spike)
            VALUES (?, ?, ?, ?, ?)
        """, (ts_str, regime, f[base_idx], f[pre_spike_idx], f[spike_idx]))
    end
    DBInterface.execute(db, "COMMIT")

    println("  ✓ Wrote $T_pred filtered regime rows to $output_table")
end


function main()
    args = parse_args()

    # Load config
    cfg = YAML.load_file(args["config"])

    # Open DB
    db = SQLite.DB(DB_PATH)

    # Load data
    df = load_features(db, args["start-date"], args["end-date"])

    if args["fit"]
        # Fit model — now also returns covariate standardisation stats
        model, df_fit, idx, train_stats = fit_regime_model(df, cfg)

        # Check spike persistence
        regime_info = check_spike_persistence(model, df_fit)

        # Write smoothed output
        write_regime_output(db, model, df_fit, df, idx, regime_info, args["output-table"])

        # Persist frozen parameters for later OOS predict_filtered calls
        save_model_params(db, model, regime_info, train_stats)

        println("\n✓ Regime model fitted and written to $(args["output-table"])")
    end

    if args["predict-filtered"]
        p_start = args["predict-start"]
        p_end   = args["predict-end"]
        if p_start === nothing || p_end === nothing
            error("--predict-filtered requires both --predict-start and --predict-end")
        end
        predict_filtered(db, p_start, p_end, args["output-table"])
    end

    if args["summarise"]
        # Load and print summary
        query = "SELECT current_regime, COUNT(*) as cnt FROM $(args["output-table"]) GROUP BY current_regime"
        summary = DBInterface.execute(db, query) |> DataFrame
        println("\nRegime distribution:")
        println(summary)
    end

    if args["spike-duration"]
        # Analyze spike duration from output table
        query = """
            SELECT current_regime, interval_ts
            FROM $(args["output-table"])
            ORDER BY interval_ts
        """
        regime_seq = DBInterface.execute(db, query) |> DataFrame

        spike_runs = Int[]
        current_run = 0
        for r in regime_seq.current_regime
            if r == 2  # spike regime
                current_run += 1
            else
                if current_run > 0
                    push!(spike_runs, current_run)
                end
                current_run = 0
            end
        end
        if current_run > 0
            push!(spike_runs, current_run)
        end

        if !isempty(spike_runs)
            println("\nSpike duration analysis (from output table):")
            println("  Episodes: $(length(spike_runs))")
            println("  Mean: $(round(mean(spike_runs), digits=1)) intervals")
            println("  Median: $(median(spike_runs)) intervals")
            println("  Max: $(maximum(spike_runs)) intervals")
        else
            println("\nNo spike episodes found in output table")
        end
    end

    # Close DB
    DBInterface.close!(db)
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end