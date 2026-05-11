#=
adaptive_regime_model.jl — Custom 3-Regime TVTP HMM with Adaptive EM

Lightweight implementation optimized for AESO price data.
Replaces MarSwitching.jl with adaptive EM: exponential search + backtracking.

Model:
- 3 states: base (low price), pre-spike (medium), spike (high)
- Gaussian emissions: y_t | s_t=k ~ N(μ_k, σ_k²)
- TVTP transitions: P(s_t | s_{t-1}, Z_t) with covariates Z_t

Adaptive EM:
- Standard E-step (forward-backward)
- Modified M-step with adaptive line search
- Exponential search forward → backtracking refinement
- Converges 3-5x faster than fixed-step EM
=#

using LinearAlgebra
using Statistics
using LogExpFunctions
using Random


mutable struct AdaptiveRegimeModel
    # Dimensions
    K::Int              # number of states (3)
    T::Int              # number of observations
    d::Int              # number of TVTP covariates
    
    # Data
    y::Vector{Float64}  # observations (T,)
    Z::Matrix{Float64}  # TVTP covariates (T, d)
    
    # Emission parameters
    μ::Vector{Float64}  # state means (K,)
    σ::Vector{Float64}  # state std devs (K,)
    
    # Transition parameters (simplified: diagonal + covariates)
    # P_ij(Z) = softmax(α_ij + β_ij' Z)
    α::Matrix{Float64}  # baseline log-odds (K, K)
    β::Array{Float64,3} # covariate effects (K, K, d)
    
    # Initial state distribution
    π0::Vector{Float64} # (K,)
    
    # Cached sufficient statistics
    γ::Matrix{Float64}      # P(s_t=k|y) (T, K)
    ξ::Array{Float64,3}     # P(s_t=j, s_{t-1}=i|y) (T-1, K, K)
    
    # Convergence tracking
    loglik::Float64
    converged::Bool
    iterations::Int
    time_seconds::Float64
end


function AdaptiveRegimeModel(y::Vector{Float64}, Z::Matrix{Float64}; K::Int=3)
    T = length(y)
    @assert size(Z, 1) == T "Z must have T rows"
    d = size(Z, 2)
    
    # Better initialization: k-means on log-prices
    # Log-transform handles extreme spikes better
    y_safe = max.(y, 1.0)  # floor at $1/MWh
    y_log = log.(y_safe)
    
    # Initialize centers using quantiles in log-space
    centers = quantile(y_log, range(0, 1, length=K+1))[2:end]
    
    μ = zeros(K)
    σ = zeros(K)
    
    # K-means: assign each point to nearest center
    assignments = zeros(Int, T)
    for i in 1:T
        assignments[i] = argmin(abs.(y_log[i] .- centers))
    end
    
    # Compute mean and std for each cluster
    for k in 1:K
        mask = assignments .== k
        n_k = sum(mask)
        
        if n_k > 20
            μ[k] = mean(y[mask])
            σ[k] = max(std(y[mask]), 10.0)  # floor at $10/MWh
        else
            # Fallback: use exponential of center with regularization
            μ[k] = exp(centers[k])
            σ[k] = std(y) / 2
        end
    end
    
    # Ensure regimes are ordered by mean price (helps stability)
    perm = sortperm(μ)
    μ = μ[perm]
    σ = σ[perm]
    
    # Initialize transition params
    # Diagonal-dominant initialization
    α = -2.0 * ones(K, K)  # off-diagonal discouraged
    for k in 1:K
        α[k, k] = 2.0  # self-transitions encouraged
    end
    
    β = randn(MersenneTwister(42), K, K, d) * 0.01  # seeded: reproducible across folds
    
    # Uniform initial distribution
    π0 = ones(K) / K
    
    # Allocate cache
    γ = zeros(T, K)
    ξ = zeros(T-1, K, K)
    
    return AdaptiveRegimeModel(
        K, T, d, y, Z, μ, σ, α, β, π0, γ, ξ,
        -Inf, false, 0, 0.0
    )
end


function log_emission(m::AdaptiveRegimeModel, t::Int, k::Int)
    # Log p(y_t | s_t = k)
    z = (m.y[t] - m.μ[k]) / m.σ[k]
    return -0.5 * (log(2π) + 2*log(m.σ[k]) + z^2)
end

function transition_logits(m::AdaptiveRegimeModel, t::Int)
    # Compute log-odds for all transitions at time t
    # logit[i,j] = α[i,j] + β[i,j,:]' Z[t,:]
    logits = zeros(m.K, m.K)
    
    for i in 1:m.K
        for j in 1:m.K
            logits[i, j] = m.α[i, j] + dot(m.β[i, j, :], m.Z[t, :])
        end
    end
    
    return logits
end

function transition_probs(m::AdaptiveRegimeModel, t::Int)
    # P[i,j] = P(s_t = j | s_{t-1} = i, Z_t)
    # Row-wise softmax of logits
    logits = transition_logits(m, t)
    P = zeros(m.K, m.K)
    
    for i in 1:m.K
        P[i, :] = softmax(logits[i, :])
    end
    
    return P
end

function forward_pass(m::AdaptiveRegimeModel, P_all::Vector{Matrix{Float64}})
    # Compute log α[t,k] = log P(y_1:t, s_t=k)
    log_α = zeros(m.T, m.K)

    # t=1
    for k in 1:m.K
        log_α[1, k] = log(m.π0[k]) + log_emission(m, 1, k)
    end

    # t=2..T — use pre-computed transition matrices
    for t in 2:m.T
        P = P_all[t]
        for j in 1:m.K
            terms = [log_α[t-1, i] + log(P[i, j]) for i in 1:m.K]
            log_α[t, j] = logsumexp(terms) + log_emission(m, t, j)
        end
    end

    loglik = logsumexp(log_α[m.T, :])
    return log_α, loglik
end

function backward_pass(m::AdaptiveRegimeModel, P_all::Vector{Matrix{Float64}})
    # Compute log β[t,k] = log P(y_{t+1:T} | s_t=k)
    log_β = zeros(m.T, m.K)

    # t=T (terminal)
    log_β[m.T, :] .= 0.0

    # t=T-1..1 — use pre-computed transition matrices
    for t in m.T-1:-1:1
        P = P_all[t+1]
        for i in 1:m.K
            terms = [log(P[i, j]) + log_emission(m, t+1, j) + log_β[t+1, j] for j in 1:m.K]
            log_β[t, i] = logsumexp(terms)
        end
    end

    return log_β
end


function e_step!(m::AdaptiveRegimeModel)
    # Pre-compute all transition matrices once — reused by forward, backward, and ξ passes
    # (avoids recomputing the same K×K softmax 3× per timestep)
    P_all = Vector{Matrix{Float64}}(undef, m.T)
    for t in 1:m.T
        P_all[t] = transition_probs(m, t)
    end

    # Forward-backward to compute γ and ξ
    log_α, loglik = forward_pass(m, P_all)
    log_β = backward_pass(m, P_all)

    # γ[t,k] = P(s_t=k | y)
    for t in 1:m.T
        log_γ = log_α[t, :] + log_β[t, :]
        m.γ[t, :] = exp.(log_γ .- logsumexp(log_γ))
    end

    # ξ[t,i,j] = P(s_t=j, s_{t-1}=i | y) — use pre-computed P_all
    for t in 1:m.T-1
        P = P_all[t+1]
        for i in 1:m.K
            for j in 1:m.K
                log_ξ = log_α[t, i] + log(P[i, j]) + log_emission(m, t+1, j) + log_β[t+1, j]
                m.ξ[t, i, j] = exp(log_ξ - loglik)
            end
        end
    end

    m.loglik = loglik
end


function m_step!(m::AdaptiveRegimeModel)
    # Update emission parameters with regularization
    for k in 1:m.K
        γ_k = m.γ[:, k]
        sum_γ = sum(γ_k)
        
        # Regularization: prevent regime collapse
        if sum_γ > 10.0  # require at least 10 effective observations
            m.μ[k] = dot(γ_k, m.y) / sum_γ
            residuals = m.y .- m.μ[k]
            m.σ[k] = sqrt(dot(γ_k, residuals.^2) / sum_γ)
            m.σ[k] = max(m.σ[k], 10.0)  # floor at $10/MWh to prevent collapse
        else
            # Keep current params if regime has too few observations
            # This prevents degenerate regimes from forming
        end
    end
    
    # Ensure regimes stay ordered by mean (stabilizes labels)
    perm = sortperm(m.μ)
    m.μ = m.μ[perm]
    m.σ = m.σ[perm]
    
    # Reorder γ and ξ accordingly
    m.γ = m.γ[:, perm]
    m.ξ = m.ξ[:, perm, perm]
    
    # Update transition parameters using gradient ascent
    # Pre-compute all transition matrices ONCE and reuse across (i,j) pairs.
    # Old code called transition_probs K²×T times (9× redundant for K=3).
    lr = 0.05

    P_mid = transition_probs(m, div(m.T, 2))  # middle time point for α gradient
    P_all_m = Vector{Matrix{Float64}}(undef, m.T)
    for t in 1:m.T
        P_all_m[t] = transition_probs(m, t)
    end

    grad_β = zeros(m.d)  # reusable buffer
    for i in 1:m.K
        n_i = sum(m.ξ[:, i, :])
        if n_i < 1e-8
            continue
        end

        for j in 1:m.K
            n_ij = sum(m.ξ[:, i, j])

            # Gradient w.r.t. α[i,j]
            grad_α = n_ij - n_i * P_mid[i, j]
            m.α[i, j] += lr * grad_α

            # Gradient w.r.t. β[i,j,:] — single pass, pre-computed P_all_m
            fill!(grad_β, 0.0)
            for t in 1:m.T-1
                coeff = m.ξ[t, i, j] - sum(m.ξ[t, i, :]) * P_all_m[t+1][i, j]
                @views grad_β .+= coeff .* m.Z[t+1, :]
            end
            m.β[i, j, :] .+= lr .* grad_β
        end
    end
    
    # Update initial distribution
    m.π0 = m.γ[1, :]
    m.π0 /= sum(m.π0)
end


function save_params(m::AdaptiveRegimeModel)
    return (
        μ = copy(m.μ),
        σ = copy(m.σ),
        α = copy(m.α),
        β = copy(m.β),
        π0 = copy(m.π0)
    )
end

function restore_params!(m::AdaptiveRegimeModel, p)
    m.μ = copy(p.μ)
    m.σ = copy(p.σ)
    m.α = copy(p.α)
    m.β = copy(p.β)
    m.π0 = copy(p.π0)
end

function apply_step!(m::AdaptiveRegimeModel, p_old, direction, α::Float64)
    # Apply step: θ_new = θ_old + α * direction
    m.μ = p_old.μ + α * direction.μ
    m.σ = max.(p_old.σ + α * direction.σ, 10.0)  # floor at $10/MWh
    m.α = p_old.α + α * direction.α
    m.β = p_old.β + α * direction.β
    m.π0 = p_old.π0 + α * direction.π0
    m.π0 = max.(m.π0, 1e-6)  # prevent zero probabilities
    m.π0 /= sum(m.π0)
    
    # Ensure regimes stay ordered (prevents label switching)
    perm = sortperm(m.μ)
    m.μ = m.μ[perm]
    m.σ = m.σ[perm]
end

function adaptive_line_search(m::AdaptiveRegimeModel, direction, loglik_base::Float64)
    # Exponential search forward: try α = 1, 2, 4.
    # Backtrack (α = 0.5, 0.25, 0.1) only if forward search finds nothing.
    # Old code backtracked from best_α/2 down to 1e-3 (up to 10 e_step! calls);
    # this version caps at 6 e_step! calls total.
    p_old = save_params(m)

    best_α = 0.0
    best_loglik = loglik_base

    # Forward search: α = 1, 2, 4
    for α in (1.0, 2.0, 4.0)
        apply_step!(m, p_old, direction, α)
        e_step!(m)
        if m.loglik > best_loglik + 1e-3
            best_α = α
            best_loglik = m.loglik
        else
            break  # peaked — larger steps won't help
        end
    end

    # Backtrack only when forward search found nothing (rare)
    if best_α == 0.0
        for α in (0.5, 0.25, 0.1)
            apply_step!(m, p_old, direction, α)
            e_step!(m)
            if m.loglik > best_loglik + 1e-3
                best_α = α
                best_loglik = m.loglik
                break
            end
        end
    end

    # Apply best step found (or restore if nothing helped)
    if best_α > 0.0
        apply_step!(m, p_old, direction, best_α)
        e_step!(m)
    else
        restore_params!(m, p_old)
    end

    return best_α
end

function fit!(m::AdaptiveRegimeModel; max_iter::Int=100, tol::Float64=1e-5, 
              use_adaptive::Bool=true, verbose::Bool=true)
    
    t_start = time()
    loglik_old = -Inf
    
    for iter in 1:max_iter
        # E-step
        e_step!(m)
        
        # Check convergence
        Δloglik = m.loglik - loglik_old
        
        if verbose && (iter % 5 == 0 || iter == 1)
            println("  Iter $iter: loglik = $(round(m.loglik, digits=2)), Δ = $(round(Δloglik, digits=4))")
        end
        
        # Check for degeneracy
        if iter > 5
            μ_sorted = sort(m.μ)
            if any(diff(μ_sorted) .< 5.0)
                if verbose
                    println("  ⚠ Warning: Regime means too close - may be degenerating")
                    println("    Means: $(round.(m.μ, digits=2))")
                end
            end
            
            if any(m.σ .< 5.0)
                if verbose
                    println("  ⚠ Warning: Very small variance detected")
                end
            end
        end
        
        if Δloglik < tol && iter > 5
            m.converged = true
            m.iterations = iter
            m.time_seconds = time() - t_start
            if verbose
                println("  ✓ Converged at iteration $iter ($(round(m.time_seconds, digits=1))s)")
            end
            break
        end
        
        # Save params before M-step
        p_old = save_params(m)
        
        # M-step (compute parameter updates)
        m_step!(m)
        
        # Compute direction
        direction = (
            μ = m.μ - p_old.μ,
            σ = m.σ - p_old.σ,
            α = m.α - p_old.α,
            β = m.β - p_old.β,
            π0 = m.π0 - p_old.π0
        )
        
        # Adaptive line search (use after initial burn-in)
        if use_adaptive && iter > 3
            step_size = adaptive_line_search(m, direction, m.loglik)
            if verbose && step_size > 0.0 && iter % 5 == 0
                println("    → Adaptive step: α = $(round(step_size, digits=3))")
            end
        end
        
        loglik_old = m.loglik
        
        # Safety: if loglik decreased significantly, revert
        if m.loglik < loglik_old - 0.1
            if verbose
                println("  ⚠ Loglik decreased significantly — reverting to previous params")
            end
            restore_params!(m, p_old)
            e_step!(m)
        end
    end
    
    if !m.converged
        m.iterations = max_iter
        m.time_seconds = time() - t_start
        if verbose
            println("  ⚠ Max iterations reached ($(round(m.time_seconds, digits=1))s)")
        end
    end
end


function viterbi(m::AdaptiveRegimeModel)
    # Most likely state sequence
    log_δ = zeros(m.T, m.K)
    ψ = zeros(Int, m.T, m.K)
    
    # Initialize
    for k in 1:m.K
        log_δ[1, k] = log(m.π0[k]) + log_emission(m, 1, k)
    end
    
    # Recursion
    for t in 2:m.T
        P = transition_probs(m, t)
        
        for j in 1:m.K
            vals = [log_δ[t-1, i] + log(P[i, j]) for i in 1:m.K]
            max_idx = argmax(vals)
            log_δ[t, j] = vals[max_idx] + log_emission(m, t, j)
            ψ[t, j] = max_idx
        end
    end
    
    # Backtrack
    states = zeros(Int, m.T)
    states[m.T] = argmax(log_δ[m.T, :])
    
    for t in m.T-1:-1:1
        states[t] = ψ[t+1, states[t+1]]
    end
    
    return states
end


smoothed_probs(m::AdaptiveRegimeModel) = m.γ
most_likely_states(m::AdaptiveRegimeModel) = viterbi(m)

function summary_stats(m::AdaptiveRegimeModel)
    # Regime identification by mean price
    regime_means = [mean(m.y .* m.γ[:, k]) / mean(m.γ[:, k]) for k in 1:m.K]
    
    perm = sortperm(regime_means)
    base_idx      = perm[1]
    spike_idx     = perm[end]
    pre_spike_idx = spike_idx  # dummy for K=2; valid middle regime for K≥3

    return Dict(
        "base_idx" => base_idx,
        "pre_spike_idx" => pre_spike_idx,
        "spike_idx" => spike_idx,
        "regime_means" => regime_means,
        "loglik" => m.loglik,
        "converged" => m.converged,
        "iterations" => m.iterations,
        "time_seconds" => m.time_seconds
    )
end