#=
test_archmodels.jl — Check ARCHModels.jl API
Run: julia --project=env/ test_archmodels.jl
=#

println("=== ARCHModels.jl API Diagnostic ===\n")

using ARCHModels

println("1. Exported names:")
for name in names(ARCHModels)
    println("   $name")
end

println("\n2. Checking fit candidates:")
for c in [:fit, :fit!, :selectmodel]
    println("   ARCHModels.$c: $(isdefined(ARCHModels, c))")
end

println("\n3. Testing GARCH(1,1) fit with tiny data...")
using Random
Random.seed!(42)
y = diff(log.(max.(cumsum(randn(500)) .+ 100, 1.0)))

# Try pattern 1: fit(GARCH{1,1}, data)
try
    m = fit(GARCH{1,1}, y)
    println("   fit(GARCH{1,1}, y) worked! Type: $(typeof(m))")
    println("   Fields: $(fieldnames(typeof(m)))")
catch e
    println("   fit(GARCH{1,1}, y) failed: $e")
end

# Try pattern 2: ARCHModels.fit
try
    m = ARCHModels.fit(GARCH{1,1}, y)
    println("   ARCHModels.fit worked!")
catch e
    println("   ARCHModels.fit failed: $e")
end

# Try pattern 3: selectmodel
try
    m = selectmodel(GARCH, y)
    println("   selectmodel(GARCH, y) worked! Type: $(typeof(m))")
catch e
    println("   selectmodel failed: $e")
end

# Check volatilities / coef / loglikelihood
println("\n4. Post-estimation methods:")
try
    m = fit(GARCH{1,1}, y)
    for fn in [:volatilities, :coef, :loglikelihood, :stderror, :predict]
        exists = isdefined(ARCHModels, fn) || applicable(getfield(Main, fn), m)
        println("   $fn: $(exists)")
    end
    println("   coef(m) = $(coef(m))")
    println("   loglikelihood(m) = $(loglikelihood(m))")
    v = volatilities(m)
    println("   volatilities length: $(length(v))")
catch e
    println("   Error: $e")
end

println("\n=== Done ===")
