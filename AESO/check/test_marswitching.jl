#=
test_marswitching.jl — Diagnostic script to find correct MarSwitching API

Run: julia --project=env/ test_marswitching.jl
=#

println("=== MarSwitching.jl API Diagnostic ===\n")

using MarSwitching

# 1. List all exported names
println("1. Exported names from MarSwitching:")
for name in names(MarSwitching)
    println("   $name")
end

# 2. List ALL names (including non-exported)
println("\n2. All names (including internal):")
for name in names(MarSwitching, all=true)
    s = string(name)
    # Skip compiler-generated names
    if !startswith(s, "#") && !startswith(s, "_")
        println("   $name")
    end
end

# 3. Check specific function candidates
println("\n3. Checking function candidates:")
candidates = [:fit, :fit!, :estimate, :estimate_msm, :fit_msm, :msm_fit]
for c in candidates
    exists = isdefined(MarSwitching, c)
    println("   MarSwitching.$c: $(exists ? "EXISTS" : "not found")")
end

# 4. Check if MSModel constructor fits automatically
println("\n4. Testing MSModel with tiny data...")
using Random
Random.seed!(42)
y = randn(200) .* 5 .+ 50  # fake price data

try
    model = MSModel(y, 2)
    println("   MSModel(y, 2) returned: $(typeof(model))")
    
    # Check what methods exist on the model
    println("   Fields of model:")
    for fn in fieldnames(typeof(model))
        println("     $fn: $(typeof(getfield(model, fn)))")
    end
catch e
    println("   MSModel(y, 2) error: $e")
end

# 5. Try fitting with StatsBase.fit if MSModel is just a spec
println("\n5. Trying StatsBase.fit / StatsAPI.fit:")
try
    using StatsBase
    model = MSModel(y, 2)
    result = StatsBase.fit(model)
    println("   StatsBase.fit(model) worked! Type: $(typeof(result))")
catch e
    println("   StatsBase.fit failed: $e")
end

try
    using StatsAPI
    model = MSModel(y, 2)
    result = StatsAPI.fit(model)
    println("   StatsAPI.fit(model) worked! Type: $(typeof(result))")
catch e
    println("   StatsAPI.fit failed: $e")
end

# 6. Try calling the model directly or with different patterns
println("\n6. Trying alternative patterns:")

patterns = [
    ("MSModel(y,2) then model()", () -> begin m = MSModel(y,2); m() end),
    ("MSModel(y,2) then estimate(m)", () -> begin m = MSModel(y,2); MarSwitching.estimate(m) end),
    ("MSModel(y,2) then fit!(m)", () -> begin m = MSModel(y,2); MarSwitching.fit!(m) end),
]

for (desc, fn) in patterns
    try
        result = fn()
        println("   $desc → SUCCESS: $(typeof(result))")
    catch e
        println("   $desc → $(typeof(e)): $(sprint(showerror, e))")
    end
end

# 7. Check methods that accept MSModel
println("\n7. Methods accepting MSModel type:")
try
    model = MSModel(y, 2)
    mt = typeof(model)
    println("   MSModel type: $mt")
    # List methods
    for m in methods(MSModel)
        println("   constructor: $m")
    end
catch e
    println("   Error: $e")
end

# 8. Try with exog_tvtp (the TVTP case we need)
println("\n8. Testing TVTP with exog_tvtp:")
try
    Z = hcat(ones(200), randn(200))
    model = MSModel(y, 3, exog_tvtp=Z, switching_var=true)
    println("   MSModel with exog_tvtp created: $(typeof(model))")
catch e
    println("   TVTP creation error: $e")
end

println("\n=== Diagnostic complete ===")
