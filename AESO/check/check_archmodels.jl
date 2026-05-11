# Run this to check what ARCHModels.jl supports
using ARCHModels

# Check if fit() supports starting values or constraints
println("=== ARCHModels.jl capabilities ===")
println("fit methods:")
println(methods(fit))
println()

# Check if EGARCH or GJR are available
println("Available model types:")
for T in [GARCH, EGARCH]
    try
        println("  $T: available")
    catch e
        println("  $T: NOT available")
    end
end

# Check fit signature for constraint options  
println()
println("fit(GARCH) keyword args:")
try
    # Try fitting with meanspec and see what options exist
    m = methods(fit, [Type{<:ARCHModels.ARCHModel}])
    println(m)
catch e
    println("Error: $e")
end
