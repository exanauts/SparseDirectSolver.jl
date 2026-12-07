# Kernel trace target: case78484 fused (default tuning on this GPU), one solve under rocprofv3 --kernel-trace.
include(get(ENV, "ACOPF", joinpath(@__DIR__, "acopf.jl")))
data = load("pglib_opf_case78484_epigrids", Float64)
opts = (preset = MadNLPCore.CondensedPreset, linear_solver = MadCore.SDSSolver, tol = 1e-8, sds_fused = true,
        print_level = MadCore.ERROR, max_iter = 3000)
# one cold solve: kernel durations are GPU execution times, unaffected by host-side compilation
m = acopf(data, Float64; backend = BACKEND)
t = @elapsed (r = madnlp(m; opts...))
println("profiled run: ", r.status, " ", r.iter, " it, ", round(t; digits = 2), " s, fact ", round(r.counters.factorization_time; digits = 2), " solve ", round(r.counters.solve_time; digits = 2))
