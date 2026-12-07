# SDSTuning sweep for the fused pipeline on the MI210, case78484 (MadNLP #781, CondensedPreset + SDSSolver, Float64).
# Starts from SDS's AMD default (gfx906-measured: merged wides, budget 8192, workgroup 256, spin_cap 16,
# solve_workgroup 64) and varies one grid of knobs. Each config runs twice (the first compiles kernels for its
# workgroup sizes); one CSV row per run is appended and flushed to tune.csv as it finishes.
include(get(ENV, "ACOPF", joinpath(@__DIR__, "acopf.jl")))   # bench/intel/acopf.jl with GPU=intel
using SparseDirectSolver: SDSTuning
const CASE = "pglib_opf_case78484_epigrids"
const OUT = joinpath(get(ENV, "TUNE_OUT", @__DIR__), "tune.csv")
base = (wides = :merged, subtree_budgets = [8192], workgroup = 256, spin_cap = 16, solve_workgroup = 64)
configs = NamedTuple[]
for wg in (256, 128), sc in (16, 128), swg in (64, 128, 256)
    push!(configs, merge(base, (workgroup = wg, spin_cap = sc, solve_workgroup = swg)))
end
push!(configs, merge(base, (subtree_budgets = [16384],)))
push!(configs, merge(base, (wides = :host,)))
open(OUT, "w") do io
    println(io, "config,wides,budget,workgroup,spin_cap,solve_workgroup,run,status,iter,total_s,factorization_s,solve_s,eval_s,timestamp")
end
data = load(CASE, Float64)
opts = (preset = MadNLPCore.CondensedPreset, linear_solver = MadCore.SDSSolver, tol = 1e-8, sds_fused = true,
        print_level = MadCore.ERROR, max_iter = 3000)
for (ci, c) in enumerate(configs), k in 1:2
    tun = SDSTuning(; c...)
    row = try
        m = acopf(data, Float64; backend = BACKEND)
        local r
        t = @elapsed (r = madnlp(m; opts..., sds_tuning = tun))
        cn = r.counters
        @sprintf("%s,%d,%.3f,%.3f,%.3f,%.3f", r.status, r.iter, t, cn.factorization_time, cn.solve_time, cn.eval_function_time)
    catch e
        "ERROR:" * replace(sprint(showerror, e)[1:min(end, 120)], r"[,\n]" => ";") * ",,,,,"
    end
    line = "$ci,$(c.wides),$(c.subtree_budgets[1]),$(c.workgroup),$(c.spin_cap),$(c.solve_workgroup),$k,$row,$(round(Int, time()))"
    open(io -> println(io, line), OUT, "a")
    println(line); flush(stdout)
end
