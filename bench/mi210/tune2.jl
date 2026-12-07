# Second SDSTuning sweep on the MI210, case78484, fused (MadNLP #781, CondensedPreset + SDSSolver, Float64).
# Base: SDS's AMD default with workgroup = 128 (the first sweep's factorization winner). Varies the subtree
# budget, then, at budget 16384, subtree parallelism, amalgamation width and the ordering's nd_nseps, one at a
# time. Each config runs twice (the first compiles); one CSV row per run is appended and flushed to tune2.csv.
include(get(ENV, "ACOPF", joinpath(@__DIR__, "acopf.jl")))   # bench/intel/acopf.jl with GPU=intel
using SparseDirectSolver: SDSTuning
const CASE = "pglib_opf_case78484_epigrids"
const OUT = joinpath(get(ENV, "TUNE_OUT", @__DIR__), "tune2.csv")
amal(w) = (max_width = w, zero_fraction = 0.25, min_width = 8)
base = (wides = :merged, subtree_budgets = [8192], workgroup = 128, spin_cap = 16, solve_workgroup = 64,
        subtree_parallelism = 16384, amalgamation = amal(48), nd_nseps = 1)
b16 = merge(base, (subtree_budgets = [16384],))
configs = [
    ("wg128", base),
    ("wg128+bud16K", b16),
    ("wg128+bud32K", merge(base, (subtree_budgets = [32768],))),
    ("wg128+bud8K,16K", merge(base, (subtree_budgets = [8192, 16384],))),
    ("bud16K+sp32K", merge(b16, (subtree_parallelism = 32768,))),
    ("bud16K+sp8K", merge(b16, (subtree_parallelism = 8192,))),
    ("bud16K+amal64", merge(b16, (amalgamation = amal(64),))),
    ("bud16K+amal96", merge(b16, (amalgamation = amal(96),))),
    ("bud16K+nseps4", merge(b16, (nd_nseps = 4,))),
]
open(OUT, "w") do io
    println(io, "config,label,budgets,workgroup,subtree_parallelism,amal_max_width,nd_nseps,run,status,iter,total_s,factorization_s,solve_s,eval_s,timestamp")
end
data = load(CASE, Float64)
opts = (preset = MadNLPCore.CondensedPreset, linear_solver = MadCore.SDSSolver, tol = 1e-8, sds_fused = true,
        print_level = MadCore.ERROR, max_iter = 3000)
for (ci, (label, c)) in enumerate(configs), k in 1:2
    row = try
        tun = SDSTuning(; c...)
        m = acopf(data, Float64; backend = BACKEND)
        local r
        t = @elapsed (r = madnlp(m; opts..., sds_tuning = tun))
        cn = r.counters
        @sprintf("%s,%d,%.3f,%.3f,%.3f,%.3f", r.status, r.iter, t, cn.factorization_time, cn.solve_time, cn.eval_function_time)
    catch e
        "ERROR:" * replace(sprint(showerror, e)[1:min(end, 120)], r"[,\n]" => ";") * ",,,,,"
    end
    line = "$ci,$label,$(join(c.subtree_budgets, ' ')),$(c.workgroup),$(c.subtree_parallelism),$(c.amalgamation.max_width),$(c.nd_nseps),$k,$row,$(round(Int, time()))"
    open(io -> println(io, line), OUT, "a")
    println(line); flush(stdout)
end
