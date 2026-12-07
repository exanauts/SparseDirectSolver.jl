# One configuration of the fused-solve constants sweep (driven by tune3.sh, which edits the constants in
# src/fused.jl before each fresh process): case78484, fused, at the MI210's best SDSTuning
# (workgroup 128, budgets [8192, 16384]). Two runs; one CSV row per run appended and flushed to tune3.csv.
include(joinpath(@__DIR__, "acopf.jl"))
using SparseDirectSolver: SDSTuning
const F = SparseDirectSolver.Fused
const OUT = joinpath(@__DIR__, "tune3.csv")
isfile(OUT) || open(io -> println(io, "label,BWR,INVWG,CHWG,NSTRIP,run,status,iter,total_s,factorization_s,solve_s,eval_s,timestamp"), OUT, "w")
label = ARGS[1]
tun = SDSTuning(; wides = :merged, subtree_budgets = [8192, 16384], workgroup = 128, spin_cap = 16, solve_workgroup = 64)
data = load("pglib_opf_case78484_epigrids", Float64)
opts = (preset = MadNLPCore.CondensedPreset, linear_solver = MadCore.SDSSolver, tol = 1e-8, sds_fused = true,
        print_level = MadCore.ERROR, max_iter = 3000, sds_tuning = tun)
for k in 1:2
    row = try
        m = acopf(data, Float64; backend = BACKEND)
        local r
        t = @elapsed (r = madnlp(m; opts...))
        c = r.counters
        @sprintf("%s,%d,%.3f,%.3f,%.3f,%.3f", r.status, r.iter, t, c.factorization_time, c.solve_time, c.eval_function_time)
    catch e
        "ERROR:" * replace(sprint(showerror, e)[1:min(end, 120)], r"[,\n]" => ";") * ",,,,,"
    end
    line = "$label,$(F.BWR),$(F.INVWG),$(F.CHWG),$(F.NSTRIP),$k,$row,$(round(Int, time()))"
    open(io -> println(io, line), OUT, "a"); println(line); flush(stdout)
end
