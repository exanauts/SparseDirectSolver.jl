# Is the MI300X tuning general? case78484 with SDS's default tuning for the backend versus the MI300X settings
# (merged wides, budgets [16384], workgroup 256, spin cap 16, solve workgroup 256), libmetis ordering, alternating
# in one process: a warm-up per setting, then REPS timed solves each. Rows in gen.csv.
include(get(ENV, "ACOPF", joinpath(@__DIR__, "acopf.jl")))
using SparseDirectSolver: SDSTuning
const OUT = joinpath(get(ENV, "TUNE_OUT", @__DIR__), "gen.csv")
isfile(OUT) || open(io -> println(io, "label,rep,status,iter,total_s,factorization_s,solve_s,triangular_s,eval_s,timestamp"), OUT, "w")
data = load("pglib_opf_case78484_epigrids", Float64)
const CFG = Dict("default" => nothing,
                 "mi300x" => (wides = :merged, subtree_budgets = [16384], workgroup = 256, spin_cap = 16, solve_workgroup = 256))
function onegen(label, rep)
    tun = CFG[label]
    kw = tun === nothing ? (;) : (sds_tuning = SDSTuning(; tun...),)
    t = @elapsed (r = madnlp(acopf(data, Float64; backend = BACKEND); preset = MadNLPCore.CondensedPreset,
                             linear_solver = MadCore.SDSSolver, tol = 1e-8, sds_fused = true, print_level = MadCore.ERROR,
                             max_iter = 3000, kw...))
    c = r.counters
    line = @sprintf("%s,%d,%s,%d,%.2f,%.2f,%.2f,%.2f,%.2f,%d", label, rep, r.status, r.iter, t, c.factorization_time,
                    c.solve_time, c.triangular_solve_time, c.eval_function_time, round(Int, time()))
    rep > 0 && (open(io -> println(io, line), OUT, "a"); println(line); flush(stdout))
end
for label in ("default", "mi300x"); onegen(label, 0); end
for rep in 1:parse(Int, get(ENV, "REPS", "2")), label in ("default", "mi300x"); onegen(label, rep); end
println("GEN_DONE")
