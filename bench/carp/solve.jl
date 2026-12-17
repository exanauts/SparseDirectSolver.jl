# v1 (this branch's src/fused.jl), case78484 fused: solve_workgroup sweep, then a breakdown of the solve time.
# One process; each config runs twice (the first compiles its kernels). Rows go to solve.csv as they finish.
ENV["GPU"] = "intel"
include(joinpath(@__DIR__, "acopf.jl"))
using SparseDirectSolver: SDSTuning
import KernelAbstractions as KA
const OUT = joinpath(@__DIR__, "solve.csv")
open(io -> println(io, "label,run,status,iter,total_s,factorization_s,solve_s,triangular_solve_s,kkt_mul_s,ir,n_factorize,n_solve,eval_s,timestamp"), OUT, "w")
const SDSExt = Base.get_extension(MadCore, :MadCoreSDSExt)
const NF = Ref(0); const NS = Ref(0)
@eval function MadCore.factorize!(M::$(SDSExt).SDSState)
    NF[] += 1
    M.opt.sds_analysis_each_factorization ? SparseDirectSolver.analyze!(M.inner) : SparseDirectSolver.factorize!(M.inner)
    M.improved = false
    return M
end
@eval function MadCore.solve_linear_system!(M::$(SDSExt).SDSState, xb)
    NS[] += 1
    SparseDirectSolver.solve!(M.inner, xb)
    return xb
end
data = load("pglib_opf_case78484_epigrids", Float64)
base = (wides = :merged, subtree_budgets = [8192], workgroup = 256, spin_cap = 16, solve_workgroup = 256)
for swg in (256, 128, 512, 1024), k in 1:2
    NF[] = 0; NS[] = 0
    row = try
        m = acopf(data, Float64; backend = BACKEND)
        local r
        t = @elapsed (r = madnlp(m; preset = MadNLPCore.CondensedPreset, linear_solver = MadCore.SDSSolver, tol = 1e-8,
                                 sds_fused = true, print_level = MadCore.ERROR, max_iter = 3000,
                                 sds_tuning = SDSTuning(; merge(base, (solve_workgroup = swg,))...)))
        c = r.counters
        @sprintf("%s,%d,%.3f,%.3f,%.3f,%.3f,%.3f,%d,%d,%d,%.3f", r.status, r.iter, t, c.factorization_time, c.solve_time,
                 c.triangular_solve_time, c.kkt_mul_time, c.ir, NF[], NS[], c.eval_function_time)
    catch e
        "ERROR:" * replace(sprint(showerror, e)[1:min(end, 150)], r"[,\n]" => ";") * ",,,,,,,,,,"
    end
    line = "swg$swg,$k,$row,$(round(Int, time()))"
    open(io -> println(io, line), OUT, "a"); println(line); flush(stdout)
end
