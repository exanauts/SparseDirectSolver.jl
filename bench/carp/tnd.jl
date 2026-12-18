# case78484: libmetis versus the threaded nested dissection (SDSTuning nd_threaded = 0 / 1), alternating in one
# process, warm solves. Every factorize! is timed (the first is analysis + first factorization); one CSV row per
# solve in tnd.csv. GPU and ACOPF (path of acopf.jl) from the environment.
include(get(ENV, "ACOPF", joinpath(@__DIR__, "acopf.jl")))
using SparseDirectSolver: SDSTuning
import KernelAbstractions as KA
const OUT = joinpath(get(ENV, "TUNE_OUT", @__DIR__), "tnd.csv")
open(io -> println(io, "nd_threaded,round,status,iter,total_s,first_factorize_s,refactor_ms,nnz_L,flops,sdepth,threads,timestamp"), OUT, "w")
const SDSExt = Base.get_extension(MadCore, :MadCoreSDSExt)
const TS = Float64[]
const LAST = Ref{Any}(nothing)
@eval function MadCore.factorize!(M::$(SDSExt).SDSState)
    KA.synchronize(BACKEND); t0 = time()
    M.opt.sds_analysis_each_factorization ? SparseDirectSolver.analyze!(M.inner) : SparseDirectSolver.factorize!(M.inner)
    KA.synchronize(BACKEND); push!(TS, time() - t0)
    LAST[] = M
    M.improved = false
    return M
end
function ostats(M)
    D = M.inner.inner
    while !hasproperty(D, :ordering); D = D.inner; end
    return D.ordering.stats
end
data = load("pglib_opf_case78484_epigrids", Float64)
base = (wides = :merged, subtree_budgets = [8192], workgroup = 256, spin_cap = 16, solve_workgroup = 128)
run1(nt) = madnlp(acopf(data, Float64; backend = BACKEND); preset = MadNLPCore.CondensedPreset, linear_solver = MadCore.SDSSolver,
                  tol = 1e-8, sds_fused = true, print_level = MadCore.ERROR, max_iter = 3000,
                  sds_tuning = SDSTuning(; base..., nd_threaded = nt))
println("threads = ", Threads.nthreads(), " settings ", get(ENV, "KS", "0,8"))
const KS = parse.(Int, split(get(ENV, "KS", "0,8"), ","))
for rnd in 1:2, nt in KS
    run1(nt)                                    # warm-up for this setting
    empty!(TS)
    t = @elapsed (r = run1(nt))
    s = ostats(LAST[])
    line = "$nt,$rnd,$(r.status),$(r.iter),$(round(t; digits = 3)),$(round(TS[1]; digits = 3)),$(round(1e3 * sum(TS[2:end]) / (length(TS) - 1); digits = 2)),$(s.nnz_L),$(s.flops),$(s.sdepth),$(Threads.nthreads()),$(round(Int, time()))"
    open(io -> println(io, line), OUT, "a"); println(line); flush(stdout)
end
