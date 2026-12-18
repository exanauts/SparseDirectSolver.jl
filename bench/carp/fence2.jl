# MI210: SDS's default AMD profile versus the gfx90a/gfx94x settings of #214, each with the system-scope fallback
# fence and with #209's agent-scope fence, libmetis ordering, one process. The fence is switched by redefining
# device_fence (the fused kernels recompile); a warm-up per setting, then REPS timed solves. Rows in fence2.csv.
include(get(ENV, "ACOPF", joinpath(@__DIR__, "acopf.jl")))
using SparseDirectSolver: SDSTuning
const OUT = joinpath(get(ENV, "TUNE_OUT", @__DIR__), "fence2.csv")
isfile(OUT) || open(io -> println(io, "label,rep,status,iter,total_s,factorization_s,solve_s,triangular_s,eval_s,timestamp"), OUT, "w")
data = load("pglib_opf_case78484_epigrids", Float64)
const CDNA = (wides = :merged, subtree_budgets = [16384], workgroup = 256, spin_cap = 16, solve_workgroup = 256)
function onef(label, tun, rep)
    kw = tun === nothing ? (;) : (sds_tuning = SDSTuning(; tun...),)
    run() = madnlp(acopf(data, Float64; backend = BACKEND); preset = MadNLPCore.CondensedPreset, linear_solver = MadCore.SDSSolver,
                   tol = 1e-8, sds_fused = true, print_level = MadCore.ERROR, max_iter = 3000, kw...)
    t = @elapsed (r = Base.invokelatest(run))
    c = r.counters
    line = @sprintf("%s,%d,%s,%d,%.2f,%.2f,%.2f,%.2f,%.2f,%d", label, rep, r.status, r.iter, t, c.factorization_time,
                    c.solve_time, c.triangular_solve_time, c.eval_function_time, round(Int, time()))
    rep > 0 && (open(io -> println(io, line), OUT, "a"); println(line); flush(stdout))
end
const REPS = parse(Int, get(ENV, "REPS", "2"))
for (label, tun) in (("default_system", nothing), ("cdna_system", CDNA)), rep in 0:REPS
    onef(label, tun, rep)
end
@eval SparseDirectSolver.device_fence(::AMDGPU.ROCDeviceArray) =
    AMDGPU.UnsafeAtomics.fence(AMDGPU.UnsafeAtomics.seq_cst, AMDGPU.syncscope_agent)
for (label, tun) in (("default_agent", nothing), ("cdna_agent", CDNA)), rep in 0:REPS
    onef(label, tun, rep)
end
println("FENCE2_DONE")
