# v1 + synced timers (fused_v1_probe.jl in src/), case78484: one full MadNLP solve to get the final KKT factor, then
# 30 standalone solves unprobed (total ms per solve) and 30 probed (time per part and number of calls per solve).
ENV["GPU"] = "intel"
include(joinpath(@__DIR__, "acopf.jl"))
using SparseDirectSolver: SDSTuning
import KernelAbstractions as KA
const Fz = SparseDirectSolver.Fused
OUT = joinpath(@__DIR__, "solveprobe.txt")
rec(k, v) = (open(io -> println(io, "$k=$v"), OUT, "a"); println("$k=$v"); flush(stdout))
tun = SDSTuning(; wides = :merged, subtree_budgets = [8192], workgroup = 256, spin_cap = 16, solve_workgroup = 128)
data = load("pglib_opf_case78484_epigrids", Float64)
opts = (preset = MadNLPCore.CondensedPreset, linear_solver = MadCore.SDSSolver, tol = 1e-8, sds_fused = true,
        print_level = MadCore.ERROR, max_iter = 3000, sds_tuning = tun)
local s
for k in 1:2
    m = acopf(data, Float64; backend = BACKEND)
    global s = MadNLPCore.MadNLPSolver(MadNLPCore.ModelBarrier(m); opts...)
    t = @elapsed (r = Base.invokelatest(MadNLPCore.solve!, s))
    rec("run$(k)_total_s", round(t; digits = 3)); rec("run$(k)_status", r.status)
end
function unwrap(s)
    M = s.kkt.linear_solver
    while !(M.inner isa SparseDirectSolver.KKTSolver); M = M.inner; end
    D = M.inner.inner
    while !hasproperty(D, :symbolic); D = D.inner; end
    return M, M.inner, D
end
M, K, D = unwrap(s)
S = D.symbolic; plan = D.workspace.plan
rec("plan_entries", length(plan.kind))
for kd in unique(plan.kind); rec("plan_kind_$(kd)", count(==(kd), plan.kind)); end
rec("fronts_wider_than_MW", count(>(Fz.MW), S.schedule.width))
rec("max_front_width", maximum(S.schedule.width))
xb = KA.ones(BACKEND, Float64, size(M.csc, 1))
SparseDirectSolver.solve!(K, xb); KA.synchronize(BACKEND)
ts = Float64[]; for _ in 1:30; push!(ts, @elapsed (SparseDirectSolver.solve!(K, xb); KA.synchronize(BACKEND))); end
rec("ms_per_solve_unprobed_median", round(sort(ts)[15] * 1e3; digits = 3))
Fz.PROBE_ON[] = true; fill!(Fz.PROBE_T, 0); fill!(Fz.PROBE_N, 0)
tp = @elapsed (for _ in 1:30; SparseDirectSolver.solve!(K, xb); end; KA.synchronize(BACKEND))
Fz.PROBE_ON[] = false
rec("ms_per_solve_probed", round(tp / 30 * 1e3; digits = 3))
for (i, nm) in enumerate(("fused_fwd", "fused_bwd", "level_launches", "dense_calls"))
    rec("ms_per_solve_$(nm)", round(Fz.PROBE_T[i] / 30 * 1e3; digits = 3))
    rec("calls_per_solve_$(nm)", Fz.PROBE_N[i] / 30)
end
