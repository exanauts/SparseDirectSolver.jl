# One tuning round on the MI210 with the agent-scope device_fence of exanauts/SparseDirectSolver.jl#209
# (installed here at run time, as in the PR). case78484, fused, MadNLP #781. Grid over the knobs that moved
# before: workgroup {128, 256} x solve_workgroup {64, 128, 256} x subtree_budgets {[8192], [16384],
# [8192, 16384], [32768]}. The AMD default (workgroup 256, solve 64, [8192]) is re-run after every 6 configs
# to track runner drift. Two runs per config (the first compiles); one CSV row per run, flushed, to tune4.csv.
include(get(ENV, "ACOPF", joinpath(@__DIR__, "acopf.jl")))
using SparseDirectSolver: SDSTuning
const UA = AMDGPU.UnsafeAtomics
@eval SparseDirectSolver.device_fence(::AMDGPU.ROCDeviceArray) = $(UA).fence($(UA).seq_cst, AMDGPU.syncscope_agent)
const OUT = joinpath(get(ENV, "TUNE_OUT", @__DIR__), "tune4.csv")
open(io -> println(io, "label,workgroup,solve_workgroup,budgets,run,status,iter,total_s,factorization_s,solve_s,eval_s,timestamp"), OUT, "w")
data = load("pglib_opf_case78484_epigrids", Float64)
base = (preset = MadNLPCore.CondensedPreset, linear_solver = MadCore.SDSSolver, tol = 1e-8, sds_fused = true,
        print_level = MadCore.ERROR, max_iter = 3000)
function onerun(tun)
    m = acopf(data, Float64; backend = BACKEND)
    t = @elapsed (r = madnlp(m; base..., sds_tuning = tun))
    c = r.counters
    return @sprintf("%s,%d,%.3f,%.3f,%.3f,%.3f", r.status, r.iter, t, c.factorization_time, c.solve_time, c.eval_function_time)
end
tun(wg, swg, bud) = SDSTuning(; wides = :merged, subtree_budgets = bud, workgroup = wg, spin_cap = 16, solve_workgroup = swg)
grid = [(wg, swg, bud) for bud in ([8192], [16384], [8192, 16384], [32768]) for wg in (128, 256) for swg in (64, 128, 256)]
default = (256, 64, [8192])
order = Any[]
for (i, c) in enumerate(grid)
    (i - 1) % 6 == 0 && push!(order, ("default", default))
    push!(order, ("grid", c))
end
push!(order, ("default", default))
for (label, (wg, swg, bud)) in order, k in 1:2
    row = try
        Base.invokelatest(onerun, tun(wg, swg, bud))
    catch e
        "ERROR:" * replace(sprint(showerror, e)[1:min(end, 120)], r"[,\n]" => ";") * ",,,,,"
    end
    line = "$label,$wg,$swg,$(join(bud, ' ')),$k,$row,$(round(Int, time()))"
    open(io -> println(io, line), OUT, "a"); println(line); flush(stdout)
end
