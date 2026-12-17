# v1, case78484: interleaved A/B of device_fence in ONE process: system (SDS fallback) vs device scope (seq_cst),
# switched by redefining the method (the fused kernels recompile at the switch). 4 rounds x (1 warm-up + 2 timed) per side.
ENV["GPU"] = "intel"
include(joinpath(@__DIR__, "acopf.jl"))
using SparseDirectSolver: SDSTuning
const SI = oneAPI.SPIRVIntrinsics
const OUT = joinpath(@__DIR__, "fenceab.csv")
open(io -> println(io, "fence,round,rep,status,iter,total_s,factorization_s,solve_s,eval_s,timestamp"), OUT, "w")
setfence(f) = f == :device ?
    (@eval SparseDirectSolver.device_fence(::oneAPI.oneDeviceArray) =
        $(SI).atomic_work_item_fence($(SI).GLOBAL_MEM_FENCE, $(SI).memory_order_seq_cst, $(SI).memory_scope_device)) :
    (@eval SparseDirectSolver.device_fence(::oneAPI.oneDeviceArray) = Threads.atomic_fence())
data = load("pglib_opf_case78484_epigrids", Float64)
tun = SDSTuning(; wides = :merged, subtree_budgets = [8192], workgroup = 256, spin_cap = 16, solve_workgroup = 256)
function onerun()
    m = acopf(data, Float64; backend = BACKEND)
    local r
    t = @elapsed (r = madnlp(m; preset = MadNLPCore.CondensedPreset, linear_solver = MadCore.SDSSolver, tol = 1e-8,
                             sds_fused = true, print_level = MadCore.ERROR, max_iter = 3000, sds_tuning = tun))
    c = r.counters
    @sprintf("%s,%d,%.3f,%.3f,%.3f,%.3f", r.status, r.iter, t, c.factorization_time, c.solve_time, c.eval_function_time)
end
for rnd in 1:4, f in (:system, :device)
    setfence(f)
    Base.invokelatest(onerun)                       # warm-up: recompiles the kernels for this fence
    for rep in 1:2
        line = "$f,$rnd,$rep,$(Base.invokelatest(onerun)),$(round(Int, time()))"
        open(io -> println(io, line), OUT, "a"); println(line); flush(stdout)
    end
end
