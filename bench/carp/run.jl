# case78484 (Float64, tol 1e-8, CondensedPreset + SDSSolver, fused, Tamarind's best Intel tuning), REPS warm-or-cold runs
# in one process; one CSV row per run appended to results.csv. TAG names the fused.jl variant in src/.
ENV["GPU"] = "intel"
include(joinpath(@__DIR__, "acopf.jl"))
include(joinpath(@__DIR__, "hop.jl"))
using SparseDirectSolver: SDSTuning
# FENCE: system (SDS fallback Threads.atomic_fence) | device (seq_cst, device scope) | devacqrel (acq_rel, device scope)
const SI = oneAPI.SPIRVIntrinsics
const FENCE = get(ENV, "FENCE", "system")
if FENCE == "device"
    @eval SparseDirectSolver.device_fence(::oneAPI.oneDeviceArray) =
        $(SI).atomic_work_item_fence($(SI).GLOBAL_MEM_FENCE, $(SI).memory_order_seq_cst, $(SI).memory_scope_device)
elseif FENCE == "devacqrel"
    @eval SparseDirectSolver.device_fence(::oneAPI.oneDeviceArray) =
        $(SI).atomic_work_item_fence($(SI).GLOBAL_MEM_FENCE, $(SI).memory_order_acq_rel, $(SI).memory_scope_device)
end
println("fence = ", FENCE)
const TAG = get(ENV, "TAG", "v")
const OUT = joinpath(@__DIR__, "results.csv")
isfile(OUT) || open(io -> println(io, "tag,run,status,iter,obj,total_s,factorization_s,solve_s,eval_s,device,timestamp"), OUT, "w")
println(oneAPI.device()); hopreport()
include(joinpath(@__DIR__, "syncbench.jl")); syncbench(BACKEND, DV); flush(stdout)
data = load("pglib_opf_case78484_epigrids", Float64)
tun = SDSTuning(; wides = :merged, subtree_budgets = [8192], workgroup = 256, spin_cap = 16, solve_workgroup = 256)
for k in 1:parse(Int, get(ENV, "REPS", "3"))
    row = try
        m = acopf(data, Float64; backend = BACKEND)
        local r
        t = @elapsed (r = madnlp(m; preset = MadNLPCore.CondensedPreset, linear_solver = MadCore.SDSSolver, tol = 1e-8,
                                 sds_fused = true, print_level = MadCore.ERROR, max_iter = 3000, sds_tuning = tun))
        c = r.counters
        @sprintf("%s,%d,%.10e,%.3f,%.3f,%.3f,%.3f", r.status, r.iter, Float64(r.objective), t, c.factorization_time,
                 c.solve_time, c.eval_function_time)
    catch e
        "ERROR:" * replace(sprint(showerror, e)[1:min(end, 150)], r"[,\n]" => ";") * ",,,,,,"
    end
    line = "$TAG-$FENCE,$k,$row,$(replace(string(oneAPI.device()), ',' => ';')),$(round(Int, time()))"
    open(io -> println(io, line), OUT, "a"); println(line); flush(stdout)
end
