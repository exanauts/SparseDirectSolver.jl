# Fence-scope experiment on Intel (oneAPI). SDS's oneAPI extension defines no `device_fence`, so the fused
# kernels use the fallback `Threads.atomic_fence()` (system scope). Measures (B) one counter hand-off with a
# system-scope, a device-scope and no fence, and (C) case78484 fused (default tuning, 2 runs each) before and
# after overriding `device_fence(::oneDeviceArray)` with a device-scope fence (SDS itself is not edited).
# key=value lines appended to fence.txt as each result arrives.
ENV["GPU"] = "intel"
include(joinpath(@__DIR__, "acopf.jl"))
import KernelAbstractions as KA
using Atomix
const SI = oneAPI.SPIRVIntrinsics
const OUT = joinpath(get(ENV, "TUNE_OUT", @__DIR__), "fence.txt")
rm(OUT; force = true)
rec(k, v) = (open(io -> println(io, "$k=$v"), OUT, "a"); println("$k=$v"); flush(stdout))
rec("device", string(oneAPI.device()))

@inline fence_system() = Threads.atomic_fence()
@inline fence_device() = SI.atomic_work_item_fence(SI.GLOBAL_MEM_FENCE, SI.memory_order_seq_cst, SI.memory_scope_device)
@inline fence_none() = nothing
const FENCES = (system = fence_system, device = fence_device, none = fence_none)

KA.@kernel function chain_kernel!(flag, ::Val{F}) where {F}
    g = KA.@index(Group, Linear)
    l = KA.@index(Local, Linear)
    if l == 1
        if g > 1
            while (Atomix.@atomic flag[g - 1] += Int32(0)) == Int32(0)
            end
        end
        F()
        Atomix.@atomic flag[g] = Int32(1)
    end
end
function chain_time(n, f; wg = 64, reps = 20)
    flag = KA.zeros(BACKEND, Int32, n)
    k = chain_kernel!(BACKEND, wg)
    k(flag, Val(f); ndrange = wg * n); KA.synchronize(BACKEND)
    ts = Float64[]
    for _ in 1:reps
        fill!(flag, 0); KA.synchronize(BACKEND)
        push!(ts, @elapsed (k(flag, Val(f); ndrange = wg * n); KA.synchronize(BACKEND)))
    end
    return sort(ts)[cld(reps, 2)]
end
for (name, f) in pairs(FENCES)
    t1 = chain_time(1, f); tn = chain_time(1024, f)
    rec("hop_us_$(name)", round((tn - t1) / 1023 * 1e6; digits = 3))
end

data = load("pglib_opf_case78484_epigrids", Float64)
opts = (preset = MadNLPCore.CondensedPreset, linear_solver = MadCore.SDSSolver, tol = 1e-8, sds_fused = true,
        print_level = MadCore.ERROR, max_iter = 3000)
function onerun()
    m = acopf(data, Float64; backend = BACKEND)
    t = @elapsed (r = madnlp(m; opts...))
    c = r.counters
    return "$(r.status) $(r.iter)it total=$(round(t; digits = 2)) fact=$(round(c.factorization_time; digits = 2)) solve=$(round(c.solve_time; digits = 2))"
end
for k in 1:2
    rec("solver_systemfence_run$k", Base.invokelatest(onerun))
end
@eval SparseDirectSolver.device_fence(::oneAPI.oneDeviceArray) =
    $(SI).atomic_work_item_fence($(SI).GLOBAL_MEM_FENCE, $(SI).memory_order_seq_cst, $(SI).memory_scope_device)
for k in 1:2
    rec("solver_devicefence_run$k", Base.invokelatest(onerun))
end
