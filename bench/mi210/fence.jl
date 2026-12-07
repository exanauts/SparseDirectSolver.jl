# Fence-scope experiment on AMD. SDS's AMDGPU extension defines no `device_fence`, so the fused kernels use the
# fallback `Threads.atomic_fence()`, a SYSTEM-scope seq_cst fence (the CUDA extension uses the gpu-scope
# `threadfence`, #154). Atomix 1.7 already issues its atomics at device (agent) scope.
# (A) ISA: count cache-maintenance instructions in a tiny kernel per fence variant.
# (B) Hop latency: a chain of workgroups handing off through a counter, with each fence variant.
# (C) case78484 fused (default tuning, 2 runs each): stock SDS, then with `device_fence` overridden to an
#     agent-scope fence (method added at run time; SDS itself is not edited).
# key=value lines appended to fence.txt as each result arrives.
include(get(ENV, "ACOPF", joinpath(@__DIR__, "acopf.jl")))
import KernelAbstractions as KA
using Atomix
const UA = AMDGPU.UnsafeAtomics
const OUT = joinpath(get(ENV, "TUNE_OUT", @__DIR__), "fence.txt")
rm(OUT; force = true)
rec(k, v) = (open(io -> println(io, "$k=$v"), OUT, "a"); println("$k=$v"); flush(stdout))
rec("device", string(AMDGPU.device()))

@inline fence_system() = Threads.atomic_fence()
@inline fence_agent() = UA.fence(UA.seq_cst, AMDGPU.syncscope_agent)
@inline fence_none() = nothing
const FENCES = (system = fence_system, agent = fence_agent, none = fence_none)

# (A) ISA
function isa_kernel!(y, ::Val{F}) where {F}
    i = AMDGPU.workitemIdx().x
    y[i] = 1.0
    F()
    y[i + 1] = 2.0
    return
end
for (name, f) in pairs(FENCES)
    y = AMDGPU.zeros(Float64, 4)
    io = IOBuffer()
    AMDGPU.@device_code_gcn io = io @roc launch = false isa_kernel!(y, Val(f))
    s = String(take!(io))
    ops = Dict{String, Int}()
    for m in eachmatch(r"\b(buffer_wbl2\w*|buffer_inv\w*|buffer_wbinvl1\w*|buffer_gl\w*_inv|global_wb\w*|global_inv\w*|s_waitcnt)\b", s)
        ops[m.match] = get(ops, m.match, 0) + 1
    end
    rec("isa_$(name)", join(sort(["$k:$v" for (k, v) in ops]), " "))
end

# (B) hop latency per fence variant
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

# (C) the solver, before and after the override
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
@eval SparseDirectSolver.device_fence(::AMDGPU.ROCDeviceArray) = $(UA).fence($(UA).seq_cst, AMDGPU.syncscope_agent)
for k in 1:2
    rec("solver_agentfence_run$k", Base.invokelatest(onerun))
end
