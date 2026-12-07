# Critical-path probe, case78484 fused (MadNLP #781, CondensedPreset + SDSSolver, Float64, MI210-best tuning).
# (1) SDS analysis stats: supernodal schedule depth (sdepth), supernodes, nnz(L), flops.
# (2) Calls per IPM run: factorize! and triangular solves, from counting wrappers; time per call.
# (3) Hop latency microbenchmark: a chain of N workgroups, each spinning on its predecessor's flag
#     (atomic load) and then setting its own; time(N) / N is one dependency handoff on this GPU.
# Writes key=value lines to probe.txt (TUNE_OUT or this directory) as each result arrives.
include(get(ENV, "ACOPF", joinpath(@__DIR__, "acopf.jl")))
using SparseDirectSolver: SDSTuning
import KernelAbstractions as KA
using Atomix
const OUT = joinpath(get(ENV, "TUNE_OUT", @__DIR__), "probe.txt")
rm(OUT; force = true)
rec(k, v) = (open(io -> println(io, "$k=$v"), OUT, "a"); println("$k=$v"); flush(stdout))
rec("device", string(KA.device(BACKEND)))
try; rec("device_name", string(AMDGPU.device())); catch; end

# (3) hop latency first: independent of the solver
KA.@kernel function chain_kernel!(flag)
    g = KA.@index(Group, Linear)
    l = KA.@index(Local, Linear)
    if l == 1
        if g > 1
            while (Atomix.@atomic flag[g - 1]) == Int32(0)
            end
        end
        Atomix.@atomic flag[g] = Int32(1)
    end
end
function chain_time(n; wg = 64, reps = 20)
    flag = KA.zeros(BACKEND, Int32, n)
    k = chain_kernel!(BACKEND, wg)
    k(flag; ndrange = wg * n); KA.synchronize(BACKEND)
    ts = Float64[]
    for _ in 1:reps
        fill!(flag, 0); KA.synchronize(BACKEND)
        t = @elapsed (k(flag; ndrange = wg * n); KA.synchronize(BACKEND))
        push!(ts, t)
    end
    @assert all(==(1), Array(flag))
    return sort(ts)[cld(reps, 2)]
end
t1 = chain_time(1); rec("chain_1_us", round(t1 * 1e6; digits = 2))
for n in (256, 1024, 4096)
    tn = chain_time(n)
    rec("chain_$(n)_us", round(tn * 1e6; digits = 1))
    rec("hop_us_n$(n)", round((tn - t1) / (n - 1) * 1e6; digits = 3))
end

# (2) counting wrappers around the SDS calls MadNLP makes
const SDSExt = Base.get_extension(MadCore, :MadCoreSDSExt)
const NFACT = Ref(0); const NSOLVE = Ref(0); const SDST = Ref(0.0); const SDSV = Float64[]
@eval function MadCore.factorize!(M::$(SDSExt).SDSState)
    NFACT[] += 1
    KA.synchronize(BACKEND); t0 = time()   # queued earlier work finishes outside the SDS window
    M.opt.sds_analysis_each_factorization ? SparseDirectSolver.analyze!(M.inner) : SparseDirectSolver.factorize!(M.inner)
    KA.synchronize(BACKEND); dt = time() - t0; SDST[] += dt; push!(SDSV, dt)
    M.improved = false
    return M
end
@eval function MadCore.solve_linear_system!(M::$(SDSExt).SDSState, xb)
    NSOLVE[] += 1
    SparseDirectSolver.solve!(M.inner, xb)
    return xb
end
tun = SDSTuning(; wides = :merged, subtree_budgets = [8192, 16384], workgroup = 128, spin_cap = 16, solve_workgroup = 64)
data = load("pglib_opf_case78484_epigrids", Float64)
opts = (preset = MadNLPCore.CondensedPreset, linear_solver = MadCore.SDSSolver, tol = 1e-8, sds_fused = true,
        print_level = MadCore.ERROR, max_iter = 3000, sds_tuning = tun)
for k in 1:2
    NFACT[] = 0; NSOLVE[] = 0; SDST[] = 0.0; empty!(SDSV)
    m = acopf(data, Float64; backend = BACKEND)
    s = MadNLPCore.MadNLPSolver(MadNLPCore.ModelBarrier(m); opts...)
    local r
    t = @elapsed (r = Base.invokelatest(MadNLPCore.solve!, s))
    k == 1 && continue
    c = r.counters
    rec("iter", r.iter); rec("status", r.status); rec("total_s", round(t; digits = 3))
    rec("factorization_s", round(c.factorization_time; digits = 3)); rec("solve_s", round(c.solve_time; digits = 3))
    rec("triangular_solve_s", round(c.triangular_solve_time; digits = 3)); rec("kkt_mul_s", round(c.kkt_mul_time; digits = 3))
    rec("n_factorize", NFACT[]); rec("n_solve", NSOLVE[]); rec("ir_counter", c.ir)
    rec("ms_per_factorize", round(c.factorization_time / NFACT[] * 1e3; digits = 3))
    rec("ms_per_triangular_solve", round(c.triangular_solve_time / NSOLVE[] * 1e3; digits = 3))
    d = s.kkt.linear_solver                # SDSState -> KKTSolver -> FusedSolver -> DirectSolver
    while !hasproperty(d, :ordering)
        d = d.inner
    end
    st = d.ordering.stats
    for f in propertynames(st)
        v = getproperty(st, f)
        v isa Number && rec("sds_$(f)", v)
    end
    # (4) SDS alone on the final KKT matrix: 20 refactorizations and 20 solves, medians
    M = s.kkt.linear_solver
    while !(M.inner isa SparseDirectSolver.KKTSolver)   # wrappers -> SDSState
        M = M.inner
    end
    K = M.inner; F = K.inner
    v = sort(SDSV) .* 1e3
    rec("inrun_ms_first3", join(round.(SDSV[1:3] .* 1e3; digits = 1), " "))
    rec("inrun_ms_min_median_max", join(round.((v[1], v[cld(end, 2)], v[end]); digits = 1), " "))
    rec("inrun_ms_sum_top5", round(sum(v[end-4:end]); digits = 1))
    rec("inrun_sds_ms_per_factorize_synced", round(SDST[] / NFACT[] * 1e3; digits = 3))
    W = s.kkt.linear_solver
    chain = String[]; x = W
    while hasproperty(x, :inner); push!(chain, string(nameof(typeof(x)))); x = x.inner; end
    rec("wrapper_chain", join(chain, " > "))
    tw = Float64[]; for _ in 1:20; push!(tw, @elapsed (MadCore.factorize!(W); KA.synchronize(BACKEND))); end
    rec("wrapper_alone_ms_per_factorize", round(sort(tw)[10] * 1e3; digits = 3))
    rec("sds_pipeline", nameof(typeof(F)))
    hasproperty(F, :ldl) && rec("sds_ldl", F.ldl)
    tf = Float64[]; for _ in 1:20; push!(tf, @elapsed (SparseDirectSolver.factorize!(K); KA.synchronize(BACKEND))); end
    rec("sds_alone_ms_per_factorize", round(sort(tf)[10] * 1e3; digits = 3))
    xb = KA.ones(BACKEND, Float64, size(M.csc, 1))
    ts = Float64[]; for _ in 1:20; push!(ts, @elapsed (SparseDirectSolver.solve!(K, xb); KA.synchronize(BACKEND))); end
    rec("sds_alone_ms_per_solve", round(sort(ts)[10] * 1e3; digits = 3))
    rec("ms_per_factorize_per_level", round(c.factorization_time / NFACT[] * 1e3 / st.sdepth; digits = 4))
    rec("ms_per_solve_per_level", round(c.triangular_solve_time / NSOLVE[] * 1e3 / st.sdepth; digits = 4))
end
