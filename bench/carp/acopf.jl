# Polar ACOPF (pglib) on MadNLP #781 (branch recover-gpu-perf) + SparseDirectSolver 0.4.1, on AMD (ROCm) or
# Intel (oneAPI). Start with `./start amd` or `./start intel` (loads this file for that GPU), then e.g.
#
#   solve("pglib_opf_case2869_pegase")                          # Float64 (AMD), SDS fused chosen by SDS
#   solve("pglib_opf_case2869_pegase"; T = Float32, tol = 1e-4) # Intel: FP64 is emulated (./start sets it)
#   solve("pglib_opf_case78484_epigrids"; fused = false, reps = 1)
#   solve(case; print_level = MadCore.INFO)                     # any extra keyword goes to madnlp
#
# Each run builds the model again; the first run of a session includes compilation.
const GPU = get(ENV, "GPU", "amd")
if GPU == "amd"
    using AMDGPU, RocMadNLP; const BACKEND = ROCBackend(); const DV = ROCVector
else
    using oneAPI, OneMadNLP; const BACKEND = oneAPIBackend(); const DV = oneVector
end
using ExaModels, MadNLPCore, SparseDirectSolver, ExaPowerIO, LinearAlgebra, Printf
import MadCore
if GPU == "intel"                                   # oneAPI.jl has no sort! of tuple vectors
    include(joinpath(@__DIR__, "MadCoreKA.jl")); using .MadCoreKA
    MadCoreKA.install_tuple_sorts!(DV)
end

_tconv(::Type{T}, x::AbstractFloat) where {T} = T(x)
_tconv(::Type{T}, x::Integer) where {T} = x
_tconv(::Type{T}, x::Tuple) where {T} = map(y -> _tconv(T, y), x)
_tconv(::Type{T}, x::NamedTuple{K}) where {T, K} = NamedTuple{K}(map(y -> _tconv(T, y), values(x)))
_tconv(::Type{T}, v::AbstractVector) where {T} = [_tconv(T, x) for x in v]
_tconv(::Type{T}, x) where {T} = (K = fieldnames(typeof(x)); NamedTuple{K}(map(k -> _tconv(T, getfield(x, k)), K)))

function load(case, ::Type{T}) where {T}
    d = ExaPowerIO.parse_matpower(case * ".m"; library = :pglib)
    data = (bus = d.bus, gen = d.gen, arc = d.arc, branch = d.branch,
            ref_buses = [i for i in 1:length(d.bus) if d.bus[i].type == 3],
            vmax = [b.vmax for b in d.bus], vmin = [b.vmin for b in d.bus],
            pmax = [g.pmax for g in d.gen], pmin = [g.pmin for g in d.gen],
            qmax = [g.qmax for g in d.gen], qmin = [g.qmin for g in d.gen],
            angmax = [b.angmax for b in d.branch], angmin = [b.angmin for b in d.branch],
            rate_a = [a.rate_a for a in d.arc])
    return NamedTuple{keys(data)}(map(v -> _tconv(T, v), values(data)))
end

function acopf(data, ::Type{T}; backend = nothing) where {T}
    dv = NamedTuple{keys(data)}(map(v -> ExaModels.convert_array(v, backend), values(data)))
    c = ExaCore(T; backend, concrete = Val(true))
    nb, ng, na, nl = length(data.bus), length(data.gen), length(data.arc), length(data.branch)
    @add_var(c, va, nb)
    @add_var(c, vm, nb; start = fill(one(T), nb), lvar = data.vmin, uvar = data.vmax)
    @add_var(c, pg, ng; lvar = data.pmin, uvar = data.pmax)
    @add_var(c, qg, ng; lvar = data.qmin, uvar = data.qmax)
    @add_var(c, p, na; lvar = -data.rate_a, uvar = data.rate_a)
    @add_var(c, q, na; lvar = -data.rate_a, uvar = data.rate_a)
    @add_obj(c, g.c[1] * pg[g.i]^2 + g.c[2] * pg[g.i] + g.c[3] for g in dv.gen)
    @add_con(c, va[i] for i in dv.ref_buses)
    @add_con(c, p[b.f_idx] - b.c5 * vm[b.f_bus]^2 - b.c3 * (vm[b.f_bus] * vm[b.t_bus] * cos(va[b.f_bus] - va[b.t_bus])) -
                b.c4 * (vm[b.f_bus] * vm[b.t_bus] * sin(va[b.f_bus] - va[b.t_bus])) for b in dv.branch)
    @add_con(c, q[b.f_idx] + b.c6 * vm[b.f_bus]^2 + b.c4 * (vm[b.f_bus] * vm[b.t_bus] * cos(va[b.f_bus] - va[b.t_bus])) -
                b.c3 * (vm[b.f_bus] * vm[b.t_bus] * sin(va[b.f_bus] - va[b.t_bus])) for b in dv.branch)
    @add_con(c, p[b.t_idx] - b.c7 * vm[b.t_bus]^2 - b.c1 * (vm[b.t_bus] * vm[b.f_bus] * cos(va[b.t_bus] - va[b.f_bus])) -
                b.c2 * (vm[b.t_bus] * vm[b.f_bus] * sin(va[b.t_bus] - va[b.f_bus])) for b in dv.branch)
    @add_con(c, q[b.t_idx] + b.c8 * vm[b.t_bus]^2 + b.c2 * (vm[b.t_bus] * vm[b.f_bus] * cos(va[b.t_bus] - va[b.f_bus])) -
                b.c1 * (vm[b.t_bus] * vm[b.f_bus] * sin(va[b.t_bus] - va[b.f_bus])) for b in dv.branch)
    @add_con(c, va[b.f_bus] - va[b.t_bus] for b in dv.branch; lcon = data.angmin, ucon = data.angmax)
    @add_con(c, cp, b.pd + b.gs * vm[b.i]^2 for b in dv.bus)
    @add_con(c, cq, b.qd - b.bs * vm[b.i]^2 for b in dv.bus)
    @add_con!(c, cp, a.bus => p[a.i] for a in dv.arc)
    @add_con!(c, cq, a.bus => q[a.i] for a in dv.arc)
    @add_con!(c, cp, g.bus => -pg[g.i] for g in dv.gen)
    @add_con!(c, cq, g.bus => -qg[g.i] for g in dv.gen)
    @add_con(c, p[b.f_idx]^2 + q[b.f_idx]^2 - b.rate_a^2 for b in dv.branch; lcon = fill(T(-Inf), nl))
    @add_con(c, p[b.t_idx]^2 + q[b.t_idx]^2 - b.rate_a^2 for b in dv.branch; lcon = fill(T(-Inf), nl))
    return ExaModel(c; prod = true)
end

function solve(case; T = Float64, fused = nothing, reps = 2, tol = (T === Float32 ? 1e-4 : 1e-8), kw...)
    data = load(case, T)
    opts = (preset = MadNLPCore.CondensedPreset, linear_solver = MadCore.SDSSolver, tol = tol, sds_fused = fused,
            print_level = MadCore.ERROR, max_iter = 3000, kw...)
    r = nothing
    for k in 1:reps
        m = acopf(data, T; backend = BACKEND)
        t = @elapsed (r = madnlp(m; opts...))
        c = r.counters
        @printf("%s %s %s run %d: %s, %d it, obj %.10e, %.2f s (factorization %.2f, solve %.2f, eval %.2f)\n",
                case, GPU, T, k, r.status, r.iter, Float64(r.objective), t, c.factorization_time,
                c.solve_time, c.eval_function_time)
    end
    return r
end
